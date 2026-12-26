import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { getRealStockDataset } from '../src/quant/marketData';
import { normalizeToThscode } from '../src/quant/fuyaoClient';

const FUYAO_BASE_URL = 'https://fuyao.aicubes.cn';

export interface PitAnnualRecord {
  fy: number;
  /** Strict zero-lookahead date: actual report_date + 1 day (or statutory fallback YYYY+1-05-01). */
  effDate: string;
  periodEnd: string;
  rev: number | null;
  cost: number | null;
  opProfit: number | null;
  netProfit: number | null;
  equity: number | null;
  assets: number | null;
  debt: number | null;
  cash: number | null;
  ar: number | null;
  ocf: number | null;
  capex: number | null;
}

export interface PitDataset {
  generatedAt: string;
  source: 'fuyao_financials_batch_annual';
  stockCount: number;
  byCode: Record<string, PitAnnualRecord[]>;
}

function toNum(v: unknown): number | null {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function msToCstDatePlusDays(ms: number | null, addDays: number): string {
  if (ms === null || !Number.isFinite(ms)) return '';
  const d = new Date(ms + (8 * 3600 + addDays * 86400) * 1000);
  return d.toISOString().slice(0, 10);
}

async function fetchBatch(
  endpoint: string,
  thscodes: string[],
  apiKey: string
): Promise<Array<{ thscode: string; item: Array<Record<string, unknown>> }>> {
  const url = `${FUYAO_BASE_URL}/api/a-share/financials/${endpoint}?thscodes=${encodeURIComponent(
    thscodes.join(',')
  )}&period=annual&limit=12`;
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const res = await fetch(url, {
        headers: { 'X-api-key': apiKey, Accept: 'application/json' },
        signal: AbortSignal.timeout(15000),
      });
      if (res.status === 429) {
        await new Promise((r) => setTimeout(r, 1500 * attempt));
        continue;
      }
      if (!res.ok) {
        if (attempt === 4) return [];
        await new Promise((r) => setTimeout(r, 500 * attempt));
        continue;
      }
      const body = (await res.json()) as {
        code?: number;
        data?: { item?: Array<{ thscode?: string; item?: Array<Record<string, unknown>> }> };
      };
      if (body.code === 4001) {
        await new Promise((r) => setTimeout(r, 1500 * attempt));
        continue;
      }
      if (body.code !== 0 || !Array.isArray(body.data?.item)) return [];
      return body.data.item.map((x) => ({
        thscode: String(x.thscode || ''),
        item: Array.isArray(x.item) ? x.item : [],
      }));
    } catch {
      if (attempt === 4) return [];
      await new Promise((r) => setTimeout(r, 600 * attempt));
    }
  }
  return [];
}

async function main() {
  const apiKey = (process.env.HITHINK_FINANCE_API_KEY || '').trim();
  if (!apiKey) {
    throw new Error('Missing HITHINK_FINANCE_API_KEY env var.');
  }
  const outArg = process.argv.find((a) => a.startsWith('--out='));
  const outPath = path.resolve(
    outArg ? outArg.slice('--out='.length) : '/tmp/fuyao_pit_fundamentals.json.gz'
  );

  const sds = getRealStockDataset();
  if (!sds) throw new Error('Missing local stock dataset.');

  const codes = sds.stocks.map((s) => s.code);
  const thsToCode = new Map<string, string>();
  const thscodes: string[] = [];
  for (const c of codes) {
    const t = normalizeToThscode(c, true);
    if (t && !thsToCode.has(t)) {
      thsToCode.set(t, c);
      thscodes.push(t);
    }
  }

  const chunks: string[][] = [];
  for (let i = 0; i < thscodes.length; i += 10) chunks.push(thscodes.slice(i, i + 10));

  console.log(
    `[PIT] Fetching 12Y annual income/balance/cash-flow for ${thscodes.length} stocks (${chunks.length} batches x 3 statements = ${chunks.length * 3} reqs)...`
  );

  const byCodeYear = new Map<string, Map<number, PitAnnualRecord>>();
  const ensure = (code: string, fy: number): PitAnnualRecord => {
    let ym = byCodeYear.get(code);
    if (!ym) {
      ym = new Map();
      byCodeYear.set(code, ym);
    }
    let rec = ym.get(fy);
    if (!rec) {
      rec = {
        fy,
        effDate: `${fy + 1}-05-01`,
        periodEnd: `${fy}-12-31`,
        rev: null,
        cost: null,
        opProfit: null,
        netProfit: null,
        equity: null,
        assets: null,
        debt: null,
        cash: null,
        ar: null,
        ocf: null,
        capex: null,
      };
      ym.set(fy, rec);
    }
    return rec;
  };

  const t0 = Date.now();
  let done = 0;
  const totalTasks = chunks.length * 3;
  const tasks: Array<{ ep: string; chunk: string[] }> = [];
  for (const chunk of chunks) {
    tasks.push({ ep: 'income-statements-batch', chunk });
    tasks.push({ ep: 'balance-sheets-batch', chunk });
    tasks.push({ ep: 'cash-flow-statements-batch', chunk });
  }

  let cursor = 0;
  const CONCURRENCY = 6;
  const workers = Array.from({ length: CONCURRENCY }, async () => {
    while (cursor < tasks.length) {
      const idx = cursor++;
      const task = tasks[idx];
      const rows = await fetchBatch(task.ep, task.chunk, apiKey);
      for (const s of rows) {
        const code = thsToCode.get(s.thscode);
        if (!code) continue;
        for (const r of s.item) {
          const fy = Number(r.fiscal_year);
          if (!Number.isFinite(fy) || fy < 2013 || fy > 2026) continue;
          const rec = ensure(code, fy);
          const repMs = toNum(r.report_date_ms);
          const endMs = toNum(r.period_end_ms);
          if (endMs !== null) rec.periodEnd = msToCstDatePlusDays(endMs, 0);
          if (repMs !== null) {
            const safeEff = msToCstDatePlusDays(repMs, 1);
            // Keep the latest filing date across the 3 statements so no partial statement leaks early.
            if (!rec.effDate || safeEff > rec.effDate || rec.effDate === `${fy + 1}-05-01`) {
              rec.effDate = safeEff;
            }
          }
          if (task.ep === 'income-statements-batch') {
            rec.rev = toNum(r.operating_income);
            rec.cost = toNum(r.operating_costs);
            rec.opProfit = toNum(r.operating_profit);
            rec.netProfit = toNum(r.parent_holder_net_profit) ?? toNum(r.net_profit);
          } else if (task.ep === 'balance-sheets-batch') {
            rec.equity = toNum(r.holder_equity_total);
            rec.assets = toNum(r.assets_total);
            rec.debt = toNum(r.total_debt);
            rec.cash = toNum(r.cash);
            rec.ar = toNum(r.accounts_receivable);
          } else {
            rec.ocf = toNum(r.act_cash_flow_net);
            rec.capex = toNum(r.pay_fixed_assets_etc_cash);
          }
        }
      }
      done++;
      if (done % 60 === 0 || done === totalTasks) {
        console.log(`[PIT] Progress ${done}/${totalTasks} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
      }
    }
  });
  await Promise.all(workers);

  const byCode: Record<string, PitAnnualRecord[]> = {};
  for (const [code, ym] of byCodeYear.entries()) {
    byCode[code] = Array.from(ym.values()).sort((a, b) => a.effDate.localeCompare(b.effDate) || a.fy - b.fy);
  }

  const payload: PitDataset = {
    generatedAt: new Date().toISOString(),
    source: 'fuyao_financials_batch_annual',
    stockCount: Object.keys(byCode).length,
    byCode,
  };
  const gz = zlib.gzipSync(Buffer.from(JSON.stringify(payload), 'utf8'));
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, gz);
  console.log(
    `[PIT] Saved ${outPath}: stocks=${payload.stockCount}, size=${(gz.length / 1024).toFixed(1)} KB, elapsed=${((Date.now() - t0) / 1000).toFixed(1)}s`
  );
}

main().catch((err) => {
  console.error('[PIT] Fatal:', err);
  process.exit(1);
});
