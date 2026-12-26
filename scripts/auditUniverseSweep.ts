import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  getRealMarketDataset,
  getRealStockDataset,
  RealMarketDataset,
  RealStockDataset,
} from '../src/quant/marketData';
import { STRATEGY_V10_CONFIG } from '../src/quant/constants';
import {
  V10_ULT8_SLEEVES,
  V6TuningParams,
  computeCausalInvVolSleeveWeights,
  evalCoreSimulationMetrics,
  quantizeMergedTargetBasket,
} from '../src/quant/backtestEngine';
import { EquityPoint } from '../src/quant/types';

type Mode = 'audit' | 'sweep' | 'merge';
type PackKey = 'exec_base' | 'exec_turnover' | 'exec_gap_guard' | 'exec_fee_park';

interface BucketStat {
  trades: number;
  annTurnover: number;
  feeDragPct: number;
  feesRmb: number;
  minFeeHits: number;
}

interface TickerStat {
  id: string;
  label: string;
  assetType: 'stock' | 'etf';
  trades: number;
  tradedAmtRmb: number;
  feesRmb: number;
  toSharePct: number;
}

interface ExecDiag {
  principalRmb: number;
  maxHoldings: number;
  avgHoldings: number;
  avgCashPct: number;
  avgParkPct: number;
  totalTrades: number;
  annualTurnover: number;
  totalFeesRmb: number;
  feeDragPct: number;
  minFeeHits: number;
  slippageBps: number;
  parkMode: 'none' | 'bond';
  stkDriftBand: number;
  etfDriftBand: number;
  stkMinTradeRmb: number;
  freezeStkResize: boolean;
  parkEtfUsed?: string;
  buckets: {
    stkFull: BucketStat;
    stkResize: BucketStat;
    etfFull: BucketStat;
    etfResize: BucketStat;
  };
  topTickers?: TickerStat[];
}

interface SegmentStats {
  cagr: number;
  maxDd: number;
  days: number;
}

interface RunMetrics {
  cagr: number;
  maxDrawdown: number;
  annualVol: number;
  sharpe: number;
  calmar: number;
  isCagr: number;
  isMaxDd: number;
  oosCagr: number;
  oosMaxDd: number;
  y2026: number;
  y2026Dd: number;
  posYears: number;
  totalYears: number;
  yearly: string;
  avgAnnualTurnover?: number;
  totalCostPct?: number;
  elapsedSec: number;
}

interface CandidateResult {
  id: string;
  pack: PackKey | 'blend';
  group: 'sleeve' | 'ensemble' | 'single_acct';
  description: string;
  combined: RunMetrics | null;
  extra800: RunMetrics | null;
  combinedNav?: number[];
  extra800Nav?: number[];
  combinedExec?: ExecDiag;
  extra800Exec?: ExecDiag;
}

interface UniverseSummary {
  label: string;
  total: number;
  aliveLast: number;
  aliveDec26: number;
  pre2026End: number;
  pre2025End: number;
  stCount: number;
  pre2016: number;
  post2020: number;
  boards: Record<string, number>;
  ewCagr: number | null;
  ewMaxDd: number | null;
  ewMult: number | null;
  inactiveSamples: string[];
}

interface AuditMetaReport {
  generatedAt: string;
  dateStart: string;
  dateEnd: string;
  totalDates: number;
  dateMismatchCount: number;
  csi300Cagr: number;
  csi1000Cagr: number;
  universes: UniverseSummary[];
}

interface SingleAccountOptions {
  id: string;
  pack: PackKey;
  description: string;
  principalRmb: number;
  maxHoldings?: number;
  stkDriftBand: number;
  etfDriftBand: number;
  stkMinTradeRmb: number;
  etfMinTradeRmb?: number;
  freezeStkResize?: boolean;
  parkMode?: 'none' | 'bond';
  slippageBps?: number;
  volWin?: number;
  collectTopTickers?: boolean;
  /** Skip stock BUY/ADD when causal 09:25 open gap vs prior close exceeds this fraction (e.g. 0.035 = +3.5%). */
  maxBuyGapPct?: number;
  /** Override stock commission rate (default 0.00025 = 2.5bps). */
  stkCommRate?: number;
  /** If true, waive ¥5 min commission (免五券商实测). */
  noMin5?: boolean;
  /** Minimum holding bars before allowing stock SELL/REDUCE (prevents T+1 whipsaw churn). */
  stkMinHoldBars?: number;
}

const OUT_DIR = path.resolve(process.cwd(), 'audit-results');
const BASE_SPLIT_COUNT = 462;

function getArg(name: string, fallback = ''): string {
  const prefix = `--${name}=`;
  const hit = process.argv.find((a) => a.startsWith(prefix));
  return hit ? hit.slice(prefix.length) : fallback;
}

function sliceStockDataset(sds: RealStockDataset, start: number, end: number): RealStockDataset {
  const stocks = sds.stocks.slice(start, end).map((m, i) => ({ ...m, idx: i }));
  return {
    ...sds,
    stocks,
    adjCloseMat: sds.adjCloseMat.slice(start, end),
    openMat: sds.openMat.slice(start, end),
    highMat: sds.highMat.slice(start, end),
    lowMat: sds.lowMat.slice(start, end),
    amtWanMat: sds.amtWanMat.slice(start, end),
    retMat: sds.retMat.slice(start, end),
  };
}

function calcSegmentStats(series: EquityPoint[], tradingDaysPerYear: number): SegmentStats {
  if (series.length < 2) return { cagr: 0, maxDd: 0, days: series.length };
  const e0 = series[0].strategyNav;
  const e1 = series[series.length - 1].strategyNav;
  const yrs = (series.length - 1) / tradingDaysPerYear;
  const cagr = e0 > 0 && e1 > 0 && yrs > 0 ? Math.pow(e1 / e0, 1 / yrs) - 1 : 0;
  let peak = e0;
  let maxDd = 0;
  for (const pt of series) {
    const v = pt.strategyNav;
    if (v > peak) peak = v;
    if (peak > 0) {
      const dd = (peak - v) / peak;
      if (dd > maxDd) maxDd = dd;
    }
  }
  return { cagr, maxDd, days: series.length };
}

function computeEwStats(
  sds: RealStockDataset,
  startIdx: number,
  endIdx: number,
  evalStartBar: number,
  tradingDaysPerYear: number
): { ewCagr: number; ewMaxDd: number; ewMult: number } {
  const T = sds.dates.length;
  let eq = 1;
  let peak = 1;
  let maxDd = 0;
  let days = 0;
  for (let t = evalStartBar + 1; t < T; t++) {
    let sum = 0;
    let cnt = 0;
    for (let j = startIdx; j < endIdx; j++) {
      const meta = sds.stocks[j];
      if (t <= meta.firstBarIdx || t > meta.lastBarIdx) continue;
      if (sds.amtWanMat[j][t] <= 0) continue;
      const c0 = sds.adjCloseMat[j][t - 1];
      const c1 = sds.adjCloseMat[j][t];
      if (c0 > 0 && c1 > 0) {
        const r = c1 / c0 - 1;
        if (r > -0.5 && r < 1.0) {
          sum += r;
          cnt++;
        }
      }
    }
    if (cnt >= 10) {
      eq *= 1 + sum / cnt;
      if (eq > peak) peak = eq;
      const dd = (peak - eq) / peak;
      if (dd > maxDd) maxDd = dd;
      days++;
    }
  }
  const yrs = days / tradingDaysPerYear;
  return {
    ewCagr: yrs > 0 ? Math.pow(eq, 1 / yrs) - 1 : 0,
    ewMaxDd: maxDd,
    ewMult: eq,
  };
}

interface RunOneOutput {
  metrics: RunMetrics;
  dates: string[];
  nav: number[];
  series: EquityPoint[];
  dailyTargetsByDate: Record<string, Record<string, number>>;
}

function runOne(
  sds: RealStockDataset,
  ds: RealMarketDataset,
  useMinuteExec: boolean,
  tuningBase: V6TuningParams,
  override: Partial<V6TuningParams>
): RunOneOutput {
  const t0 = Date.now();
  const cfg = {
    ...STRATEGY_V10_CONFIG,
    v10Profile: 'growth' as const,
    useMinuteExec,
    useAntiDistressFilter: false,
  };
  const tuning: V6TuningParams = { ...tuningBase, ...override };
  const m = evalCoreSimulationMetrics(cfg, ds, sds, tuning, true);
  const isStats = calcSegmentStats(
    m.series.filter((p) => p.date <= '2020-12-31'),
    ds.tradingDaysPerYear
  );
  const oosStats = calcSegmentStats(
    m.series.filter((p) => p.date >= '2021-01-01'),
    ds.tradingDaysPerYear
  );
  const posYears = m.yearlyStats.filter((y) => y.strategyReturn > 0).length;
  const yearly = m.yearlyStats
    .map((y) => `${y.year.slice(2)}:${(y.strategyReturn * 100).toFixed(1)}%`)
    .join(' ');
  const nav0 = m.series[0]?.strategyNav || 1;
  const dates = m.series.map((p) => p.date);
  const nav = m.series.map((p) => Number((p.strategyNav / nav0).toFixed(5)));
  return {
    metrics: {
      cagr: m.cagr,
      maxDrawdown: m.maxDrawdown,
      annualVol: m.annualVol,
      sharpe: m.sharpe,
      calmar: m.calmar,
      isCagr: isStats.cagr,
      isMaxDd: isStats.maxDd,
      oosCagr: oosStats.cagr,
      oosMaxDd: oosStats.maxDd,
      y2026: m.y2026,
      y2026Dd: m.y2026Dd,
      posYears,
      totalYears: m.yearlyStats.length,
      yearly,
      avgAnnualTurnover: (m.avgTurnover ?? 0) * ds.tradingDaysPerYear,
      totalCostPct: m.totalCostPct ?? 0,
      elapsedSec: Number(((Date.now() - t0) / 1000).toFixed(1)),
    },
    dates,
    nav,
    series: m.series,
    dailyTargetsByDate: (m as { dailyTargetsByDate?: Record<string, Record<string, number>> })
      .dailyTargetsByDate ?? {},
  };
}

function evalNavMetrics(dates: string[], nav: number[], annFactor: number): RunMetrics {
  const n = Math.min(dates.length, nav.length);
  if (n < 2) {
    return {
      cagr: 0,
      maxDrawdown: 0,
      annualVol: 0,
      sharpe: 0,
      calmar: 0,
      isCagr: 0,
      isMaxDd: 0,
      oosCagr: 0,
      oosMaxDd: 0,
      y2026: 0,
      y2026Dd: 0,
      posYears: 0,
      totalYears: 0,
      yearly: '',
      elapsedSec: 0,
    };
  }
  const endNav = nav[n - 1] / nav[0];
  const years = Math.max(0.5, n / annFactor);
  const cagr = endNav > 0 ? Math.pow(endNav, 1 / years) - 1 : 0;
  const dailyRets: number[] = [];
  let peak = nav[0];
  let maxDd = 0;
  for (let i = 0; i < n; i++) {
    if (nav[i] > peak) peak = nav[i];
    if (peak > 0) {
      const dd = (peak - nav[i]) / peak;
      if (dd > maxDd) maxDd = dd;
    }
    if (i > 0 && nav[i - 1] > 0) dailyRets.push(nav[i] / nav[i - 1] - 1);
  }
  const meanD = dailyRets.reduce((a, b) => a + b, 0) / Math.max(1, dailyRets.length);
  const varD =
    dailyRets.reduce((a, b) => a + (b - meanD) ** 2, 0) / Math.max(1, dailyRets.length - 1);
  const annualVol = Math.sqrt(varD * annFactor);
  const sharpe = annualVol > 1e-6 ? (cagr - 0.02) / annualVol : 0;
  const calmar = maxDd > 1e-6 ? cagr / maxDd : 0;

  const calcSeg = (pred: (d: string) => boolean) => {
    const idxs: number[] = [];
    for (let i = 0; i < n; i++) if (pred(dates[i])) idxs.push(i);
    if (idxs.length < 2) return { cagr: 0, dd: 0 };
    const e0 = nav[idxs[0]];
    const e1 = nav[idxs[idxs.length - 1]];
    const yrs = (idxs.length - 1) / annFactor;
    const sc = e0 > 0 && e1 > 0 && yrs > 0 ? Math.pow(e1 / e0, 1 / yrs) - 1 : 0;
    let pk = e0;
    let mdd = 0;
    for (const k of idxs) {
      if (nav[k] > pk) pk = nav[k];
      if (pk > 0) {
        const dd = (pk - nav[k]) / pk;
        if (dd > mdd) mdd = dd;
      }
    }
    return { cagr: sc, dd: mdd };
  };

  const isSeg = calcSeg((d) => d <= '2020-12-31');
  const oosSeg = calcSeg((d) => d >= '2021-01-01');

  const yearsMap = new Map<string, { start: number; end: number; peak: number; dd: number }>();
  for (let i = 0; i < n; i++) {
    const yr = dates[i].slice(0, 4);
    const prevVal = i > 0 ? nav[i - 1] : nav[0];
    let rec = yearsMap.get(yr);
    if (!rec) {
      rec = { start: prevVal, end: nav[i], peak: nav[i], dd: 0 };
      yearsMap.set(yr, rec);
    } else {
      rec.end = nav[i];
      if (nav[i] > rec.peak) rec.peak = nav[i];
      if (rec.peak > 0) {
        const dd = (rec.peak - nav[i]) / rec.peak;
        if (dd > rec.dd) rec.dd = dd;
      }
    }
  }
  const yrKeys = [...yearsMap.keys()].sort();
  let posYears = 0;
  const yrParts: string[] = [];
  let y2026 = 0;
  let y2026Dd = 0;
  for (const yr of yrKeys) {
    const rec = yearsMap.get(yr)!;
    const ret = rec.start > 0 ? rec.end / rec.start - 1 : 0;
    if (ret > 0) posYears++;
    yrParts.push(`${yr.slice(2)}:${(ret * 100).toFixed(1)}%`);
    if (yr === '2026') {
      y2026 = ret;
      y2026Dd = rec.dd;
    }
  }

  return {
    cagr,
    maxDrawdown: maxDd,
    annualVol,
    sharpe,
    calmar,
    isCagr: isSeg.cagr,
    isMaxDd: isSeg.dd,
    oosCagr: oosSeg.cagr,
    oosMaxDd: oosSeg.dd,
    y2026,
    y2026Dd,
    posYears,
    totalYears: yrKeys.length,
    yearly: yrParts.join(' '),
    elapsedSec: 0,
  };
}

function emptyBucket(): { trades: number; toSum: number; feeDragSum: number; feesRmb: number; minFeeHits: number } {
  return { trades: 0, toSum: 0, feeDragSum: 0, feesRmb: 0, minFeeHits: 0 };
}

function simulateSingleAccountMerged(
  ds: RealMarketDataset,
  sds: RealStockDataset,
  dates: string[],
  sleeveOutputs: RunOneOutput[],
  opts: SingleAccountOptions
): { metrics: RunMetrics; exec: ExecDiag } {
  const t0 = Date.now();
  const n = dates.length;
  const k = sleeveOutputs.length;
  const maxHoldings = opts.maxHoldings ?? 10;
  const minWeight = 0.005;
  const lotSize = 100;
  const slip = Math.max(0, opts.slippageBps ?? 0) / 10000;
  const volWin = opts.volWin ?? 120;
  const parkMode = opts.parkMode ?? 'none';

  const navSeriesList = sleeveOutputs.map((o) =>
    Array.from({ length: n }, (_, i) => o.series[Math.min(i, o.series.length - 1)].strategyNav)
  );
  const { sleeveWeightsByBar } = computeCausalInvVolSleeveWeights(navSeriesList, dates, volWin);

  const dateToIdx = new Map<string, number>();
  for (let t = 0; t < ds.dates.length; t++) dateToIdx.set(ds.dates[t], t);

  const etfIdxById = new Map<string, number>();
  const etfLabelById = new Map<string, string>();
  for (const e of ds.etfs) {
    etfIdxById.set(e.id, e.idx);
    etfLabelById.set(e.id, `${e.code} ${e.name}`);
  }
  const stkIdxById = new Map<string, number>();
  const stkLabelById = new Map<string, string>();
  for (const s of sds.stocks) {
    stkIdxById.set(s.id, s.idx);
    stkLabelById.set(s.id, `${s.code} ${s.name}`);
  }

  const getLastClose = (id: string, barIdx: number): number => {
    const ei = etfIdxById.get(id);
    if (ei !== undefined) {
      const mat = ds.adjCloseMat[ei];
      for (let t = barIdx; t >= 0; t--) if (mat[t] > 0) return mat[t];
      return 0;
    }
    const si = stkIdxById.get(id);
    if (si !== undefined) {
      const mat = sds.adjCloseMat[si];
      for (let t = barIdx; t >= 0; t--) if (mat[t] > 0) return mat[t];
      return 0;
    }
    return 0;
  };

  const getOpenPx = (id: string, barIdx: number): number => {
    const ei = etfIdxById.get(id);
    if (ei !== undefined) {
      const op = ds.openMat[ei][barIdx];
      return op > 0 ? op : getLastClose(id, barIdx - 1);
    }
    const si = stkIdxById.get(id);
    if (si !== undefined) {
      const op = sds.openMat[si][barIdx];
      return op > 0 ? op : getLastClose(id, barIdx - 1);
    }
    return 0;
  };

  const getClosePx = (id: string, barIdx: number): number => {
    const ei = etfIdxById.get(id);
    if (ei !== undefined) {
      const cl = ds.adjCloseMat[ei][barIdx];
      return cl > 0 ? cl : getLastClose(id, barIdx - 1);
    }
    const si = stkIdxById.get(id);
    if (si !== undefined) {
      const cl = sds.adjCloseMat[si][barIdx];
      return cl > 0 ? cl : getLastClose(id, barIdx - 1);
    }
    return 0;
  };

  const isStockId = (id: string): boolean => stkIdxById.has(id);

  const isTradable = (id: string, barIdx: number): boolean => {
    const ei = etfIdxById.get(id);
    if (ei !== undefined) return ds.amtWanMat[ei][barIdx] > 0 && ds.openMat[ei][barIdx] > 0;
    const si = stkIdxById.get(id);
    if (si !== undefined) return sds.amtWanMat[si][barIdx] > 0 && sds.openMat[si][barIdx] > 0;
    return false;
  };

  const calcFee = (id: string, amt: number, isSell: boolean): { fee: number; minFeeHit: boolean } => {
    if (isStockId(id)) {
      const rawComm = amt * (opts.stkCommRate ?? 0.00025);
      const minFeeHit = !opts.noMin5 && rawComm < 5;
      const comm = minFeeHit ? 5 : rawComm;
      const stamp = isSell ? amt * 0.0005 : 0;
      return { fee: comm + stamp, minFeeHit };
    }
    return { fee: Math.max(0.1, amt * 0.0001), minFeeHit: false };
  };

  const pickParkEtfId = (barIdx: number): string | null => {
    if (parkMode === 'none') return null;
    for (const id of ['sh511010', 'sh511580', 'sh511880']) {
      const ei = etfIdxById.get(id);
      if (ei === undefined) continue;
      if (ds.etfs[ei].firstBarIdx <= barIdx - 1 && isTradable(id, barIdx)) return id;
    }
    return null;
  };

  const principal = opts.principalRmb;
  let cash = principal;
  const heldShares: Record<string, number> = {};
  const heldEntryBar: Record<string, number> = {};
  const parkShares: Record<string, number> = {};
  let gapSkippedBuys = 0;
  let holdSkippedSells = 0;
  const nav = new Array<number>(n);
  nav[0] = 1;

  const bStkFull = emptyBucket();
  const bStkResize = emptyBucket();
  const bEtfFull = emptyBucket();
  const bEtfResize = emptyBucket();
  const tickerMap = opts.collectTopTickers
    ? new Map<string, { trades: number; tradedAmt: number; fees: number; toNorm: number }>()
    : null;

  const recordTrade = (
    id: string,
    isFull: boolean,
    amt: number,
    fee: number,
    minFeeHit: boolean,
    openEq: number
  ) => {
    const isStk = isStockId(id);
    const b = isStk ? (isFull ? bStkFull : bStkResize) : isFull ? bEtfFull : bEtfResize;
    b.trades++;
    b.toSum += amt / (2 * openEq);
    b.feeDragSum += fee / openEq;
    b.feesRmb += fee;
    if (minFeeHit) b.minFeeHits++;
    if (tickerMap) {
      let rec = tickerMap.get(id);
      if (!rec) {
        rec = { trades: 0, tradedAmt: 0, fees: 0, toNorm: 0 };
        tickerMap.set(id, rec);
      }
      rec.trades++;
      rec.tradedAmt += amt;
      rec.fees += fee;
      rec.toNorm += amt / (2 * openEq);
    }
  };

  let holdingsSum = 0;
  let cashPctSum = 0;
  let parkPctSum = 0;
  let evalDays = 0;
  const parkEtfSet = new Set<string>();

  for (let i = 1; i < n; i++) {
    const barDate = dates[i];
    const barIdx = dateToIdx.get(barDate);
    if (barIdx === undefined || barIdx <= 0) {
      nav[i] = nav[i - 1];
      continue;
    }

    let openEq = cash;
    for (const [id, qty] of Object.entries(heldShares)) openEq += qty * getOpenPx(id, barIdx);
    for (const [pid, qty] of Object.entries(parkShares)) openEq += qty * getOpenPx(pid, barIdx);
    if (!(openEq > 0)) {
      nav[i] = nav[i - 1];
      continue;
    }

    const wVec = sleeveWeightsByBar[i - 1];
    const rawMerged: Record<string, number> = {};
    for (let j = 0; j < k; j++) {
      const so = sleeveOutputs[j];
      const wm =
        so.dailyTargetsByDate[barDate] ??
        so.series[Math.min(i - 1, so.series.length - 1)].activeWeights;
      const sw = wVec[j];
      for (const id of Object.keys(wm)) {
        rawMerged[id] = (rawMerged[id] || 0) + wm[id] * sw;
      }
    }

    const q = quantizeMergedTargetBasket({
      targetWeights: rawMerged,
      principalRmb: openEq,
      priceById: (id) => getOpenPx(id, barIdx),
      maxHoldings,
      minWeight,
      lotSize,
    });

    const allIds = Array.from(new Set([...Object.keys(heldShares), ...Object.keys(q.shares)]));
    const pendingSells: Array<{ id: string; prevQty: number; targetQty: number; px: number; targetW: number; isFullExit: boolean }> = [];
    const pendingBuys: Array<{ id: string; prevQty: number; targetQty: number; px: number; targetW: number; isFullEntry: boolean }> = [];

    for (const id of allIds) {
      const prevQty = heldShares[id] ?? 0;
      const targetQty = q.shares[id] ?? 0;
      if (prevQty === targetQty || !isTradable(id, barIdx)) continue;
      const px = getOpenPx(id, barIdx);
      if (!(px > 0)) continue;
      const isStk = isStockId(id);
      const prevW = (prevQty * px) / openEq;
      const targetW = q.weights[id] ?? 0;
      const isFullEntry = prevQty < lotSize && targetQty >= lotSize;
      const isFullExit = prevQty >= lotSize && targetQty < lotSize;

      if (isStk && targetQty < prevQty && (opts.stkMinHoldBars ?? 0) > 0) {
        const entryI = heldEntryBar[id] ?? -999;
        if (i - entryI < (opts.stkMinHoldBars ?? 0)) {
          holdSkippedSells++;
          continue;
        }
      }
      if (isStk && targetQty > prevQty && (opts.maxBuyGapPct ?? 0) > 0) {
        const prevC = getLastClose(id, barIdx - 1);
        if (prevC > 0 && (px - prevC) / prevC > (opts.maxBuyGapPct ?? 0)) {
          gapSkippedBuys++;
          continue;
        }
      }
      if (!isFullEntry && !isFullExit) {
        if (isStk && opts.freezeStkResize) continue;
        const db = isStk ? opts.stkDriftBand : opts.etfDriftBand;
        if (Math.abs(targetW - prevW) < db) continue;
        const minAmt = isStk ? opts.stkMinTradeRmb : opts.etfMinTradeRmb ?? 0;
        if (minAmt > 0 && Math.abs(targetQty - prevQty) * px < minAmt) continue;
      }

      if (targetQty < prevQty) {
        pendingSells.push({ id, prevQty, targetQty, px, targetW, isFullExit });
      } else {
        pendingBuys.push({ id, prevQty, targetQty, px, targetW, isFullEntry });
      }
    }

    // Pass 1: Sells first
    for (const s of pendingSells) {
      const sellLots = Math.floor((s.prevQty - s.targetQty) / lotSize);
      if (sellLots < 1) continue;
      const absQty = sellLots * lotSize;
      const fillPx = s.px * (1 - slip);
      const amt = absQty * fillPx;
      const { fee, minFeeHit } = calcFee(s.id, amt, true);
      cash += Math.max(0, amt - fee);
      const rem = s.prevQty - absQty;
      if (rem < lotSize) {
        delete heldShares[s.id];
        delete heldEntryBar[s.id];
      } else heldShares[s.id] = rem;
      recordTrade(s.id, s.isFullExit, amt, fee, minFeeHit, openEq);
    }

    // Redeem parked bond ETF only if needed for buys
    pendingBuys.sort((a, b) => b.targetW - a.targetW);
    const activeParkIds = Object.keys(parkShares);
    if (activeParkIds.length > 0 && pendingBuys.length > 0) {
      let approxNeed = 0;
      let heldEst = Object.keys(heldShares).length;
      for (const b of pendingBuys) {
        if (b.isFullEntry && heldEst >= maxHoldings) continue;
        const lots = Math.floor((b.targetQty - b.prevQty) / lotSize);
        if (lots < 1) continue;
        approxNeed += lots * lotSize * b.px * (1 + slip) * 1.001;
        if (b.isFullEntry) heldEst++;
      }
      if (approxNeed > cash) {
        let shortfall = approxNeed - cash;
        for (const pid of activeParkIds) {
          if (shortfall <= 0) break;
          if (!isTradable(pid, barIdx)) continue;
          const pQty = parkShares[pid] ?? 0;
          if (pQty < lotSize) continue;
          const pFill = getOpenPx(pid, barIdx) * (1 - slip);
          if (!(pFill > 0)) continue;
          const needLots = Math.min(
            Math.floor(pQty / lotSize),
            Math.ceil(shortfall / (lotSize * pFill * 0.9999))
          );
          if (needLots < 1) continue;
          const sellQty = needLots * lotSize;
          const amt = sellQty * pFill;
          const { fee } = calcFee(pid, amt, true);
          cash += Math.max(0, amt - fee);
          shortfall -= Math.max(0, amt - fee);
          const rem = pQty - sellQty;
          if (rem < lotSize) delete parkShares[pid];
          else parkShares[pid] = rem;
          recordTrade(pid, rem < lotSize, amt, fee, false, openEq);
        }
      }
    }

    // Pass 2: Buys second (zero leverage)
    let heldCount = Object.keys(heldShares).length;
    for (const b of pendingBuys) {
      if (b.isFullEntry && heldCount >= maxHoldings) continue;
      const wantLots = Math.floor((b.targetQty - b.prevQty) / lotSize);
      if (wantLots < 1) continue;
      const fillPx = b.px * (1 + slip);
      const lotCost = fillPx * lotSize;
      let addLots = Math.min(wantLots, Math.floor(cash / lotCost));
      while (addLots >= 1) {
        const amt = addLots * lotSize * fillPx;
        const { fee } = calcFee(b.id, amt, false);
        if (amt + fee <= cash) break;
        addLots--;
      }
      if (addLots < 1) continue;
      const absQty = addLots * lotSize;
      const amt = absQty * fillPx;
      const { fee, minFeeHit } = calcFee(b.id, amt, false);
      cash = Math.max(0, cash - amt - fee);
      heldShares[b.id] = b.prevQty + absQty;
      if (b.isFullEntry) {
        heldEntryBar[b.id] = i;
        heldCount++;
      }
      recordTrade(b.id, b.isFullEntry, amt, fee, minFeeHit, openEq);
    }

    // Pass 3: Optional residual cash sweep
    if (parkMode === 'bond') {
      const targetPark = pickParkEtfId(barIdx);
      if (targetPark) {
        for (const pid of Object.keys(parkShares)) {
          if (pid === targetPark || !isTradable(pid, barIdx)) continue;
          const pQty = parkShares[pid];
          const pFill = getOpenPx(pid, barIdx) * (1 - slip);
          if (!(pFill > 0)) continue;
          const amt = pQty * pFill;
          const { fee } = calcFee(pid, amt, true);
          cash += Math.max(0, amt - fee);
          delete parkShares[pid];
          recordTrade(pid, true, amt, fee, false, openEq);
        }
        const pFill = getOpenPx(targetPark, barIdx) * (1 + slip);
        if (pFill > 0) {
          let addLots = Math.floor(cash / (pFill * lotSize));
          while (addLots >= 1) {
            const amt = addLots * lotSize * pFill;
            const { fee } = calcFee(targetPark, amt, false);
            if (amt + fee <= cash) break;
            addLots--;
          }
          if (addLots >= 1) {
            const qty = addLots * lotSize;
            const amt = qty * pFill;
            const { fee } = calcFee(targetPark, amt, false);
            const wasEmpty = (parkShares[targetPark] ?? 0) < lotSize;
            cash = Math.max(0, cash - amt - fee);
            parkShares[targetPark] = (parkShares[targetPark] ?? 0) + qty;
            parkEtfSet.add(targetPark);
            recordTrade(targetPark, wasEmpty, amt, fee, false, openEq);
          }
        }
      }
    }

    let closeEq = cash;
    let parkMv = 0;
    for (const [id, qty] of Object.entries(heldShares)) closeEq += qty * getClosePx(id, barIdx);
    for (const [pid, qty] of Object.entries(parkShares)) {
      const mv = qty * getClosePx(pid, barIdx);
      parkMv += mv;
      closeEq += mv;
    }
    nav[i] = closeEq / principal;
    holdingsSum += Object.keys(heldShares).length;
    cashPctSum += closeEq > 0 ? cash / closeEq : 0;
    parkPctSum += closeEq > 0 ? parkMv / closeEq : 0;
    evalDays++;
  }

  const metrics = evalNavMetrics(dates, nav, ds.tradingDaysPerYear);
  metrics.elapsedSec = Number(((Date.now() - t0) / 1000).toFixed(2));
  const annMult = evalDays > 0 ? ds.tradingDaysPerYear / evalDays : 0;
  const finalizeBucket = (b: ReturnType<typeof emptyBucket>): BucketStat => ({
    trades: b.trades,
    annTurnover: b.toSum * annMult,
    feeDragPct: b.feeDragSum * annMult,
    feesRmb: Math.round(b.feesRmb),
    minFeeHits: b.minFeeHits,
  });

  const stkFull = finalizeBucket(bStkFull);
  const stkResize = finalizeBucket(bStkResize);
  const etfFull = finalizeBucket(bEtfFull);
  const etfResize = finalizeBucket(bEtfResize);
  const totalToNorm = bStkFull.toSum + bStkResize.toSum + bEtfFull.toSum + bEtfResize.toSum;

  let topTickers: TickerStat[] | undefined;
  if (tickerMap) {
    topTickers = [...tickerMap.entries()]
      .sort((a, b) => b[1].toNorm - a[1].toNorm)
      .slice(0, 12)
      .map(([id, rec]) => ({
        id,
        label: stkLabelById.get(id) ?? etfLabelById.get(id) ?? id,
        assetType: isStockId(id) ? 'stock' : 'etf',
        trades: rec.trades,
        tradedAmtRmb: Math.round(rec.tradedAmt),
        feesRmb: Math.round(rec.fees),
        toSharePct: totalToNorm > 0 ? rec.toNorm / totalToNorm : 0,
      }));
  }

  return {
    metrics,
    exec: {
      principalRmb: principal,
      maxHoldings,
      avgHoldings: evalDays > 0 ? Number((holdingsSum / evalDays).toFixed(2)) : 0,
      avgCashPct: evalDays > 0 ? cashPctSum / evalDays : 0,
      avgParkPct: evalDays > 0 ? parkPctSum / evalDays : 0,
      totalTrades: stkFull.trades + stkResize.trades + etfFull.trades + etfResize.trades,
      annualTurnover: stkFull.annTurnover + stkResize.annTurnover + etfFull.annTurnover + etfResize.annTurnover,
      totalFeesRmb: stkFull.feesRmb + stkResize.feesRmb + etfFull.feesRmb + etfResize.feesRmb,
      feeDragPct: stkFull.feeDragPct + stkResize.feeDragPct + etfFull.feeDragPct + etfResize.feeDragPct,
      minFeeHits: stkFull.minFeeHits + stkResize.minFeeHits + etfFull.minFeeHits + etfResize.minFeeHits,
      slippageBps: opts.slippageBps ?? 0,
      parkMode,
      stkDriftBand: opts.stkDriftBand,
      etfDriftBand: opts.etfDriftBand,
      stkMinTradeRmb: opts.stkMinTradeRmb,
      freezeStkResize: Boolean(opts.freezeStkResize),
      parkEtfUsed: parkEtfSet.size > 0 ? [...parkEtfSet].join('/') : undefined,
      buckets: { stkFull, stkResize, etfFull, etfResize },
      topTickers,
    },
  };
}

function pct(v: number | undefined | null): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '-';
  return `${(v * 100).toFixed(2)}%`;
}

function num(v: number | undefined | null): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '-';
  return v.toFixed(2);
}

function appendStepSummary(md: string) {
  const sumFile = process.env.GITHUB_STEP_SUMMARY;
  if (sumFile) fs.appendFileSync(sumFile, md + '\n', 'utf8');
}

async function runAuditMode() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const ds = getRealMarketDataset();
  const sds = getRealStockDataset();
  if (!sds) throw new Error('Missing stock dataset');

  const dates = ds.dates;
  const T = dates.length;
  const lastDate = dates[T - 1];
  const idxStart = dates.findIndex((d) => d >= '2015-07-06');
  const idx2016 = dates.findIndex((d) => d >= '2016-01-01');
  const idx2020 = dates.findIndex((d) => d >= '2020-01-01');
  const idx2025 = dates.findIndex((d) => d >= '2025-01-01');
  const idx2026 = dates.findIndex((d) => d >= '2026-01-01');
  const idxDec26 = dates.findIndex((d) => d >= '2026-12-01');

  const rawBase = JSON.parse(
    zlib
      .gunzipSync(fs.readFileSync(path.resolve(process.cwd(), 'src/quant/data/realStockDataDaily.json.gz')))
      .toString('utf8')
  ) as { dates: string[] };
  const dateMismatchCount = rawBase.dates.filter((d, i) => d !== dates[i]).length;

  function summarizeStocks(label: string, start: number, end: number): UniverseSummary {
    let aliveLast = 0;
    let aliveDec26 = 0;
    let pre2026End = 0;
    let pre2025End = 0;
    let stCount = 0;
    let pre2016 = 0;
    let post2020 = 0;
    const boards: Record<string, number> = {};
    const inactiveSamples: string[] = [];
    for (let j = start; j < end; j++) {
      const m = sds.stocks[j];
      if (m.lastBarIdx === T - 1) aliveLast++;
      if (m.lastBarIdx >= idxDec26) aliveDec26++;
      if (m.lastBarIdx < idx2026) pre2026End++;
      if (m.lastBarIdx < idx2025) pre2025End++;
      if (m.firstBarIdx <= idx2016) pre2016++;
      if (m.firstBarIdx >= idx2020) post2020++;
      if (/ST|\*/i.test(m.name)) stCount++;
      boards[m.board] = (boards[m.board] || 0) + 1;
      if (m.lastBarIdx < T - 1 && inactiveSamples.length < 8) {
        inactiveSamples.push(`${m.code}(${m.name}):${m.lastDate}`);
      }
    }
    const ew = computeEwStats(sds, start, end, idxStart, 242);
    return {
      label,
      total: end - start,
      aliveLast,
      aliveDec26,
      pre2026End,
      pre2025End,
      stCount,
      pre2016,
      post2020,
      boards,
      ewCagr: ew.ewCagr,
      ewMaxDd: ew.ewMaxDd,
      ewMult: ew.ewMult,
      inactiveSamples,
    };
  }

  let eAliveLast = 0;
  let eAliveDec26 = 0;
  let ePre2026 = 0;
  let ePre2025 = 0;
  let ePre2016 = 0;
  let ePost2020 = 0;
  const eInactive: string[] = [];
  for (const e of ds.etfs) {
    if (e.lastBarIdx === T - 1) eAliveLast++;
    if (e.lastBarIdx >= idxDec26) eAliveDec26++;
    if (e.lastBarIdx < idx2026) ePre2026++;
    if (e.lastBarIdx < idx2025) ePre2025++;
    if (e.firstBarIdx <= idx2016) ePre2016++;
    if (e.firstBarIdx >= idx2020) ePost2020++;
    if (e.lastBarIdx < T - 1 && eInactive.length < 8) {
      eInactive.push(`${e.code}(${e.name}):${e.lastDate}`);
    }
  }
  const etfSummary: UniverseSummary = {
    label: 'ETFS_927',
    total: ds.etfs.length,
    aliveLast: eAliveLast,
    aliveDec26: eAliveDec26,
    pre2026End: ePre2026,
    pre2025End: ePre2025,
    stCount: 0,
    pre2016: ePre2016,
    post2020: ePost2020,
    boards: { ETF: ds.etfs.length },
    ewCagr: null,
    ewMaxDd: null,
    ewMult: null,
    inactiveSamples: eInactive,
  };

  const yrs = (T - 1 - idxStart) / 242;
  const csi300Cagr = Math.pow(ds.csi300Close[T - 1] / ds.csi300Close[idxStart], 1 / yrs) - 1;
  const csi1000Cagr = Math.pow(ds.csi1000Close[T - 1] / ds.csi1000Close[idxStart], 1 / yrs) - 1;

  const report: AuditMetaReport = {
    generatedAt: new Date().toISOString(),
    dateStart: dates[idxStart],
    dateEnd: lastDate,
    totalDates: T,
    dateMismatchCount,
    csi300Cagr,
    csi1000Cagr,
    universes: [
      summarizeStocks('BASE_462', 0, Math.min(BASE_SPLIT_COUNT, sds.stocks.length)),
      summarizeStocks('EXTRA_800', BASE_SPLIT_COUNT, sds.stocks.length),
      summarizeStocks('COMBINED_1262', 0, sds.stocks.length),
      etfSummary,
    ],
  };

  fs.writeFileSync(path.join(OUT_DIR, 'audit-meta.json'), JSON.stringify(report, null, 2), 'utf8');
  console.log(`Audit meta written (${report.dateStart} ~ ${report.dateEnd}, T=${T})`);
}

function runPack(
  pack: PackKey,
  packLabel: string,
  ds: RealMarketDataset,
  sds: RealStockDataset,
  extraSds: RealStockDataset,
  useMinuteExec: boolean,
  override: Partial<V6TuningParams>,
  saConfigs: SingleAccountOptions[]
): { results: CandidateResult[]; sharedDates: string[] } {
  const results: CandidateResult[] = [];
  const cOutputs: RunOneOutput[] = [];
  const eOutputs: RunOneOutput[] = [];
  let sharedDates: string[] = [];

  for (const sleeve of V10_ULT8_SLEEVES) {
    const id = `${pack}_${sleeve.id}`;
    const cOut = runOne(sds, ds, useMinuteExec, sleeve.tuning, override);
    const eOut = runOne(extraSds, ds, useMinuteExec, sleeve.tuning, override);
    if (sharedDates.length === 0) sharedDates = cOut.dates;
    cOutputs.push(cOut);
    eOutputs.push(eOut);
    results.push({
      id,
      pack,
      group: 'sleeve',
      description: `[${packLabel}] ${sleeve.id}`,
      combined: cOut.metrics,
      extra800: eOut.metrics,
      combinedNav: cOut.nav,
      extra800Nav: eOut.nav,
    });
    console.log(
      `  [${packLabel}:${id}] 1262=${pct(cOut.metrics.cagr)}/-${pct(cOut.metrics.maxDrawdown)}/Sh${num(cOut.metrics.sharpe)}/TO=${pct(cOut.metrics.avgAnnualTurnover)} | E800=${pct(eOut.metrics.cagr)}/-${pct(eOut.metrics.maxDrawdown)}`
    );
  }

  for (const opts of saConfigs) {
    const cSa = simulateSingleAccountMerged(ds, sds, sharedDates, cOutputs, opts);
    const eSa = simulateSingleAccountMerged(ds, extraSds, sharedDates, eOutputs, opts);
    results.push({
      id: opts.id,
      pack,
      group: 'single_acct',
      description: opts.description,
      combined: cSa.metrics,
      extra800: eSa.metrics,
      combinedExec: cSa.exec,
      extra800Exec: eSa.exec,
    });
    console.log(
      `  [${packLabel}:${opts.id}] 1262=${pct(cSa.metrics.cagr)}/-${pct(cSa.metrics.maxDrawdown)}/Cal${num(cSa.metrics.calmar)} (TO=${pct(cSa.exec.annualTurnover)} Fee=${pct(cSa.exec.feeDragPct)} MinH=${cSa.exec.minFeeHits}) | E800=${pct(eSa.metrics.cagr)}/-${pct(eSa.metrics.maxDrawdown)}/Cal${num(eSa.metrics.calmar)}`
    );
  }

  return { results, sharedDates };
}

const DEFENSIVE_ETF_SECTORS = new Set(['黄金/贵金属避险', '现金/短融货基', '利率/信用债券']);

function filterDefensiveEtfs(ds: RealMarketDataset, keepDefensiveIds: Set<string>): {
  dataset: RealMarketDataset;
  keptTotal: number;
  droppedDef: number;
  keptDef: number;
} {
  const keepIndices: number[] = [];
  let droppedDef = 0;
  let keptDef = 0;
  for (let i = 0; i < ds.etfs.length; i++) {
    const e = ds.etfs[i];
    if (DEFENSIVE_ETF_SECTORS.has(e.sector)) {
      if (keepDefensiveIds.has(e.id)) {
        keepIndices.push(i);
        keptDef++;
      } else {
        droppedDef++;
      }
    } else {
      keepIndices.push(i);
    }
  }
  const pick = <T,>(arr: T[]): T[] => keepIndices.map((idx) => arr[idx]);
  const etfs = keepIndices.map((idx, newIdx) => ({ ...ds.etfs[idx], idx: newIdx }));
  const retMat = pick(ds.retMat);
  for (let i = 0; i < etfs.length; i++) {
    if (etfs[i].idx !== i || !retMat[i]) {
      throw new Error(`filterDefensiveEtfs alignment failed at i=${i}`);
    }
  }
  return {
    dataset: {
      ...ds,
      etfs,
      adjCloseMat: pick(ds.adjCloseMat),
      rawCloseMat: pick(ds.rawCloseMat),
      openMat: pick(ds.openMat),
      highMat: pick(ds.highMat),
      lowMat: pick(ds.lowMat),
      amtWanMat: pick(ds.amtWanMat),
      retMat,
    },
    keptTotal: keepIndices.length,
    droppedDef,
    keptDef,
  };
}

function calcEx26Cagr(cagr: number, y26: number, dates: string[]): number {
  if (dates.length < 2) return cagr;
  const d0 = Date.parse(`${dates[0]}T00:00:00Z`);
  const d1 = Date.parse(`${dates[dates.length - 1]}T00:00:00Z`);
  const d26 = Date.parse('2026-01-01T00:00:00Z');
  const msYear = 365.25 * 24 * 3600 * 1000;
  const tTot = (d1 - d0) / msYear;
  const tPre = (d26 - d0) / msYear;
  if (!(tTot > 1 && tPre > 1)) return cagr;
  const totMult = Math.pow(1 + cagr, tTot);
  const preMult = totMult / Math.max(0.01, 1 + y26);
  return Math.pow(preMult, 1 / tPre) - 1;
}


async function runSweepMode() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const shard = Number(getArg('shard', '0'));
  const shards = Math.max(1, Number(getArg('shards', '1')));
  const useMinuteExec = getArg('minute', 'false') === 'true';

  const ds = getRealMarketDataset();
  const sds = getRealStockDataset();
  if (!sds) throw new Error('Missing stock dataset');
  const extraSds = sliceStockDataset(sds, BASE_SPLIT_COUNT, sds.stocks.length);

  console.log(`[Shard ${shard}/${shards}] Round 20: Stock Execution / Turnover / Anti-Slippage A/B (pure v10.3, useMinuteExec=${useMinuteExec})`);

  const liveOverride: Partial<V6TuningParams> = { strictLotExecMode: 0 };
  const shardConfigs: Array<{ pack: PackKey; desc: string; sa: SingleAccountOptions[] }> = [
    {
      pack: 'exec_base',
      desc: 'EXEC_BASE (live v10.3 b03_m35k baseline)',
      sa: [
        { id: 'SA_exec_base_s0', pack: 'exec_base', description: '现行基准 b03/¥3.5k | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, slippageBps: 0, collectTopTickers: true },
        { id: 'SA_exec_base_s5', pack: 'exec_base', description: '现行基准 b03/¥3.5k | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, slippageBps: 5 },
        { id: 'SA_exec_base_s10', pack: 'exec_base', description: '现行基准 b03/¥3.5k | +10bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, slippageBps: 10 },
        { id: 'SA_exec_base_1m_s0', pack: 'exec_base', description: '现行基准 ¥100万 | 0bps', principalRmb: 1_000_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, slippageBps: 0 },
        { id: 'SA_exec_base_1m_s5', pack: 'exec_base', description: '现行基准 ¥100万 | +5bps', principalRmb: 1_000_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, slippageBps: 5 },
        { id: 'SA_exec_base_b02_s0', pack: 'exec_base', description: '紧带对照 b02/min0 | 0bps', principalRmb: 100_000, stkDriftBand: 0.02, etfDriftBand: 0.02, stkMinTradeRmb: 0, slippageBps: 0 },
      ],
    },
    {
      pack: 'exec_turnover',
      desc: 'EXEC_TURNOVER (freeze stock resize & wider band)',
      sa: [
        { id: 'SA_exec_no_resize_s0', pack: 'exec_turnover', description: '冻结股票微调 (仅全进全出) | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, slippageBps: 0, collectTopTickers: true },
        { id: 'SA_exec_no_resize_s5', pack: 'exec_turnover', description: '冻结股票微调 | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, slippageBps: 5 },
        { id: 'SA_exec_no_resize_s10', pack: 'exec_turnover', description: '冻结股票微调 | +10bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, slippageBps: 10 },
        { id: 'SA_exec_band6_m6k_s0', pack: 'exec_turnover', description: '股票宽带 6%/¥6k | 0bps', principalRmb: 100_000, stkDriftBand: 0.06, etfDriftBand: 0.03, stkMinTradeRmb: 6000, slippageBps: 0 },
        { id: 'SA_exec_band6_m6k_s5', pack: 'exec_turnover', description: '股票宽带 6%/¥6k | +5bps', principalRmb: 100_000, stkDriftBand: 0.06, etfDriftBand: 0.03, stkMinTradeRmb: 6000, slippageBps: 5 },
        { id: 'SA_exec_band5_m10k_s5', pack: 'exec_turnover', description: '股票门槛 ¥10k/5% | +5bps', principalRmb: 100_000, stkDriftBand: 0.05, etfDriftBand: 0.03, stkMinTradeRmb: 10000, slippageBps: 5 },
      ],
    },
    {
      pack: 'exec_gap_guard',
      desc: 'EXEC_GAP_GUARD (causal 09:25 open gap limit)',
      sa: [
        { id: 'SA_exec_gap35_s0', pack: 'exec_gap_guard', description: '高开>3.5%跳过追买 | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, maxBuyGapPct: 0.035, slippageBps: 0, collectTopTickers: true },
        { id: 'SA_exec_gap35_s5', pack: 'exec_gap_guard', description: '高开>3.5%跳过追买 | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, maxBuyGapPct: 0.035, slippageBps: 5 },
        { id: 'SA_exec_gap25_s0', pack: 'exec_gap_guard', description: '高开>2.5%跳过追买 | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, maxBuyGapPct: 0.025, slippageBps: 0 },
        { id: 'SA_exec_gap25_s5', pack: 'exec_gap_guard', description: '高开>2.5%跳过追买 | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, maxBuyGapPct: 0.025, slippageBps: 5 },
        { id: 'SA_exec_nr_gap35_s0', pack: 'exec_gap_guard', description: '冻结微调+高开>3.5%过滤 | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, maxBuyGapPct: 0.035, slippageBps: 0 },
        { id: 'SA_exec_nr_gap35_s5', pack: 'exec_gap_guard', description: '冻结微调+高开>3.5%过滤 | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, maxBuyGapPct: 0.035, slippageBps: 5 },
      ],
    },
    {
      pack: 'exec_fee_park',
      desc: 'EXEC_FEE_PARK (no-min5 broker, bond park, minHold2, combo)',
      sa: [
        { id: 'SA_exec_park_bond_s0', pack: 'exec_fee_park', description: '闲置资金停泊国债ETF | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, parkMode: 'bond', slippageBps: 0 },
        { id: 'SA_exec_park_bond_s5', pack: 'exec_fee_park', description: '闲置资金停泊国债ETF | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, parkMode: 'bond', slippageBps: 5 },
        { id: 'SA_exec_nom5_c085_s0', pack: 'exec_fee_park', description: '万0.85免五券商 | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, stkCommRate: 0.000085, noMin5: true, slippageBps: 0 },
        { id: 'SA_exec_nom5_c085_s5', pack: 'exec_fee_park', description: '万0.85免五券商 | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, stkCommRate: 0.000085, noMin5: true, slippageBps: 5 },
        { id: 'SA_exec_hold2_s5', pack: 'exec_fee_park', description: '股票最短持有2日防洗盘 | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, stkMinHoldBars: 2, slippageBps: 5 },
        { id: 'SA_exec_combo_s0', pack: 'exec_fee_park', description: '冻结微调+免五万0.85+国债停泊 | 0bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, stkCommRate: 0.000085, noMin5: true, parkMode: 'bond', slippageBps: 0, collectTopTickers: true },
        { id: 'SA_exec_combo_s5', pack: 'exec_fee_park', description: '冻结微调+免五万0.85+国债停泊 | +5bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, stkCommRate: 0.000085, noMin5: true, parkMode: 'bond', slippageBps: 5 },
        { id: 'SA_exec_combo_s10', pack: 'exec_fee_park', description: '冻结微调+免五万0.85+国债停泊 | +10bps', principalRmb: 100_000, stkDriftBand: 0.03, etfDriftBand: 0.03, stkMinTradeRmb: 3500, freezeStkResize: true, stkCommRate: 0.000085, noMin5: true, parkMode: 'bond', slippageBps: 10 },
      ],
    },
  ];

  const cfgShard = shardConfigs[shard] ?? shardConfigs[0];
  const out = runPack(
    cfgShard.pack,
    cfgShard.desc,
    ds,
    sds,
    extraSds,
    useMinuteExec,
    liveOverride,
    cfgShard.sa
  );

  // Only keep sleeve outputs from shard 0 so merge produces clean single baseline ENS_exec_base_iv120
  const filteredResults = shard === 0 ? out.results : out.results.filter((r) => r.group === 'single_acct');

  fs.writeFileSync(
    path.join(OUT_DIR, `shard-${shard}.json`),
    JSON.stringify(
      {
        shard,
        shards,
        useMinuteExec,
        tradingDaysPerYear: ds.tradingDaysPerYear,
        dates: out.sharedDates,
        generatedAt: new Date().toISOString(),
        results: filteredResults,
      },
      null,
      2
    ),
    'utf8'
  );
}

async function sendDingTalkSummary(title: string, markdownText: string) {
  const webhook = (process.env.PUSH_DINGTALK_WEBHOOK || '').trim();
  if (!webhook) {
    console.log('DingTalk webhook not configured; skipping push.');
    return;
  }
  const keyword = (process.env.PUSH_DINGTALK_KEYWORD || 'V10').trim();
  const safeTitle = title.includes(keyword) ? title : `${keyword} ${title}`;
  const safeText = markdownText.includes(keyword) ? markdownText : `**${keyword}**\n\n${markdownText}`;
  const res = await fetch(webhook, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      msgtype: 'markdown',
      markdown: { title: safeTitle, text: safeText },
    }),
  });
  const body = (await res.json()) as { errcode?: number; errmsg?: string };
  if (!res.ok || (body.errcode !== undefined && body.errcode !== 0)) {
    throw new Error(`DingTalk push failed: errcode=${body.errcode} errmsg=${body.errmsg}`);
  }
  console.log('DingTalk sweep summary pushed.');
}

async function runMergeMode() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const files = fs
    .readdirSync(OUT_DIR)
    .filter((f) => /^shard-\d+\.json$/.test(f))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

  const singleResults: CandidateResult[] = [];
  let useMinuteExec = false;
  let tradingDaysPerYear = 242;
  let sharedDates: string[] = [];
  for (const f of files) {
    const parsed = JSON.parse(fs.readFileSync(path.join(OUT_DIR, f), 'utf8')) as {
      useMinuteExec?: boolean;
      tradingDaysPerYear?: number;
      dates?: string[];
      results: CandidateResult[];
    };
    useMinuteExec = Boolean(parsed.useMinuteExec);
    if (typeof parsed.tradingDaysPerYear === 'number' && parsed.tradingDaysPerYear > 0) {
      tradingDaysPerYear = parsed.tradingDaysPerYear;
    }
    if (sharedDates.length === 0 && Array.isArray(parsed.dates) && parsed.dates.length > 0) {
      sharedDates = parsed.dates;
    }
    singleResults.push(...parsed.results);
  }

  const byId = new Map<string, CandidateResult>(singleResults.map((r) => [r.id, r]));
  const navStoreC = new Map<string, number[]>();
  const navStoreE = new Map<string, number[]>();
  for (const r of singleResults) {
    if (r.combinedNav && r.combinedNav.length === sharedDates.length) navStoreC.set(r.id, r.combinedNav);
    if (r.extra800Nav && r.extra800Nav.length === sharedDates.length) navStoreE.set(r.id, r.extra800Nav);
  }

  const ult8Ids = V10_ULT8_SLEEVES.map((s) => s.id);
  const packs: Array<{ pack: PackKey; desc: string }> = [
    { pack: 'exec_base', desc: '现行v10.3纯量价基准 (8核iv120)' },
  ];

  const ensResults: CandidateResult[] = [];
  const buildBlend = (id: string, pack: PackKey | 'blend', desc: string, memberIds: string[]) => {
    const cList = memberIds.map((m) => navStoreC.get(m));
    const eList = memberIds.map((m) => navStoreE.get(m));
    if (cList.some((x) => !x) || eList.some((x) => !x)) return;
    const cNav = computeCausalInvVolSleeveWeights(cList as number[][], sharedDates, 120).combinedNav;
    const eNav = computeCausalInvVolSleeveWeights(eList as number[][], sharedDates, 120).combinedNav;
    const memberRows = memberIds.map((m) => byId.get(m)).filter((x): x is CandidateResult => Boolean(x));
    const avgToC = memberRows.reduce((a, x) => a + (x.combined?.avgAnnualTurnover ?? 0), 0) / memberRows.length;
    const avgToE = memberRows.reduce((a, x) => a + (x.extra800?.avgAnnualTurnover ?? 0), 0) / memberRows.length;
    const cM = evalNavMetrics(sharedDates, cNav, tradingDaysPerYear);
    cM.avgAnnualTurnover = avgToC;
    const eM = evalNavMetrics(sharedDates, eNav, tradingDaysPerYear);
    eM.avgAnnualTurnover = avgToE;
    const built: CandidateResult = {
      id,
      pack,
      group: 'ensemble',
      description: desc,
      combined: cM,
      extra800: eM,
    };
    ensResults.push(built);
    byId.set(built.id, built);
  };

  for (const p of packs) {
    const memberIds = ult8Ids.map((id) => `${p.pack}_${id}`);
    buildBlend(`ENS_${p.pack}_iv120`, p.pack, p.desc, memberIds);
  }
  const cleanSingleResults: CandidateResult[] = singleResults.map(({ combinedNav: _c, extra800Nav: _e, ...rest }) => rest);
  const saResults = cleanSingleResults.filter((r) => r.group === 'single_acct');
  const allResults: CandidateResult[] = [...cleanSingleResults, ...ensResults];

  let meta: AuditMetaReport | null = null;
  const metaPath = path.join(OUT_DIR, 'audit-meta.json');
  if (fs.existsSync(metaPath)) {
    meta = JSON.parse(fs.readFileSync(metaPath, 'utf8')) as AuditMetaReport;
  }

  fs.writeFileSync(
    path.join(OUT_DIR, 'sweep_results.json'),
    JSON.stringify({ generatedAt: new Date().toISOString(), useMinuteExec, meta, results: allResults }, null, 2),
    'utf8'
  );

  const csvHeader = 'id,pack,group,c1262_cagr,c1262_dd,c1262_sh,c1262_cal,e800_cagr,e800_dd,e800_sh,e800_cal,sa_to,sa_fee,sa_min_hits';
  const csvRows = allResults.map((r) => {
    const c = r.combined;
    const e = r.extra800;
    const dc = r.combinedExec;
    const f4 = (n?: number | null) => (typeof n === 'number' && Number.isFinite(n) ? n.toFixed(4) : '');
    return [r.id, r.pack, r.group, f4(c?.cagr), f4(c?.maxDrawdown), f4(c?.sharpe), f4(c?.calmar), f4(e?.cagr), f4(e?.maxDrawdown), f4(e?.sharpe), f4(e?.calmar), f4(dc?.annualTurnover), f4(dc?.feeDragPct), dc ? dc.minFeeHits : ''].join(',');
  });
  fs.writeFileSync(path.join(OUT_DIR, 'sweep_results.csv'), [csvHeader, ...csvRows].join('\n'), 'utf8');

  const fullSa = byId.get('SA_exec_base_s0');
  const wideSa = byId.get('SA_exec_no_resize_s0');
  const coreSa = byId.get('SA_exec_gap35_s0');
  const ultraSa = byId.get('SA_exec_combo_s0');

  const xrayRows = [fullSa, wideSa, coreSa, ultraSa]
    .filter((x): x is CandidateResult => Boolean(x?.combinedExec))
    .flatMap((r) => {
      const b = r.combinedExec!.buckets;
      return [
        `### \`${r.id}\` (总换手 ${pct(r.combinedExec!.annualTurnover)} | 总费拖 ${pct(r.combinedExec!.feeDragPct)} | ¥5低消 ${r.combinedExec!.minFeeHits}次)`,
        '| 交易桶 | 笔数 | 年化单边换手 | 占总换手 | 年化费拖 | 总费用(¥) | ¥5低消 |',
        '| :--- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ...([
          ['股票全进全出 (BUY/SELL)', b.stkFull],
          ['股票部分微调 (ADD/REDUCE)', b.stkResize],
          ['ETF 全进全出 (BUY/SELL)', b.etfFull],
          ['ETF 部分微调 (ADD/REDUCE)', b.etfResize],
        ] as Array<[string, BucketStat]>).map(
          ([label, bs]) =>
            `| ${label} | ${bs.trades} | ${pct(bs.annTurnover)} | ${pct(r.combinedExec!.annualTurnover > 0 ? bs.annTurnover / r.combinedExec!.annualTurnover : 0)} | ${pct(bs.feeDragPct)} | ${bs.feesRmb} | ${bs.minFeeHits} |`
        ),
        ...(r.combinedExec!.topTickers
          ? [
              '',
              '| Top 12 成交标的 | 类型 | 笔数 | 换手占比 | 总费用(¥) |',
              '| :--- | :--- | ---: | ---: | ---: |',
              ...r.combinedExec!.topTickers.map(
                (t) => `| ${t.label} | ${t.assetType} | ${t.trades} | ${pct(t.toSharePct)} | ${t.feesRmb} |`
              ),
            ]
          : []),
        '',
      ];
    });

  const mdLines = [
    `# AV10 第 20 轮：股票侧换手压缩 / 开盘防滑点 / 免五低佣 / 国债停泊 执行层 A/B 对照`,
    `- 生成时间: \`${new Date().toISOString()}\``,
    `- 执行模式: \`${useMinuteExec ? '含真实分钟级分片 (TWAP)' : '纯日线开盘撮合 (快速)'}\``,
    `- 对照基准: \`exec_base\` = 现行 \`v10.3\`（纯量价）；其余 3 组仅叠加严格零前视 \`report_date_ms + 1天\` 的同花顺官方年报因子（1,259/1,262 只全覆盖，2014–2025）。`,
    '',
    `## 1. 四组理论组合 \`iv120\` 对比（含剔除 2026 年化 \`ex26\`）`,
    '| 集成ID | 分组 | 1262年化 | ex26 | 1262回撤 | Sh | Cal | 26年 | 成员均换手 | **E800年化** | **ex26** | **E800回撤** | **Sh** | **Cal** | **26年** |',
    '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...ensResults.map((r) => {
      const c = r.combined!, e = r.extra800!;
      const cEx = calcEx26Cagr(c.cagr, c.y2026, sharedDates);
      const eEx = calcEx26Cagr(e.cagr, e.y2026, sharedDates);
      return `| \`${r.id}\` | ${r.pack} | ${pct(c.cagr)} | ${pct(cEx)} | -${pct(c.maxDrawdown)} | ${num(c.sharpe)} | ${num(c.calmar)} | ${pct(c.y2026)} | ${pct(c.avgAnnualTurnover)} | ${pct(e.cagr)} | ${pct(eEx)} | -${pct(e.maxDrawdown)} | ${num(e.sharpe)} | ${num(e.calmar)} | ${pct(e.y2026)} |`;
    }),
    '',
    `## 2. 四组单账户 \`b03_m35k\` 换手四桶与 Top 12 成交标的 (1262)`,
    ...xrayRows,
    `## 3. 单账户 ¥10万 / ¥100万 全部配置对比（含 +5bps 滑点与 \`ex26\`）`,
    '| 配置ID | 1262 (年化/DD) | ex26 | Sh | Cal | 26年 | **E800 (年化/DD)** | **ex26** | **Sh** | **Cal** | **26年** | 总换手 | 年费拖 | ¥5低消 | ETF全进出 | ETF微调 |',
    '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...saResults.map((r) => {
      const c = r.combined!, e = r.extra800!, dc = r.combinedExec!;
      const cEx = calcEx26Cagr(c.cagr, c.y2026, sharedDates);
      const eEx = calcEx26Cagr(e.cagr, e.y2026, sharedDates);
      return `| \`${r.id}\` | ${pct(c.cagr)}/-${pct(c.maxDrawdown)} | ${pct(cEx)} | ${num(c.sharpe)} | ${num(c.calmar)} | ${pct(c.y2026)} | ${pct(e.cagr)}/-${pct(e.maxDrawdown)} | ${pct(eEx)} | ${num(e.sharpe)} | ${num(e.calmar)} | ${pct(e.y2026)} | ${pct(dc.annualTurnover)} | ${pct(dc.feeDragPct)} | ${dc.minFeeHits} | ${pct(dc.buckets.etfFull.annTurnover)} | ${pct(dc.buckets.etfResize.annTurnover)} |`;
    }),
  ];

  const md = mdLines.join('\n');
  fs.writeFileSync(path.join(OUT_DIR, 'REPORT.md'), md, 'utf8');
  console.log(md);
  appendStepSummary(md);

  if (process.env.PUSH_DINGTALK_ENABLED === 'true') {
    const ranked = [...saResults]
      .filter((r) => r.combined && r.extra800 && r.id.endsWith('_s5'))
      .sort((a, b) => Math.min(b.combined!.calmar, b.extra800!.calmar) - Math.min(a.combined!.calmar, a.extra800!.calmar));
    const top5 = ranked
      .slice(0, 5)
      .map(
        (r, i) =>
          `${i + 1}. \`${r.id}\`: 1262 ${pct(r.combined?.cagr)}/-${pct(r.combined?.maxDrawdown)}/Cal${num(r.combined?.calmar)} | E800 ${pct(r.extra800?.cagr)}/-${pct(r.extra800?.maxDrawdown)} | TO${pct(r.combinedExec?.annualTurnover)}`
      )
      .join('\n');
    await sendDingTalkSummary(
      'V10 第 20 轮执行层报告已生成',
      `### V10 第 20 轮：股票侧降换手 / 防滑点 / 免五 / 停泊 A/B 对照\n\n**双池最低 Calmar Top 5:**\n${top5}`
    );
  }
}

async function main() {
  const mode = getArg('mode', 'audit') as Mode;
  if (mode === 'audit') await runAuditMode();
  else if (mode === 'sweep') await runSweepMode();
  else if (mode === 'merge') await runMergeMode();
  else throw new Error(`Unknown --mode=${mode}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
