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
  DEFAULT_V10_STEADY_TUNING,
  V10_ULT8_SLEEVES,
  V6TuningParams,
  computeCausalInvVolSleeveWeights,
  evalCoreSimulationMetrics,
  quantizeMergedTargetBasket,
} from '../src/quant/backtestEngine';
import { EquityPoint } from '../src/quant/types';

type Mode = 'audit' | 'sweep' | 'merge';

type CandidateGroup =
  | 'baseline'
  | 'sleeve'
  | 'ad_sleeve'
  | 'ensemble'
  | 'ad_ensemble'
  | 'single_acct'
  | 'ad_single_acct';

interface ExecDiag {
  principalRmb: number;
  avgHoldings: number;
  avgCashPct: number;
  avgParkPct: number;
  totalTrades: number;
  annualTurnover: number;
  totalFeesRmb: number;
  feeDragPct: number;
  minFeeHits: number;
  slippageBps: number;
  parkMode: 'none' | 'bond' | 'mmf';
  driftBand: number;
  minTradeRmb: number;
  parkEtfUsed?: string;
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
  elapsedSec: number;
}

interface CandidateResult {
  id: string;
  group: CandidateGroup;
  description: string;
  tuning: Partial<V6TuningParams>;
  combined: RunMetrics | null;
  extra800: RunMetrics | null;
  base462: RunMetrics | null;
  combinedNav?: number[];
  extra800Nav?: number[];
  combinedExec?: ExecDiag;
  extra800Exec?: ExecDiag;
  ensembleMeta?: {
    members: string[];
    weights: number[];
    rebal: 'annual' | 'invvol120';
    bhCombinedCagr?: number;
    bhCombinedDd?: number;
    bhExtraCagr?: number;
    bhExtraDd?: number;
    worstMemberC1262Dd?: number;
    worstMemberE800Dd?: number;
    avgMemberC1262Cagr?: number;
    avgMemberE800Cagr?: number;
  };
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
  description: string;
  group: 'single_acct' | 'ad_single_acct';
  principalRmb: number;
  maxHoldings?: number;
  minWeight?: number;
  lotSize?: number;
  driftBand: number;
  minTradeRmb: number;
  parkMode: 'none' | 'bond' | 'mmf';
  slippageBps?: number;
  volWin?: number;
}

const OUT_DIR = path.resolve(process.cwd(), 'audit-results');
const BASE_SPLIT_COUNT = 462;
const ANTI_DISTRESS_OVERRIDE: Partial<V6TuningParams> = {
  satMinPrice: 1.5,
  satMaxDdCap: 0.90,
  satMaxLd60: 2,
};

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
  if (series.length < 2) {
    return { cagr: 0, maxDd: 0, days: series.length };
  }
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
}

function runOne(
  sds: RealStockDataset,
  ds: RealMarketDataset,
  useMinuteExec: boolean,
  antiDistress: boolean,
  tuningBase: V6TuningParams
): RunOneOutput {
  const t0 = Date.now();
  const cfg = {
    ...STRATEGY_V10_CONFIG,
    v10Profile: 'growth' as const,
    useMinuteExec,
    useAntiDistressFilter: antiDistress,
  };
  const tuning: V6TuningParams = antiDistress
    ? { ...tuningBase, ...ANTI_DISTRESS_OVERRIDE }
    : { ...tuningBase };
  const m = evalCoreSimulationMetrics(cfg, ds, sds, tuning);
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
      elapsedSec: Number(((Date.now() - t0) / 1000).toFixed(1)),
    },
    dates,
    nav,
    series: m.series,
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

/**
 * Strictly causal single-account real-lot simulator for merged ENS_ult8_iv120 targets.
 * - Signal on bar i comes STRICTLY from bar i - 1 closing weights and causal inv-vol sleeve weights.
 * - Execution happens at open of bar i (tradable only if amtWan > 0 and open > 0).
 * - Two-pass sell-first, buy-second reconciliation with zero leverage, <= maxHoldings, real lotSize lots.
 * - Realistic A-share fees: stock comm max(5, amt * 0.00025) + 0.05% sell stamp duty; ETF comm max(0.1, amt * 0.0001).
 * - Optional residual-cash sweep into a separate liquid T+0 bond/MMF ETF reserve bucket (zero collision with V10 hedge ETFs).
 * Note: stock forward-adjusted open/adjClose matrices are used consistently for both lot sizing and MTM so split/dividend jumps cannot distort returns.
 */
function simulateSingleAccountMerged(
  ds: RealMarketDataset,
  sds: RealStockDataset,
  dates: string[],
  sleeveOutputs: RunOneOutput[],
  opts: SingleAccountOptions
): { metrics: RunMetrics; nav: number[]; exec: ExecDiag } {
  const t0 = Date.now();
  const n = dates.length;
  const k = sleeveOutputs.length;
  const maxHoldings = opts.maxHoldings ?? 10;
  const minWeight = opts.minWeight ?? 0.005;
  const lotSize = opts.lotSize ?? 100;
  const slip = Math.max(0, opts.slippageBps ?? 0) / 10000;
  const volWin = opts.volWin ?? 120;

  const navSeriesList = sleeveOutputs.map((o) =>
    Array.from({ length: n }, (_, i) => o.series[Math.min(i, o.series.length - 1)].strategyNav)
  );
  const { sleeveWeightsByBar } = computeCausalInvVolSleeveWeights(navSeriesList, dates, volWin);

  const dateToIdx = new Map<string, number>();
  for (let t = 0; t < ds.dates.length; t++) dateToIdx.set(ds.dates[t], t);

  const etfIdxById = new Map<string, number>();
  for (const e of ds.etfs) etfIdxById.set(e.id, e.idx);
  const stkIdxById = new Map<string, number>();
  for (const s of sds.stocks) stkIdxById.set(s.id, s.idx);

  const getLastClose = (id: string, barIdx: number): number => {
    const ei = etfIdxById.get(id);
    if (ei !== undefined) {
      const mat = ds.adjCloseMat[ei];
      for (let t = barIdx; t >= 0; t--) {
        if (mat[t] > 0) return mat[t];
      }
      return 0;
    }
    const si = stkIdxById.get(id);
    if (si !== undefined) {
      const mat = sds.adjCloseMat[si];
      for (let t = barIdx; t >= 0; t--) {
        if (mat[t] > 0) return mat[t];
      }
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
    if (ei !== undefined) {
      return ds.amtWanMat[ei][barIdx] > 0 && ds.openMat[ei][barIdx] > 0;
    }
    const si = stkIdxById.get(id);
    if (si !== undefined) {
      return sds.amtWanMat[si][barIdx] > 0 && sds.openMat[si][barIdx] > 0;
    }
    return false;
  };

  const calcFee = (id: string, amt: number, isSell: boolean): { fee: number; minFeeHit: boolean } => {
    if (isStockId(id)) {
      const rawComm = amt * 0.00025;
      const minFeeHit = rawComm < 5;
      const comm = minFeeHit ? 5 : rawComm;
      const stamp = isSell ? amt * 0.0005 : 0;
      return { fee: comm + stamp, minFeeHit };
    }
    const comm = Math.max(0.1, amt * 0.0001);
    return { fee: comm, minFeeHit: false };
  };

  const pickParkEtfId = (barIdx: number): string | null => {
    if (opts.parkMode === 'none') return null;
    const priority =
      opts.parkMode === 'bond'
        ? ['sh511010', 'sh511580', 'sh511880']
        : ['sh511880', 'sh511580', 'sh511010'];
    for (const id of priority) {
      const ei = etfIdxById.get(id);
      if (ei === undefined) continue;
      const meta = ds.etfs[ei];
      if (meta.firstBarIdx <= barIdx - 1 && isTradable(id, barIdx)) {
        return id;
      }
    }
    return null;
  };

  const principal = opts.principalRmb;
  let cash = principal;
  const heldShares: Record<string, number> = {};
  const parkShares: Record<string, number> = {};
  const nav = new Array<number>(n);
  nav[0] = 1;

  let totalTrades = 0;
  let totalFeesRmb = 0;
  let minFeeHits = 0;
  let oneWayTurnoverSum = 0;
  let feeDragSum = 0;
  let holdingsSum = 0;
  let cashPctSum = 0;
  let parkPctSum = 0;
  let evalDays = 0;
  const parkEtfSet = new Set<string>();

  for (let i = 1; i < n; i++) {
    const barIdx = dateToIdx.get(dates[i]);
    if (barIdx === undefined || barIdx <= 0) {
      nav[i] = nav[i - 1];
      continue;
    }

    // Current account equity at open of bar i
    let openEq = cash;
    for (const [id, qty] of Object.entries(heldShares)) {
      openEq += qty * getOpenPx(id, barIdx);
    }
    for (const [pid, qty] of Object.entries(parkShares)) {
      openEq += qty * getOpenPx(pid, barIdx);
    }
    if (!(openEq > 0)) {
      nav[i] = nav[i - 1];
      continue;
    }

    // Strictly causal target merge from bar i - 1 closing weights & inv-vol weights
    const wVec = sleeveWeightsByBar[i - 1];
    const rawMerged: Record<string, number> = {};
    for (let j = 0; j < k; j++) {
      const sArr = sleeveOutputs[j].series;
      const wm = sArr[Math.min(i - 1, sArr.length - 1)].activeWeights;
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
    const pendingSells: Array<{ id: string; prevQty: number; targetQty: number; px: number; targetW: number }> = [];
    const pendingBuys: Array<{ id: string; prevQty: number; targetQty: number; px: number; targetW: number; isFullEntry: boolean }> = [];

    for (const id of allIds) {
      const prevQty = heldShares[id] ?? 0;
      const targetQty = q.shares[id] ?? 0;
      if (prevQty === targetQty) continue;
      if (!isTradable(id, barIdx)) continue;
      const px = getOpenPx(id, barIdx);
      if (!(px > 0)) continue;
      const prevW = (prevQty * px) / openEq;
      const targetW = q.weights[id] ?? 0;
      const isFullEntry = prevQty < lotSize && targetQty >= lotSize;
      const isFullExit = prevQty >= lotSize && targetQty < lotSize;
      if (!isFullEntry && !isFullExit && Math.abs(targetW - prevW) < opts.driftBand) continue;
      const tradeNotional = Math.abs(targetQty - prevQty) * px;
      if (!isFullEntry && !isFullExit && opts.minTradeRmb > 0 && tradeNotional < opts.minTradeRmb) {
        continue;
      }
      if (targetQty < prevQty) {
        pendingSells.push({ id, prevQty, targetQty, px, targetW });
      } else {
        pendingBuys.push({ id, prevQty, targetQty, px, targetW, isFullEntry });
      }
    }

    let dayTradedAmt = 0;
    let dayFees = 0;

    // Pass 1: Sells first (release cash)
    for (const s of pendingSells) {
      const sellLots = Math.floor((s.prevQty - s.targetQty) / lotSize);
      if (sellLots < 1) continue;
      const absQty = sellLots * lotSize;
      const fillPx = s.px * (1 - slip);
      const amt = absQty * fillPx;
      const { fee, minFeeHit } = calcFee(s.id, amt, true);
      cash += Math.max(0, amt - fee);
      const rem = s.prevQty - absQty;
      if (rem < lotSize) delete heldShares[s.id];
      else heldShares[s.id] = rem;
      totalTrades++;
      totalFeesRmb += fee;
      dayFees += fee;
      dayTradedAmt += amt;
      if (minFeeHit) minFeeHits++;
    }

    // If we have residual parked ETF shares and need cash for planned buys, liquidate just enough first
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
          const pOpen = getOpenPx(pid, barIdx);
          if (!(pOpen > 0)) continue;
          const pFill = pOpen * (1 - slip);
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
          totalTrades++;
          totalFeesRmb += fee;
          dayFees += fee;
          dayTradedAmt += amt;
        }
      }
    }

    // Pass 2: Buys second (strictly cash-capped, zero leverage)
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
      if (b.isFullEntry) heldCount++;
      totalTrades++;
      totalFeesRmb += fee;
      dayFees += fee;
      dayTradedAmt += amt;
      if (minFeeHit) minFeeHits++;
    }

    // Pass 3: Optional residual cash sweep into T+0 bond/MMF ETF reserve bucket
    if (opts.parkMode !== 'none') {
      const targetPark = pickParkEtfId(barIdx);
      if (targetPark) {
        // Liquidate any older parked ETF if switching
        for (const pid of Object.keys(parkShares)) {
          if (pid === targetPark) continue;
          if (!isTradable(pid, barIdx)) continue;
          const pQty = parkShares[pid];
          const pFill = getOpenPx(pid, barIdx) * (1 - slip);
          if (!(pFill > 0)) continue;
          const amt = pQty * pFill;
          const { fee } = calcFee(pid, amt, true);
          cash += Math.max(0, amt - fee);
          delete parkShares[pid];
          totalTrades++;
          totalFeesRmb += fee;
          dayFees += fee;
          dayTradedAmt += amt;
        }
        const pFill = getOpenPx(targetPark, barIdx) * (1 + slip);
        if (pFill > 0) {
          const pLotCost = pFill * lotSize;
          let addLots = Math.floor(cash / pLotCost);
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
            cash = Math.max(0, cash - amt - fee);
            parkShares[targetPark] = (parkShares[targetPark] ?? 0) + qty;
            parkEtfSet.add(targetPark);
            totalTrades++;
            totalFeesRmb += fee;
            dayFees += fee;
            dayTradedAmt += amt;
          }
        }
      }
    }

    oneWayTurnoverSum += dayTradedAmt / (2 * openEq);
    feeDragSum += dayFees / openEq;

    // Mark-to-market at close of bar i
    let closeEq = cash;
    let parkMv = 0;
    for (const [id, qty] of Object.entries(heldShares)) {
      closeEq += qty * getClosePx(id, barIdx);
    }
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
  return {
    metrics,
    nav: nav.map((v) => Number(v.toFixed(5))),
    exec: {
      principalRmb: principal,
      avgHoldings: evalDays > 0 ? Number((holdingsSum / evalDays).toFixed(2)) : 0,
      avgCashPct: evalDays > 0 ? cashPctSum / evalDays : 0,
      avgParkPct: evalDays > 0 ? parkPctSum / evalDays : 0,
      totalTrades,
      annualTurnover: oneWayTurnoverSum * annMult,
      totalFeesRmb: Math.round(totalFeesRmb),
      feeDragPct: feeDragSum * annMult,
      minFeeHits,
      slippageBps: opts.slippageBps ?? 0,
      parkMode: opts.parkMode,
      driftBand: opts.driftBand,
      minTradeRmb: opts.minTradeRmb,
      parkEtfUsed: parkEtfSet.size > 0 ? [...parkEtfSet].join('/') : undefined,
    },
  };
}

function combineNavSeries(
  dates: string[],
  seriesList: number[][],
  weights: number[],
  mode: 'annual' | 'bh'
): number[] {
  const n = dates.length;
  const k = seriesList.length;
  const wSum = weights.reduce((a, b) => a + b, 0) || 1;
  const normW = weights.map((w) => w / wSum);
  if (mode === 'bh') {
    const out = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let j = 0; j < k; j++) acc += normW[j] * seriesList[j][i];
      out[i] = acc;
    }
    return out;
  }
  const units = normW.map((w, j) => (seriesList[j][0] > 0 ? w / seriesList[j][0] : 0));
  const out = new Array<number>(n);
  let lastYear = dates[0].slice(0, 4);
  for (let i = 0; i < n; i++) {
    let total = 0;
    for (let j = 0; j < k; j++) total += units[j] * seriesList[j][i];
    out[i] = total;
    const yr = dates[i].slice(0, 4);
    if (yr !== lastYear && i > 0) {
      for (let j = 0; j < k; j++) {
        units[j] = seriesList[j][i] > 0 ? (total * normW[j]) / seriesList[j][i] : 0;
      }
      lastYear = yr;
    }
  }
  return out;
}

function pct(v: number | undefined | null): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '-';
  return `${(v * 100).toFixed(2)}%`;
}

function signedPct(v: number | undefined | null): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '-';
  return `${v >= 0 ? '+' : ''}${(v * 100).toFixed(2)}%`;
}

function num(v: number | undefined | null): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '-';
  return v.toFixed(2);
}

function appendStepSummary(md: string) {
  const sumFile = process.env.GITHUB_STEP_SUMMARY;
  if (sumFile) {
    fs.appendFileSync(sumFile, md + '\n', 'utf8');
  }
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

  const lines = [
    `## 样本池与幸存者偏差审计 (${report.dateStart} ~ ${report.dateEnd})`,
    `- 总交易日: \`${T}\` | 日期错位: \`${dateMismatchCount}\` | 沪深300 年化: **${pct(csi300Cagr)}** | 中证1000 年化: **${pct(csi1000Cagr)}**`,
    '',
    '| 池子 | 总数 | 最新活跃 | 2026前终止 | 2025前终止 | ST | 2020+新发 | 复权等权年化 | 等权最大回撤 | 倍数 |',
    '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...report.universes.map(
      (u) =>
        `| ${u.label} | ${u.total} | ${u.aliveLast} | ${u.pre2026End} | ${u.pre2025End} | ${u.stCount} | ${u.post2020} | ${pct(u.ewCagr)} | ${u.ewMaxDd !== null ? `-${pct(u.ewMaxDd)}` : '-'} | ${u.ewMult !== null ? `${u.ewMult.toFixed(2)}x` : '-'} |`
    ),
  ];
  const md = lines.join('\n');
  console.log(md);
  appendStepSummary(md);
}

function runUlt8Pack(
  shardLabel: string,
  ds: RealMarketDataset,
  sds: RealStockDataset,
  extraSds: RealStockDataset,
  useMinuteExec: boolean,
  antiDistress: boolean,
  saConfigs: SingleAccountOptions[]
): { results: CandidateResult[]; sharedDates: string[] } {
  const prefix = antiDistress ? 'ad_' : '';
  const sleeveGrp: CandidateGroup = antiDistress ? 'ad_sleeve' : 'sleeve';
  const results: CandidateResult[] = [];
  const cOutputs: RunOneOutput[] = [];
  const eOutputs: RunOneOutput[] = [];
  let sharedDates: string[] = [];

  for (const sleeve of V10_ULT8_SLEEVES) {
    const id = `${prefix}${sleeve.id}`;
    const cOut = runOne(sds, ds, useMinuteExec, antiDistress, sleeve.tuning);
    const eOut = runOne(extraSds, ds, useMinuteExec, antiDistress, sleeve.tuning);
    if (sharedDates.length === 0) sharedDates = cOut.dates;
    cOutputs.push(cOut);
    eOutputs.push(eOut);
    results.push({
      id,
      group: sleeveGrp,
      description: `${antiDistress ? '[AntiDistress] ' : ''}ULT8 sleeve: ${sleeve.id}`,
      tuning: antiDistress ? { ...ANTI_DISTRESS_OVERRIDE } : {},
      combined: cOut.metrics,
      extra800: eOut.metrics,
      base462: null,
      combinedNav: cOut.nav,
      extra800Nav: eOut.nav,
    });
    console.log(
      `  [${shardLabel}:${id}] 1262=${pct(cOut.metrics.cagr)}/-${pct(cOut.metrics.maxDrawdown)}/Sh${num(cOut.metrics.sharpe)} | E800=${pct(eOut.metrics.cagr)}/-${pct(eOut.metrics.maxDrawdown)}/Sh${num(eOut.metrics.sharpe)}`
    );
  }

  for (const opts of saConfigs) {
    const cSa = simulateSingleAccountMerged(ds, sds, sharedDates, cOutputs, opts);
    const eSa = simulateSingleAccountMerged(ds, extraSds, sharedDates, eOutputs, opts);
    results.push({
      id: opts.id,
      group: opts.group,
      description: opts.description,
      tuning: antiDistress ? { ...ANTI_DISTRESS_OVERRIDE } : {},
      combined: cSa.metrics,
      extra800: eSa.metrics,
      base462: null,
      combinedExec: cSa.exec,
      extra800Exec: eSa.exec,
    });
    console.log(
      `  [${shardLabel}:${opts.id}] 1262=${pct(cSa.metrics.cagr)}/-${pct(cSa.metrics.maxDrawdown)}/Sh${num(cSa.metrics.sharpe)} (TO=${pct(cSa.exec.annualTurnover)} Fee=${pct(cSa.exec.feeDragPct)} MinH=${cSa.exec.minFeeHits}) | E800=${pct(eSa.metrics.cagr)}/-${pct(eSa.metrics.maxDrawdown)}/Sh${num(eSa.metrics.sharpe)}`
    );
  }

  return { results, sharedDates };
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

  console.log(`[Shard ${shard}/${shards}] Round 13 sweep (useMinuteExec=${useMinuteExec})`);

  const results: CandidateResult[] = [];
  let sharedDates: string[] = [];

  if (shard === 0) {
    const saNormalConfigs: SingleAccountOptions[] = [
      { id: 'SA_ult8_b01', group: 'single_acct', description: '¥100k 单账户 | drift=1%, minTrade=0', principalRmb: 100_000, driftBand: 0.01, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_ult8_b02', group: 'single_acct', description: '¥100k 单账户 (现行live规则) | drift=2%, minTrade=0', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_ult8_b03', group: 'single_acct', description: '¥100k 单账户 | drift=3%, minTrade=0', principalRmb: 100_000, driftBand: 0.03, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_ult8_b04', group: 'single_acct', description: '¥100k 单账户 | drift=4%, minTrade=0', principalRmb: 100_000, driftBand: 0.04, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_ult8_b02_m2k', group: 'single_acct', description: '¥100k 单账户 | drift=2%, minTrade=¥2,000', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 2000, parkMode: 'none' },
      { id: 'SA_ult8_b02_m35k', group: 'single_acct', description: '¥100k 单账户 | drift=2%, minTrade=¥3,500', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 3500, parkMode: 'none' },
      { id: 'SA_ult8_b02_m5k', group: 'single_acct', description: '¥100k 单账户 | drift=2%, minTrade=¥5,000', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 5000, parkMode: 'none' },
      { id: 'SA_ult8_b03_m35k', group: 'single_acct', description: '¥100k 单账户 | drift=3%, minTrade=¥3,500', principalRmb: 100_000, driftBand: 0.03, minTradeRmb: 3500, parkMode: 'none' },
      { id: 'SA_ult8_b02_park_bond', group: 'single_acct', description: '¥100k 单账户 | drift=2%, 闲置资金扫国债ETF', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'bond' },
      { id: 'SA_ult8_b02_park_mmf', group: 'single_acct', description: '¥100k 单账户 | drift=2%, 闲置资金扫银华日利', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'mmf' },
      { id: 'SA_ult8_b03_m35k_park_bond', group: 'single_acct', description: '¥100k 单账户 | drift=3%, minTrade=¥3,500, 扫国债ETF', principalRmb: 100_000, driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
      { id: 'SA_ult8_b02_slip5', group: 'single_acct', description: '¥100k 压力测试 | drift=2%, 额外单边滑点5bps', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'none', slippageBps: 5 },
      { id: 'SA_ult8_b02_1m', group: 'single_acct', description: '¥100万 粒度对照 | drift=2%, minTrade=0', principalRmb: 1_000_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
    ];
    const pack = runUlt8Pack('S0-norm', ds, sds, extraSds, useMinuteExec, false, saNormalConfigs);
    results.push(...pack.results);
    sharedDates = pack.sharedDates;
  } else if (shard === 1) {
    const saAdConfigs: SingleAccountOptions[] = [
      { id: 'SA_ult8_ad_b02', group: 'ad_single_acct', description: '¥100k 防雷单账户 | drift=2%, minTrade=0', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_ult8_ad_b03_m35k', group: 'ad_single_acct', description: '¥100k 防雷单账户 | drift=3%, minTrade=¥3,500', principalRmb: 100_000, driftBand: 0.03, minTradeRmb: 3500, parkMode: 'none' },
      { id: 'SA_ult8_ad_b02_park_bond', group: 'ad_single_acct', description: '¥100k 防雷单账户 | drift=2%, 扫国债ETF', principalRmb: 100_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'bond' },
      { id: 'SA_ult8_ad_b03_m35k_park_bond', group: 'ad_single_acct', description: '¥100k 防雷单账户 | drift=3%, minTrade=¥3,500, 扫国债ETF', principalRmb: 100_000, driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
      { id: 'SA_ult8_ad_b02_1m', group: 'ad_single_acct', description: '¥100万 防雷粒度对照 | drift=2%, minTrade=0', principalRmb: 1_000_000, driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
    ];
    const pack = runUlt8Pack('S1-AD', ds, sds, extraSds, useMinuteExec, true, saAdConfigs);
    results.push(...pack.results);
    sharedDates = pack.sharedDates;
  } else if (shard === 2) {
    const cOut = runOne(sds, ds, useMinuteExec, false, DEFAULT_V10_STEADY_TUNING);
    const eOut = runOne(extraSds, ds, useMinuteExec, false, DEFAULT_V10_STEADY_TUNING);
    sharedDates = cOut.dates;
    results.push({
      id: 'v10_steady_new',
      group: 'baseline',
      description: 'Live V10.2 Steady baseline (eq=0.80, antiDistress=false)',
      tuning: {},
      combined: cOut.metrics,
      extra800: eOut.metrics,
      base462: null,
      combinedNav: cOut.nav,
      extra800Nav: eOut.nav,
    });
    console.log(
      `  [S2:v10_steady_new] 1262=${pct(cOut.metrics.cagr)}/-${pct(cOut.metrics.maxDrawdown)}/Sh${num(cOut.metrics.sharpe)} | E800=${pct(eOut.metrics.cagr)}/-${pct(eOut.metrics.maxDrawdown)}/Sh${num(eOut.metrics.sharpe)}`
    );
  } else if (shard === 3) {
    const cOut = runOne(sds, ds, useMinuteExec, true, DEFAULT_V10_STEADY_TUNING);
    const eOut = runOne(extraSds, ds, useMinuteExec, true, DEFAULT_V10_STEADY_TUNING);
    sharedDates = cOut.dates;
    results.push({
      id: 'ad_v10_steady_new',
      group: 'ad_sleeve',
      description: '[AntiDistress] V10.2 Steady (satMinPrice=1.5, satMaxDdCap=0.90, satMaxLd60=2)',
      tuning: { ...ANTI_DISTRESS_OVERRIDE },
      combined: cOut.metrics,
      extra800: eOut.metrics,
      base462: null,
      combinedNav: cOut.nav,
      extra800Nav: eOut.nav,
    });
    console.log(
      `  [S3:ad_v10_steady_new] 1262=${pct(cOut.metrics.cagr)}/-${pct(cOut.metrics.maxDrawdown)}/Sh${num(cOut.metrics.sharpe)} | E800=${pct(eOut.metrics.cagr)}/-${pct(eOut.metrics.maxDrawdown)}/Sh${num(eOut.metrics.sharpe)}`
    );
  }

  fs.writeFileSync(
    path.join(OUT_DIR, `shard-${shard}.json`),
    JSON.stringify(
      {
        shard,
        shards,
        useMinuteExec,
        tradingDaysPerYear: ds.tradingDaysPerYear,
        dates: sharedDates,
        generatedAt: new Date().toISOString(),
        results,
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

function buildRowMd(r: CandidateResult): string {
  const c = r.combined ?? r.base462;
  const e = r.extra800;
  return `| \`${r.id}\` | ${r.group} | ${pct(c?.cagr)} | ${c ? `-${pct(c.maxDrawdown)}` : '-'} | ${num(c?.sharpe)} | ${num(c?.calmar)} | ${pct(c?.y2026)} | ${pct(e?.cagr)} | ${e ? `-${pct(e.maxDrawdown)}` : '-'} | ${num(e?.sharpe)} | ${num(e?.calmar)} | ${pct(e?.y2026)} | ${pct(e?.oosCagr)} |`;
}

function buildSaDiagRowMd(r: CandidateResult): string {
  const c = r.combined;
  const e = r.extra800;
  const dc = r.combinedExec;
  return `| \`${r.id}\` | ${pct(c?.cagr)} / ${c ? `-${pct(c.maxDrawdown)}` : '-'} | ${num(c?.sharpe)} | ${num(c?.calmar)} | ${pct(c?.y2026)} | ${pct(e?.cagr)} / ${e ? `-${pct(e.maxDrawdown)}` : '-'} | ${num(e?.sharpe)} | ${pct(e?.y2026)} | ${dc ? dc.avgHoldings.toFixed(1) : '-'} | ${dc ? pct(dc.avgCashPct) : '-'} | ${dc ? pct(dc.avgParkPct) : '-'} | ${dc ? dc.totalTrades : '-'} | ${dc ? pct(dc.annualTurnover) : '-'} | ${dc ? pct(dc.feeDragPct) : '-'} | ${dc ? dc.minFeeHits : '-'} |`;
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

  const makeEnsemble = (
    id: string,
    group: 'ensemble' | 'ad_ensemble',
    description: string,
    members: string[],
    mode: 'annual' | 'invvol120'
  ): CandidateResult | null => {
    if (sharedDates.length < 2) return null;
    const cList = members.map((m) => navStoreC.get(m));
    const eList = members.map((m) => navStoreE.get(m));
    if (cList.some((x) => !x) || eList.some((x) => !x)) return null;
    const cArr = cList as number[][];
    const eArr = eList as number[][];
    const eqW = members.map(() => 1);
    const cNav =
      mode === 'invvol120'
        ? computeCausalInvVolSleeveWeights(cArr, sharedDates, 120).combinedNav
        : combineNavSeries(sharedDates, cArr, eqW, 'annual');
    const eNav =
      mode === 'invvol120'
        ? computeCausalInvVolSleeveWeights(eArr, sharedDates, 120).combinedNav
        : combineNavSeries(sharedDates, eArr, eqW, 'annual');
    const cBh = combineNavSeries(sharedDates, cArr, eqW, 'bh');
    const eBh = combineNavSeries(sharedDates, eArr, eqW, 'bh');
    const memberRows = members.map((m) => byId.get(m)).filter((x): x is CandidateResult => Boolean(x));
    const built: CandidateResult = {
      id,
      group,
      description,
      tuning: group === 'ad_ensemble' ? { ...ANTI_DISTRESS_OVERRIDE } : {},
      combined: evalNavMetrics(sharedDates, cNav, tradingDaysPerYear),
      extra800: evalNavMetrics(sharedDates, eNav, tradingDaysPerYear),
      base462: null,
      ensembleMeta: {
        members,
        weights: eqW,
        rebal: mode,
        bhCombinedCagr: evalNavMetrics(sharedDates, cBh, tradingDaysPerYear).cagr,
        bhCombinedDd: evalNavMetrics(sharedDates, cBh, tradingDaysPerYear).maxDrawdown,
        bhExtraCagr: evalNavMetrics(sharedDates, eBh, tradingDaysPerYear).cagr,
        bhExtraDd: evalNavMetrics(sharedDates, eBh, tradingDaysPerYear).maxDrawdown,
        worstMemberC1262Dd: memberRows.length ? Math.max(...memberRows.map((x) => x.combined?.maxDrawdown ?? 0)) : undefined,
        worstMemberE800Dd: memberRows.length ? Math.max(...memberRows.map((x) => x.extra800?.maxDrawdown ?? 0)) : undefined,
        avgMemberC1262Cagr: memberRows.length ? memberRows.reduce((a, x) => a + (x.combined?.cagr ?? 0), 0) / memberRows.length : undefined,
        avgMemberE800Cagr: memberRows.length ? memberRows.reduce((a, x) => a + (x.extra800?.cagr ?? 0), 0) / memberRows.length : undefined,
      },
    };
    byId.set(id, built);
    return built;
  };

  const ult8Ids = V10_ULT8_SLEEVES.map((s) => s.id);
  const ult6Ids = ult8Ids.slice(0, 6);
  const adUlt8Ids = ult8Ids.map((id) => `ad_${id}`);

  const ensResults: CandidateResult[] = [];
  const pushEns = (r: CandidateResult | null) => {
    if (r) ensResults.push(r);
  };
  pushEns(makeEnsemble('ENS_ult6', 'ensemble', 'Ref old v10.3: 6-sleeve equal 1/6', ult6Ids, 'annual'));
  pushEns(makeEnsemble('ENS_ult8', 'ensemble', '8-sleeve equal 1/8', ult8Ids, 'annual'));
  pushEns(makeEnsemble('ENS_ult8_iv120', 'ensemble', 'Live v10.3 theoretical NAV blend (iv120)', ult8Ids, 'invvol120'));
  pushEns(makeEnsemble('ENS_ult8_ad', 'ad_ensemble', 'Anti-distress 8-sleeve equal 1/8', adUlt8Ids, 'annual'));
  pushEns(makeEnsemble('ENS_ult8_ad_iv120', 'ad_ensemble', 'Anti-distress theoretical NAV blend (iv120)', adUlt8Ids, 'invvol120'));

  const cleanSingleResults: CandidateResult[] = singleResults.map(({ combinedNav: _c, extra800Nav: _e, ...rest }) => rest);
  const allResults: CandidateResult[] = [...cleanSingleResults, ...ensResults];
  const saResults = cleanSingleResults.filter(
    (r) => r.group === 'single_acct' || r.group === 'ad_single_acct'
  );
  const sleeveResults = cleanSingleResults.filter(
    (r) => r.group === 'sleeve' || r.group === 'ad_sleeve' || r.group === 'baseline'
  );

  let meta: AuditMetaReport | null = null;
  const metaPath = path.join(OUT_DIR, 'audit-meta.json');
  if (fs.existsSync(metaPath)) {
    meta = JSON.parse(fs.readFileSync(metaPath, 'utf8')) as AuditMetaReport;
  }

  // CSV export
  const csvHeader = [
    'id',
    'group',
    'description',
    'c1262_cagr',
    'c1262_dd',
    'c1262_sharpe',
    'c1262_calmar',
    'c1262_y26',
    'e800_cagr',
    'e800_dd',
    'e800_sharpe',
    'e800_calmar',
    'e800_y26',
    'sa_avg_holdings',
    'sa_avg_cash_pct',
    'sa_avg_park_pct',
    'sa_total_trades',
    'sa_annual_turnover',
    'sa_fee_drag_pct',
    'sa_total_fees_rmb',
    'sa_min_fee_hits',
  ].join(',');

  const csvRows = allResults.map((r) => {
    const c = r.combined;
    const e = r.extra800;
    const dc = r.combinedExec;
    const esc = (s: string) => `"${s.replace(/"/g, '""')}"`;
    const f4 = (n?: number | null) => (typeof n === 'number' && Number.isFinite(n) ? n.toFixed(4) : '');
    return [
      esc(r.id),
      esc(r.group),
      esc(r.description),
      f4(c?.cagr),
      f4(c?.maxDrawdown),
      f4(c?.sharpe),
      f4(c?.calmar),
      f4(c?.y2026),
      f4(e?.cagr),
      f4(e?.maxDrawdown),
      f4(e?.sharpe),
      f4(e?.calmar),
      f4(e?.y2026),
      dc ? dc.avgHoldings.toFixed(2) : '',
      f4(dc?.avgCashPct),
      f4(dc?.avgParkPct),
      dc ? String(dc.totalTrades) : '',
      f4(dc?.annualTurnover),
      f4(dc?.feeDragPct),
      dc ? String(dc.totalFeesRmb) : '',
      dc ? String(dc.minFeeHits) : '',
    ].join(',');
  });

  fs.writeFileSync(path.join(OUT_DIR, 'sweep_results.csv'), [csvHeader, ...csvRows].join('\n'), 'utf8');
  fs.writeFileSync(
    path.join(OUT_DIR, 'sweep_results.json'),
    JSON.stringify({ generatedAt: new Date().toISOString(), useMinuteExec, meta, results: allResults }, null, 2),
    'utf8'
  );

  const tableHdr = [
    '| ID | 分组 | 1262年化 | 1262回撤 | Sh | Cal | 26年 | **E800年化** | **E800回撤** | **Sh** | **Cal** | **26年** | **OOS>=21** |',
    '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];

  const saDiagHdr = [
    '| 配置ID | 1262 (年化/DD) | Sh | Cal | 26年 | **E800 (年化/DD)** | **Sh** | **26年** | 均持仓 | 均现金% | 均停泊% | 总笔数 | 单边换手 | 年费拖累 | ¥5低消 |',
    '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];

  // Build sleeve-by-sleeve Anti-Distress A/B table
  const abPairs: Array<{ label: string; baseId: string; adId: string }> = [
    ...ult8Ids.map((id) => ({ label: id, baseId: id, adId: `ad_${id}` })),
    { label: 'ENS_ult8_iv120', baseId: 'ENS_ult8_iv120', adId: 'ENS_ult8_ad_iv120' },
    { label: 'ENS_ult8 (1/8)', baseId: 'ENS_ult8', adId: 'ENS_ult8_ad' },
    { label: 'v10_steady_new', baseId: 'v10_steady_new', adId: 'ad_v10_steady_new' },
  ];
  const abHdr = [
    '| 策略/组合 | 1262 原版 | 1262 防雷 | 1262 Δ年化/ΔDD | E800 原版 | E800 防雷 | E800 Δ年化/ΔDD | 26年 (1262 原→防 / E800 原→防) |',
    '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];
  const abRows = abPairs
    .map((p) => {
      const b = byId.get(p.baseId);
      const a = byId.get(p.adId);
      if (!b?.combined || !a?.combined || !b.extra800 || !a.extra800) return '';
      const dCc = a.combined.cagr - b.combined.cagr;
      const dCd = a.combined.maxDrawdown - b.combined.maxDrawdown; // negative means shallower DD (better)
      const dEc = a.extra800.cagr - b.extra800.cagr;
      const dEd = a.extra800.maxDrawdown - b.extra800.maxDrawdown;
      return `| \`${p.label}\` | ${pct(b.combined.cagr)}/-${pct(b.combined.maxDrawdown)} | ${pct(a.combined.cagr)}/-${pct(a.combined.maxDrawdown)} | ${signedPct(dCc)} / ${signedPct(dCd)} | ${pct(b.extra800.cagr)}/-${pct(b.extra800.maxDrawdown)} | ${pct(a.extra800.cagr)}/-${pct(a.extra800.maxDrawdown)} | ${signedPct(dEc)} / ${signedPct(dEd)} | ${pct(b.combined.y2026)}→${pct(a.combined.y2026)} / ${pct(b.extra800.y2026)}→${pct(a.extra800.y2026)} |`;
    })
    .filter(Boolean);

  const ensIv = byId.get('ENS_ult8_iv120');
  const saLive = byId.get('SA_ult8_b02');
  const saBest = [...saResults]
    .filter((r) => r.combined && r.extra800)
    .sort(
      (a, b) =>
        Math.min(b.combined!.calmar, b.extra800!.calmar) -
        Math.min(a.combined!.calmar, a.extra800!.calmar)
    );
  const gap1262 =
    ensIv?.combined && saLive?.combined ? saLive.combined.cagr - ensIv.combined.cagr : null;
  const gapE800 =
    ensIv?.extra800 && saLive?.extra800 ? saLive.extra800.cagr - ensIv.extra800.cagr : null;

  const mdLines = [
    `# AV10 第 13 轮：单账户 ¥10万合并整手闭环回测 + 摩擦带宽 + 防雷 A/B`,
    `- 生成时间: \`${new Date().toISOString()}\``,
    `- 执行模式: \`${useMinuteExec ? '含真实分钟级分片 (TWAP)' : '纯日线开盘撮合 (快速)'}\``,
    `- 单核/对照: \`${sleeveResults.length}\` | 理论集成: \`${ensResults.length}\` | 单账户真实整手回测: \`${saResults.length}\` | 分片数: \`${files.length}\``,
    `- 方法说明: 严格零前视 T+1 开盘撮合（\`t-1\` 收盘权重与因果 \`iv120\`），100 股整手、\`<=10\` 持仓、零杠杆、先卖后买、股票佣金 \`max(¥5, 0.025%)\` + 卖出 \`0.05%\` 印花税、ETF 佣金 \`max(¥0.1, 0.01%)\`；个股仅含前复权开盘/收盘矩阵，已同步纳入 \`¥100万\` 粒度对照（\`SA_ult8_b02_1m\`）校验整手偏差。`,
    '',
    ...(meta
      ? [
          `## 1. 样本池与幸存者偏差 (${meta.dateStart} ~ ${meta.dateEnd})`,
          `- 沪深300 年化: **${pct(meta.csi300Cagr)}** | 中证1000 年化: **${pct(meta.csi1000Cagr)}** | 日期错位: \`${meta.dateMismatchCount}\``,
          '| 池子 | 总数 | 最新活跃 | 2026前终止 | 2025前终止 | ST | 复权等权年化 | 等权回撤 |',
          '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
          ...meta.universes.map(
            (u) =>
              `| ${u.label} | ${u.total} | ${u.aliveLast} | ${u.pre2026End} | ${u.pre2025End} | ${u.stCount} | ${pct(u.ewCagr)} | ${u.ewMaxDd !== null ? `-${pct(u.ewMaxDd)}` : '-'} |`
          ),
          '',
        ]
      : []),
    `## 2. 理论组合 vs 单账户 ¥10万合并整手落差（核心闭环审计）`,
    ...(ensIv && saLive
      ? [
          `- 理论 \`ENS_ult8_iv120\`: 1262 **${pct(ensIv.combined?.cagr)} / -${pct(ensIv.combined?.maxDrawdown)} / Sh${num(ensIv.combined?.sharpe)}** | E800 **${pct(ensIv.extra800?.cagr)} / -${pct(ensIv.extra800?.maxDrawdown)} / Sh${num(ensIv.extra800?.sharpe)}**`,
          `- 现行实盘规则 \`SA_ult8_b02\` (¥10万 / drift=2%): 1262 **${pct(saLive.combined?.cagr)} / -${pct(saLive.combined?.maxDrawdown)} / Sh${num(saLive.combined?.sharpe)}** (Δ年化 **${signedPct(gap1262)}**) | E800 **${pct(saLive.extra800?.cagr)} / -${pct(saLive.extra800?.maxDrawdown)} / Sh${num(saLive.extra800?.sharpe)}** (Δ年化 **${signedPct(gapE800)}**)`,
          '',
        ]
      : []),
    ...saDiagHdr,
    ...saResults.map(buildSaDiagRowMd),
    '',
    `## 3. 理论集成净值对照（含旧 v10.3 ENS_ult6）`,
    ...tableHdr,
    ...ensResults.map(buildRowMd),
    '',
    `## 4. 防雷过滤 A/B 逐核对照 (\`useAntiDistressFilter\`: 价>=1.5, 回撤<=90%, 60日跌停<2)`,
    '> 注：ΔDD 为防雷减去原版，**负数表示最大回撤变浅（更好）**。',
    ...abHdr,
    ...abRows,
    '',
    `## 5. 全部 8 核 + 稳健对照单策略明细`,
    ...tableHdr,
    ...sleeveResults.map(buildRowMd),
  ];

  const md = mdLines.join('\n');
  fs.writeFileSync(path.join(OUT_DIR, 'REPORT.md'), md, 'utf8');
  console.log(md);
  appendStepSummary(md);

  if (process.env.PUSH_DINGTALK_ENABLED === 'true') {
    const top5Sa = saBest
      .slice(0, 5)
      .map(
        (r, i) =>
          `${i + 1}. \`${r.id}\`: 1262 ${pct(r.combined?.cagr)}/-${pct(r.combined?.maxDrawdown)}/Cal${num(r.combined?.calmar)} | E800 ${pct(r.extra800?.cagr)}/-${pct(r.extra800?.maxDrawdown)}/Cal${num(r.extra800?.calmar)} | 费拖${pct(r.combinedExec?.feeDragPct)}`
      )
      .join('\n');
    const summaryText = [
      `### V10 第 13 轮单账户闭环 & 防雷 A/B 完成`,
      ensIv
        ? `- 理论 \`ENS_ult8_iv120\`: 1262 **${pct(ensIv.combined?.cagr)} / -${pct(ensIv.combined?.maxDrawdown)}** | E800 **${pct(ensIv.extra800?.cagr)} / -${pct(ensIv.extra800?.maxDrawdown)}**`
        : '',
      saLive
        ? `- 实盘规则 \`SA_ult8_b02\` (¥10万): 1262 **${pct(saLive.combined?.cagr)} / -${pct(saLive.combined?.maxDrawdown)}** (${signedPct(gap1262)}) | E800 **${pct(saLive.extra800?.cagr)} / -${pct(saLive.extra800?.maxDrawdown)}** (${signedPct(gapE800)})`
        : '',
      '',
      '**单账户真实整手双池最低 Calmar Top 5:**',
      top5Sa || '- 暂无',
      '',
      '完整报告请打开 GitHub Actions 页面的 Summary 或查看 `audit-results` 分支。',
    ]
      .filter(Boolean)
      .join('\n');
    await sendDingTalkSummary('V10 第 13 轮报告已生成', summaryText);
  }
}

async function main() {
  const mode = getArg('mode', 'audit') as Mode;
  if (mode === 'audit') {
    await runAuditMode();
  } else if (mode === 'sweep') {
    await runSweepMode();
  } else if (mode === 'merge') {
    await runMergeMode();
  } else {
    throw new Error(`Unknown --mode=${mode}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
