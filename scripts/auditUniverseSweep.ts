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

type PackKey = 'live' | 'sq' | 'lowto' | 'medto';

interface ExecDiag {
  principalRmb: number;
  maxHoldings: number;
  signalTiming: 'zero_lag' | 'lag1';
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
  avgAnnualTurnover?: number;
  totalCostPct?: number;
  elapsedSec: number;
}

interface CandidateResult {
  id: string;
  pack: PackKey;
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
  maxHoldings: number;
  signalTiming: 'zero_lag' | 'lag1';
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

/**
 * Strictly causal single-account real-lot simulator.
 * - signalTiming='zero_lag': uses each sleeve's exact dailyTargetsByDate[dates[i]] (decided at bar i-1 close for bar i open)
 *   merged with causal inv-vol weights from bars <= i-1. ZERO lookahead, ZERO extra 1-day lag!
 * - signalTiming='lag1': Round 13 comparison mode using series[i-1].activeWeights (decided at bar i-2 close -> bar i open).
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
  const maxHoldings = opts.maxHoldings;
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
    const barDate = dates[i];
    const barIdx = dateToIdx.get(barDate);
    if (barIdx === undefined || barIdx <= 0) {
      nav[i] = nav[i - 1];
      continue;
    }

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

    const wVec = sleeveWeightsByBar[i - 1];
    const rawMerged: Record<string, number> = {};
    for (let j = 0; j < k; j++) {
      const so = sleeveOutputs[j];
      const wm =
        opts.signalTiming === 'zero_lag'
          ? so.dailyTargetsByDate[barDate] ??
            so.series[Math.min(i - 1, so.series.length - 1)].activeWeights
          : so.series[Math.min(i - 1, so.series.length - 1)].activeWeights;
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
      if (rem < lotSize) delete heldShares[s.id];
      else heldShares[s.id] = rem;
      totalTrades++;
      totalFeesRmb += fee;
      dayFees += fee;
      dayTradedAmt += amt;
      if (minFeeHit) minFeeHits++;
    }

    // Redeem parked bond/MMF ETF only for cash shortfall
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
      if (b.isFullEntry) heldCount++;
      totalTrades++;
      totalFeesRmb += fee;
      dayFees += fee;
      dayTradedAmt += amt;
      if (minFeeHit) minFeeHits++;
    }

    // Pass 3: Optional residual cash sweep into T+0 bond/MMF ETF
    if (opts.parkMode !== 'none') {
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
      maxHoldings,
      signalTiming: opts.signalTiming,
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
      `  [${packLabel}:${id}] 1262=${pct(cOut.metrics.cagr)}/-${pct(cOut.metrics.maxDrawdown)}/Sh${num(cOut.metrics.sharpe)}/TO=${pct(cOut.metrics.avgAnnualTurnover)} | E800=${pct(eOut.metrics.cagr)}/-${pct(eOut.metrics.maxDrawdown)}/Sh${num(eOut.metrics.sharpe)}`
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
      `  [${packLabel}:${opts.id}] 1262=${pct(cSa.metrics.cagr)}/-${pct(cSa.metrics.maxDrawdown)}/Sh${num(cSa.metrics.sharpe)}/Cal${num(cSa.metrics.calmar)} (H=${cSa.exec.avgHoldings} TO=${pct(cSa.exec.annualTurnover)} Fee=${pct(cSa.exec.feeDragPct)}) | E800=${pct(eSa.metrics.cagr)}/-${pct(eSa.metrics.maxDrawdown)}/Sh${num(eSa.metrics.sharpe)}`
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

  console.log(`[Shard ${shard}/${shards}] Round 14 zero-lag & turnover sweep (useMinuteExec=${useMinuteExec})`);

  let out: { results: CandidateResult[]; sharedDates: string[] } = { results: [], sharedDates: [] };

  if (shard === 0) {
    const p: PackKey = 'live';
    out = runPack(p, 'LIVE (lot=2,h10,k14,db4%)', ds, sds, extraSds, useMinuteExec, {}, [
      { id: 'SA_live_lag1_h10_b02', pack: p, description: 'R13对照(T+2晚1日) | h10, drift=2%', principalRmb: 100_000, maxHoldings: 10, signalTiming: 'lag1', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h10_b02', pack: p, description: '零延迟现行规则 | h10, drift=2%', principalRmb: 100_000, maxHoldings: 10, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h12_b02', pack: p, description: '零延迟 | h12, drift=2%', principalRmb: 100_000, maxHoldings: 12, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h15_b02', pack: p, description: '零延迟 | h15, drift=2%', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h20_b02', pack: p, description: '零延迟 | h20, drift=2%', principalRmb: 100_000, maxHoldings: 20, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h30_b02', pack: p, description: '零延迟 | h30(近似不限), drift=2%', principalRmb: 100_000, maxHoldings: 30, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h10_b03_m35k_park', pack: p, description: '零延迟 | h10, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 10, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
      { id: 'SA_live_zlag_h15_b03_m35k_park', pack: p, description: '零延迟 | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
      { id: 'SA_live_zlag_h20_b03_m35k_park', pack: p, description: '零延迟 | h20, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 20, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
      { id: 'SA_live_zlag_h10_b02_1m', pack: p, description: '¥100万粒度对照 | h10, drift=2%', principalRmb: 1_000_000, maxHoldings: 10, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h15_b02_1m', pack: p, description: '¥100万粒度对照 | h15, drift=2%', principalRmb: 1_000_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
      { id: 'SA_live_zlag_h10_b02_slip5', pack: p, description: '压力测试+5bps | h10, drift=2%', principalRmb: 100_000, maxHoldings: 10, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none', slippageBps: 5 },
      { id: 'SA_live_zlag_h15_b03_m35k_park_slip5', pack: p, description: '压力测试+5bps | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond', slippageBps: 5 },
    ]);
  } else if (shard === 1) {
    const p: PackKey = 'sq';
    out = runPack(
      p,
      'SQ (lot=0 single-quant)',
      ds,
      sds,
      extraSds,
      useMinuteExec,
      { strictLotExecMode: 0 },
      [
        { id: 'SA_sq_zlag_h10_b02', pack: p, description: '去双重整手 | h10, drift=2%', principalRmb: 100_000, maxHoldings: 10, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_sq_zlag_h12_b02', pack: p, description: '去双重整手 | h12, drift=2%', principalRmb: 100_000, maxHoldings: 12, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_sq_zlag_h15_b02', pack: p, description: '去双重整手 | h15, drift=2%', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_sq_zlag_h20_b02', pack: p, description: '去双重整手 | h20, drift=2%', principalRmb: 100_000, maxHoldings: 20, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_sq_zlag_h30_b02', pack: p, description: '去双重整手 | h30, drift=2%', principalRmb: 100_000, maxHoldings: 30, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_sq_zlag_h15_b03_m35k_park', pack: p, description: '去双重整手 | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
        { id: 'SA_sq_zlag_h20_b03_m35k_park', pack: p, description: '去双重整手 | h20, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 20, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
        { id: 'SA_sq_zlag_h15_b02_1m', pack: p, description: '去双重整手 ¥100万 | h15, drift=2%', principalRmb: 1_000_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_sq_zlag_h15_b03_m35k_park_slip5', pack: p, description: '去双重整手 +5bps | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond', slippageBps: 5 },
      ]
    );
  } else if (shard === 2) {
    const p: PackKey = 'lowto';
    out = runPack(
      p,
      'LOWTO (lot=2,h15,k18,db6%)',
      ds,
      sds,
      extraSds,
      useMinuteExec,
      { satSmHold: 15, satSmKeep: 18, satRebalDeadband: 0.06 },
      [
        { id: 'SA_lowto_zlag_h10_b02', pack: p, description: '降换手(hold15/keep18/db6%) | h10, drift=2%', principalRmb: 100_000, maxHoldings: 10, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_lowto_zlag_h15_b02', pack: p, description: '降换手 | h15, drift=2%', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_lowto_zlag_h15_b03_m35k_park', pack: p, description: '降换手 | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
        { id: 'SA_lowto_zlag_h15_b02_1m', pack: p, description: '降换手 ¥100万 | h15, drift=2%', principalRmb: 1_000_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_lowto_zlag_h15_b03_m35k_park_slip5', pack: p, description: '降换手 +5bps | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond', slippageBps: 5 },
      ]
    );
  } else if (shard === 3) {
    const p: PackKey = 'medto';
    out = runPack(
      p,
      'MEDTO (lot=0,h12,k20,db6%,etf30%)',
      ds,
      sds,
      extraSds,
      useMinuteExec,
      {
        strictLotExecMode: 0,
        satSmHold: 12,
        satSmKeep: 20,
        satRebalDeadband: 0.06,
        etfRebalThresh: 0.30,
      },
      [
        { id: 'SA_medto_zlag_h10_b02', pack: p, description: '中降换手+单次整手 | h10, drift=2%', principalRmb: 100_000, maxHoldings: 10, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_medto_zlag_h15_b02', pack: p, description: '中降换手+单次整手 | h15, drift=2%', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_medto_zlag_h20_b02', pack: p, description: '中降换手+单次整手 | h20, drift=2%', principalRmb: 100_000, maxHoldings: 20, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_medto_zlag_h15_b03_m35k_park', pack: p, description: '中降换手+单次整手 | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond' },
        { id: 'SA_medto_zlag_h15_b02_1m', pack: p, description: '中降换手+单次整手 ¥100万 | h15, drift=2%', principalRmb: 1_000_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.02, minTradeRmb: 0, parkMode: 'none' },
        { id: 'SA_medto_zlag_h15_b03_m35k_park_slip5', pack: p, description: '中降换手+单次整手 +5bps | h15, drift=3%, min¥3.5k, 扫国债', principalRmb: 100_000, maxHoldings: 15, signalTiming: 'zero_lag', driftBand: 0.03, minTradeRmb: 3500, parkMode: 'bond', slippageBps: 5 },
      ]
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
        dates: out.sharedDates,
        generatedAt: new Date().toISOString(),
        results: out.results,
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

function buildEnsRowMd(r: CandidateResult): string {
  const c = r.combined;
  const e = r.extra800;
  return `| \`${r.id}\` | ${r.pack} | ${pct(c?.cagr)} | ${c ? `-${pct(c.maxDrawdown)}` : '-'} | ${num(c?.sharpe)} | ${num(c?.calmar)} | ${pct(c?.y2026)} | ${pct(c?.avgAnnualTurnover)} | ${pct(e?.cagr)} | ${e ? `-${pct(e.maxDrawdown)}` : '-'} | ${num(e?.sharpe)} | ${num(e?.calmar)} | ${pct(e?.y2026)} |`;
}

function buildSaDiagRowMd(r: CandidateResult): string {
  const c = r.combined;
  const e = r.extra800;
  const dc = r.combinedExec;
  return `| \`${r.id}\` | ${pct(c?.cagr)} / ${c ? `-${pct(c.maxDrawdown)}` : '-'} | ${num(c?.sharpe)} | ${num(c?.calmar)} | ${pct(c?.y2026)} | ${pct(e?.cagr)} / ${e ? `-${pct(e.maxDrawdown)}` : '-'} | ${num(e?.sharpe)} | ${pct(e?.y2026)} | ${dc ? dc.avgHoldings.toFixed(1) : '-'} | ${dc ? pct(dc.avgCashPct) : '-'} | ${dc ? pct(dc.annualTurnover) : '-'} | ${dc ? pct(dc.feeDragPct) : '-'} | ${dc ? dc.minFeeHits : '-'} |`;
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
    { pack: 'live', desc: '现行 (lot=2, hold=10, keep=14, db=4%, etf=20%)' },
    { pack: 'sq', desc: '单次整手 (lot=0, hold=10, keep=14, db=4%, etf=20%)' },
    { pack: 'lowto', desc: '降换手 (lot=2, hold=15, keep=18, db=6%, etf=20%)' },
    { pack: 'medto', desc: '中降换手+单次整手 (lot=0, hold=12, keep=20, db=6%, etf=30%)' },
  ];

  const ensResults: CandidateResult[] = [];
  for (const p of packs) {
    const memberIds = ult8Ids.map((id) => `${p.pack}_${id}`);
    const cList = memberIds.map((m) => navStoreC.get(m));
    const eList = memberIds.map((m) => navStoreE.get(m));
    if (cList.some((x) => !x) || eList.some((x) => !x)) continue;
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
      id: `ENS_${p.pack}_iv120`,
      pack: p.pack,
      group: 'ensemble',
      description: p.desc,
      combined: cM,
      extra800: eM,
    };
    ensResults.push(built);
    byId.set(built.id, built);
  }

  const cleanSingleResults: CandidateResult[] = singleResults.map(({ combinedNav: _c, extra800Nav: _e, ...rest }) => rest);
  const saResults = cleanSingleResults.filter((r) => r.group === 'single_acct');
  const sleeveResults = cleanSingleResults.filter((r) => r.group === 'sleeve');
  const allResults: CandidateResult[] = [...cleanSingleResults, ...ensResults];

  let meta: AuditMetaReport | null = null;
  const metaPath = path.join(OUT_DIR, 'audit-meta.json');
  if (fs.existsSync(metaPath)) {
    meta = JSON.parse(fs.readFileSync(metaPath, 'utf8')) as AuditMetaReport;
  }

  const csvHeader = [
    'id',
    'pack',
    'group',
    'description',
    'c1262_cagr',
    'c1262_dd',
    'c1262_sharpe',
    'c1262_calmar',
    'c1262_y26',
    'c1262_to',
    'e800_cagr',
    'e800_dd',
    'e800_sharpe',
    'e800_calmar',
    'e800_y26',
    'sa_max_h',
    'sa_avg_h',
    'sa_cash_pct',
    'sa_park_pct',
    'sa_to',
    'sa_fee_drag',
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
      esc(r.pack),
      esc(r.group),
      esc(r.description),
      f4(c?.cagr),
      f4(c?.maxDrawdown),
      f4(c?.sharpe),
      f4(c?.calmar),
      f4(c?.y2026),
      f4(c?.avgAnnualTurnover),
      f4(e?.cagr),
      f4(e?.maxDrawdown),
      f4(e?.sharpe),
      f4(e?.calmar),
      f4(e?.y2026),
      dc ? String(dc.maxHoldings) : '',
      dc ? dc.avgHoldings.toFixed(2) : '',
      f4(dc?.avgCashPct),
      f4(dc?.avgParkPct),
      f4(dc?.annualTurnover),
      f4(dc?.feeDragPct),
      dc ? String(dc.minFeeHits) : '',
    ].join(',');
  });

  fs.writeFileSync(path.join(OUT_DIR, 'sweep_results.csv'), [csvHeader, ...csvRows].join('\n'), 'utf8');
  fs.writeFileSync(
    path.join(OUT_DIR, 'sweep_results.json'),
    JSON.stringify({ generatedAt: new Date().toISOString(), useMinuteExec, meta, results: allResults }, null, 2),
    'utf8'
  );

  const ensHdr = [
    '| 集成ID | 分组 | 1262年化 | 1262回撤 | Sh | Cal | 26年 | 成员均换手 | **E800年化** | **E800回撤** | **Sh** | **Cal** | **26年** |',
    '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];

  const saDiagHdr = [
    '| 配置ID | 1262 (年化/DD) | Sh | Cal | 26年 | **E800 (年化/DD)** | **Sh** | **26年** | 均持仓 | 均现金% | 单边换手 | 年费拖累 | ¥5低消 |',
    '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];

  const saLag1 = byId.get('SA_live_lag1_h10_b02');
  const saZlag = byId.get('SA_live_zlag_h10_b02');
  const ensLive = byId.get('ENS_live_iv120');

  const lagGain1262 = saZlag?.combined && saLag1?.combined ? saZlag.combined.cagr - saLag1.combined.cagr : null;
  const lagGainE800 = saZlag?.extra800 && saLag1?.extra800 ? saZlag.extra800.cagr - saLag1.extra800.cagr : null;

  const saRanked = [...saResults]
    .filter((r) => r.combined && r.extra800 && !r.id.includes('_1m') && !r.id.includes('slip5') && !r.id.includes('lag1'))
    .sort(
      (a, b) =>
        Math.min(b.combined!.calmar, b.extra800!.calmar) -
        Math.min(a.combined!.calmar, a.extra800!.calmar)
    );

  const mdLines = [
    `# AV10 第 14 轮：零延迟单账户闭环 + 持仓上限 + 去双重整手 + 降换手终审`,
    `- 生成时间: \`${new Date().toISOString()}\``,
    `- 执行模式: \`${useMinuteExec ? '含真实分钟级分片 (TWAP)' : '纯日线开盘撮合 (快速)'}\``,
    `- 4 大对照组: \`live\`(现行双整手) / \`sq\`(去双重整手) / \`lowto\`(hold15/keep18/db6%) / \`medto\`(单次整手+hold12/keep20/db6%/etf30%)`,
    '',
    ...(meta
      ? [
          `## 1. 样本池 (${meta.dateStart} ~ ${meta.dateEnd})`,
          `- 沪深300: **${pct(meta.csi300Cagr)}** | 中证1000: **${pct(meta.csi1000Cagr)}** | 日期错位: \`${meta.dateMismatchCount}\``,
          '',
        ]
      : []),
    `## 2. 四组理论组合 \`iv120\` 净值与单核平均换手对比`,
    ...ensHdr,
    ...ensResults.map(buildEnsRowMd),
    '',
    `## 3. 零延迟修复验证（R13 晚1日 vs R14 严格零延迟）`,
    ...(saLag1 && saZlag && ensLive
      ? [
          `- 理论 \`ENS_live_iv120\`: 1262 **${pct(ensLive.combined?.cagr)} / -${pct(ensLive.combined?.maxDrawdown)}** | E800 **${pct(ensLive.extra800?.cagr)} / -${pct(ensLive.extra800?.maxDrawdown)}**`,
          `- R13 晚1日 \`SA_live_lag1_h10_b02\`: 1262 **${pct(saLag1.combined?.cagr)} / -${pct(saLag1.combined?.maxDrawdown)}** | E800 **${pct(saLag1.extra800?.cagr)} / -${pct(saLag1.extra800?.maxDrawdown)}**`,
          `- R14 零延迟 \`SA_live_zlag_h10_b02\`: 1262 **${pct(saZlag.combined?.cagr)} / -${pct(saZlag.combined?.maxDrawdown)}** (Δ年化 **${signedPct(lagGain1262)}**) | E800 **${pct(saZlag.extra800?.cagr)} / -${pct(saZlag.extra800?.maxDrawdown)}** (Δ年化 **${signedPct(lagGainE800)}**)`,
          '',
        ]
      : []),
    `## 4. 单账户 ¥10万 真实整手全矩阵（按双池较低 Calmar 降序 Top 15）`,
    ...saDiagHdr,
    ...saRanked.slice(0, 15).map(buildSaDiagRowMd),
    '',
    `## 5. 全部单账户配置（含 ¥100万 对照与 +5bps 滑点压力测试）`,
    ...saDiagHdr,
    ...saResults.map(buildSaDiagRowMd),
    '',
    `## 6. 32 个子核明细`,
    ...ensHdr,
    ...sleeveResults.map(buildEnsRowMd),
  ];

  const md = mdLines.join('\n');
  fs.writeFileSync(path.join(OUT_DIR, 'REPORT.md'), md, 'utf8');
  console.log(md);
  appendStepSummary(md);

  if (process.env.PUSH_DINGTALK_ENABLED === 'true') {
    const top5 = saRanked
      .slice(0, 5)
      .map(
        (r, i) =>
          `${i + 1}. \`${r.id}\`: 1262 ${pct(r.combined?.cagr)}/-${pct(r.combined?.maxDrawdown)}/Cal${num(r.combined?.calmar)} | E800 ${pct(r.extra800?.cagr)}/-${pct(r.extra800?.maxDrawdown)}/Cal${num(r.extra800?.calmar)} | TO${pct(r.combinedExec?.annualTurnover)}`
      )
      .join('\n');
    const summaryText = [
      `### V10 第 14 轮零延迟单账户 & 降换手终审完成`,
      saZlag && saLag1
        ? `- 消除晚1日偏差: 1262 **${signedPct(lagGain1262)}** | E800 **${signedPct(lagGainE800)}**`
        : '',
      '',
      '**单账户 ¥10万 双池最低 Calmar Top 5:**',
      top5 || '- 暂无',
      '',
      '完整报告请打开 GitHub Actions 页面的 Summary 或查看 `audit-results` 分支。',
    ]
      .filter(Boolean)
      .join('\n');
    await sendDingTalkSummary('V10 第 14 轮报告已生成', summaryText);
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
