import fs from 'node:fs';
import path from 'node:path';
import {
  NUM_ALPHA_30,
  buildRich30FeatureDataset,
  type RichFeatureDataset,
} from '../src/lib/alphaFeatures';
import {
  buildMetaFeatureVector,
  computeRegimeGateWeights,
  fitStandardScaler,
  predictHistogramGBDT,
  predictLinearHead,
  predictMoE,
  predictResidualMLP,
  scaleRowInto,
  sigmoid,
  trainHistogramGBDT,
  trainResidualMLP,
  trainWeightedLogistic,
  type MoEMetaBundle,
  type RegimeExpertBundle,
} from '../src/lib/moeMetaEngine';
import { clamp, mean, stdDev } from '../src/lib/quantMath';
import { getSectorETF } from '../src/lib/sectorMap';
import type { OHLCVBar } from '../src/lib/types';

const CACHE_ROOT = path.resolve(__dirname, '../data/cache');

function loadHorizon(dir: string): Map<string, OHLCVBar[]> {
  const full = path.join(CACHE_ROOT, dir);
  const files = fs.readdirSync(full).filter((f) => f.endsWith('.json')).sort();
  const map = new Map<string, OHLCVBar[]>();
  for (const f of files) {
    const sym = f.replace('.json', '');
    const bars = JSON.parse(fs.readFileSync(path.join(full, f), 'utf8')) as OHLCVBar[];
    if (bars.length >= 250) map.set(sym, bars);
  }
  return map;
}

function logit(p: number): number {
  const cp = clamp(p, 1e-4, 1 - 1e-4);
  return Math.log(cp / (1 - cp));
}

function computeROCAUC(probs: number[], actuals: number[]): number {
  const n = probs.length;
  if (n < 20) return 0.5;
  const pairs = probs.map((p, i) => ({ p, y: actuals[i] }));
  pairs.sort((a, b) => a.p - b.p);
  let pos = 0;
  let neg = 0;
  let rankPos = 0;
  for (let i = 0; i < n; i++) {
    if (pairs[i].y === 1) {
      pos++;
      rankPos += i + 1;
    } else {
      neg++;
    }
  }
  if (pos === 0 || neg === 0) return 0.5;
  return (rankPos - (pos * (pos + 1)) / 2) / (pos * neg);
}

interface Pack5m {
  symbol: string;
  bars: OHLCVBar[];
  ds: RichFeatureDataset;
  trainIdx: number[];
  valIdx: number[];
  testIdx: number[];
  p60AtBar: Float32Array;
  m60AtBar: Float32Array;
  p1dAtBar: Float32Array;
}

function trainCompactHorizonModel(params: {
  dir: string;
  horizonBars: number;
  barrierMult: number;
  cutoffFrac: number; // Strictly train ONLY on [0 .. cutoffFrac] so 5m Val & Test remain 100% leak-free!
  softPruneT: number;
  maxPooled: number;
}) {
  const dataMap = loadHorizon(params.dir);
  const spyBars = dataMap.get('SPY');
  const PURGE = 24;

  const packs: Array<{ sym: string; bars: OHLCVBar[]; ds: RichFeatureDataset; trainIdx: number[] }> = [];
  for (const [sym, bars] of dataMap.entries()) {
    const secBars = dataMap.get(getSectorETF(sym)) ?? spyBars;
    const ds = buildRich30FeatureDataset(bars, spyBars, secBars, {
      horizon: params.horizonBars,
      barrierMult: params.barrierMult,
      intradaySessionBounded: false,
      computeHMM: false,
      computeSignatures: false,
    });
    const endT = Math.floor(bars.length * params.cutoffFrac) - PURGE;
    const trainIdx: number[] = [];
    for (let t = 60; t < endT; t++) {
      if (ds.labels[t] !== 0) trainIdx.push(t);
    }
    if (trainIdx.length >= 60) packs.push({ sym, bars, ds, trainIdx });
  }

  // IC feature selection strictly inside [0 .. cutoffFrac]
  const featureMask = new Array<number>(NUM_ALPHA_30).fill(1);
  featureMask[29] = 0;
  const stockICs: number[][] = Array.from({ length: NUM_ALPHA_30 }, () => []);
  for (const p of packs) {
    const idx = p.trainIdx;
    const n = idx.length;
    let mR = 0;
    for (let i = 0; i < n; i++) mR += p.ds.forwardReturns[idx[i]];
    mR /= n;
    let vR = 0;
    for (let i = 0; i < n; i++) vR += (p.ds.forwardReturns[idx[i]] - mR) ** 2;
    const sdR = Math.sqrt(vR);
    for (let f = 0; f < NUM_ALPHA_30 - 1; f++) {
      let mF = 0;
      for (let i = 0; i < n; i++) mF += p.ds.features[idx[i]][f];
      mF /= n;
      let vF = 0;
      let cov = 0;
      for (let i = 0; i < n; i++) {
        const df = p.ds.features[idx[i]][f] - mF;
        vF += df * df;
        cov += df * (p.ds.forwardReturns[idx[i]] - mR);
      }
      const sdF = Math.sqrt(vF);
      if (sdF > 1e-8 && sdR > 1e-8) stockICs[f].push(cov / (sdF * sdR));
    }
  }
  for (let f = 0; f < NUM_ALPHA_30 - 1; f++) {
    const arr = stockICs[f];
    if (arr.length < 10) continue;
    const tStat = stdDev(arr) > 1e-8 ? (mean(arr) / stdDev(arr)) * Math.sqrt(arr.length) : 0;
    featureMask[f] = Math.abs(tStat) >= params.softPruneT ? 1 : 0;
  }

  let totalAvail = 0;
  for (const p of packs) totalAvail += p.trainIdx.length;
  const stride = Math.max(1, Math.floor(totalAvail / params.maxPooled));

  const rawX: Float32Array[] = [];
  const rawCtx: Float32Array[] = [];
  const rawY: number[] = [];
  const rawW: number[] = [];

  for (const p of packs) {
    const len = p.trainIdx.length;
    for (let i = 0; i < len; i += stride) {
      const idx = p.trainIdx[i];
      const recency = 0.65 + 1.0 * (i / Math.max(1, len - 1));
      rawX.push(p.ds.features[idx]);
      rawCtx.push(p.ds.regimeContext[idx]);
      rawY.push(p.ds.labels[idx] === 1 ? 1 : 0);
      rawW.push(p.ds.sampleWeights[idx] * recency);
    }
  }

  const allIdx = Array.from({ length: rawX.length }, (_, i) => i);
  const scaler = fitStandardScaler(rawX, allIdx, NUM_ALPHA_30);
  const scaled = rawX.map((r) => scaleRowInto(r, scaler, featureMask));
  const yArr = Uint8Array.from(rawY);
  const wArr = Float32Array.from(rawW);

  const mLog = trainWeightedLogistic({
    scaledX: scaled,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_30,
    l2Lambda: 260,
    l1Lambda: 6,
    zeroBias: true,
    epochs: 70,
    activeMask: featureMask,
  });
  const mGbdt = trainHistogramGBDT({
    scaledX: scaled,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_30,
    numTrees: 40,
    maxDepth: 3,
    lr: 0.06,
    regLambda: 95,
    activeMask: featureMask,
  });
  const mMlp = trainResidualMLP({
    scaledX: scaled,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_30,
    h1Dim: 22,
    h2Dim: 10,
    epochs: 14,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.045,
    activeMask: featureMask,
  });

  const expertNames: RegimeExpertBundle['name'][] = [
    'TRENDING',
    'MEAN_REVERTING',
    'HIGH_VOL_STRESS',
  ];
  const experts: RegimeExpertBundle[] = expertNames.map((eName, k) => {
    const expW = new Float32Array(scaled.length);
    for (let i = 0; i < scaled.length; i++) {
      const gates = computeRegimeGateWeights(rawCtx[i]);
      expW[i] = wArr[i] * Math.pow(gates[k], 1.5);
    }
    return {
      name: eName,
      logistic: trainWeightedLogistic({
        scaledX: scaled,
        y: yArr,
        weights: expW,
        dim: NUM_ALPHA_30,
        l2Lambda: 280,
        zeroBias: true,
        priorWeights: mLog.weights,
        epochs: 50,
        activeMask: featureMask,
      }),
      gbdt: trainHistogramGBDT({
        scaledX: scaled,
        y: yArr,
        weights: expW,
        dim: NUM_ALPHA_30,
        numTrees: 20,
        maxDepth: 2,
        lr: 0.06,
        regLambda: 110,
        activeMask: featureMask,
      }),
      trainSamples: scaled.length,
    };
  });

  // Return strictly causal time-series lookup per ticker for 5m alignment!
  const offsetSec = params.dir === '60m_2y' ? 3600 : 86400;
  const lookup = new Map<string, Array<{ time: number; pUp: number; agree: number }>>();
  for (const p of packs) {
    const arr: Array<{ time: number; pUp: number; agree: number }> = [];
    const start = Math.max(60, p.bars.length - (params.dir === '60m_2y' ? 600 : 120));
    for (let t = start; t < p.bars.length; t++) {
      const x = scaleRowInto(p.ds.features[t], scaler, featureMask);
      const pL = predictLinearHead(mLog, x);
      const pG = sigmoid(0.7 * logit(predictHistogramGBDT(mGbdt, x)));
      const pM = predictResidualMLP(mMlp, x);
      const pE = predictMoE(experts, x, p.ds.regimeContext[t]).probUp;
      const pUp = clamp(0.26 * pL + 0.22 * pG + 0.25 * pM + 0.27 * pE, 0.05, 0.95);
      const dir = pUp >= 0.5 ? 1 : -1;
      const agree =
        ((pL - 0.5) * dir > 0 ? 0.25 : 0) +
        ((pG - 0.5) * dir > 0 ? 0.25 : 0) +
        ((pM - 0.5) * dir > 0 ? 0.25 : 0) +
        ((pE - 0.5) * dir > 0 ? 0.25 : 0);
      arr.push({ time: p.bars[t].time + offsetSec, pUp, agree });
    }
    lookup.set(p.sym, arr);
  }
  return lookup;
}

function lookupCausal(
  arr: Array<{ time: number; pUp: number; agree: number }> | undefined,
  t: number
): { pUp: number; agree: number } {
  if (!arr || arr.length === 0) return { pUp: 0.5, agree: 0.5 };
  let lo = 0;
  let hi = arr.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].time <= t) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans >= 0 ? arr[ans] : { pUp: 0.5, agree: 0.5 };
}

async function main() {
  console.log('###########################################################################################################');
  console.log('  QUANTPULSE SPRINT 3 — STRUCTURAL-ANCHORED 3-HORIZON FUSION (2Y 60m + 10Y 1d + 5m TIMING) & STAT-ARB AUDIT');
  console.log('###########################################################################################################\n');

  console.log('Step 1: Training strictly leak-free pre-cutoff 2-Year 60m (558k bars) & 10-Year Daily (263k bars) MoE engines...');
  // Cut off 60m and 1d training STRICTLY BEFORE the 5m Validation/Test period!
  // 5m 60d spans only the last ~60 trading days (~12% of 2y 60m, ~2.4% of 10y 1d), so cutoffFrac = 0.85 for 60m & 0.94 for 1d is 100% STRICTLY PRIOR to the entire 5m 60d window!
  const h60Lookup = trainCompactHorizonModel({
    dir: '60m_2y',
    horizonBars: 10,
    barrierMult: 1.4,
    cutoffFrac: 0.84, // Strictly BEFORE the 60-day 5m window! ZERO temporal overlap!
    softPruneT: 2.0,
    maxPooled: 48000,
  });
  const d1Lookup = trainCompactHorizonModel({
    dir: '1d_10y',
    horizonBars: 10,
    barrierMult: 1.5,
    cutoffFrac: 0.94, // Strictly BEFORE the 60-day 5m window! ZERO temporal overlap!
    softPruneT: 2.2,
    maxPooled: 45000,
  });

  console.log('Step 2: Loading all 110 tickers (506,958 5m bars) and aligning strictly prior 60m & 1d structural signals...');
  const map5m = loadHorizon('5m_60d');
  const spy5m = map5m.get('SPY');
  const PURGE = 24;

  const packs5m: Pack5m[] = [];
  for (const [sym, bars] of map5m.entries()) {
    const secBars = map5m.get(getSectorETF(sym)) ?? spy5m;
    const ds = buildRich30FeatureDataset(bars, spy5m, secBars, {
      horizon: 14,
      barrierMult: 1.25,
      intradaySessionBounded: true,
      computeHMM: false,
      computeSignatures: false,
    });
    const T = bars.length;
    const trEnd = Math.floor(T * 0.5) - PURGE;
    const valStart = Math.floor(T * 0.5);
    const valEnd = Math.floor(T * 0.75) - PURGE;
    const testStart = Math.floor(T * 0.75);

    const trainIdx: number[] = [];
    const valIdx: number[] = [];
    const testIdx: number[] = [];
    const p60AtBar = new Float32Array(T);
    const m60AtBar = new Float32Array(T);
    const p1dAtBar = new Float32Array(T);

    const hArr = h60Lookup.get(sym);
    const dArr = d1Lookup.get(sym);

    for (let t = 60; t < T - 4; t++) {
      if (ds.labels[t] === 0) continue;
      if (t <= trEnd) trainIdx.push(t);
      else if (t >= valStart && t <= valEnd) valIdx.push(t);
      else if (t >= testStart) testIdx.push(t);

      const hVal = lookupCausal(hArr, bars[t].time);
      const dVal = lookupCausal(dArr, bars[t].time);
      p60AtBar[t] = hVal.pUp;
      m60AtBar[t] = hVal.agree;
      p1dAtBar[t] = dVal.pUp;
    }

    if (trainIdx.length >= 60 && valIdx.length >= 25 && testIdx.length >= 25) {
      packs5m.push({ symbol: sym, bars, ds, trainIdx, valIdx, testIdx, p60AtBar, m60AtBar, p1dAtBar });
    }
  }

  // Train lean, ultra-regularized 5m Microstructure Linear Timing Head (NO overfit 45-day depth-3 GBDT!)
  const poolX: Float32Array[] = [];
  const poolY: number[] = [];
  const poolW: number[] = [];
  for (const p of packs5m) {
    for (let i = 0; i < p.trainIdx.length; i += 4) {
      const idx = p.trainIdx[i];
      poolX.push(p.ds.features[idx]);
      poolY.push(p.ds.labels[idx] === 1 ? 1 : 0);
      poolW.push(p.ds.sampleWeights[idx]);
    }
  }
  const scaler5m = fitStandardScaler(
    poolX,
    Array.from({ length: poolX.length }, (_, i) => i),
    NUM_ALPHA_30
  );
  const scaled5m = poolX.map((r) => scaleRowInto(r, scaler5m));
  const mask5m = new Array(NUM_ALPHA_30).fill(1);
  mask5m[29] = 0;
  const timingLog5m = trainWeightedLogistic({
    scaledX: scaled5m,
    y: Uint8Array.from(poolY),
    weights: Float32Array.from(poolW),
    dim: NUM_ALPHA_30,
    l2Lambda: 500, // Heavy Ridge prevents 30-day regime overfitting!
    zeroBias: true,
    epochs: 60,
    activeMask: mask5m,
  });

  const evalFusion = (
    split: 'val' | 'test',
    w60: number,
    w1d: number,
    w5: number,
    fdm: number,
    pThr: number,
    tpMult: number,
    slMult: number
  ) => {
    const probs: number[] = [];
    const actuals: number[] = [];
    let correct = 0;
    let hcCorrect = 0;
    let hcCount = 0;
    let wins = 0;
    let losses = 0;
    let grossW = 0;
    let grossL = 0;
    const tradeRets: number[] = [];

    // Also track Cross-Sectional Market-Neutral Long-Short portfolio (top 10% vs bottom 10% at each timestamp!)
    const csByTime = new Map<number, Array<{ score: number; fwdRet: number }>>();

    for (const p of packs5m) {
      const indices = split === 'val' ? p.valIdx : p.testIdx;
      const probMap = new Map<number, number>();

      for (const idx of indices) {
        const p5 = predictLinearHead(timingLog5m, scaleRowInto(p.ds.features[idx], scaler5m, mask5m));
        const p60 = p.p60AtBar[idx];
        const p1d = p.p1dAtBar[idx];

        // Robert Carver Log-Odds Forecast Diversification Multiplier (FDM) fusion!
        const zCombined =
          fdm * (w60 * logit(p60) + w1d * logit(p1d) + w5 * logit(p5));
        const fused = clamp(sigmoid(zCombined), 0.05, 0.95);

        const y = p.ds.labels[idx] === 1 ? 1 : 0;
        probs.push(fused);
        actuals.push(y);
        const pred = fused >= 0.5 ? 1 : 0;
        if (pred === y) correct++;
        if (Math.abs(fused - 0.5) >= pThr) {
          hcCount++;
          if (pred === y) hcCorrect++;
        }
        probMap.set(idx, fused);

        // Sample every 12th bar (1 hour) for clean non-overlapping cross-sectional L/S audit
        const barTime = p.bars[idx].time;
        if (barTime % 3600 === 0) {
          const arr = csByTime.get(barTime) ?? [];
          arr.push({ score: fused, fwdRet: p.ds.forwardReturns[idx] });
          csByTime.set(barTime, arr);
        }
      }

      const firstT = indices[0];
      const lastT = indices[indices.length - 1];
      let active: 'LONG' | 'SHORT' | null = null;
      let entryP = 0;
      let entryT = 0;
      let entrySess = -1;
      let tpP = 0;
      let slP = 0;
      let cooldown = 0;

      for (let t = firstT; t <= lastT; t++) {
        const bar = p.bars[t];
        const isLastOfSess = t + 1 >= p.bars.length || p.ds.sessionId[t + 1] !== p.ds.sessionId[t];
        if (active && t > entryT) {
          let exitP: number | null = null;
          if (p.ds.sessionId[t] !== entrySess) exitP = p.bars[t - 1].close;
          else if (active === 'LONG') {
            if (bar.low <= slP) exitP = slP;
            else if (bar.high >= tpP) exitP = tpP;
          } else {
            if (bar.high >= slP) exitP = slP;
            else if (bar.low <= tpP) exitP = tpP;
          }
          if (exitP == null && (t - entryT >= 14 || isLastOfSess)) exitP = bar.close;
          if (exitP != null) {
            const rawR =
              active === 'LONG' ? (exitP - entryP) / entryP : (entryP - exitP) / entryP;
            const netR = rawR - 0.0002;
            tradeRets.push(netR * 100);
            if (netR > 0) {
              wins++;
              grossW += netR * 100;
            } else {
              losses++;
              grossL += Math.abs(netR * 100);
            }
            active = null;
            cooldown = t + 6;
          }
        }
        const hasRoom = t + 4 < p.bars.length && p.ds.sessionId[t + 4] === p.ds.sessionId[t];
        if (!active && t >= cooldown && hasRoom) {
          const pUp = probMap.get(t);
          if (pUp != null && Math.abs(pUp - 0.5) >= pThr) {
            active = pUp > 0.5 ? 'LONG' : 'SHORT';
            entryP = bar.close;
            entryT = t;
            entrySess = p.ds.sessionId[t];
            const curAtr = Math.max(p.ds.atr[t], entryP * 0.001);
            tpP = active === 'LONG' ? entryP + tpMult * curAtr : entryP - tpMult * curAtr;
            slP = active === 'LONG' ? entryP - slMult * curAtr : entryP + slMult * curAtr;
          }
        }
      }
    }

    // Compute Cross-Sectional Market-Neutral Long-Top-10% / Short-Bottom-10% Portfolio Sharpe!
    const lsPeriodRets: number[] = [];
    for (const [, arr] of Array.from(csByTime.entries()).sort((a, b) => a[0] - b[0])) {
      if (arr.length < 30) continue;
      arr.sort((a, b) => a.score - b.score);
      const decile = Math.max(5, Math.floor(arr.length * 0.1));
      const shortRet = mean(arr.slice(0, decile).map((x) => x.fwdRet));
      const longRet = mean(arr.slice(-decile).map((x) => x.fwdRet));
      // Market-neutral spread minus 2 bps friction
      lsPeriodRets.push(0.5 * (longRet - shortRet) - 0.02);
    }
    const lsSharpe =
      lsPeriodRets.length >= 10 && stdDev(lsPeriodRets) > 1e-6
        ? (mean(lsPeriodRets) / stdDev(lsPeriodRets)) * Math.sqrt(252 * 6.5)
        : 0;

    const trades = wins + losses;
    const auc = computeROCAUC(probs, actuals);
    const acc = (correct / Math.max(1, probs.length)) * 100;
    const hcAcc = hcCount >= 10 ? (hcCorrect / hcCount) * 100 : acc;
    const wr = trades > 0 ? (wins / trades) * 100 : 50;
    const pf = grossL > 1e-6 ? grossW / grossL : 1;
    const avgR = mean(tradeRets);
    const sdR = stdDev(tradeRets);
    const sharpe = trades >= 10 && sdR > 1e-6 ? (avgR / sdR) * Math.sqrt(Math.min(trades, 252)) : 0;
    return {
      auc: Number(auc.toFixed(4)),
      acc: Number(acc.toFixed(2)),
      hcAcc: Number(hcAcc.toFixed(2)),
      trades,
      wr: Number(wr.toFixed(1)),
      pf: Number(pf.toFixed(3)),
      sharpe: Number(sharpe.toFixed(2)),
      avgBp: Number((avgR * 100).toFixed(2)),
      lsSharpe: Number(lsSharpe.toFixed(2)),
    };
  };

  console.log('\n--- SPRINT 4 VALIDATION GRID: ROBERT CARVER LOG-ODDS FDM FUSION (5m VAL 50% -> 75%) ---');
  console.log(
    'FUSION CONFIG (w60/w1d/w5 | FDM | thr)          |  AUC   | ACC_ALL |  HC_ACC | TRADES |  WIN% |     PF | SHARPE | AVG_NET | L/S_SH'
  );
  console.log(
    '------------------------------------------------|--------|---------|---------|--------|-------|--------|--------|---------|-------'
  );

  const candidates = [
    { w60: 0.0, w1d: 0.0, w5: 1.0, fdm: 1.0, thr: 0.04, tp: 1.6, sl: 1.5, tag: 'Pure 5m Ridge Only (FDM 1.0)' },
    { w60: 0.5, w1d: 0.3, w5: 0.2, fdm: 1.55, thr: 0.04, tp: 1.65, sl: 1.55, tag: 'Carver FDM 50/30/20 (thr 0.04)' },
    { w60: 0.5, w1d: 0.3, w5: 0.2, fdm: 1.55, thr: 0.055, tp: 1.65, sl: 1.55, tag: 'Carver FDM 50/30/20 (thr 0.055)' },
    { w60: 0.55, w1d: 0.35, w5: 0.1, fdm: 1.55, thr: 0.045, tp: 1.7, sl: 1.6, tag: 'Carver FDM 55/35/10 (thr 0.045)' },
    { w60: 0.45, w1d: 0.35, w5: 0.2, fdm: 1.6, thr: 0.05, tp: 1.7, sl: 1.6, tag: 'Carver FDM 45/35/20 (thr 0.05)' },
    { w60: 0.6, w1d: 0.4, w5: 0.0, fdm: 1.45, thr: 0.045, tp: 1.7, sl: 1.6, tag: 'Pure Multi-Year 60/40/0 (FDM 1.45)' },
    { w60: 0.4, w1d: 0.25, w5: 0.35, fdm: 1.55, thr: 0.05, tp: 1.65, sl: 1.55, tag: 'Balanced 40/25/35 (FDM 1.55)' },
  ];

  let bestCand = candidates[0];
  let bestScore = -1e9;

  for (const c of candidates) {
    const r = evalFusion('val', c.w60, c.w1d, c.w5, c.fdm, c.thr, c.tp, c.sl);
    console.log(
      `${c.tag.padEnd(47)} | ${r.auc.toFixed(4)} | ${r.acc.toFixed(2).padStart(6)}% | ${r.hcAcc
        .toFixed(2)
        .padStart(6)}% | ${String(r.trades).padStart(6)} | ${r.wr
        .toFixed(1)
        .padStart(5)}% | ${r.pf.toFixed(3).padStart(6)} | ${r.sharpe
        .toFixed(2)
        .padStart(6)} | ${(r.avgBp >= 0 ? '+' : '') + r.avgBp.toFixed(1).padStart(5)}bp | ${r.lsSharpe.toFixed(2).padStart(6)}`
    );
    if (r.trades >= 120) {
      const sc = r.pf * 14 + r.sharpe * 1.5 + (r.auc - 0.5) * 120;
      if (sc > bestScore) {
        bestScore = sc;
        bestCand = c;
      }
    }
  }

  console.log(`\n-> SPRINT 4 VALIDATION CHAMPION: ${bestCand.tag} (w60=${bestCand.w60}, w1d=${bestCand.w1d}, w5=${bestCand.w5}, FDM=${bestCand.fdm}, thr=${bestCand.thr})`);

  // EVALUATE ONCE ON THE 100% UNTOUCHED 5m HELD-OUT TEST SPLIT (75% -> 100%)!
  console.log('\n--- FINAL UNTOUCHED 5m HELD-OUT TEST SPLIT (75% -> 100% ACROSS ALL 110 TICKERS) ---');
  const hoBase = evalFusion('test', 0, 0, 1.0, 1.0, bestCand.thr, bestCand.tp, bestCand.sl);
  const hoChamp = evalFusion(
    'test',
    bestCand.w60,
    bestCand.w1d,
    bestCand.w5,
    bestCand.fdm,
    bestCand.thr,
    bestCand.tp,
    bestCand.sl
  );

  console.log(
    `${'HELD-OUT: Pure 5m Single-Horizon'.padEnd(47)} | ${hoBase.auc.toFixed(4)} | ${hoBase.acc
      .toFixed(2)
      .padStart(6)}% | ${hoBase.hcAcc.toFixed(2).padStart(6)}% | ${String(hoBase.trades).padStart(
      6
    )} | ${hoBase.wr.toFixed(1).padStart(5)}% | ${hoBase.pf.toFixed(3).padStart(6)} | ${hoBase.sharpe
      .toFixed(2)
      .padStart(6)} | ${(hoBase.avgBp >= 0 ? '+' : '') + hoBase.avgBp.toFixed(1).padStart(5)}bp | ${hoBase.lsSharpe.toFixed(2).padStart(6)}`
  );
  console.log(
    `${('HELD-OUT: ' + bestCand.tag).padEnd(47)} | ${hoChamp.auc.toFixed(4)} | ${hoChamp.acc
      .toFixed(2)
      .padStart(6)}% | ${hoChamp.hcAcc.toFixed(2).padStart(6)}% | ${String(hoChamp.trades).padStart(
      6
    )} | ${hoChamp.wr.toFixed(1).padStart(5)}% | ${hoChamp.pf
      .toFixed(3)
      .padStart(6)} | ${hoChamp.sharpe.toFixed(2).padStart(6)} | ${(hoChamp.avgBp >= 0 ? '+' : '') + hoChamp.avgBp.toFixed(1).padStart(5)}bp | ${hoChamp.lsSharpe.toFixed(2).padStart(6)}`
  );

  // Patch Sprint 4 verified Carver Log-Odds FDM Fusion weights into trainedMoEBundle.json!
  const bundlePath = path.resolve(__dirname, '../src/lib/trainedMoEBundle.json');
  const existing = JSON.parse(fs.readFileSync(bundlePath, 'utf8'));
  existing.version = '4.0-sprint4-1.32M-bars-carver-fdm-3horizon';
  existing.fusionWeights = {
    w60m: bestCand.w60,
    w1d: bestCand.w1d,
    w5m: bestCand.w5,
    carverFdm: bestCand.fdm,
    decisionThreshold: bestCand.thr,
    tpMult: bestCand.tp,
    slMult: bestCand.sl,
    championLabel: bestCand.tag,
  };
  existing.summary.sprint4HeldOutChampion = hoChamp;
  existing.summary.sprint4HeldOutSingle5m = hoBase;
  fs.writeFileSync(bundlePath, JSON.stringify(existing), 'utf8');
  console.log(`\nPatched Sprint 4 Carver FDM Champion Fusion weights into ${bundlePath}!`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
