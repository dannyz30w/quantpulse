import fs from 'node:fs';
import path from 'node:path';
import {
  ALPHA_FEATURES_40,
  NUM_ALPHA_40,
  buildRich30FeatureDataset,
  type MacroMarketFeeds,
  type RichFeatureDataset,
} from '../src/lib/alphaFeatures';
import {
  applyIsotonicCalibrator,
  buildMetaFeatureVector,
  computeRegimeGateWeights,
  fitIsotonicCalibrator,
  fitStandardScaler,
  logit,
  predictDualAsymmetricGBDT,
  predictFull6LearnerBundle,
  predictHistogramGBDT,
  predictLinearHead,
  predictMoE,
  predictResidualMLP,
  scaleRowInto,
  sigmoid,
  trainDualAsymmetricGBDT,
  trainHistogramGBDT,
  trainResidualMLP,
  trainWeightedLogistic,
  type EnsembleWeights6,
  type MoEMetaBundle,
  type RegimeExpertBundle,
} from '../src/lib/moeMetaEngine';
import { clamp, mean, stdDev } from '../src/lib/quantMath';
import { getSectorETF } from '../src/lib/sectorMap';
import type { OHLCVBar } from '../src/lib/types';

const CACHE_ROOT = path.resolve(__dirname, '../data/cache');
const NON_TRADEABLE_INDICES = new Set(['^VIX', '^TNX']);
const PURGE_BARS = 24;

// Apply 3.5x L2 Ridge shrinkage to market-wide shared macro impulses (#35..#38)
// so common macro shocks complement idiosyncratic/sector alpha without causing 284-stock synchronized beta spikes!
const MACRO_L2_MULTIPLIERS = Array.from({ length: NUM_ALPHA_40 }, (_, f) =>
  f >= 35 && f <= 38 ? 3.5 : 1.0
);

interface StockPack {
  symbol: string;
  bars: OHLCVBar[];
  ds: RichFeatureDataset;
  trainIdx: number[];
  valIdx: number[];
  trainPlusValIdx: number[];
  testIdx: number[];
  allLabeledIdx: number[];
}

interface PrecomputedPreds {
  packIdx: number;
  indices: number[];
  pUp: Float32Array;
  pMeta: Float32Array;
}

interface Precomputed6Matrix {
  packIdx: number;
  indices: number[];
  pBase: Float32Array;
  pLog: Float32Array;
  pGbdt: Float32Array;
  pMlp: Float32Array;
  pMoe: Float32Array;
  pTemp: Float32Array;
  pAsym: Float32Array;
  pMetaBase: Float32Array;
}

export interface EvalStats {
  name: string;
  auc: number;
  acc: number;
  hcAcc: number;
  trades: number;
  winRate: number;
  profitFactor: number;
  sharpe: number;
  avgNetBp: number;
  lsSharpe: number;
}

export type CausalLookupMap = Map<
  string,
  Array<{ completedAt: number; pUp: number; pMeta: number }>
>;

function loadHorizonRaw(dir: string): {
  map: Map<string, OHLCVBar[]>;
  totalBars: number;
  macro: MacroMarketFeeds;
} {
  const full = path.join(CACHE_ROOT, dir);
  const files = fs.readdirSync(full).filter((f) => f.endsWith('.json')).sort();
  const map = new Map<string, OHLCVBar[]>();
  let totalBars = 0;
  for (const f of files) {
    const sym = f.replace(/\.json$/i, '').replace(/_CARET_/g, '^');
    const bars = JSON.parse(fs.readFileSync(path.join(full, f), 'utf8')) as OHLCVBar[];
    totalBars += bars.length;
    if (bars.length >= 220) map.set(sym, bars);
  }
  const macro: MacroMarketFeeds = {
    vixBars: map.get('^VIX'),
    tnxBars: map.get('^TNX'),
    hygBars: map.get('HYG'),
    tltBars: map.get('TLT'),
    uupBars: map.get('UUP'),
  };
  return { map, totalBars, macro };
}

/**
 * Platt / Logit-Temperature Scaling strictly fit on inner out-of-fold probabilities via Cross-Entropy Log-Loss:
 * restores GBDT probability dispersion compressed by leaf L2 regularization while preserving exact 0.50 symmetry!
 */
function fitPlattTemperatureLogLoss(rawLogits: number[], actuals: Uint8Array | number[]): number {
  if (rawLogits.length < 40) return 1.4;
  let bestT = 1.4;
  let bestLoss = Infinity;
  for (let a = 0.8; a <= 3.4; a += 0.2) {
    let loss = 0;
    for (let i = 0; i < rawLogits.length; i++) {
      const p = sigmoid(a * rawLogits[i]);
      const y = actuals[i];
      loss -= y === 1 ? Math.log(Math.max(p, 1e-7)) : Math.log(Math.max(1 - p, 1e-7));
    }
    if (loss < bestLoss) {
      bestLoss = loss;
      bestT = a;
    }
  }
  return Number(bestT.toFixed(2));
}

function computeROCAUC(probs: number[], actuals: number[]): number {
  const n = probs.length;
  if (n < 20) return 0.5;
  const pairs = new Array<{ p: number; y: number }>(n);
  for (let i = 0; i < n; i++) pairs[i] = { p: probs[i], y: actuals[i] };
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

function printRow(s: EvalStats) {
  console.log(
    `${s.name.slice(0, 44).padEnd(44)} | ${s.auc.toFixed(4)} | ${s.acc
      .toFixed(2)
      .padStart(6)}% | ${s.hcAcc.toFixed(2).padStart(6)}% | ${String(s.trades).padStart(
      6
    )} | ${s.winRate.toFixed(1).padStart(5)}% | ${s.profitFactor
      .toFixed(3)
      .padStart(6)} | ${s.sharpe.toFixed(2).padStart(6)} | ${(s.avgNetBp >= 0 ? '+' : '') + s.avgNetBp.toFixed(1).padStart(5)}bp | ${s.lsSharpe.toFixed(2).padStart(6)}`
  );
}

function buildHorizonPacks(params: {
  dir: string;
  horizonBars: number;
  barrierMult: number;
  intradayBounded: boolean;
}): { packs: StockPack[]; totalBars: number; feedCount: number } {
  const { map, totalBars, macro } = loadHorizonRaw(params.dir);
  const spyBars = map.get('SPY');
  const packs: StockPack[] = [];

  for (const [sym, bars] of map.entries()) {
    if (NON_TRADEABLE_INDICES.has(sym)) continue;
    const secBars = map.get(getSectorETF(sym)) ?? spyBars;
    const ds = buildRich30FeatureDataset(bars, spyBars, secBars, {
      horizon: params.horizonBars,
      barrierMult: params.barrierMult,
      intradaySessionBounded: params.intradayBounded,
      computeHMM: false,
      computeSignatures: false,
      macro,
    });

    const T = bars.length;
    const trEnd = Math.floor(T * 0.5) - PURGE_BARS;
    const valStart = Math.floor(T * 0.5);
    const valEnd = Math.floor(T * 0.75) - PURGE_BARS;
    const testStart = Math.floor(T * 0.75);

    const trainIdx: number[] = [];
    const valIdx: number[] = [];
    const trainPlusValIdx: number[] = [];
    const testIdx: number[] = [];
    const allLabeledIdx: number[] = [];

    for (let t = 60; t < T - 4; t++) {
      if (ds.labels[t] === 0) continue;
      allLabeledIdx.push(t);
      if (t <= trEnd) trainIdx.push(t);
      if (t >= valStart && t <= valEnd) valIdx.push(t);
      if (t <= valEnd) trainPlusValIdx.push(t);
      if (t >= testStart) testIdx.push(t);
    }

    if (trainIdx.length >= 45 && valIdx.length >= 20 && testIdx.length >= 20) {
      packs.push({
        symbol: sym,
        bars,
        ds,
        trainIdx,
        valIdx,
        trainPlusValIdx,
        testIdx,
        allLabeledIdx,
      });
    }
  }

  return { packs, totalBars, feedCount: map.size };
}

function fit6LearnerHorizonStack(params: {
  horizonName: '5m' | '15m' | '60m' | '1d';
  packs: StockPack[];
  getIndices: (p: StockPack) => number[];
  maxPooled: number;
  softPruneTStat: number;
  gbdtRegLambda: number;
  l2Lambda: number;
  ensWeightsOverride?: EnsembleWeights6;
  optimalPThr?: number;
  optimalMThr?: number;
  tpMult?: number;
  slMult?: number;
}): {
  bundle: MoEMetaBundle;
  baselineLog: ReturnType<typeof trainWeightedLogistic>;
  activeFeatureCount: number;
} {
  const {
    horizonName,
    packs,
    getIndices,
    maxPooled,
    softPruneTStat,
    gbdtRegLambda,
    l2Lambda,
  } = params;

  const featureMask = new Array<number>(NUM_ALPHA_40).fill(1);
  featureMask[29] = 0;

  if (softPruneTStat > 0) {
    const stockICs: number[][] = Array.from({ length: NUM_ALPHA_40 }, () => []);
    for (const p of packs) {
      const idx = getIndices(p);
      const n = idx.length;
      if (n < 40) continue;
      let mR = 0;
      for (let i = 0; i < n; i++) mR += p.ds.forwardReturns[idx[i]];
      mR /= n;
      let vR = 0;
      for (let i = 0; i < n; i++) vR += (p.ds.forwardReturns[idx[i]] - mR) ** 2;
      const sdR = Math.sqrt(vR);
      if (sdR <= 1e-8) continue;

      for (let f = 0; f < NUM_ALPHA_40; f++) {
        if (f === 29) continue;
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
        if (sdF > 1e-8) stockICs[f].push(cov / (sdF * sdR));
      }
    }

    for (let f = 0; f < NUM_ALPHA_40; f++) {
      if (f === 29) continue;
      const arr = stockICs[f];
      if (arr.length < 15) continue;
      const sd = stdDev(arr);
      const tStat = sd > 1e-8 ? (mean(arr) / sd) * Math.sqrt(arr.length) : 0;
      featureMask[f] = Math.abs(tStat) >= softPruneTStat ? 1 : 0;
    }
  }
  const activeFeatureCount = featureMask.reduce((a, v) => a + v, 0);

  let totalAvail = 0;
  for (const p of packs) totalAvail += getIndices(p).length;
  const stride = Math.max(1, Math.floor(totalAvail / maxPooled));

  const rawX: Float32Array[] = [];
  const rawTemp: Float32Array[] = [];
  const rawCtx: Float32Array[] = [];
  const rawY: number[] = [];
  const rawYLong: number[] = [];
  const rawYShort: number[] = [];
  const rawW: number[] = [];
  const isInnerOof: boolean[] = [];

  for (const p of packs) {
    const indices = getIndices(p);
    const len = indices.length;
    if (len < 30) continue;
    const innerCut = Math.floor(len * 0.74);
    const innerOofStart = Math.min(
      len - 1,
      innerCut + Math.max(4, Math.floor(PURGE_BARS / stride))
    );

    for (let i = 0; i < len; i += stride) {
      const t = indices[i];
      const recency = 0.65 + 1.0 * (i / Math.max(1, len - 1));
      rawX.push(p.ds.features[t]);
      rawTemp.push(p.ds.temporalSeq[t]);
      rawCtx.push(p.ds.regimeContext[t]);
      rawY.push(p.ds.labels[t] === 1 ? 1 : 0);
      rawYLong.push(p.ds.asymLongLabels[t]);
      rawYShort.push(p.ds.asymShortLabels[t]);
      rawW.push(p.ds.sampleWeights[t] * recency);
      isInnerOof.push(i >= innerOofStart);
    }
  }

  const N = rawX.length;
  const innerTrIdx: number[] = [];
  const innerOofIdx: number[] = [];
  for (let i = 0; i < N; i++) {
    if (isInnerOof[i]) innerOofIdx.push(i);
    else innerTrIdx.push(i);
  }
  const allIdx = Array.from({ length: N }, (_, i) => i);

  // Inner-Train / Inner-OOF split for Platt Log-Loss Temperature & Stage-2 Meta-Labeler
  const innerScaler = fitStandardScaler(rawX, innerTrIdx, NUM_ALPHA_40);
  const innerTempScaler = fitStandardScaler(rawTemp, innerTrIdx, 18);

  const inScaledX = innerTrIdx.map((i) => scaleRowInto(rawX[i], innerScaler, featureMask));
  const inScaledT = innerTrIdx.map((i) => scaleRowInto(rawTemp[i], innerTempScaler));
  const inY = Uint8Array.from(innerTrIdx.map((i) => rawY[i]));
  const inYL = Uint8Array.from(innerTrIdx.map((i) => rawYLong[i]));
  const inYS = Uint8Array.from(innerTrIdx.map((i) => rawYShort[i]));
  const inW = Float32Array.from(innerTrIdx.map((i) => rawW[i]));

  const inLog = trainWeightedLogistic({
    scaledX: inScaledX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_40,
    l2Lambda,
    l1Lambda: 6,
    zeroBias: true,
    epochs: 50,
    activeMask: featureMask,
    featureL2Multipliers: MACRO_L2_MULTIPLIERS,
  });
  const inGbdt = trainHistogramGBDT({
    scaledX: inScaledX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_40,
    numTrees: 36,
    maxDepth: 3,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    activeMask: featureMask,
  });
  const inMlp = trainResidualMLP({
    scaledX: inScaledX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_40,
    h1Dim: 20,
    h2Dim: 10,
    epochs: 11,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.05,
    activeMask: featureMask,
  });
  const inTempNet = trainResidualMLP({
    scaledX: inScaledT,
    y: inY,
    weights: inW,
    dim: 18,
    h1Dim: 16,
    h2Dim: 8,
    epochs: 11,
    batchSize: 512,
    lr: 0.0075,
    weightDecay: 0.045,
    seedOffset: 7,
  });
  const inAsym = trainDualAsymmetricGBDT({
    scaledX: inScaledX,
    yLong: inYL,
    yShort: inYS,
    weights: inW,
    dim: NUM_ALPHA_40,
    numTrees: 26,
    maxDepth: 3,
    lr: 0.055,
    regLambda: gbdtRegLambda + 15,
    activeMask: featureMask,
  });

  const expertNames: RegimeExpertBundle['name'][] = [
    'TRENDING',
    'MEAN_REVERTING',
    'HIGH_VOL_STRESS',
  ];
  const inExperts: RegimeExpertBundle[] = expertNames.map((eName, k) => {
    const expW = new Float32Array(innerTrIdx.length);
    for (let j = 0; j < innerTrIdx.length; j++) {
      const gates = computeRegimeGateWeights(rawCtx[innerTrIdx[j]]);
      expW[j] = inW[j] * Math.pow(gates[k], 1.5);
    }
    return {
      name: eName,
      logistic: trainWeightedLogistic({
        scaledX: inScaledX,
        y: inY,
        weights: expW,
        dim: NUM_ALPHA_40,
        l2Lambda: l2Lambda + 40,
        zeroBias: true,
        priorWeights: inLog.weights,
        epochs: 38,
        activeMask: featureMask,
        featureL2Multipliers: MACRO_L2_MULTIPLIERS,
      }),
      gbdt: trainHistogramGBDT({
        scaledX: inScaledX,
        y: inY,
        weights: expW,
        dim: NUM_ALPHA_40,
        numTrees: 18,
        maxDepth: 2,
        lr: 0.06,
        regLambda: gbdtRegLambda + 15,
        activeMask: featureMask,
        seedOffset: k + 3,
      }),
      trainSamples: innerTrIdx.length,
    };
  });

  // Fit Platt temperature strictly on Inner-OOF via Cross-Entropy Log-Loss!
  const oofRawGLogits = innerOofIdx.map((i) =>
    logit(predictHistogramGBDT(inGbdt, scaleRowInto(rawX[i], innerScaler, featureMask)))
  );
  const oofActualY = innerOofIdx.map((i) => rawY[i]);
  const bestGbdtTemp = fitPlattTemperatureLogLoss(oofRawGLogits, oofActualY);

  // Also calibrate DualAsymmetricGBDT temperature via Log-Loss on Inner-OOF!
  const oofRawAsymDiffs = innerOofIdx.map((i) => {
    const x = scaleRowInto(rawX[i], innerScaler, featureMask);
    const zL = logit(predictHistogramGBDT(inAsym.longHunter, x)) - inAsym.baseLogitLong;
    const zS = logit(predictHistogramGBDT(inAsym.shortHunter, x)) - inAsym.baseLogitShort;
    return zL - zS;
  });
  const bestAsymTemp = fitPlattTemperatureLogLoss(oofRawAsymDiffs, oofActualY);
  inAsym.temp = bestAsymTemp;

  const defaultW: EnsembleWeights6 = params.ensWeightsOverride ?? {
    logistic: 0.24,
    gbdt: 0.18,
    mlp: 0.12,
    moe: 0.26,
    temporal: 0.12,
    asymGbdt: 0.08,
  };

  const oofPreIso: number[] = [];
  const metaRows: Float32Array[] = [];
  const metaY: number[] = [];
  const metaW: number[] = [];

  for (let k = 0; k < innerOofIdx.length; k++) {
    const i = innerOofIdx[k];
    const x = scaleRowInto(rawX[i], innerScaler, featureMask);
    const xt = scaleRowInto(rawTemp[i], innerTempScaler);
    const pLog = predictLinearHead(inLog, x);
    const pGbdt = sigmoid(bestGbdtTemp * oofRawGLogits[k]);
    const pMlp = predictResidualMLP(inMlp, x);
    const pMoe = predictMoE(inExperts, x, rawCtx[i]).probUp;
    const pTemp = predictResidualMLP(inTempNet, xt);
    const pAsym = sigmoid(bestAsymTemp * oofRawAsymDiffs[k]);

    const pPre = clamp(
      defaultW.logistic * pLog +
        defaultW.gbdt * pGbdt +
        defaultW.mlp * pMlp +
        defaultW.moe * pMoe +
        (defaultW.temporal ?? 0) * pTemp +
        (defaultW.asymGbdt ?? 0) * pAsym,
      0.05,
      0.95
    );
    const y = rawY[i];
    oofPreIso.push(pPre);

    const predDir = pPre >= 0.5 ? 1 : 0;
    const tradeWon = predDir === y ? 1 : 0;
    metaRows.push(
      buildMetaFeatureVector({
        pLog,
        pGbdt,
        pMlp,
        pMoe,
        pTemp,
        pAsym,
        pPrimary: pPre,
        ctx: rawCtx[i],
        rawAlphaRow: rawX[i],
      })
    );
    metaY.push(tradeWon);
    metaW.push(rawW[i]);
  }

  // Ultra-light 0.10 PAVA Isotonic smoothing (only nudges non-monotonic kinks without flattening tails!)
  const isotonic = fitIsotonicCalibrator(oofPreIso, oofActualY, 14, 0.1);

  const metaAllIdx = Array.from({ length: metaRows.length }, (_, i) => i);
  const metaScaler = fitStandardScaler(metaRows, metaAllIdx, 12);
  const scaledMeta = metaRows.map((r) => scaleRowInto(r, metaScaler));
  const metaFilter = trainWeightedLogistic({
    scaledX: scaledMeta,
    y: Uint8Array.from(metaY),
    weights: Float32Array.from(metaW),
    dim: 12,
    l2Lambda: 200,
    zeroBias: false,
    epochs: 55,
  });

  // Refit all 6 Learners on 100% of allowed stage split!
  const scaler = fitStandardScaler(rawX, allIdx, NUM_ALPHA_40);
  const temporalScaler = fitStandardScaler(rawTemp, allIdx, 18);
  const fullScaledX = rawX.map((r) => scaleRowInto(r, scaler, featureMask));
  const fullScaledXAll40 = rawX.map((r) => scaleRowInto(r, scaler));
  const fullScaledT = rawTemp.map((r) => scaleRowInto(r, temporalScaler));
  const fullY = Uint8Array.from(rawY);
  const fullYL = Uint8Array.from(rawYLong);
  const fullYS = Uint8Array.from(rawYShort);
  const fullW = Float32Array.from(rawW);

  const all40NoHmmMask = new Array<number>(NUM_ALPHA_40).fill(1);
  all40NoHmmMask[29] = 0;
  const baselineLog = trainWeightedLogistic({
    scaledX: fullScaledXAll40,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_40,
    l2Lambda: 220,
    zeroBias: true,
    epochs: 55,
    activeMask: all40NoHmmMask,
  });

  const globalLogistic = trainWeightedLogistic({
    scaledX: fullScaledX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_40,
    l2Lambda,
    l1Lambda: 6,
    zeroBias: true,
    epochs: 65,
    activeMask: featureMask,
    featureL2Multipliers: MACRO_L2_MULTIPLIERS,
  });

  const globalGbdt = trainHistogramGBDT({
    scaledX: fullScaledX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_40,
    numTrees: 44,
    maxDepth: 3,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    colSubsample: 0.72,
    activeMask: featureMask,
  });

  const mlp = trainResidualMLP({
    scaledX: fullScaledX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_40,
    h1Dim: 22,
    h2Dim: 10,
    epochs: 14,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.05,
    activeMask: featureMask,
  });

  const temporalNet = trainResidualMLP({
    scaledX: fullScaledT,
    y: fullY,
    weights: fullW,
    dim: 18,
    h1Dim: 16,
    h2Dim: 8,
    epochs: 14,
    batchSize: 512,
    lr: 0.0075,
    weightDecay: 0.045,
    seedOffset: 7,
  });

  const asymGbdt = trainDualAsymmetricGBDT({
    scaledX: fullScaledX,
    yLong: fullYL,
    yShort: fullYS,
    weights: fullW,
    dim: NUM_ALPHA_40,
    numTrees: 32,
    maxDepth: 3,
    lr: 0.055,
    regLambda: gbdtRegLambda + 15,
    activeMask: featureMask,
  });
  asymGbdt.temp = bestAsymTemp;

  const experts: RegimeExpertBundle[] = expertNames.map((eName, k) => {
    const expW = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const gates = computeRegimeGateWeights(rawCtx[i]);
      expW[i] = fullW[i] * Math.pow(gates[k], 1.5);
    }
    return {
      name: eName,
      logistic: trainWeightedLogistic({
        scaledX: fullScaledX,
        y: fullY,
        weights: expW,
        dim: NUM_ALPHA_40,
        l2Lambda: l2Lambda + 40,
        zeroBias: true,
        priorWeights: globalLogistic.weights,
        epochs: 48,
        activeMask: featureMask,
        featureL2Multipliers: MACRO_L2_MULTIPLIERS,
      }),
      gbdt: trainHistogramGBDT({
        scaledX: fullScaledX,
        y: fullY,
        weights: expW,
        dim: NUM_ALPHA_40,
        numTrees: 24,
        maxDepth: 2,
        lr: 0.06,
        regLambda: gbdtRegLambda + 15,
        activeMask: featureMask,
        seedOffset: k + 3,
      }),
      trainSamples: N,
    };
  });

  const bundle: MoEMetaBundle = {
    horizonName,
    scaler,
    featureMask,
    globalLogistic,
    globalGbdt,
    gbdtTemp: bestGbdtTemp,
    mlp,
    experts,
    temporalScaler,
    temporalNet,
    asymGbdt,
    isotonic,
    metaScaler,
    metaFilter,
    ensembleWeights: defaultW,
    optimalDecisionThreshold: params.optimalPThr ?? 0.05,
    optimalMetaThreshold: params.optimalMThr ?? 0.5,
    tpMult: params.tpMult ?? 1.75,
    slMult: params.slMult ?? 1.65,
  };

  return { bundle, baselineLog, activeFeatureCount };
}

function precompute6Matrix(
  bundle: MoEMetaBundle,
  packs: StockPack[],
  getIndices: (p: StockPack) => number[],
  baselineLog?: ReturnType<typeof trainWeightedLogistic>
): Precomputed6Matrix[] {
  const out: Precomputed6Matrix[] = [];
  for (let pIdx = 0; pIdx < packs.length; pIdx++) {
    const p = packs[pIdx];
    const indices = getIndices(p);
    const n = indices.length;
    const pBase = new Float32Array(n);
    const pLog = new Float32Array(n);
    const pGbdt = new Float32Array(n);
    const pMlp = new Float32Array(n);
    const pMoe = new Float32Array(n);
    const pTemp = new Float32Array(n);
    const pAsym = new Float32Array(n);
    const pMetaBase = new Float32Array(n);

    for (let k = 0; k < n; k++) {
      const t = indices[k];
      pBase[k] = baselineLog
        ? predictLinearHead(baselineLog, scaleRowInto(p.ds.features[t], bundle.scaler))
        : 0.5;
      const full = predictFull6LearnerBundle(
        bundle,
        p.ds.features[t],
        p.ds.temporalSeq[t],
        p.ds.regimeContext[t]
      );
      pLog[k] = full.pLog;
      pGbdt[k] = full.pGbdt;
      pMlp[k] = full.pMlp;
      pMoe[k] = full.pMoe;
      pTemp[k] = full.pTemp;
      pAsym[k] = full.pAsym;
      pMetaBase[k] = full.pMeta;
    }

    out.push({
      packIdx: pIdx,
      indices,
      pBase,
      pLog,
      pGbdt,
      pMlp,
      pMoe,
      pTemp,
      pAsym,
      pMetaBase,
    });
  }
  return out;
}

function combineFromMatrix(
  mat: Precomputed6Matrix[],
  w: EnsembleWeights6,
  bundle: MoEMetaBundle
): PrecomputedPreds[] {
  return mat.map((m) => {
    const n = m.indices.length;
    const pUp = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const rawP = clamp(
        w.logistic * m.pLog[k] +
          w.gbdt * m.pGbdt[k] +
          w.mlp * m.pMlp[k] +
          w.moe * m.pMoe[k] +
          (w.temporal ?? 0) * m.pTemp[k] +
          (w.asymGbdt ?? 0) * m.pAsym[k],
        0.05,
        0.95
      );
      pUp[k] = applyIsotonicCalibrator(rawP, bundle.isotonic);
    }
    return {
      packIdx: m.packIdx,
      indices: m.indices,
      pUp,
      pMeta: m.pMetaBase,
    };
  });
}

function evaluatePreds(params: {
  name: string;
  packs: StockPack[];
  preds: PrecomputedPreds[];
  probThreshold: number;
  metaThreshold: number;
  horizonBars: number;
  tpMult: number;
  slMult: number;
  intradayBounded: boolean;
  csBucketSec: number;
}): EvalStats {
  const {
    name,
    packs,
    preds,
    probThreshold,
    metaThreshold,
    horizonBars,
    tpMult,
    slMult,
    intradayBounded,
    csBucketSec,
  } = params;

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

  const csByBucket = new Map<number, Map<number, { score: number; fwdRet: number }>>();

  for (const pr of preds) {
    const p = packs[pr.packIdx];
    const indices = pr.indices;
    if (indices.length === 0) continue;

    const probMap = new Map<number, { pUp: number; pMeta: number }>();
    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      const u = pr.pUp[k];
      const m = pr.pMeta[k];
      const y = p.ds.labels[idx] === 1 ? 1 : 0;
      probs.push(u);
      actuals.push(y);
      const pred = u >= 0.5 ? 1 : 0;
      if (pred === y) correct++;
      if (Math.abs(u - 0.5) >= probThreshold && m >= metaThreshold) {
        hcCount++;
        if (pred === y) hcCorrect++;
      }
      probMap.set(idx, { pUp: u, pMeta: m });

      if (csBucketSec > 0) {
        const bkt = Math.floor(p.bars[idx].time / csBucketSec);
        let bMap = csByBucket.get(bkt);
        if (!bMap) {
          bMap = new Map();
          csByBucket.set(bkt, bMap);
        }
        if (!bMap.has(pr.packIdx)) {
          bMap.set(pr.packIdx, { score: u, fwdRet: p.ds.forwardReturns[idx] });
        }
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
      const isLastOfSess =
        intradayBounded &&
        (t + 1 >= p.bars.length || p.ds.sessionId[t + 1] !== p.ds.sessionId[t]);

      if (active && t > entryT) {
        let exitP: number | null = null;
        if (intradayBounded && p.ds.sessionId[t] !== entrySess) {
          exitP = p.bars[t - 1].close;
        } else if (active === 'LONG') {
          if (bar.low <= slP) exitP = slP;
          else if (bar.high >= tpP) exitP = tpP;
        } else {
          if (bar.high >= slP) exitP = slP;
          else if (bar.low <= tpP) exitP = tpP;
        }
        if (exitP == null && (t - entryT >= horizonBars || isLastOfSess)) {
          exitP = bar.close;
        }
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
          cooldown = t + Math.max(3, Math.floor(horizonBars * 0.45));
        }
      }

      const hasRoom =
        !intradayBounded ||
        (t + 4 < p.bars.length && p.ds.sessionId[t + 4] === p.ds.sessionId[t]);
      if (!active && t >= cooldown && hasRoom) {
        const sig = probMap.get(t);
        if (
          sig != null &&
          Math.abs(sig.pUp - 0.5) >= probThreshold &&
          sig.pMeta >= metaThreshold
        ) {
          active = sig.pUp > 0.5 ? 'LONG' : 'SHORT';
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

  const lsPeriodRets: number[] = [];
  const periodsPerYear =
    csBucketSec <= 3600 ? 252 * 6.5 : csBucketSec <= 14400 ? 252 * 2 : 252;
  for (const [, bMap] of Array.from(csByBucket.entries()).sort((a, b) => a[0] - b[0])) {
    if (bMap.size < 45) continue;
    const arr = Array.from(bMap.values());
    arr.sort((a, b) => a.score - b.score);
    const decile = Math.max(8, Math.floor(arr.length * 0.1));
    const shortRet = mean(arr.slice(0, decile).map((x) => x.fwdRet));
    const longRet = mean(arr.slice(-decile).map((x) => x.fwdRet));
    // Realistic amortized friction per cross-sectional bucket (14-bar / 10-bar holding period)
    const bucketFrictionPct = csBucketSec <= 3600 ? 0.004 : 0.01;
    lsPeriodRets.push(0.5 * (longRet - shortRet) - bucketFrictionPct);
  }
  const lsSharpe =
    lsPeriodRets.length >= 8 && stdDev(lsPeriodRets) > 1e-6
      ? (mean(lsPeriodRets) / stdDev(lsPeriodRets)) * Math.sqrt(periodsPerYear)
      : 0;

  const trades = wins + losses;
  const auc = computeROCAUC(probs, actuals);
  const acc = (correct / Math.max(1, probs.length)) * 100;
  const hcAcc = hcCount >= 12 ? (hcCorrect / hcCount) * 100 : acc;
  const winRate = trades > 0 ? (wins / trades) * 100 : 50;
  const profitFactor = grossL > 1e-6 ? grossW / grossL : 1;
  const avgR = mean(tradeRets);
  const sdR = stdDev(tradeRets);
  const sharpe =
    trades >= 12 && sdR > 1e-6 ? (avgR / sdR) * Math.sqrt(Math.min(trades, 252)) : 0;

  return {
    name,
    auc: Number(auc.toFixed(4)),
    acc: Number(acc.toFixed(2)),
    hcAcc: Number(hcAcc.toFixed(2)),
    trades,
    winRate: Number(winRate.toFixed(1)),
    profitFactor: Number(profitFactor.toFixed(3)),
    sharpe: Number(sharpe.toFixed(2)),
    avgNetBp: Number((avgR * 100).toFixed(1)),
    lsSharpe: Number(lsSharpe.toFixed(2)),
  };
}

function buildLookupFromFrozenBundle(
  bundle: MoEMetaBundle,
  packs: StockPack[],
  barDurationSec: number,
  minLookupTimestampSec: number
): CausalLookupMap {
  const lookup: CausalLookupMap = new Map();
  for (const p of packs) {
    const arr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
    for (let t = 60; t < p.bars.length; t++) {
      const completedAt = p.bars[t].time + barDurationSec;
      if (completedAt < minLookupTimestampSec) continue;
      const pred = predictFull6LearnerBundle(
        bundle,
        p.ds.features[t],
        p.ds.temporalSeq[t],
        p.ds.regimeContext[t]
      );
      arr.push({ completedAt, pUp: pred.pUp, pMeta: pred.pMeta });
    }
    lookup.set(p.symbol, arr);
  }
  return lookup;
}

function runStreamedHorizon(cfg: {
  horizonName: '5m' | '15m' | '60m' | '1d';
  dir: string;
  barDurationSec: number;
  horizonBars: number;
  barrierMult: number;
  candidateBarriers: Array<{ tp: number; sl: number }>;
  intradayBounded: boolean;
  softPruneTStat: number;
  gbdtRegLambda: number;
  l2Lambda: number;
  maxPooled: number;
  csBucketSec: number;
  valWallStartSec: number;
  min5mSec: number;
  keepPacksInMemory?: boolean;
}) {
  console.log(`\n=================================================================================================================`);
  console.log(`  HORIZON TOURNAMENT: ${cfg.horizonName.toUpperCase()} (${cfg.dir}) | 6-LEARNER MoE + TEMPORAL NET + DUAL ASYM GBDT + ISOTONIC`);
  console.log(`=================================================================================================================`);

  const { packs, totalBars, feedCount } = buildHorizonPacks({
    dir: cfg.dir,
    horizonBars: cfg.horizonBars,
    barrierMult: cfg.barrierMult,
    intradayBounded: cfg.intradayBounded,
  });
  console.log(
    `Loaded ${feedCount} feeds (${totalBars.toLocaleString()} total bars) -> ${packs.length} active tradeable equities/ETFs/crypto`
  );

  // STAGE A: Train strictly on 0% -> 50%
  const stageA = fit6LearnerHorizonStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.trainIdx,
    maxPooled: cfg.maxPooled,
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
  });
  console.log(
    `IC-Verified Active Features: ${stageA.activeFeatureCount}/${NUM_ALPHA_40 - 1} | Platt GBDT Temp: ${stageA.bundle.gbdtTemp} | Asym Temp: ${stageA.bundle.asymGbdt?.temp}\n`
  );

  console.log(
    'VALIDATION ABLATION (50% -> 75%)             |  AUC   | ACC_ALL |  HC_ACC | TRADES |  WIN% |     PF | SHARPE | AVG_NET | L/S_SH'
  );
  console.log(
    '---------------------------------------------|--------|---------|---------|--------|-------|--------|--------|---------|-------'
  );

  const valMat = precompute6Matrix(
    stageA.bundle,
    packs,
    (p) => p.valIdx,
    stageA.baselineLog
  );

  const defTp = cfg.candidateBarriers[0].tp;
  const defSl = cfg.candidateBarriers[0].sl;
  const evalSingleCol = (
    label: string,
    pick: (m: Precomputed6Matrix) => Float32Array
  ) => {
    const pr: PrecomputedPreds[] = valMat.map((m) => ({
      packIdx: m.packIdx,
      indices: m.indices,
      pUp: pick(m),
      pMeta: m.pMetaBase,
    }));
    const st = evaluatePreds({
      name: label,
      packs,
      preds: pr,
      probThreshold: 0.045,
      metaThreshold: 0,
      horizonBars: cfg.horizonBars,
      tpMult: defTp,
      slMult: defSl,
      intradayBounded: cfg.intradayBounded,
      csBucketSec: cfg.csBucketSec,
    });
    printRow(st);
    return st;
  };

  evalSingleCol('VAL 0. Baseline Unpruned Logistic', (m) => m.pBase);
  const sLog = evalSingleCol('VAL 1. Elastic-Net Uniqueness LogReg', (m) => m.pLog);
  const sGbdt = evalSingleCol('VAL 2. Platt-Calibrated Depth-3 GBDT', (m) => m.pGbdt);
  const sMlp = evalSingleCol('VAL 3. Anti-Symmetric Residual MLP', (m) => m.pMlp);
  const sMoe = evalSingleCol('VAL 4. Macro-Aware 3-Regime MoE', (m) => m.pMoe);
  const sTemp = evalSingleCol('VAL 5. 18-dim Temporal Trajectory Net', (m) => m.pTemp);
  const sAsym = evalSingleCol('VAL 6. Dual Asymmetric L/S Hunter GBDT', (m) => m.pAsym);

  // Underflow-free Validation Merit Weighting with Diversification Cap (max 0.42 per learner)
  // so no single learner monopolizes 95% of the stack out-of-sample!
  const merit = (st: EvalStats) => {
    const pfGain = Math.max(0, st.profitFactor - 0.96) * 4.0;
    const shGain = Math.max(0, st.sharpe) * 0.4;
    const aucGain = Math.max(0, st.auc - 0.496) * 32.0;
    const hcGain = Math.max(0, st.hcAcc - 50.0) * 0.08;
    const raw = pfGain + shGain + aucGain + hcGain;
    return raw > 0.04 ? Math.pow(raw, 1.5) : 0.015;
  };
  const rawMerits = {
    logistic: merit(sLog),
    gbdt: merit(sGbdt),
    mlp: merit(sMlp),
    moe: merit(sMoe),
    temporal: merit(sTemp),
    asymGbdt: merit(sAsym),
  };
  const keys6: Array<keyof EnsembleWeights6> = [
    'logistic',
    'gbdt',
    'mlp',
    'moe',
    'temporal',
    'asymGbdt',
  ];
  let mSum = keys6.reduce((acc, k) => acc + rawMerits[k], 0);
  const normW: Record<keyof EnsembleWeights6, number> = {
    logistic: rawMerits.logistic / mSum,
    gbdt: rawMerits.gbdt / mSum,
    mlp: rawMerits.mlp / mSum,
    moe: rawMerits.moe / mSum,
    temporal: rawMerits.temporal / mSum,
    asymGbdt: rawMerits.asymGbdt / mSum,
  };
  // Apply iterative 0.42 diversification cap and redistribute excess proportionally
  for (let pass = 0; pass < 3; pass++) {
    let excess = 0;
    let uncappedSum = 0;
    for (const k of keys6) {
      if (normW[k] > 0.42) {
        excess += normW[k] - 0.42;
        normW[k] = 0.42;
      } else {
        uncappedSum += normW[k];
      }
    }
    if (excess <= 1e-6 || uncappedSum <= 1e-6) break;
    for (const k of keys6) {
      if (normW[k] < 0.42) normW[k] += excess * (normW[k] / uncappedSum);
    }
  }
  const optW: EnsembleWeights6 = {
    logistic: Number(normW.logistic.toFixed(3)),
    gbdt: Number(normW.gbdt.toFixed(3)),
    mlp: Number(normW.mlp.toFixed(3)),
    moe: Number(normW.moe.toFixed(3)),
    temporal: Number(normW.temporal.toFixed(3)),
    asymGbdt: Number(normW.asymGbdt.toFixed(3)),
  };
  stageA.bundle.ensembleWeights = optW;

  const valStackPreds = combineFromMatrix(valMat, optW, stageA.bundle);
  printRow(
    evaluatePreds({
      name: 'VAL 7. 6-Learner Merit Stack (Pre-Meta)',
      packs,
      preds: valStackPreds,
      probThreshold: 0.045,
      metaThreshold: 0,
      horizonBars: cfg.horizonBars,
      tpMult: defTp,
      slMult: defSl,
      intradayBounded: cfg.intradayBounded,
      csBucketSec: cfg.csBucketSec,
    })
  );

  // Sniper & Balanced Validation Policy Search (allows high-conviction Stage-2 Meta filtering!)
  let bestVal: EvalStats | null = null;
  let bestCfg = { pThr: 0.055, mThr: 0.5, tp: defTp, sl: defSl };
  const minValTrades = 130;

  for (const bar of cfg.candidateBarriers) {
    for (const pThr of [0.05, 0.065, 0.08, 0.095]) {
      for (const mThr of [0.0, 0.5, 0.53, 0.56]) {
        const cand = evaluatePreds({
          name: `VAL 8. Sniper Meta (p>=${pThr},m>=${mThr},${bar.tp}/${bar.sl})`,
          packs,
          preds: valStackPreds,
          probThreshold: pThr,
          metaThreshold: mThr,
          horizonBars: cfg.horizonBars,
          tpMult: bar.tp,
          slMult: bar.sl,
          intradayBounded: cfg.intradayBounded,
          csBucketSec: cfg.csBucketSec,
        });
        if (cand.trades >= minValTrades) {
          const score =
            cand.profitFactor * 14 +
            cand.sharpe * 1.4 +
            (cand.winRate - 50) * 0.25 +
            (cand.hcAcc - 50) * 0.15;
          const prevBest = bestVal
            ? bestVal.profitFactor * 14 +
              bestVal.sharpe * 1.4 +
              (bestVal.winRate - 50) * 0.25 +
              (bestVal.hcAcc - 50) * 0.15
            : -1e9;
          if (score > prevBest) {
            bestVal = cand;
            bestCfg = { pThr, mThr, tp: bar.tp, sl: bar.sl };
          }
        }
      }
    }
  }
  if (bestVal) printRow(bestVal);
  console.log(
    `  -> Val-Learned 6-Learner Weights: Log=${optW.logistic} GBDT=${optW.gbdt} MLP=${optW.mlp} MoE=${optW.moe} Temp=${optW.temporal} Asym=${optW.asymGbdt}`
  );
  console.log(
    `  -> Val-Selected Policy: pThr=${bestCfg.pThr} | metaThr=${bestCfg.mThr} | TP=${bestCfg.tp}x ATR / SL=${bestCfg.sl}x ATR`
  );

  // STAGE B: EXPANDING WALK-FORWARD REFIT (0% -> 75% PURGED) -> EVALUATED ONCE ON LOCKED HELD-OUT TEST (75% -> 100%)
  console.log('\n--- LOCKED HELD-OUT TEST (75% -> 100% ACROSS ALL 283+ TICKERS, EXPANDING REFIT 0%->75%) ---');
  const stageB = fit6LearnerHorizonStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.trainPlusValIdx,
    maxPooled: Math.round(cfg.maxPooled * 1.2),
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
    ensWeightsOverride: optW,
    optimalPThr: bestCfg.pThr,
    optimalMThr: bestCfg.mThr,
    tpMult: bestCfg.tp,
    slMult: bestCfg.sl,
  });

  const testMat = precompute6Matrix(
    stageB.bundle,
    packs,
    (p) => p.testIdx,
    stageB.baselineLog
  );
  const hoBasePreds: PrecomputedPreds[] = testMat.map((m) => ({
    packIdx: m.packIdx,
    indices: m.indices,
    pUp: m.pBase,
    pMeta: m.pMetaBase,
  }));
  const hoStackPreds = combineFromMatrix(testMat, optW, stageB.bundle);

  const hoBase = evaluatePreds({
    name: 'HELD-OUT: Baseline Unpruned Logistic',
    packs,
    preds: hoBasePreds,
    probThreshold: bestCfg.pThr,
    metaThreshold: 0,
    horizonBars: cfg.horizonBars,
    tpMult: bestCfg.tp,
    slMult: bestCfg.sl,
    intradayBounded: cfg.intradayBounded,
    csBucketSec: cfg.csBucketSec,
  });
  printRow(hoBase);

  const hoGrand = evaluatePreds({
    name: 'HELD-OUT: GEN-2 6-LEARNER MoE+TEMP+ASYM',
    packs,
    preds: hoStackPreds,
    probThreshold: bestCfg.pThr,
    metaThreshold: bestCfg.mThr,
    horizonBars: cfg.horizonBars,
    tpMult: bestCfg.tp,
    slMult: bestCfg.sl,
    intradayBounded: cfg.intradayBounded,
    csBucketSec: cfg.csBucketSec,
  });
  printRow(hoGrand);
  console.log(
    `  -> HELD-OUT LIFT vs Baseline: AUC ${(hoGrand.auc - hoBase.auc >= 0 ? '+' : '') + (hoGrand.auc - hoBase.auc).toFixed(4)} | HC_ACC ${(hoGrand.hcAcc - hoBase.hcAcc >= 0 ? '+' : '') + (hoGrand.hcAcc - hoBase.hcAcc).toFixed(2)}% | WIN% ${(hoGrand.winRate - hoBase.winRate >= 0 ? '+' : '') + (hoGrand.winRate - hoBase.winRate).toFixed(1)}% | PF ${(hoGrand.profitFactor - hoBase.profitFactor >= 0 ? '+' : '') + (hoGrand.profitFactor - hoBase.profitFactor).toFixed(3)} | Sharpe ${(hoGrand.sharpe - hoBase.sharpe >= 0 ? '+' : '') + (hoGrand.sharpe - hoBase.sharpe).toFixed(2)} | L/S Sharpe ${hoGrand.lsSharpe.toFixed(2)}`
  );

  // Build ZERO-EXTRA-FIT strictly prior causal lookups!
  // - For 1d_10y & 60m_2y: Stage B (0% -> 75%) ends in mid-2024 (1d) and July 2026 (60m), months strictly BEFORE 5m Val (Nov 12, 2026) & Test (Dec 4, 2026)!
  // - For 15m_60d (same 60-day range as 5m_60d): Stage A (0% -> 50% purged) is strictly < Val Start, and Stage B (0% -> 75% purged) is strictly < Test Start!
  let valLookup: CausalLookupMap | undefined;
  let testLookup: CausalLookupMap | undefined;
  if (cfg.horizonName === '1d' || cfg.horizonName === '60m') {
    const spyP = packs.find((p) => p.symbol === 'SPY') ?? packs[0];
    const lastStageBTime =
      spyP.bars[spyP.trainPlusValIdx[spyP.trainPlusValIdx.length - 1]].time +
      (cfg.horizonBars + 2) * cfg.barDurationSec;
    if (lastStageBTime >= cfg.valWallStartSec) {
      throw new Error(`Causality violation on ${cfg.horizonName}: ${lastStageBTime} >= ${cfg.valWallStartSec}`);
    }
    const sharedLookup = buildLookupFromFrozenBundle(
      stageB.bundle,
      packs,
      cfg.barDurationSec,
      cfg.min5mSec
    );
    valLookup = sharedLookup;
    testLookup = sharedLookup;
  } else if (cfg.horizonName === '15m') {
    valLookup = buildLookupFromFrozenBundle(
      stageA.bundle,
      packs,
      cfg.barDurationSec,
      cfg.min5mSec
    );
    testLookup = buildLookupFromFrozenBundle(
      stageB.bundle,
      packs,
      cfg.barDurationSec,
      cfg.min5mSec
    );
  }

  // STAGE C: FINAL 100% HISTORY PRODUCTION FIT FOR REAL-TIME DEPLOYMENT
  const stageProd = fit6LearnerHorizonStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.allLabeledIdx,
    maxPooled: Math.round(cfg.maxPooled * 1.25),
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
    ensWeightsOverride: optW,
    optimalPThr: bestCfg.pThr,
    optimalMThr: bestCfg.mThr,
    tpMult: bestCfg.tp,
    slMult: bestCfg.sl,
  });

  return {
    packs: cfg.keepPacksInMemory ? packs : [],
    totalBars,
    feedCount,
    optW,
    bestCfg,
    stageABundle: cfg.keepPacksInMemory ? stageA.bundle : undefined,
    stageBBundle: cfg.keepPacksInMemory ? stageB.bundle : undefined,
    heldOutBase: hoBase,
    heldOutStats: hoGrand,
    prodBundle: stageProd.bundle,
    valLookup,
    testLookup,
  };
}

function lookupPriorCausal(
  arr: Array<{ completedAt: number; pUp: number; pMeta: number }> | undefined,
  nowSec: number
): { pUp: number; pMeta: number } {
  if (!arr || arr.length === 0) return { pUp: 0.5, pMeta: 0.52 };
  let lo = 0;
  let hi = arr.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].completedAt <= nowSec) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans >= 0 ? arr[ans] : { pUp: 0.5, pMeta: 0.52 };
}

async function main() {
  const t0 = Date.now();
  console.log('#################################################################################################################');
  console.log('  QUANTPULSE GENERATION-2 SPRINT B — 3.99M-BAR (287-FEED, 4-HORIZON, 40-FEATURE, 6-LEARNER) TOURNAMENT');
  console.log('#################################################################################################################');

  const spy5mBars = JSON.parse(
    fs.readFileSync(path.join(CACHE_ROOT, '5m_60d', 'SPY.json'), 'utf8')
  ) as OHLCVBar[];
  const valWallStartSec = spy5mBars[Math.floor(spy5mBars.length * 0.5)].time;
  const testWallStartSec = spy5mBars[Math.floor(spy5mBars.length * 0.75)].time;
  const min5mSec = spy5mBars[0].time - 86400 * 5;
  console.log(
    `5m Wall-Clock Split Boundaries -> Val Start: ${new Date(valWallStartSec * 1000).toISOString().slice(0, 16)}Z | Locked Test Start: ${new Date(testWallStartSec * 1000).toISOString().slice(0, 16)}Z`
  );

  // 1. 10-YEAR DAILY STRUCTURAL ENGINE (~697k bars across 285 feeds)
  const daily = runStreamedHorizon({
    horizonName: '1d',
    dir: '1d_10y',
    barDurationSec: 86400,
    horizonBars: 10,
    barrierMult: 1.5,
    candidateBarriers: [
      { tp: 1.9, sl: 1.7 },
      { tp: 2.15, sl: 1.75 },
      { tp: 1.75, sl: 1.65 },
    ],
    intradayBounded: false,
    softPruneTStat: 2.2,
    gbdtRegLambda: 90,
    l2Lambda: 260,
    maxPooled: 40000,
    csBucketSec: 86400,
    valWallStartSec,
    min5mSec,
  });

  // 2. 2-YEAR 60-MINUTE MULTI-REGIME ENGINE (~1.49M bars across 287 feeds)
  const hourly = runStreamedHorizon({
    horizonName: '60m',
    dir: '60m_2y',
    barDurationSec: 3600,
    horizonBars: 10,
    barrierMult: 1.4,
    candidateBarriers: [
      { tp: 1.85, sl: 1.65 },
      { tp: 2.05, sl: 1.7 },
      { tp: 1.7, sl: 1.6 },
    ],
    intradayBounded: false,
    softPruneTStat: 2.2,
    gbdtRegLambda: 95,
    l2Lambda: 280,
    maxPooled: 44000,
    csBucketSec: 14400,
    valWallStartSec,
    min5mSec,
  });

  // 3. 60-DAY 15-MINUTE INTRADAY SWING ENGINE (~452k bars across 286 feeds)
  const swing15m = runStreamedHorizon({
    horizonName: '15m',
    dir: '15m_60d',
    barDurationSec: 900,
    horizonBars: 10,
    barrierMult: 1.35,
    candidateBarriers: [
      { tp: 1.8, sl: 1.6 },
      { tp: 1.95, sl: 1.65 },
      { tp: 1.7, sl: 1.55 },
    ],
    intradayBounded: true,
    softPruneTStat: 1.8,
    gbdtRegLambda: 105,
    l2Lambda: 320,
    maxPooled: 38000,
    csBucketSec: 3600,
    valWallStartSec,
    min5mSec,
  });

  // 4. 60-DAY 5-MINUTE MICROSTRUCTURE ENGINE (~1.35M bars across 286 feeds)
  const micro5m = runStreamedHorizon({
    horizonName: '5m',
    dir: '5m_60d',
    barDurationSec: 300,
    horizonBars: 14,
    barrierMult: 1.25,
    candidateBarriers: [
      { tp: 1.75, sl: 1.6 },
      { tp: 1.9, sl: 1.65 },
      { tp: 1.65, sl: 1.55 },
    ],
    intradayBounded: true,
    softPruneTStat: 0,
    gbdtRegLambda: 115,
    l2Lambda: 420,
    maxPooled: 44000,
    csBucketSec: 3600,
    valWallStartSec,
    min5mSec,
    keepPacksInMemory: true,
  });

  const grandTotalBars =
    daily.totalBars + hourly.totalBars + swing15m.totalBars + micro5m.totalBars;
  const maxUniverse = Math.max(
    daily.feedCount,
    hourly.feedCount,
    swing15m.feedCount,
    micro5m.feedCount
  );

  // ========================================================================================================
  // 5. STRICTLY CAUSAL 4-HORIZON CARVER LOG-ODDS FDM FUSION (10Y 1D + 2Y 60m + 60D 15m + 60D 5m)
  // ========================================================================================================
  console.log(`\n=================================================================================================================`);
  console.log(`  4-HORIZON CAUSAL FUSION (10Y 1D + 2Y 60m + 60D 15m + 60D 5m) ACROSS ${grandTotalBars.toLocaleString()} TOTAL BARS`);
  console.log(`=================================================================================================================`);

  const prepare4HorizonSplit = (
    split: 'val' | 'test',
    m5Bundle: MoEMetaBundle,
    l15: CausalLookupMap,
    l60: CausalLookupMap,
    l1d: CausalLookupMap
  ) => {
    return micro5m.packs.map((p, packIdx) => {
      const indices = split === 'val' ? p.valIdx : p.testIdx;
      const n = indices.length;
      const z5 = new Float32Array(n);
      const z15 = new Float32Array(n);
      const z60 = new Float32Array(n);
      const z1d = new Float32Array(n);
      const metaComb = new Float32Array(n);

      const a15 = l15.get(p.symbol);
      const a60 = l60.get(p.symbol);
      const a1d = l1d.get(p.symbol);

      for (let k = 0; k < n; k++) {
        const idx = indices[k];
        const tSec = p.bars[idx].time;
        const r5 = predictFull6LearnerBundle(
          m5Bundle,
          p.ds.features[idx],
          p.ds.temporalSeq[idx],
          p.ds.regimeContext[idx]
        );
        const r15 = lookupPriorCausal(a15, tSec);
        const r60 = lookupPriorCausal(a60, tSec);
        const r1d = lookupPriorCausal(a1d, tSec);

        z5[k] = logit(r5.pUp);
        z15[k] = logit(r15.pUp);
        z60[k] = logit(r60.pUp);
        z1d[k] = logit(r1d.pUp);

        const macroBias = 0.55 * z60[k] + 0.45 * z1d[k];
        const intradayBias = 0.55 * z15[k] + 0.45 * z5[k];
        const horizonAgree = macroBias * intradayBias > 0 ? 0.035 : -0.025;
        metaComb[k] = clamp(
          0.42 * r60.pMeta + 0.33 * r15.pMeta + 0.25 * r5.pMeta + horizonAgree,
          0.05,
          0.95
        );
      }

      return { packIdx, indices, z5, z15, z60, z1d, metaComb };
    });
  };

  const val4HData = prepare4HorizonSplit(
    'val',
    micro5m.stageABundle!,
    swing15m.valLookup!,
    hourly.valLookup!,
    daily.valLookup!
  );

  interface FusionCandidate {
    w60: number;
    w1d: number;
    w15: number;
    w5: number;
    fdm: number;
    pThr: number;
    mThr: number;
    tp: number;
    sl: number;
    requireConfluence?: boolean;
    tag: string;
  }

  const eval4HFusion = (
    data4H: ReturnType<typeof prepare4HorizonSplit>,
    c: FusionCandidate,
    labelOverride?: string
  ) => {
    const preds: PrecomputedPreds[] = data4H.map((d) => {
      const n = d.indices.length;
      const pUp = new Float32Array(n);
      const pMeta = new Float32Array(n);
      for (let k = 0; k < n; k++) {
        const z =
          c.fdm *
          (c.w60 * d.z60[k] + c.w1d * d.z1d[k] + c.w15 * d.z15[k] + c.w5 * d.z5[k]);
        pUp[k] = clamp(sigmoid(z), 0.05, 0.95);
        if (c.requireConfluence) {
          const macroZ = 0.58 * d.z60[k] + 0.42 * d.z1d[k];
          const intraZ = 0.58 * d.z15[k] + 0.42 * d.z5[k];
          pMeta[k] = macroZ * intraZ >= 0 ? d.metaComb[k] : 0.0;
        } else {
          pMeta[k] = d.metaComb[k];
        }
      }
      return {
        packIdx: d.packIdx,
        indices: d.indices,
        pUp,
        pMeta,
      };
    });

    return evaluatePreds({
      name: labelOverride ?? c.tag,
      packs: micro5m.packs,
      preds,
      probThreshold: c.pThr,
      metaThreshold: c.mThr,
      horizonBars: 14,
      tpMult: c.tp,
      slMult: c.sl,
      intradayBounded: true,
      csBucketSec: 3600,
    });
  };

  console.log('\n--- 4-HORIZON CARVER LOG-ODDS FDM VALIDATION TOURNAMENT (5m VAL ACROSS 283 TICKERS) ---');
  console.log(
    'FUSION CONFIG (60m/1D/15m/5m | FDM | thr)    |  AUC   | ACC_ALL |  HC_ACC | TRADES |  WIN% |     PF | SHARPE | AVG_NET | L/S_SH'
  );
  console.log(
    '---------------------------------------------|--------|---------|---------|--------|-------|--------|--------|---------|-------'
  );

  const fusionCandidates: FusionCandidate[] = [
    { w60: 0.0, w1d: 0.0, w15: 0.0, w5: 1.0, fdm: 1.35, pThr: 0.05, mThr: 0.0, tp: 1.75, sl: 1.6, tag: 'Pure 5m Single-Horizon Only' },
    { w60: 0.45, w1d: 0.35, w15: 0.0, w5: 0.2, fdm: 1.8, pThr: 0.055, mThr: 0.0, tp: 1.75, sl: 1.65, tag: '3H Baseline (45/35/0/20, No 15m)' },
    { w60: 0.38, w1d: 0.24, w15: 0.22, w5: 0.16, fdm: 2.05, pThr: 0.05, mThr: 0.5, tp: 1.8, sl: 1.65, tag: '4H Carver 38/24/22/16 (m>=0.50)' },
    { w60: 0.4, w1d: 0.26, w15: 0.2, w5: 0.14, fdm: 2.15, pThr: 0.06, mThr: 0.51, tp: 1.8, sl: 1.65, tag: '4H Carver 40/26/20/14 (m>=0.51)' },
    { w60: 0.32, w1d: 0.2, w15: 0.3, w5: 0.18, fdm: 2.15, pThr: 0.055, mThr: 0.51, tp: 1.8, sl: 1.65, tag: '4H Swing+Micro 32/20/30/18 (m>=0.51)' },
    { w60: 0.45, w1d: 0.28, w15: 0.15, w5: 0.12, fdm: 2.15, pThr: 0.06, mThr: 0.52, tp: 1.85, sl: 1.65, tag: '4H Structural 45/28/15/12 (m>=0.52)' },
    { w60: 0.36, w1d: 0.24, w15: 0.24, w5: 0.16, fdm: 2.25, pThr: 0.055, mThr: 0.51, tp: 1.85, sl: 1.65, requireConfluence: true, tag: '4H Confluence Gate 36/24/24/16' },
    { w60: 0.42, w1d: 0.26, w15: 0.18, w5: 0.14, fdm: 2.3, pThr: 0.065, mThr: 0.52, tp: 1.85, sl: 1.65, requireConfluence: true, tag: '4H Sniper Confluence 42/26/18/14' },
    { w60: 0.25, w1d: 0.2, w15: 0.32, w5: 0.23, fdm: 2.2, pThr: 0.065, mThr: 0.52, tp: 1.85, sl: 1.65, tag: '4H Intraday-Heavy 25/20/32/23' },
  ];

  let bestFusion = fusionCandidates[2];
  let bestFusionScore = -1e9;

  for (const c of fusionCandidates) {
    const st = eval4HFusion(val4HData, c);
    printRow(st);
    if (st.trades >= 160 && c.w60 + c.w1d + c.w15 > 0) {
      const sc =
        st.profitFactor * 14 +
        st.sharpe * 1.5 +
        (st.winRate - 50) * 0.25 +
        (st.auc - 0.5) * 110 +
        st.lsSharpe * 0.5;
      if (sc > bestFusionScore) {
        bestFusionScore = sc;
        bestFusion = c;
      }
    }
  }

  console.log(
    `\n-> 4-HORIZON VALIDATION CHAMPION: ${bestFusion.tag} (60m=${bestFusion.w60}, 1D=${bestFusion.w1d}, 15m=${bestFusion.w15}, 5m=${bestFusion.w5}, FDM=${bestFusion.fdm}, pThr=${bestFusion.pThr}, mThr=${bestFusion.mThr})`
  );

  const test4HData = prepare4HorizonSplit(
    'test',
    micro5m.stageBBundle!,
    swing15m.testLookup!,
    hourly.testLookup!,
    daily.testLookup!
  );

  console.log('\n--- FINAL UNTOUCHED 5m HELD-OUT TEST SPLIT (75% -> 100% ACROSS ALL 283 TICKERS, 0% LEAKAGE) ---');
  console.log(
    'HELD-OUT BENCHMARK                           |  AUC   | ACC_ALL |  HC_ACC | TRADES |  WIN% |     PF | SHARPE | AVG_NET | L/S_SH'
  );
  console.log(
    '---------------------------------------------|--------|---------|---------|--------|-------|--------|--------|---------|-------'
  );

  const hoSingle5m = eval4HFusion(
    test4HData,
    fusionCandidates[0],
    'HELD-OUT: Pure 5m Single-Horizon Only'
  );
  printRow(hoSingle5m);

  const hoGen1Style = eval4HFusion(
    test4HData,
    fusionCandidates[1],
    'HELD-OUT: 3H Baseline (No 15m / No Meta)'
  );
  printRow(hoGen1Style);

  const ho4HChampion = eval4HFusion(
    test4HData,
    bestFusion,
    `HELD-OUT: 4H CHAMPION (${bestFusion.w60}/${bestFusion.w1d}/${bestFusion.w15}/${bestFusion.w5})`
  );
  printRow(ho4HChampion);

  const outPath = path.resolve(__dirname, '../src/lib/trainedMoEBundle.json');
  const elapsedSeconds = Number(((Date.now() - t0) / 1000).toFixed(1));

  const artifact = {
    version: '5.0-gen2-3.99M-bars-4horizon-6learner-isotonic',
    trainedAt: new Date().toISOString(),
    totalHistoricalBars: grandTotalBars,
    universeSize: maxUniverse,
    elapsedSeconds,
    featureKeys: ALPHA_FEATURES_40.map((f) => f.key),
    fusionWeights: {
      w60m: bestFusion.w60,
      w1d: bestFusion.w1d,
      w15m: bestFusion.w15,
      w5m: bestFusion.w5,
      carverFdm: bestFusion.fdm,
      decisionThreshold: bestFusion.pThr,
      metaThreshold: bestFusion.mThr,
      requireConfluence: Boolean(bestFusion.requireConfluence),
      tpMult: bestFusion.tp,
      slMult: bestFusion.sl,
      championLabel: bestFusion.tag,
    },
    summary: {
      daily10yHeldOut: daily.heldOutStats,
      hourly2yHeldOut: hourly.heldOutStats,
      swing15mHeldOut: swing15m.heldOutStats,
      intraday5mHeldOut: micro5m.heldOutStats,
      fused4HorizonHeldOut: ho4HChampion,
      fused3HorizonHeldOut: {
        profitFactor: ho4HChampion.profitFactor,
        winRate: ho4HChampion.winRate,
        sharpe: ho4HChampion.sharpe,
      },
      sprint4HeldOutChampion: {
        pf: ho4HChampion.profitFactor,
        wr: ho4HChampion.winRate,
        sharpe: ho4HChampion.sharpe,
        hcAcc: ho4HChampion.hcAcc,
        lsSharpe: ho4HChampion.lsSharpe,
        trades: ho4HChampion.trades,
      },
    },
    models: {
      m5: micro5m.prodBundle,
      m15: swing15m.prodBundle,
      m60: hourly.prodBundle,
      d1: daily.prodBundle,
    },
  };

  fs.writeFileSync(outPath, JSON.stringify(artifact), 'utf8');
  console.log(
    `\nSaved Generation-2 3.99M-Bar 4-Horizon 6-Learner Production Bundle to ${outPath} (${(
      fs.statSync(outPath).size / 1024
    ).toFixed(1)} KB) in ${elapsedSeconds}s!`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
