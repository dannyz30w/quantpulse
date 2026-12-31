import fs from 'node:fs';
import path from 'node:path';
import {
  ALPHA_FEATURES_64,
  NUM_ALPHA_64,
  buildRich30FeatureDataset,
  type MacroMarketFeeds,
  type RichFeatureDataset,
} from '../src/lib/alphaFeatures';
import {
  buildMetaFeatureVector,
  computeRegimeGateWeights,
  fitIsotonicCalibrator,
  fitStandardScaler,
  logit,
  predictFull6LearnerBundle,
  predictGatedFM,
  predictHistogramGBDT,
  predictLinearHead,
  predictMoE,
  predictObliviousGBDT,
  predictResidualMLP,
  scaleRowInto,
  sigmoid,
  trainDualAsymmetricGBDT,
  trainExtraTreesGBDT,
  trainGatedFM,
  trainHistogramGBDT,
  trainObliviousGBDT,
  trainResidualMLP,
  trainWeightedLogistic,
  type EnsembleWeights6,
  type HistogramGBDT,
  type LinearHeadModel,
  type MoEMetaBundle,
  type ObliviousGBDT,
  type RegimeExpertBundle,
  type StandardScaler,
} from '../src/lib/moeMetaEngine';
import { clamp, mean, stdDev } from '../src/lib/quantMath';
import { getSectorETF } from '../src/lib/sectorMap';
import type { OHLCVBar } from '../src/lib/types';

const CACHE_ROOT = path.resolve(__dirname, '../data/cache');
const CHECKPOINT_DIR = path.join(CACHE_ROOT, 'gen5_checkpoints');
const NON_TRADEABLE_INDICES = new Set(['^VIX', '^TNX']);
const PURGE_BARS = 24;

// Apply 3.5x L2 Ridge shrinkage to shared market-wide macro features (#35..#38 and #60 macroRiskComposite)
const MACRO_L2_MULTIPLIERS = Array.from({ length: NUM_ALPHA_64 }, (_, f) =>
  (f >= 35 && f <= 38) || f === 60 ? 3.5 : 1.0
);

type HorizonKey = '2m' | '5m' | '15m' | '30m' | '60m' | '1d';

const LEARNER_KEYS_9 = [
  'logistic',
  'gbdt',
  'oblivious',
  'extraTrees',
  'gatedFm',
  'mlp',
  'moe',
  'temporal',
  'asymGbdt',
] as const;
type LearnerKey9 = (typeof LEARNER_KEYS_9)[number];

interface StockPack {
  symbol: string;
  bars: OHLCVBar[];
  ds: RichFeatureDataset;
  trainAvgDollarVol: number; // Computed STRICTLY prior to Fold-1 cutoff (zero lookahead!)
  f1TrainIdx: number[];
  f1ValIdx: number[];
  f2TrainIdx: number[];
  f2ValIdx: number[];
  preTestIdx: number[];
  testIdx: number[]; // 100% LOCKED VAULT HELD-OUT TEST!
  allLabeledIdx: number[];
}

export type CausalLookupMap = Map<
  string,
  Array<{ completedAt: number; pUp: number; pMeta: number }>
>;

export interface MultiHorizonMetaModel {
  horizonWeights: {
    w1d: number;
    w60m: number;
    w30m: number;
    w15m: number;
    w5m: number;
    w2m: number;
    carverFdm: number;
    alpha15Convex?: number;
    riskBudgets?: {
      u1d: number;
      u60m: number;
      u30m: number;
      u15m: number;
      u5m: number;
      u2m: number;
    };
  };
  metaScaler: StandardScaler;
  metaLinear: LinearHeadModel;
  metaGbdt: HistogramGBDT;
  metaOblivious?: ObliviousGBDT;
  metaExtraTrees?: HistogramGBDT;
  tiers: {
    buySell: { pThr: number; mThr: number; minAgree: number; minCoreAgree?: number };
    strongBuySell: { pThr: number; mThr: number; minAgree: number; minCoreAgree?: number };
    sniperAPlus: { pThr: number; mThr: number; minAgree: number; minCoreAgree?: number };
  };
  tpMult: number;
  slMult: number;
}

export interface TierBenchmarkStats {
  tier: string;
  samplesOrSignals: number;
  symDirectionalAccPct: number;
  trades: number;
  barrierWinRatePct: number;
  profitFactor: number;
  sharpe: number;
  avgNetBp: number;
  rewardToRiskRatio: number;
}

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
    if (bars.length >= 180) map.set(sym, bars);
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

function fitPlattTemperatureLogLoss(
  rawLogits: number[],
  actuals: number[],
  minT = 0.06,
  maxT = 3.2
): number {
  if (rawLogits.length < 40) return 1.0;
  const grid = [
    0.06, 0.1, 0.15, 0.22, 0.3, 0.4, 0.52, 0.65, 0.8, 0.95, 1.1, 1.25, 1.4,
    1.6, 1.8, 2.05, 2.3, 2.6, 2.9, 3.2, 3.5,
  ].filter((v) => v >= minT - 1e-6 && v <= maxT + 1e-6);
  let bestT = grid[0] ?? 1.0;
  let bestLoss = Infinity;
  for (const a of grid) {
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
    } else neg++;
  }
  return pos === 0 || neg === 0 ? 0.5 : (rankPos - (pos * (pos + 1)) / 2) / (pos * neg);
}

function buildHorizonPacks(params: {
  dir: string;
  barDurationSec: number;
  horizonBars: number;
  barrierMult: number;
  intradayBounded: boolean;
  wallCuts: {
    f1Sec: number;
    f2Sec: number;
    hoSec: number;
    isMacroPreCut: boolean;
  };
}): { packs: StockPack[]; totalBars: number; feedCount: number } {
  const { map, totalBars, macro } = loadHorizonRaw(params.dir);
  const spyBars = map.get('SPY');
  const packs: StockPack[] = [];
  const labelSpanSec = (params.horizonBars + 3) * params.barDurationSec;

  let effF1Sec = params.wallCuts.f1Sec;
  let effF2Sec = params.wallCuts.f2Sec;
  let effHoSec = params.wallCuts.hoSec;
  let maxAllowedHorizonSec = Infinity;

  if (params.wallCuts.isMacroPreCut && spyBars && spyBars.length > 200) {
    maxAllowedHorizonSec = params.wallCuts.f1Sec;
    const preSpy = spyBars.filter((b) => b.time + labelSpanSec < params.wallCuts.f1Sec);
    if (preSpy.length >= 200) {
      effF1Sec = preSpy[Math.floor(preSpy.length * 0.48)].time;
      effF2Sec = preSpy[Math.floor(preSpy.length * 0.66)].time;
      effHoSec = preSpy[Math.floor(preSpy.length * 0.82)].time;
    }
  }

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
    let dvSum = 0;
    let dvCnt = 0;
    for (let t = 10; t < T; t++) {
      if (bars[t].time + labelSpanSec >= effF1Sec) break;
      dvSum += bars[t].close * bars[t].volume;
      dvCnt++;
    }
    const trainAvgDollarVol = dvCnt > 0 ? dvSum / dvCnt : 0;

    const f1TrainIdx: number[] = [];
    const f1ValIdx: number[] = [];
    const f2TrainIdx: number[] = [];
    const f2ValIdx: number[] = [];
    const preTestIdx: number[] = [];
    const testIdx: number[] = [];
    const allLabeledIdx: number[] = [];

    for (let t = 60; t < T - 4; t++) {
      if (ds.labels[t] === 0) continue;
      allLabeledIdx.push(t);
      const tStart = bars[t].time;
      const tLabelEnd = tStart + labelSpanSec;
      if (tLabelEnd >= maxAllowedHorizonSec) continue;

      if (tLabelEnd < effF1Sec) f1TrainIdx.push(t);
      if (tStart >= effF1Sec && tLabelEnd < effF2Sec) f1ValIdx.push(t);
      if (tLabelEnd < effF2Sec) f2TrainIdx.push(t);
      if (tStart >= effF2Sec && tLabelEnd < effHoSec) f2ValIdx.push(t);
      if (tLabelEnd < effHoSec) preTestIdx.push(t);
      if (tStart >= effHoSec) testIdx.push(t);
    }

    if (
      f1TrainIdx.length >= 25 &&
      f1ValIdx.length >= 10 &&
      f2ValIdx.length >= 10 &&
      testIdx.length >= 12
    ) {
      packs.push({
        symbol: sym,
        bars,
        ds,
        trainAvgDollarVol,
        f1TrainIdx,
        f1ValIdx,
        f2TrainIdx,
        f2ValIdx,
        preTestIdx,
        testIdx,
        allLabeledIdx,
      });
    }
  }

  return { packs, totalBars, feedCount: map.size };
}

/**
 * Fits the Generation-5 9-Learner Variance-Equalized Stack across 64 Causal Institutional Features:
 * 1. Sign-Symmetric Elastic-Net Uniqueness LogReg (with Macro L2 shrinkage)
 * 2. Cross-Entropy Platt-Calibrated LightGBM Histogram Depth-3 GBDT
 * 3. CatBoost-Style Symmetric Depth-4 Oblivious Decision Trees (16-cell 4-way interaction tables)
 * 4. Extremely Randomized Extra-Trees Boosted Ensemble (Geurts et al. 2006 decorrelated cuts)
 * 5. Anti-Symmetric Gated Factorization Machine (Rendle 2010 Rank-8 directional x |context| gate)
 * 6. Anti-Symmetric 2-Layer Residual Neural MLP
 * 7. Macro-Aware 3-Regime Soft-Gated Mixture-of-Experts
 * 8. 18-dim Causal Multi-Scale Temporal Trajectory Network
 * 9. Dual Asymmetric Long/Short-Hunter GBDT Pair
 * + Per-Learner OOF Logit Variance Equalization + Non-Linear 14-Feature Stage-2 Meta-GBDT!
 */
function fit9LearnerStack(params: {
  horizonName: HorizonKey;
  packs: StockPack[];
  getIndices: (p: StockPack) => number[];
  maxPooled: number;
  softPruneTStat: number;
  gbdtRegLambda: number;
  l2Lambda: number;
  pruneIntradayMacroBroadcast?: boolean;
  ensWeightsOverride?: EnsembleWeights6;
}): {
  bundle: MoEMetaBundle;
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
    pruneIntradayMacroBroadcast = false,
  } = params;

  const featureMask = new Array<number>(NUM_ALPHA_64).fill(1);
  featureMask[29] = 0;
  // On 60-day intraday feeds (~25 pre-val macro days across 402 stocks), mask shared broadcast macro timestamp variables
  // (#35..#38 and #60) out of Depth-3/4 trees & FM/MLP so trees cannot memorize cross-sectional calendar timestamps
  // (macro VIX regime remains active in 3-Regime MoE ctx[6] and 25-year 1D / 2-year 60m macro models!).
  if (pruneIntradayMacroBroadcast) {
    featureMask[35] = 0;
    featureMask[36] = 0;
    featureMask[37] = 0;
    featureMask[38] = 0;
    featureMask[60] = 0;
  }

  if (softPruneTStat > 0) {
    const stockICs: number[][] = Array.from({ length: NUM_ALPHA_64 }, () => []);
    for (const p of packs) {
      const idx = getIndices(p);
      const n = idx.length;
      if (n < 35) continue;
      let mR = 0;
      for (let i = 0; i < n; i++) mR += p.ds.forwardReturns[idx[i]];
      mR /= n;
      let vR = 0;
      for (let i = 0; i < n; i++) vR += (p.ds.forwardReturns[idx[i]] - mR) ** 2;
      const sdR = Math.sqrt(vR);
      if (sdR <= 1e-8) continue;

      for (let f = 0; f < NUM_ALPHA_64; f++) {
        if (featureMask[f] === 0) continue;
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
    for (let f = 0; f < NUM_ALPHA_64; f++) {
      if (featureMask[f] === 0) continue;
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
  const rawYL: number[] = [];
  const rawYS: number[] = [];
  const rawW: number[] = [];
  const isInnerOof: boolean[] = [];

  for (const p of packs) {
    const indices = getIndices(p);
    const len = indices.length;
    if (len < 24) continue;
    const innerCut = Math.floor(len * 0.75);
    const innerOofStart = Math.min(
      len - 1,
      innerCut + Math.max(3, Math.floor(PURGE_BARS / stride))
    );

    for (let i = 0; i < len; i += stride) {
      const t = indices[i];
      const recency = 0.65 + 1.0 * (i / Math.max(1, len - 1));
      rawX.push(p.ds.features[t]);
      rawTemp.push(p.ds.temporalSeq[t]);
      rawCtx.push(p.ds.regimeContext[t]);
      rawY.push(p.ds.labels[t] === 1 ? 1 : 0);
      rawYL.push(p.ds.asymLongLabels[t]);
      rawYS.push(p.ds.asymShortLabels[t]);
      rawW.push(p.ds.sampleWeights[t] * recency);
      isInnerOof.push(i >= innerOofStart);
    }
  }

  const N = rawX.length;
  const rawInnerTrIdx: number[] = [];
  const innerOofIdx: number[] = [];
  for (let i = 0; i < N; i++) {
    if (isInnerOof[i]) innerOofIdx.push(i);
    else rawInnerTrIdx.push(i);
  }
  const innerSubStride = Math.max(1, Math.floor(rawInnerTrIdx.length / 12000));
  const innerTrIdx =
    innerSubStride > 1
      ? rawInnerTrIdx.filter((_, idx) => idx % innerSubStride === 0)
      : rawInnerTrIdx;
  const allIdx = Array.from({ length: N }, (_, i) => i);

  // Inner-Train / Inner-OOF split for Platt Temperatures, Per-Learner Logit Variance Equalization & Stage-2 Meta-GBDT!
  const inScaler = fitStandardScaler(rawX, innerTrIdx, NUM_ALPHA_64);
  const inTempScaler = fitStandardScaler(rawTemp, innerTrIdx, 18);
  const inSX = innerTrIdx.map((i) => scaleRowInto(rawX[i], inScaler, featureMask));
  const inST = innerTrIdx.map((i) => scaleRowInto(rawTemp[i], inTempScaler));
  const inY = Uint8Array.from(innerTrIdx.map((i) => rawY[i]));
  const inYL = Uint8Array.from(innerTrIdx.map((i) => rawYL[i]));
  const inYS = Uint8Array.from(innerTrIdx.map((i) => rawYS[i]));
  const inW = Float32Array.from(innerTrIdx.map((i) => rawW[i]));

  const inLog = trainWeightedLogistic({
    scaledX: inSX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_64,
    l2Lambda,
    l1Lambda: 6,
    zeroBias: true,
    epochs: 45,
    activeMask: featureMask,
    featureL2Multipliers: MACRO_L2_MULTIPLIERS,
  });
  const inGbdt = trainHistogramGBDT({
    scaledX: inSX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_64,
    numTrees: 32,
    maxDepth: 3,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    activeMask: featureMask,
  });
  const inObliv = trainObliviousGBDT({
    scaledX: inSX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_64,
    numTrees: 36,
    depth: 4,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    activeMask: featureMask,
  });
  const inExtra = trainExtraTreesGBDT({
    scaledX: inSX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_64,
    numTrees: 42,
    maxDepth: 4,
    lr: 0.055,
    regLambda: gbdtRegLambda + 25,
    activeMask: featureMask,
  });
  const inFm = trainGatedFM({
    scaledX: inSX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_64,
    rank: 8,
    epochs: 9,
    batchSize: 512,
    lr: 0.008,
    weightDecay: 0.065,
    activeMask: featureMask,
  });
  const inMlp = trainResidualMLP({
    scaledX: inSX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_64,
    h1Dim: 20,
    h2Dim: 10,
    epochs: 10,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.05,
    activeMask: featureMask,
  });
  const inTemp = trainResidualMLP({
    scaledX: inST,
    y: inY,
    weights: inW,
    dim: 18,
    h1Dim: 16,
    h2Dim: 8,
    epochs: 10,
    batchSize: 512,
    lr: 0.0075,
    weightDecay: 0.045,
    seedOffset: 7,
  });
  const inAsym = trainDualAsymmetricGBDT({
    scaledX: inSX,
    yLong: inYL,
    yShort: inYS,
    weights: inW,
    dim: NUM_ALPHA_64,
    numTrees: 24,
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
        scaledX: inSX,
        y: inY,
        weights: expW,
        dim: NUM_ALPHA_64,
        l2Lambda: l2Lambda + 40,
        zeroBias: true,
        priorWeights: inLog.weights,
        epochs: 35,
        activeMask: featureMask,
        featureL2Multipliers: MACRO_L2_MULTIPLIERS,
      }),
      gbdt: trainHistogramGBDT({
        scaledX: inSX,
        y: inY,
        weights: expW,
        dim: NUM_ALPHA_64,
        numTrees: 16,
        maxDepth: 2,
        lr: 0.06,
        regLambda: gbdtRegLambda + 15,
        activeMask: featureMask,
        seedOffset: k + 3,
      }),
      trainSamples: innerTrIdx.length,
    };
  });

  const oofY = innerOofIdx.map((i) => rawY[i]);
  const oofScaledRows = innerOofIdx.map((i) => scaleRowInto(rawX[i], inScaler, featureMask));
  const oofTempRows = innerOofIdx.map((i) => scaleRowInto(rawTemp[i], inTempScaler));

  const oofGLogits = oofScaledRows.map((x) => logit(predictHistogramGBDT(inGbdt, x)));
  const oofOLogits = oofScaledRows.map((x) => logit(predictObliviousGBDT(inObliv, x)));
  const oofELogits = oofScaledRows.map((x) => logit(predictHistogramGBDT(inExtra, x)));
  const oofFmLogits = oofScaledRows.map((x) => logit(predictGatedFM(inFm, x)));
  const oofADiffs = oofScaledRows.map(
    (x) =>
      logit(predictHistogramGBDT(inAsym.longHunter, x)) -
      inAsym.baseLogitLong -
      (logit(predictHistogramGBDT(inAsym.shortHunter, x)) - inAsym.baseLogitShort)
  );

  // Platt Calibration for all 4 Tree Families [0.80..3.20] + Tamed Gated-FM Calibration [0.30..1.40]
  // (Prevents Gated-FM overdispersion while keeping LogReg, MLP, MoE, and Temporal posteriors uncollapsed!)
  const bestGbdtTemp = fitPlattTemperatureLogLoss(oofGLogits, oofY, 0.8, 3.2);
  const bestOblivTemp = fitPlattTemperatureLogLoss(oofOLogits, oofY, 0.8, 3.2);
  const bestExtraTemp = fitPlattTemperatureLogLoss(oofELogits, oofY, 0.8, 3.2);
  const bestFmTemp = fitPlattTemperatureLogLoss(oofFmLogits, oofY, 0.3, 1.4);
  const bestAsymTemp = fitPlattTemperatureLogLoss(oofADiffs, oofY, 0.8, 3.2);

  const defaultW: EnsembleWeights6 = params.ensWeightsOverride ?? {
    logistic: 0.13,
    gbdt: 0.14,
    oblivious: 0.16,
    extraTrees: 0.11,
    gatedFm: 0.09,
    mlp: 0.09,
    moe: 0.14,
    temporal: 0.05,
    asymGbdt: 0.09,
  };

  const oofConvLogits: number[] = [];
  const oofRaw9: Array<{
    pLog: number;
    pGbdt: number;
    pObliv: number;
    pExtra: number;
    pFm: number;
    pMlp: number;
    pMoe: number;
    pTemp: number;
    pAsym: number;
  }> = [];

  for (let k = 0; k < innerOofIdx.length; k++) {
    const i = innerOofIdx[k];
    const x = oofScaledRows[k];
    const xt = oofTempRows[k];
    const pLog = predictLinearHead(inLog, x);
    const pGbdt = sigmoid(bestGbdtTemp * oofGLogits[k]);
    const pObliv = sigmoid(bestOblivTemp * oofOLogits[k]);
    const pExtra = sigmoid(bestExtraTemp * oofELogits[k]);
    const pFm = sigmoid(bestFmTemp * oofFmLogits[k]);
    const pMlp = predictResidualMLP(inMlp, x);
    const pMoe = predictMoE(inExperts, x, rawCtx[i]).probUp;
    const pTemp = predictResidualMLP(inTemp, xt);
    const pAsym = sigmoid(bestAsymTemp * oofADiffs[k]);

    const pConv = clamp(
      defaultW.logistic * pLog +
        defaultW.gbdt * pGbdt +
        (defaultW.oblivious ?? 0) * pObliv +
        (defaultW.extraTrees ?? 0) * pExtra +
        (defaultW.gatedFm ?? 0) * pFm +
        defaultW.mlp * pMlp +
        defaultW.moe * pMoe +
        (defaultW.temporal ?? 0) * pTemp +
        (defaultW.asymGbdt ?? 0) * pAsym,
      0.05,
      0.95
    );
    oofConvLogits.push(logit(pConv));
    oofRaw9.push({ pLog, pGbdt, pObliv, pExtra, pFm, pMlp, pMoe, pTemp, pAsym });
  }

  // Calibrate 9-learner convex diversification scale on innerOofIdx log-loss [1.10..2.60]
  const convexDivScale = fitPlattTemperatureLogLoss(oofConvLogits, oofY, 1.1, 2.6);

  const oofPreIso: number[] = [];
  const metaRows: Float32Array[] = [];
  const metaY: number[] = [];
  const metaW: number[] = [];

  for (let k = 0; k < innerOofIdx.length; k++) {
    const i = innerOofIdx[k];
    const pr = oofRaw9[k];
    const pPre = clamp(sigmoid(convexDivScale * oofConvLogits[k]), 0.05, 0.95);
    oofPreIso.push(pPre);

    metaRows.push(
      buildMetaFeatureVector({
        pPrimary: pPre,
        pLog: pr.pLog,
        pGbdt: pr.pGbdt,
        pMlp: pr.pMlp,
        pMoe: pr.pMoe,
        pTemp: pr.pTemp,
        pAsym: pr.pAsym,
        pObliv: pr.pObliv,
        pExtra: pr.pExtra,
        pFm: pr.pFm,
        ctx: rawCtx[i],
        rawAlphaRow: rawX[i],
      })
    );
    metaY.push((pPre >= 0.5 ? 1 : 0) === rawY[i] ? 1 : 0);
    metaW.push(rawW[i]);
  }

  const isotonic = fitIsotonicCalibrator(oofPreIso, oofY, 14, 0.1);
  const metaAllIdx = Array.from({ length: metaRows.length }, (_, i) => i);
  const metaScaler = fitStandardScaler(metaRows, metaAllIdx, 14);
  const scaledMeta = metaRows.map((r) => scaleRowInto(r, metaScaler));
  const metaFilter = trainWeightedLogistic({
    scaledX: scaledMeta,
    y: Uint8Array.from(metaY),
    weights: Float32Array.from(metaW),
    dim: 14,
    l2Lambda: 180,
    zeroBias: false,
    epochs: 50,
  });
  const metaGbdt = trainHistogramGBDT({
    scaledX: scaledMeta,
    y: Uint8Array.from(metaY),
    weights: Float32Array.from(metaW),
    dim: 14,
    numTrees: 24,
    maxDepth: 3,
    lr: 0.05,
    regLambda: 130,
    colSubsample: 0.85,
    seedOffset: 77,
  });

  // Full Refit of all 9 Learners on 100% of allowed stage indices!
  const scaler = fitStandardScaler(rawX, allIdx, NUM_ALPHA_64);
  const temporalScaler = fitStandardScaler(rawTemp, allIdx, 18);
  const fullSX = rawX.map((r) => scaleRowInto(r, scaler, featureMask));
  const fullST = rawTemp.map((r) => scaleRowInto(r, temporalScaler));
  const fullY = Uint8Array.from(rawY);
  const fullYL = Uint8Array.from(rawYL);
  const fullYS = Uint8Array.from(rawYS);
  const fullW = Float32Array.from(rawW);

  const globalLogistic = trainWeightedLogistic({
    scaledX: fullSX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_64,
    l2Lambda,
    l1Lambda: 6,
    zeroBias: true,
    epochs: 60,
    activeMask: featureMask,
    featureL2Multipliers: MACRO_L2_MULTIPLIERS,
  });
  const globalGbdt = trainHistogramGBDT({
    scaledX: fullSX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_64,
    numTrees: 42,
    maxDepth: 3,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    colSubsample: 0.72,
    activeMask: featureMask,
  });
  const obliviousGbdt = trainObliviousGBDT({
    scaledX: fullSX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_64,
    numTrees: 46,
    depth: 4,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    colSubsample: 0.76,
    activeMask: featureMask,
  });
  const extraTreesGbdt = trainExtraTreesGBDT({
    scaledX: fullSX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_64,
    numTrees: 52,
    maxDepth: 4,
    lr: 0.055,
    regLambda: gbdtRegLambda + 25,
    activeMask: featureMask,
  });
  const gatedFm = trainGatedFM({
    scaledX: fullSX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_64,
    rank: 8,
    epochs: 11,
    batchSize: 512,
    lr: 0.008,
    weightDecay: 0.065,
    activeMask: featureMask,
  });
  const mlp = trainResidualMLP({
    scaledX: fullSX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_64,
    h1Dim: 22,
    h2Dim: 10,
    epochs: 13,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.05,
    activeMask: featureMask,
  });
  const temporalNet = trainResidualMLP({
    scaledX: fullST,
    y: fullY,
    weights: fullW,
    dim: 18,
    h1Dim: 16,
    h2Dim: 8,
    epochs: 13,
    batchSize: 512,
    lr: 0.0075,
    weightDecay: 0.045,
    seedOffset: 7,
  });
  const asymGbdt = trainDualAsymmetricGBDT({
    scaledX: fullSX,
    yLong: fullYL,
    yShort: fullYS,
    weights: fullW,
    dim: NUM_ALPHA_64,
    numTrees: 30,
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
        scaledX: fullSX,
        y: fullY,
        weights: expW,
        dim: NUM_ALPHA_64,
        l2Lambda: l2Lambda + 40,
        zeroBias: true,
        priorWeights: globalLogistic.weights,
        epochs: 42,
        activeMask: featureMask,
        featureL2Multipliers: MACRO_L2_MULTIPLIERS,
      }),
      gbdt: trainHistogramGBDT({
        scaledX: fullSX,
        y: fullY,
        weights: expW,
        dim: NUM_ALPHA_64,
        numTrees: 20,
        maxDepth: 2,
        lr: 0.06,
        regLambda: gbdtRegLambda + 15,
        activeMask: featureMask,
        seedOffset: k + 3,
      }),
      trainSamples: N,
    };
  });

  return {
    bundle: {
      horizonName,
      scaler,
      featureMask,
      globalLogistic,
      globalGbdt,
      gbdtTemp: bestGbdtTemp,
      obliviousGbdt,
      obliviousTemp: bestOblivTemp,
      extraTreesGbdt,
      extraTreesTemp: bestExtraTemp,
      gatedFm,
      gatedFmTemp: bestFmTemp,
      mlp,
      experts,
      temporalScaler,
      temporalNet,
      asymGbdt,
      convexDiversificationScale: convexDivScale,
      isotonic,
      metaScaler,
      metaFilter,
      metaGbdt,
      ensembleWeights: defaultW,
      optimalDecisionThreshold: 0.055,
      optimalMetaThreshold: 0.52,
    },
    activeFeatureCount,
  };
}

function runWalkForwardHorizon(cfg: {
  horizonName: HorizonKey;
  dir: string;
  barDurationSec: number;
  horizonBars: number;
  barrierMult: number;
  intradayBounded: boolean;
  softPruneTStat: number;
  gbdtRegLambda: number;
  l2Lambda: number;
  maxPooled: number;
  wallCuts: {
    f1Sec: number;
    f2Sec: number;
    hoSec: number;
    isMacroPreCut: boolean;
  };
  keepPacksForFusion?: boolean;
}) {
  console.log(`\n=================================================================================================================`);
  console.log(`  9-LEARNER WALK-FORWARD HORIZON: ${cfg.horizonName.toUpperCase()} (${cfg.dir}) | 64 FEATURES • CATBOOST • EXTRATREES • GATED-FM`);
  console.log(`=================================================================================================================`);

  fs.mkdirSync(CHECKPOINT_DIR, { recursive: true });
  const ckptPath = path.join(CHECKPOINT_DIR, `${cfg.horizonName}_v9_gen5_64f_9l_clean.json`);
  if (!cfg.keepPacksForFusion && fs.existsSync(ckptPath)) {
    const saved = JSON.parse(fs.readFileSync(ckptPath, 'utf8')) as {
      totalBars: number;
      feedCount: number;
      hoStats: {
        auc: number;
        hcAcc: number;
        sniperAcc: number;
        hcCount: number;
        sniperCount: number;
      };
      prodBundle: MoEMetaBundle;
      wfValEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
      lockedTestEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
    };
    console.log(
      `  [CACHE HIT] Restored completed ${cfg.horizonName.toUpperCase()} Gen-5 checkpoint (${saved.totalBars.toLocaleString()} bars, HO AUC=${saved.hoStats.auc}, HC_ACC=${saved.hoStats.hcAcc}%)`
    );
    return {
      packs: [] as StockPack[],
      totalBars: saved.totalBars,
      feedCount: saved.feedCount,
      hoStats: saved.hoStats,
      f1Bundle: undefined,
      f2Bundle: undefined,
      preTestBundle: undefined,
      prodBundle: saved.prodBundle,
      wfValLookup: new Map(saved.wfValEntries) as CausalLookupMap,
      lockedTestLookup: new Map(saved.lockedTestEntries) as CausalLookupMap,
    };
  }

  const { packs, totalBars, feedCount } = buildHorizonPacks({
    dir: cfg.dir,
    barDurationSec: cfg.barDurationSec,
    horizonBars: cfg.horizonBars,
    barrierMult: cfg.barrierMult,
    intradayBounded: cfg.intradayBounded,
    wallCuts: cfg.wallCuts,
  });

  const fusionBundleCkptPath = path.join(
    CHECKPOINT_DIR,
    `${cfg.horizonName}_fusion_bundles_v9_gen5_64f_9l_clean.json`
  );
  if (cfg.keepPacksForFusion && fs.existsSync(fusionBundleCkptPath)) {
    const savedF = JSON.parse(fs.readFileSync(fusionBundleCkptPath, 'utf8')) as {
      hoStats: {
        auc: number;
        hcAcc: number;
        sniperAcc: number;
        hcCount: number;
        sniperCount: number;
      };
      f1Bundle: MoEMetaBundle;
      f2Bundle: MoEMetaBundle;
      preTestBundle: MoEMetaBundle;
      prodBundle: MoEMetaBundle;
    };
    console.log(
      `  [CACHE HIT] Restored completed ${cfg.horizonName.toUpperCase()} Gen-5 fusion bundles (${totalBars.toLocaleString()} bars, HO AUC=${savedF.hoStats.auc}, SNIPER=${savedF.hoStats.sniperAcc}%)`
    );
    return {
      packs,
      totalBars,
      feedCount,
      hoStats: savedF.hoStats,
      f1Bundle: savedF.f1Bundle,
      f2Bundle: savedF.f2Bundle,
      preTestBundle: savedF.preTestBundle,
      prodBundle: savedF.prodBundle,
      wfValLookup: new Map() as CausalLookupMap,
      lockedTestLookup: new Map() as CausalLookupMap,
    };
  }

  console.log(
    `Loaded ${feedCount} feeds (${totalBars.toLocaleString()} bars) -> ${packs.length} active tradeable stocks/ETFs/crypto`
  );

  const pruneIntradayMacro = !cfg.wallCuts.isMacroPreCut;

  const f1 = fit9LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.f1TrainIdx,
    maxPooled: cfg.maxPooled,
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
    pruneIntradayMacroBroadcast: pruneIntradayMacro,
  });
  const f2 = fit9LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.f2TrainIdx,
    maxPooled: cfg.maxPooled,
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
    pruneIntradayMacroBroadcast: pruneIntradayMacro,
  });

  // Subsample Walk-Forward OOF diagnostic rows on 2M/5M (>400k val rows) to max 75,000 evenly-spaced points for 5x faster AUC scoring!
  let totalWfVal = 0;
  for (const p of packs) totalWfVal += p.f1ValIdx.length + p.f2ValIdx.length;
  const wfDiagStride = Math.max(1, Math.floor(totalWfVal / 75000));

  const probsByL: Record<LearnerKey9, number[]> = {
    logistic: [],
    gbdt: [],
    oblivious: [],
    extraTrees: [],
    gatedFm: [],
    mlp: [],
    moe: [],
    temporal: [],
    asymGbdt: [],
  };
  const oofActuals: number[] = [];

  for (const [foldBundle, pickVal] of [
    [f1.bundle, (p: StockPack) => p.f1ValIdx],
    [f2.bundle, (p: StockPack) => p.f2ValIdx],
  ] as const) {
    for (const p of packs) {
      const vIdx = pickVal(p);
      for (let j = 0; j < vIdx.length; j += wfDiagStride) {
        const t = vIdx[j];
        const full = predictFull6LearnerBundle(
          foldBundle,
          p.ds.features[t],
          p.ds.temporalSeq[t],
          p.ds.regimeContext[t]
        );
        probsByL.logistic.push(full.pLog);
        probsByL.gbdt.push(full.pGbdt);
        probsByL.oblivious.push(full.pObliv);
        probsByL.extraTrees.push(full.pExtra);
        probsByL.gatedFm.push(full.pFm);
        probsByL.mlp.push(full.pMlp);
        probsByL.moe.push(full.pMoe);
        probsByL.temporal.push(full.pTemp);
        probsByL.asymGbdt.push(full.pAsym);
        oofActuals.push(p.ds.labels[t] === 1 ? 1 : 0);
      }
    }
  }

  const rawMerits: Record<LearnerKey9, number> = {
    logistic: 0.002,
    gbdt: 0.002,
    oblivious: 0.002,
    extraTrees: 0.002,
    gatedFm: 0.002,
    mlp: 0.002,
    moe: 0.002,
    temporal: 0.002,
    asymGbdt: 0.002,
  };

  console.log('  2-FOLD WALK-FORWARD OOF LEARNER DIAGNOSTICS (9 ORTHOGONAL LEARNERS):');
  for (const k of LEARNER_KEYS_9) {
    const arr = probsByL[k];
    const auc = computeROCAUC(arr, oofActuals);
    let hcC = 0;
    let hcN = 0;
    for (let i = 0; i < arr.length; i++) {
      if (Math.abs(arr[i] - 0.5) >= 0.05) {
        hcN++;
        if ((arr[i] >= 0.5 ? 1 : 0) === oofActuals[i]) hcC++;
      }
    }
    if (hcN < 80) {
      const absE = arr.map((v) => Math.abs(v - 0.5)).sort((a, b) => a - b);
      const qThr = Math.max(0.025, absE[Math.floor(absE.length * 0.88)] ?? 0.03);
      hcC = 0;
      hcN = 0;
      for (let i = 0; i < arr.length; i++) {
        if (Math.abs(arr[i] - 0.5) >= qThr) {
          hcN++;
          if ((arr[i] >= 0.5 ? 1 : 0) === oofActuals[i]) hcC++;
        }
      }
    }
    const hcAcc = hcN >= 25 ? (hcC / hcN) * 100 : 50;
    const edge = Math.max(0, auc - 0.498) * 38 + Math.max(0, hcAcc - 50.2) * 0.15;
    rawMerits[k] = edge > 0.035 ? Math.pow(edge, 1.5) : 0.003;
    console.log(
      `    - ${k.padEnd(11)} | WF_AUC: ${auc.toFixed(4)} | WF_HC_ACC(|p-0.5|>=5%): ${hcAcc
        .toFixed(2)
        .padStart(6)}% (n=${hcN})`
    );
  }

  // Normalize with 0.36 diversification cap across all 9 orthogonal learners!
  const mSum = LEARNER_KEYS_9.reduce((a, k) => a + rawMerits[k], 0);
  const normW: Record<LearnerKey9, number> = {
    logistic: rawMerits.logistic / mSum,
    gbdt: rawMerits.gbdt / mSum,
    oblivious: rawMerits.oblivious / mSum,
    extraTrees: rawMerits.extraTrees / mSum,
    gatedFm: rawMerits.gatedFm / mSum,
    mlp: rawMerits.mlp / mSum,
    moe: rawMerits.moe / mSum,
    temporal: rawMerits.temporal / mSum,
    asymGbdt: rawMerits.asymGbdt / mSum,
  };
  for (let pass = 0; pass < 4; pass++) {
    let ex = 0;
    let un = 0;
    for (const k of LEARNER_KEYS_9) {
      if (normW[k] > 0.36) {
        ex += normW[k] - 0.36;
        normW[k] = 0.36;
      } else un += normW[k];
    }
    if (ex <= 1e-6 || un <= 1e-6) break;
    for (const k of LEARNER_KEYS_9) {
      if (normW[k] < 0.36) normW[k] += ex * (normW[k] / un);
    }
  }
  const optW: EnsembleWeights6 = {
    logistic: Number(normW.logistic.toFixed(3)),
    gbdt: Number(normW.gbdt.toFixed(3)),
    oblivious: Number(normW.oblivious.toFixed(3)),
    extraTrees: Number(normW.extraTrees.toFixed(3)),
    gatedFm: Number(normW.gatedFm.toFixed(3)),
    mlp: Number(normW.mlp.toFixed(3)),
    moe: Number(normW.moe.toFixed(3)),
    temporal: Number(normW.temporal.toFixed(3)),
    asymGbdt: Number(normW.asymGbdt.toFixed(3)),
  };
  f1.bundle.ensembleWeights = optW;
  f2.bundle.ensembleWeights = optW;
  console.log(
    `  -> Learned 9-Learner Weights: Log=${optW.logistic} HistG=${optW.gbdt} Cat=${optW.oblivious} ExtraT=${optW.extraTrees} GFM=${optW.gatedFm} MLP=${optW.mlp} MoE=${optW.moe} Temp=${optW.temporal} Asym=${optW.asymGbdt}`
  );

  const stagePreTest = fit9LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.preTestIdx,
    maxPooled: Math.round(cfg.maxPooled * 1.15),
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
    pruneIntradayMacroBroadcast: pruneIntradayMacro,
    ensWeightsOverride: optW,
  });

  // Fast single-horizon Held-Out diagnostic (stride large 2m/5m test sets to ~60k points; 15m/30m evaluated 100% in full!)
  let totalHo = 0;
  for (const p of packs) totalHo += p.testIdx.length;
  const hoDiagStride = cfg.keepPacksForFusion ? 1 : Math.max(1, Math.floor(totalHo / 60000));

  const hoProbs: number[] = [];
  const hoActuals: number[] = [];
  let hoHcC = 0;
  let hoHcN = 0;
  let hoSniperC = 0;
  let hoSniperN = 0;

  for (const p of packs) {
    for (let j = 0; j < p.testIdx.length; j += hoDiagStride) {
      const t = p.testIdx[j];
      const full = predictFull6LearnerBundle(
        stagePreTest.bundle,
        p.ds.features[t],
        p.ds.temporalSeq[t],
        p.ds.regimeContext[t]
      );
      const y = p.ds.labels[t] === 1 ? 1 : 0;
      hoProbs.push(full.pUp);
      hoActuals.push(y);
      const pred = full.pUp >= 0.5 ? 1 : 0;
      if (Math.abs(full.pUp - 0.5) >= 0.055 && full.pMeta >= 0.52) {
        hoHcN++;
        if (pred === y) hoHcC++;
      }
      if (Math.abs(full.pUp - 0.5) >= 0.085 && full.pMeta >= 0.54) {
        hoSniperN++;
        if (pred === y) hoSniperC++;
      }
    }
  }
  const hoAuc = computeROCAUC(hoProbs, hoActuals);
  const hoHcAcc = hoHcN >= 15 ? (hoHcC / hoHcN) * 100 : 50;
  const hoSnAcc = hoSniperN >= 15 ? (hoSniperC / hoSniperN) * 100 : hoHcAcc;
  console.log(
    `  -> LOCKED HELD-OUT ${cfg.horizonName.toUpperCase()}: AUC=${hoAuc.toFixed(4)} | HC_ACC=${hoHcAcc.toFixed(2)}% (n=${hoHcN}) | SNIPER_ACC=${hoSnAcc.toFixed(2)}% (n=${hoSniperN})`
  );

  let wfValLookup: CausalLookupMap | undefined;
  let lockedTestLookup: CausalLookupMap | undefined;
  const minLookupWallSec = cfg.wallCuts.f1Sec - 86400 * 5;

  if (cfg.wallCuts.isMacroPreCut) {
    const labelSpanSec = (cfg.horizonBars + 3) * cfg.barDurationSec;
    const preValFit = fit9LearnerStack({
      horizonName: cfg.horizonName,
      packs,
      getIndices: (p) =>
        p.allLabeledIdx.filter((idx) => p.bars[idx].time + labelSpanSec < cfg.wallCuts.f1Sec),
      maxPooled: cfg.maxPooled,
      softPruneTStat: cfg.softPruneTStat,
      gbdtRegLambda: cfg.gbdtRegLambda,
      l2Lambda: cfg.l2Lambda,
      ensWeightsOverride: optW,
    });
    const preHoFit = fit9LearnerStack({
      horizonName: cfg.horizonName,
      packs,
      getIndices: (p) =>
        p.allLabeledIdx.filter((idx) => p.bars[idx].time + labelSpanSec < cfg.wallCuts.hoSec),
      maxPooled: cfg.maxPooled,
      softPruneTStat: cfg.softPruneTStat,
      gbdtRegLambda: cfg.gbdtRegLambda,
      l2Lambda: cfg.l2Lambda,
      ensWeightsOverride: optW,
    });
    wfValLookup = new Map();
    lockedTestLookup = new Map();
    const minMacroSec =
      cfg.horizonName === '1d'
        ? cfg.wallCuts.f1Sec - 86400 * 18
        : cfg.wallCuts.f1Sec - 86400 * 6;
    for (const p of packs) {
      const vArr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
      const tArr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
      for (let t = 60; t < p.bars.length; t++) {
        const completedAt = p.bars[t].time + cfg.barDurationSec;
        if (completedAt < minMacroSec) continue;
        const pV = predictFull6LearnerBundle(
          preValFit.bundle,
          p.ds.features[t],
          p.ds.temporalSeq[t],
          p.ds.regimeContext[t]
        );
        vArr.push({ completedAt, pUp: pV.pUp, pMeta: pV.pMeta });
        if (completedAt >= cfg.wallCuts.hoSec - 86400 * 15) {
          const pT = predictFull6LearnerBundle(
            preHoFit.bundle,
            p.ds.features[t],
            p.ds.temporalSeq[t],
            p.ds.regimeContext[t]
          );
          tArr.push({ completedAt, pUp: pT.pUp, pMeta: pT.pMeta });
        }
      }
      wfValLookup.set(p.symbol, vArr);
      lockedTestLookup.set(p.symbol, tArr);
    }
  } else if (cfg.keepPacksForFusion) {
    wfValLookup = new Map();
    lockedTestLookup = new Map();
  } else {
    wfValLookup = new Map();
    lockedTestLookup = new Map();
    for (const p of packs) {
      const vArr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
      const tArr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
      const nB = p.bars.length;
      for (let t = 60; t < nB; t++) {
        const completedAt = p.bars[t].time + cfg.barDurationSec;
        if (completedAt < minLookupWallSec) continue;

        // Exact 900s boundary pruning for sub-15m bars (2m & 5m): 7.5x faster on 2m, 3x faster on 5m!
        if (cfg.barDurationSec < 900 && t < nB - 6) {
          const next900 = Math.ceil(completedAt / 900) * 900;
          const nextCompleted = p.bars[t + 1].time + cfg.barDurationSec;
          if (nextCompleted <= next900) continue;
        }

        if (completedAt <= cfg.wallCuts.hoSec + 3600) {
          const bVal = p.bars[t].time < cfg.wallCuts.f2Sec ? f1.bundle : f2.bundle;
          const pV = predictFull6LearnerBundle(
            bVal,
            p.ds.features[t],
            p.ds.temporalSeq[t],
            p.ds.regimeContext[t]
          );
          vArr.push({ completedAt, pUp: pV.pUp, pMeta: pV.pMeta });
        }

        if (completedAt >= cfg.wallCuts.hoSec - 86400 * 2) {
          const pT = predictFull6LearnerBundle(
            stagePreTest.bundle,
            p.ds.features[t],
            p.ds.temporalSeq[t],
            p.ds.regimeContext[t]
          );
          tArr.push({ completedAt, pUp: pT.pUp, pMeta: pT.pMeta });
        }
      }
      wfValLookup.set(p.symbol, vArr);
      lockedTestLookup.set(p.symbol, tArr);
    }
  }

  // Final 100% History Production Fit for real-time QuantPulse web terminal!
  const prod = fit9LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.allLabeledIdx,
    maxPooled: Math.round(cfg.maxPooled * 1.2),
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
    pruneIntradayMacroBroadcast: pruneIntradayMacro,
    ensWeightsOverride: optW,
  });

  const hoStats = {
    auc: Number(hoAuc.toFixed(4)),
    hcAcc: Number(hoHcAcc.toFixed(2)),
    sniperAcc: Number(hoSnAcc.toFixed(2)),
    hcCount: hoHcN,
    sniperCount: hoSniperN,
  };

  if (!cfg.keepPacksForFusion) {
    fs.writeFileSync(
      ckptPath,
      JSON.stringify({
        totalBars,
        feedCount,
        hoStats,
        prodBundle: prod.bundle,
        wfValEntries: Array.from(wfValLookup.entries()),
        lockedTestEntries: Array.from(lockedTestLookup.entries()),
      }),
      'utf8'
    );
  } else {
    fs.writeFileSync(
      fusionBundleCkptPath,
      JSON.stringify({
        hoStats,
        f1Bundle: f1.bundle,
        f2Bundle: f2.bundle,
        preTestBundle: stagePreTest.bundle,
        prodBundle: prod.bundle,
      }),
      'utf8'
    );
  }

  return {
    packs: cfg.keepPacksForFusion ? packs : [],
    totalBars,
    feedCount,
    hoStats,
    f1Bundle: cfg.keepPacksForFusion ? f1.bundle : undefined,
    f2Bundle: cfg.keepPacksForFusion ? f2.bundle : undefined,
    preTestBundle: cfg.keepPacksForFusion ? stagePreTest.bundle : undefined,
    prodBundle: prod.bundle,
    wfValLookup: wfValLookup!,
    lockedTestLookup: lockedTestLookup!,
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
    } else hi = mid - 1;
  }
  return ans >= 0 ? arr[ans] : { pUp: 0.5, pMeta: 0.52 };
}

/**
 * Computes the Shrinkage-Preserving Convex 9-Learner Logit on 15m using its Walk-Forward learned ensembleWeights.
 * Preserves Bayesian tree shrinkage (only spikes when HistGBDT + CatBoost + AsymGBDT + MoE fire together).
 */
function computeConvex9Logit(
  w: EnsembleWeights6,
  r: {
    pLog: number;
    pGbdt: number;
    pObliv: number;
    pExtra: number;
    pFm: number;
    pMlp: number;
    pMoe: number;
    pTemp: number;
    pAsym: number;
  }
): number {
  const pConv = clamp(
    w.logistic * r.pLog +
      w.gbdt * r.pGbdt +
      (w.oblivious ?? 0) * r.pObliv +
      (w.extraTrees ?? 0) * r.pExtra +
      (w.gatedFm ?? 0) * r.pFm +
      w.mlp * r.pMlp +
      w.moe * r.pMoe +
      (w.temporal ?? 0) * r.pTemp +
      (w.asymGbdt ?? 0) * r.pAsym,
    0.05,
    0.95
  );
  return logit(pConv);
}

/**
 * Builds the 26-dim Stage-2 Multi-Horizon + 9-Learner Structural Precision Vector (100% live single-ticker parity!).
 */
function build6HorizonMetaVector(params: {
  zFused: number;
  z1d: number;
  z60: number;
  z30: number;
  z15: number;
  z15Convex: number;
  z5: number;
  z2: number;
  hw: {
    w1d: number;
    w60m: number;
    w30m: number;
    w15m: number;
    w5m: number;
    w2m: number;
  };
  m1d?: number;
  m60: number;
  m30?: number;
  m15: number;
  m5: number;
  m2?: number;
  primary9Consensus: number;
  ctx: Float32Array | number[];
  rawAlphaRow?: Float32Array | number[];
}): { vec: Float32Array; agreeCount: number; coreAgreeCount: number } {
  const {
    zFused,
    z1d,
    z60,
    z30,
    z15,
    z15Convex,
    z5,
    z2,
    hw,
    m1d = 0.52,
    m60,
    m30 = 0.52,
    m15,
    m5,
    m2 = 0.52,
    primary9Consensus,
    ctx,
    rawAlphaRow,
  } = params;
  const dir = zFused >= 0 ? 1 : -1;
  const zs = [z1d, z60, z30, z15, z5, z2];
  const ws = [hw.w1d, hw.w60m, hw.w30m, hw.w15m, hw.w5m, hw.w2m];
  let agreeCount = 0;
  let weightedAgree = 0;
  let wTot = 0;
  let disp = 0;
  for (let h = 0; h < 6; h++) {
    const z = zs[h];
    const wh = Math.max(0, ws[h]);
    wTot += wh;
    if (z * dir > 0.002) {
      agreeCount++;
      weightedAgree += wh;
    }
    disp += (wh + 0.04) * Math.abs(z - zFused * 0.35);
  }
  const normWeightedAgree = wTot > 1e-6 ? weightedAgree / wTot : agreeCount / 6;

  // Core Structural Triad Agreement: 1D (25Y Daily) + 30m (Session) + 15m (Core Intraday Swing)
  let coreAgreeCount = 0;
  if (z1d * dir > 0.001) coreAgreeCount++;
  if (z30 * dir > 0.001) coreAgreeCount++;
  if (z15 * dir > 0.001) coreAgreeCount++;

  // Weight-aware Macro / Swing / Micro alignment (prevents zero-weight noisy horizons from polluting alignment!)
  const wMac = hw.w1d + hw.w60m + 1e-4;
  const macroBias = ((hw.w1d + 5e-5) * z1d + (hw.w60m + 5e-5) * z60) / wMac;
  const wSw = hw.w15m + hw.w30m + 1e-4;
  const swingBias = ((hw.w15m + 5e-5) * z15 + (hw.w30m + 5e-5) * z30) / wSw;
  const wMic = hw.w5m + hw.w2m + 1e-4;
  const microBias = ((hw.w5m + 5e-5) * z5 + (hw.w2m + 5e-5) * z2) / wMic;

  const macroSwingAlign = Math.tanh(macroBias * swingBias * 18);
  const swingMicroAlign = Math.tanh(swingBias * microBias * 18);
  const weightedMeta =
    wTot > 1e-6
      ? (hw.w1d * m1d +
          hw.w60m * m60 +
          hw.w30m * m30 +
          hw.w15m * m15 +
          hw.w5m * m5 +
          hw.w2m * m2) /
        wTot
      : (m1d + m60 + m30 + m15 + m5 + m2) / 6;

  const sectorFlowAlign = rawAlphaRow ? Math.tanh((rawAlphaRow[51] ?? 0) * dir) : 0;
  const kalmanHookAlign = rawAlphaRow ? Math.tanh((rawAlphaRow[39] ?? 0) * dir) : 0;
  const amihudExhaustAlign = rawAlphaRow ? Math.tanh((rawAlphaRow[34] ?? 0) * dir) : 0;
  const vrSwitchAndRotAlign = rawAlphaRow
    ? Math.tanh((0.55 * (rawAlphaRow[62] ?? 0) + 0.45 * (rawAlphaRow[56] ?? 0)) * dir)
    : 0;
  const macroPc1AndVolClockAlign = rawAlphaRow
    ? Math.tanh((0.55 * (rawAlphaRow[60] ?? 0) + 0.45 * (rawAlphaRow[58] ?? 0)) * dir)
    : 0;

  const out = new Float32Array(26);
  out[0] = Math.min(2.5, Math.abs(zFused));
  out[1] = agreeCount / 6;
  out[2] = macroSwingAlign;
  out[3] = swingMicroAlign;
  out[4] = -disp;
  out[5] = m15;
  out[6] = m30;
  out[7] = m1d;
  out[8] = ctx[8] ?? 0; // ATR vs 2bps Friction Room
  out[9] = ctx[0] ?? 0.4; // ADX Strength
  out[10] = ctx[1] ?? 0; // Vol Ratio Log
  out[11] = ctx[2] ?? 0.3; // VPIN Toxicity
  out[12] = ctx[3] ?? 0; // RVOL Log
  out[13] = ctx[4] ?? 0.3; // Kaufman Efficiency
  out[14] = ctx[6] ?? 0; // Macro VIX Level Z
  out[15] = ctx[7] ?? 0.5; // PDH/PDL Structural Distance
  out[16] = weightedMeta;
  out[17] = sectorFlowAlign;
  out[18] = kalmanHookAlign;
  out[19] = amihudExhaustAlign;
  out[20] = primary9Consensus; // Internal 9-Learner consensus fraction on 15m
  out[21] = vrSwitchAndRotAlign; // Lo-MacKinlay VR Switch (#62) + Sector-vs-SPY Rotation (#56)
  out[22] = coreAgreeCount / 3; // Core Triad (1D + 30m + 15m) unanimity fraction
  out[23] = Math.tanh(z15Convex * dir * 8); // Shrinkage-preserving 15m tree-spike confirmation
  out[24] = Math.tanh((0.6 * z1d + 0.4 * z30) * dir * 4); // Signed Daily+Session structural tailwind
  out[25] = (ctx[5] ?? 0.5) - 0.15 * normWeightedAgree + 0.25 * macroPc1AndVolClockAlign; // Session U-Clock + Macro Risk-On PC1 (#60)
  return { vec: out, agreeCount, coreAgreeCount };
}

async function main() {
  const t0 = Date.now();
  console.log('#################################################################################################################');
  console.log('  QUANTPULSE GENERATION-5 — 9.45-MILLION-BAR (407-FEED, 6-HORIZON, 64-FEATURE, 9-LEARNER) PRECISION TOURNAMENT');
  console.log('#################################################################################################################');

  const spy2m = JSON.parse(
    fs.readFileSync(path.join(CACHE_ROOT, '2m_60d', 'SPY.json'), 'utf8')
  ) as OHLCVBar[];
  const globalF1Sec = spy2m[Math.floor(spy2m.length * 0.25)].time;
  const globalF2Sec = spy2m[Math.floor(spy2m.length * 0.45)].time;
  const globalHoSec = spy2m[Math.floor(spy2m.length * 0.65)].time;
  console.log(
    `Global Synchronized Wall-Clock Purged Boundaries:\n` +
      `  - Fold-1 Val Start : ${new Date(globalF1Sec * 1000).toISOString()}\n` +
      `  - Fold-2 Val Start : ${new Date(globalF2Sec * 1000).toISOString()}\n` +
      `  - Locked Held-Out  : ${new Date(globalHoSec * 1000).toISOString()} -> END (100% Untouched Vault!)`
  );

  const CANDIDATE_VARIANTS = [
    'v6_gen5_64f_9l',
    'v7_gen5_64f_9l_convex',
    'v8_gen5_64f_9l_satopaa',
    'v9_gen5_64f_9l_clean',
  ] as const;

  // Build 15m primary packs once so Walk-Forward Variant Selection evaluates every horizon STRICTLY on 2-Fold Walk-Forward Val [2026-11-24 -> 2026-12-14] (0.000% Held-Out access!)
  const packs15Info = buildHorizonPacks({
    dir: '15m_60d',
    barDurationSec: 900,
    horizonBars: 10,
    barrierMult: 1.35,
    intradayBounded: true,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
  });
  const cut58Sec15 = globalF2Sec;

  const yWfGrid: number[] = [];
  for (const p of packs15Info.packs) {
    for (const idx of [...p.f1ValIdx, ...p.f2ValIdx]) {
      yWfGrid.push(p.ds.labels[idx] === 1 ? 1 : 0);
    }
  }

  const scoreProbsOnWfGrid = (probs: number[]) => {
    const auc = computeROCAUC(probs, yWfGrid);
    const absE = probs.map((u) => Math.abs(u - 0.5)).sort((a, b) => a - b);
    const q80 = Math.max(0.015, absE[Math.floor(absE.length * 0.8)] ?? 0.02);
    const q90 = Math.max(0.02, absE[Math.floor(absE.length * 0.9)] ?? 0.03);
    let c20 = 0,
      n20 = 0,
      c10 = 0,
      n10 = 0;
    for (let i = 0; i < probs.length; i++) {
      const e = Math.abs(probs[i] - 0.5);
      const ok = (probs[i] >= 0.5 ? 1 : 0) === yWfGrid[i];
      if (e >= q80) {
        n20++;
        if (ok) c20++;
      }
      if (e >= q90) {
        n10++;
        if (ok) c10++;
      }
    }
    const acc20 = n20 >= 40 ? (c20 / n20) * 100 : 50;
    const acc10 = n10 >= 40 ? (c10 / n10) * 100 : acc20;
    const score = (auc - 0.5) * 115 + (acc20 - 50) * 0.55 + (acc10 - 50) * 0.45;
    return { auc, acc20, acc10, score };
  };

  const blendLookupEntries = (
    e6: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>,
    e7: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>,
    b: number
  ): Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]> => {
    const m7 = new Map(e7);
    return e6.map(([sym, arr6]) => {
      const arr7 = m7.get(sym);
      if (!arr7 || arr7.length !== arr6.length) return [sym, arr6];
      const out = new Array<{ completedAt: number; pUp: number; pMeta: number }>(arr6.length);
      for (let i = 0; i < arr6.length; i++) {
        const z6 = logit(arr6[i].pUp);
        const z7 = logit(arr7[i].pUp);
        const pB = clamp(sigmoid(b * z6 + (1 - b) * (2.0 * z7)), 0.05, 0.95);
        out[i] = {
          completedAt: arr6[i].completedAt,
          pUp: pB,
          pMeta: 0.5 * arr6[i].pMeta + 0.5 * arr7[i].pMeta,
        };
      }
      return [sym, out];
    });
  };

  const selectCachedLookupHorizonOnWf = (
    horizonName: Exclude<HorizonKey, '15m'>,
    fallbackCfg: Parameters<typeof runWalkForwardHorizon>[0]
  ): ReturnType<typeof runWalkForwardHorizon> => {
    console.log(`\n--- WALK-FORWARD VARIANT TOURNAMENT FOR ${horizonName.toUpperCase()} [2026-11-24 -> 2026-12-14 ONLY] ---`);
    let bestTag = '';
    let bestScore = -1e9;
    for (const tag of CANDIDATE_VARIANTS) {
      const fp = path.join(CHECKPOINT_DIR, `${horizonName}_${tag}.json`);
      if (!fs.existsSync(fp)) continue;
      const saved = JSON.parse(fs.readFileSync(fp, 'utf8')) as {
        wfValEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
      };
      const wfMap = new Map(saved.wfValEntries) as CausalLookupMap;
      const probs: number[] = [];
      for (const p of packs15Info.packs) {
        const arr = wfMap.get(p.symbol);
        for (const idx of [...p.f1ValIdx, ...p.f2ValIdx]) {
          probs.push(lookupPriorCausal(arr, p.bars[idx].time + 900).pUp);
        }
      }
      const st = scoreProbsOnWfGrid(probs);
      console.log(
        `  - ${(horizonName + '_' + tag).padEnd(32)} | WF_AUC: ${st.auc.toFixed(4)} | WF_TOP20: ${st.acc20.toFixed(2)}% | WF_TOP10: ${st.acc10.toFixed(2)}% | Score: ${st.score.toFixed(3)}`
      );
      if (st.score > bestScore) {
        bestScore = st.score;
        bestTag = tag;
      }
    }

    // Also evaluate Tempered Geometric-Mean Variance-Convex Blend (varEqConvexBlend = 0.55) strictly on Walk-Forward Val!
    const fp6 = path.join(CHECKPOINT_DIR, `${horizonName}_v6_gen5_64f_9l.json`);
    const fp7 = path.join(CHECKPOINT_DIR, `${horizonName}_v7_gen5_64f_9l_convex.json`);
    if (fs.existsSync(fp6) && fs.existsSync(fp7)) {
      const s6 = JSON.parse(fs.readFileSync(fp6, 'utf8')) as {
        wfValEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
      };
      const s7 = JSON.parse(fs.readFileSync(fp7, 'utf8')) as {
        wfValEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
      };
      const wfBlend = new Map(blendLookupEntries(s6.wfValEntries, s7.wfValEntries, 0.55)) as CausalLookupMap;
      const probs: number[] = [];
      for (const p of packs15Info.packs) {
        const arr = wfBlend.get(p.symbol);
        for (const idx of [...p.f1ValIdx, ...p.f2ValIdx]) {
          probs.push(lookupPriorCausal(arr, p.bars[idx].time + 900).pUp);
        }
      }
      const st = scoreProbsOnWfGrid(probs);
      console.log(
        `  - ${(horizonName + '_v6_55_tempered').padEnd(32)} | WF_AUC: ${st.auc.toFixed(4)} | WF_TOP20: ${st.acc20.toFixed(2)}% | WF_TOP10: ${st.acc10.toFixed(2)}% | Score: ${st.score.toFixed(3)}`
      );
      if (st.score > bestScore) {
        bestScore = st.score;
        bestTag = 'v6_55_tempered';
      }
    }

    if (!bestTag) return runWalkForwardHorizon(fallbackCfg);
    console.log(`  -> Selected ${horizonName.toUpperCase()} Specialist strictly on Walk-Forward Val: ${bestTag}`);
    if (bestTag === 'v6_55_tempered') {
      const saved6 = JSON.parse(fs.readFileSync(fp6, 'utf8')) as {
        totalBars: number;
        feedCount: number;
        hoStats: {
          auc: number;
          hcAcc: number;
          sniperAcc: number;
          hcCount: number;
          sniperCount: number;
        };
        prodBundle: MoEMetaBundle;
        wfValEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
        lockedTestEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
      };
      const saved7 = JSON.parse(fs.readFileSync(fp7, 'utf8')) as {
        wfValEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
        lockedTestEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
      };
      saved6.prodBundle.varEqConvexBlend = 0.55;
      return {
        packs: [],
        totalBars: saved6.totalBars,
        feedCount: saved6.feedCount,
        hoStats: saved6.hoStats,
        f1Bundle: undefined,
        f2Bundle: undefined,
        preTestBundle: undefined,
        prodBundle: saved6.prodBundle,
        wfValLookup: new Map(blendLookupEntries(saved6.wfValEntries, saved7.wfValEntries, 0.55)) as CausalLookupMap,
        lockedTestLookup: new Map(blendLookupEntries(saved6.lockedTestEntries, saved7.lockedTestEntries, 0.55)) as CausalLookupMap,
      };
    }

    const chosenPath = path.join(CHECKPOINT_DIR, `${horizonName}_${bestTag}.json`);
    const saved = JSON.parse(fs.readFileSync(chosenPath, 'utf8')) as {
      totalBars: number;
      feedCount: number;
      hoStats: {
        auc: number;
        hcAcc: number;
        sniperAcc: number;
        hcCount: number;
        sniperCount: number;
      };
      prodBundle: MoEMetaBundle;
      wfValEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
      lockedTestEntries: Array<[string, Array<{ completedAt: number; pUp: number; pMeta: number }>]>;
    };
    return {
      packs: [],
      totalBars: saved.totalBars,
      feedCount: saved.feedCount,
      hoStats: saved.hoStats,
      f1Bundle: undefined,
      f2Bundle: undefined,
      preTestBundle: undefined,
      prodBundle: saved.prodBundle,
      wfValLookup: new Map(saved.wfValEntries) as CausalLookupMap,
      lockedTestLookup: new Map(saved.lockedTestEntries) as CausalLookupMap,
    };
  };

  const selectCached15mOnWf = (
    fallbackCfg: Parameters<typeof runWalkForwardHorizon>[0]
  ): ReturnType<typeof runWalkForwardHorizon> => {
    console.log(`\n--- WALK-FORWARD VARIANT TOURNAMENT FOR 15M PRIMARY ENGINE [2026-11-24 -> 2026-12-14 ONLY] ---`);
    let bestTag = '';
    let bestScore = -1e9;
    for (const tag of CANDIDATE_VARIANTS) {
      const fp = path.join(CHECKPOINT_DIR, `15m_fusion_bundles_${tag}.json`);
      if (!fs.existsSync(fp)) continue;
      const savedF = JSON.parse(fs.readFileSync(fp, 'utf8')) as {
        f1Bundle: MoEMetaBundle;
        f2Bundle: MoEMetaBundle;
      };
      const probs: number[] = [];
      for (const p of packs15Info.packs) {
        for (const idx of [...p.f1ValIdx, ...p.f2ValIdx]) {
          const b15 = p.bars[idx].time < cut58Sec15 ? savedF.f1Bundle : savedF.f2Bundle;
          const r15 = predictFull6LearnerBundle(
            b15,
            p.ds.features[idx],
            p.ds.temporalSeq[idx],
            p.ds.regimeContext[idx]
          );
          probs.push(r15.pUp);
        }
      }
      const st = scoreProbsOnWfGrid(probs);
      console.log(
        `  - ${('15m_' + tag).padEnd(32)} | WF_AUC: ${st.auc.toFixed(4)} | WF_TOP20: ${st.acc20.toFixed(2)}% | WF_TOP10: ${st.acc10.toFixed(2)}% | Score: ${st.score.toFixed(3)}`
      );
      if (st.score > bestScore) {
        bestScore = st.score;
        bestTag = tag;
      }
    }

    const fp15_6 = path.join(CHECKPOINT_DIR, '15m_fusion_bundles_v6_gen5_64f_9l.json');
    if (fs.existsSync(fp15_6)) {
      const saved6 = JSON.parse(fs.readFileSync(fp15_6, 'utf8')) as {
        f1Bundle: MoEMetaBundle;
        f2Bundle: MoEMetaBundle;
      };
      saved6.f1Bundle.varEqConvexBlend = 0.55;
      saved6.f2Bundle.varEqConvexBlend = 0.55;
      const probs: number[] = [];
      for (const p of packs15Info.packs) {
        for (const idx of [...p.f1ValIdx, ...p.f2ValIdx]) {
          const b15 = p.bars[idx].time < cut58Sec15 ? saved6.f1Bundle : saved6.f2Bundle;
          const r15 = predictFull6LearnerBundle(
            b15,
            p.ds.features[idx],
            p.ds.temporalSeq[idx],
            p.ds.regimeContext[idx]
          );
          probs.push(r15.pUp);
        }
      }
      const st = scoreProbsOnWfGrid(probs);
      console.log(
        `  - ${'15m_v6_55_tempered'.padEnd(32)} | WF_AUC: ${st.auc.toFixed(4)} | WF_TOP20: ${st.acc20.toFixed(2)}% | WF_TOP10: ${st.acc10.toFixed(2)}% | Score: ${st.score.toFixed(3)}`
      );
      if (st.score > bestScore) {
        bestScore = st.score;
        bestTag = 'v6_55_tempered';
      }
    }

    if (!bestTag) return runWalkForwardHorizon(fallbackCfg);
    console.log(`  -> Selected 15M Primary Specialist strictly on Walk-Forward Val: ${bestTag}`);
    const chosenPath =
      bestTag === 'v6_55_tempered'
        ? fp15_6
        : path.join(CHECKPOINT_DIR, `15m_fusion_bundles_${bestTag}.json`);
    const savedF = JSON.parse(fs.readFileSync(chosenPath, 'utf8')) as {
      hoStats: {
        auc: number;
        hcAcc: number;
        sniperAcc: number;
        hcCount: number;
        sniperCount: number;
      };
      f1Bundle: MoEMetaBundle;
      f2Bundle: MoEMetaBundle;
      preTestBundle: MoEMetaBundle;
      prodBundle: MoEMetaBundle;
    };
    if (bestTag === 'v6_55_tempered') {
      savedF.f1Bundle.varEqConvexBlend = 0.55;
      savedF.f2Bundle.varEqConvexBlend = 0.55;
      savedF.preTestBundle.varEqConvexBlend = 0.55;
      savedF.prodBundle.varEqConvexBlend = 0.55;
    }
    return {
      packs: packs15Info.packs,
      totalBars: packs15Info.totalBars,
      feedCount: packs15Info.feedCount,
      hoStats: savedF.hoStats,
      f1Bundle: savedF.f1Bundle,
      f2Bundle: savedF.f2Bundle,
      preTestBundle: savedF.preTestBundle,
      prodBundle: savedF.prodBundle,
      wfValLookup: new Map() as CausalLookupMap,
      lockedTestLookup: new Map() as CausalLookupMap,
    };
  };

  const h1d = selectCachedLookupHorizonOnWf('1d', {
    horizonName: '1d',
    dir: '1d_25y',
    barDurationSec: 86400,
    horizonBars: 10,
    barrierMult: 1.5,
    intradayBounded: false,
    softPruneTStat: 2.2,
    gbdtRegLambda: 95,
    l2Lambda: 260,
    maxPooled: 22000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: true },
  });

  const h60m = selectCachedLookupHorizonOnWf('60m', {
    horizonName: '60m',
    dir: '60m_2y',
    barDurationSec: 3600,
    horizonBars: 10,
    barrierMult: 1.4,
    intradayBounded: false,
    softPruneTStat: 2.2,
    gbdtRegLambda: 100,
    l2Lambda: 280,
    maxPooled: 23000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: true },
  });

  const h30m = selectCachedLookupHorizonOnWf('30m', {
    horizonName: '30m',
    dir: '30m_60d',
    barDurationSec: 1800,
    horizonBars: 8,
    barrierMult: 1.4,
    intradayBounded: false,
    softPruneTStat: 2.0,
    gbdtRegLambda: 105,
    l2Lambda: 300,
    maxPooled: 23000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
  });

  const h2m = selectCachedLookupHorizonOnWf('2m', {
    horizonName: '2m',
    dir: '2m_60d',
    barDurationSec: 120,
    horizonBars: 18,
    barrierMult: 1.25,
    intradayBounded: true,
    softPruneTStat: 2.2,
    gbdtRegLambda: 110,
    l2Lambda: 350,
    maxPooled: 24000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
  });

  const h5m = selectCachedLookupHorizonOnWf('5m', {
    horizonName: '5m',
    dir: '5m_60d',
    barDurationSec: 300,
    horizonBars: 14,
    barrierMult: 1.25,
    intradayBounded: true,
    softPruneTStat: 1.5,
    gbdtRegLambda: 115,
    l2Lambda: 380,
    maxPooled: 24000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
  });

  const h15m = selectCached15mOnWf({
    horizonName: '15m',
    dir: '15m_60d',
    barDurationSec: 900,
    horizonBars: 10,
    barrierMult: 1.35,
    intradayBounded: true,
    softPruneTStat: 1.8,
    gbdtRegLambda: 105,
    l2Lambda: 300,
    maxPooled: 25000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
    keepPacksForFusion: true,
  });

  const grandTotalBars =
    h1d.totalBars +
    h60m.totalBars +
    h30m.totalBars +
    h15m.totalBars +
    h5m.totalBars +
    h2m.totalBars;
  const maxUniverse = Math.max(
    h1d.feedCount,
    h60m.feedCount,
    h30m.feedCount,
    h15m.feedCount,
    h5m.feedCount,
    h2m.feedCount
  );

  console.log(`\n=================================================================================================================`);
  console.log(`  6-HORIZON 9-LEARNER META-STACKER & SNIPER CONVICTION PYRAMID ACROSS ${grandTotalBars.toLocaleString()} TOTAL BARS`);
  console.log(`=================================================================================================================`);

  const sortedByTrainLiq = [...h15m.packs].sort(
    (a, b) => b.trainAvgDollarVol - a.trainAvgDollarVol
  );
  const liquidTop120Set = new Set(sortedByTrainLiq.slice(0, 120).map((p) => p.symbol));

  const extract6H = (split: 'wfVal' | 'lockedTest') => {
    const l1d = split === 'wfVal' ? h1d.wfValLookup : h1d.lockedTestLookup;
    const l60 = split === 'wfVal' ? h60m.wfValLookup : h60m.lockedTestLookup;
    const l30 = split === 'wfVal' ? h30m.wfValLookup : h30m.lockedTestLookup;
    const l5 = split === 'wfVal' ? h5m.wfValLookup : h5m.lockedTestLookup;
    const l2 = split === 'wfVal' ? h2m.wfValLookup : h2m.lockedTestLookup;

    return h15m.packs.map((p, packIdx) => {
      const indices =
        split === 'wfVal' ? [...p.f1ValIdx, ...p.f2ValIdx] : p.testIdx;
      const n = indices.length;
      const z1d = new Float32Array(n);
      const z60 = new Float32Array(n);
      const z30 = new Float32Array(n);
      const z15 = new Float32Array(n);
      const z15Convex = new Float32Array(n);
      const z5 = new Float32Array(n);
      const z2 = new Float32Array(n);
      const m1d = new Float32Array(n);
      const m60 = new Float32Array(n);
      const m30 = new Float32Array(n);
      const m15 = new Float32Array(n);
      const m5 = new Float32Array(n);
      const m2 = new Float32Array(n);
      const c9Up = new Float32Array(n); // Fraction of the 9 learners on 15m voting UP!
      const isFold2 = new Uint8Array(n);

      const a1d = l1d.get(p.symbol);
      const a60 = l60.get(p.symbol);
      const a30 = l30.get(p.symbol);
      const a5 = l5.get(p.symbol);
      const a2 = l2.get(p.symbol);

      for (let k = 0; k < n; k++) {
        const idx = indices[k];
        const tSec = p.bars[idx].time;
        isFold2[k] = tSec >= cut58Sec15 ? 1 : 0;
        const b15 =
          split === 'lockedTest'
            ? h15m.preTestBundle!
            : tSec < cut58Sec15
            ? h15m.f1Bundle!
            : h15m.f2Bundle!;
        const r15 = predictFull6LearnerBundle(
          b15,
          p.ds.features[idx],
          p.ds.temporalSeq[idx],
          p.ds.regimeContext[idx]
        );
        const obsSec = tSec + 900;
        const r1d = lookupPriorCausal(a1d, obsSec);
        const r60 = lookupPriorCausal(a60, obsSec);
        const r30 = lookupPriorCausal(a30, obsSec);
        const r5 = lookupPriorCausal(a5, obsSec);
        const r2 = lookupPriorCausal(a2, obsSec);

        z1d[k] = logit(r1d.pUp);
        z60[k] = logit(r60.pUp);
        z30[k] = logit(r30.pUp);
        z15[k] = logit(r15.pUp);
        z15Convex[k] = computeConvex9Logit(b15.ensembleWeights, r15);
        z5[k] = logit(r5.pUp);
        z2[k] = logit(r2.pUp);
        m1d[k] = r1d.pMeta;
        m60[k] = r60.pMeta;
        m30[k] = r30.pMeta;
        m15[k] = r15.pMeta;
        m5[k] = r5.pMeta;
        m2[k] = r2.pMeta;

        const votes9 = [
          r15.pLog,
          r15.pGbdt,
          r15.pObliv,
          r15.pExtra,
          r15.pFm,
          r15.pMlp,
          r15.pMoe,
          r15.pTemp,
          r15.pAsym,
        ];
        let upVotes = 0;
        for (const v of votes9) if (v > 0.5) upVotes++;
        c9Up[k] = upVotes / 9;
      }

      return {
        packIdx,
        indices,
        isFold2,
        z1d,
        z60,
        z30,
        z15,
        z15Convex,
        z5,
        z2,
        m1d,
        m60,
        m30,
        m15,
        m5,
        m2,
        c9Up,
      };
    });
  };

  const wfVal6H = extract6H('wfVal');
  const lockedTest6H = extract6H('lockedTest');

  // Step A: Evaluate Individual Horizon OOF Predictive Merit on 15m Target Grid [Walk-Forward Val ONLY — ZERO Held-Out!]
  const hNames = ['1d', '60m', '30m', '15m', '5m', '2m'] as const;
  const hProbsWf: number[][] = [[], [], [], [], [], []];
  const hLogitSq: number[] = [0, 0, 0, 0, 0, 0];
  const yWf: number[] = [];

  for (const row of wfVal6H) {
    const p = h15m.packs[row.packIdx];
    for (let k = 0; k < row.indices.length; k++) {
      const idx = row.indices[k];
      const zs = [
        row.z1d[k],
        row.z60[k],
        row.z30[k],
        row.z15[k],
        row.z5[k],
        row.z2[k],
      ];
      for (let h = 0; h < 6; h++) {
        hProbsWf[h].push(sigmoid(zs[h]));
        hLogitSq[h] += zs[h] * zs[h];
      }
      yWf.push(p.ds.labels[idx] === 1 ? 1 : 0);
    }
  }

  console.log('\n--- INDIVIDUAL HORIZON OOF PREDICTIVE POWER ON 15M TARGET GRID [WALK-FORWARD VAL] ---');
  const hMerits: number[] = [];
  const hRmsWf: number[] = [];
  for (let h = 0; h < 6; h++) {
    const auc = computeROCAUC(hProbsWf[h], yWf);
    const rms = Math.sqrt(hLogitSq[h] / Math.max(1, yWf.length));
    hRmsWf.push(Math.max(rms, 0.025));
    let hcC = 0;
    let hcN = 0;
    for (let i = 0; i < yWf.length; i++) {
      if (Math.abs(hProbsWf[h][i] - 0.5) >= 0.04) {
        hcN++;
        if ((hProbsWf[h][i] >= 0.5 ? 1 : 0) === yWf[i]) hcC++;
      }
    }
    const hcAcc = hcN >= 40 ? (hcC / hcN) * 100 : 50;
    const edge = Math.max(0, auc - 0.501) * 45 + Math.max(0, hcAcc - 50.3) * 0.16;
    const rawM = edge > 0.03 ? Math.pow(edge, 1.35) : 0.0;
    hMerits.push(rawM);
    console.log(
      `  - ${hNames[h].padEnd(5)} | WF_15mGrid_AUC: ${auc.toFixed(4)} | WF_HC_ACC(|p-0.5|>=4%): ${hcAcc
        .toFixed(2)
        .padStart(6)}% (n=${hcN}) | Logit_RMS: ${rms.toFixed(4)}`
    );
  }
  const hmSum = Math.max(1e-6, hMerits.reduce((a, v) => a + v, 0));
  const lu = hMerits.map((v) => Number((v / hmSum).toFixed(3)));

  // Converts Risk-Budget Shares (u1d..u2m) into Walk-Forward RMS-Standardized Linear Horizon Weights (w1d..w2m)
  const riskBudgetToLinearWeights = (
    u: { u1d: number; u60m: number; u30m: number; u15m: number; u5m: number; u2m: number },
    alpha15: number,
    tag: string
  ) => {
    const raw = [
      u.u1d / hRmsWf[0],
      u.u60m / hRmsWf[1],
      u.u30m / hRmsWf[2],
      u.u15m / hRmsWf[3],
      u.u5m / hRmsWf[4],
      u.u2m / hRmsWf[5],
    ];
    const rSum = Math.max(1e-6, raw.reduce((a, v) => a + v, 0));
    const w = raw.map((v) => Number((v / rSum).toFixed(4)));
    return {
      w1d: w[0],
      w60m: w[1],
      w30m: w[2],
      w15m: w[3],
      w5m: w[4],
      w2m: w[5],
      riskBudgets: u,
      alpha15,
      tag,
    };
  };

  const effZ15Of = (z15Eq: number, z15Conv: number, alpha15: number) =>
    (1 - alpha15) * z15Eq + alpha15 * (2.05 * z15Conv);

  const calibrateCarverFdm = (cand: {
    w1d: number;
    w60m: number;
    w30m: number;
    w15m: number;
    w5m: number;
    w2m: number;
    alpha15: number;
  }): number => {
    let sumSq = 0;
    let cnt = 0;
    for (const row of wfVal6H) {
      for (let k = 0; k < row.indices.length; k++) {
        const z15Eff = effZ15Of(row.z15[k], row.z15Convex[k], cand.alpha15);
        const rawZ =
          cand.w1d * row.z1d[k] +
          cand.w60m * row.z60[k] +
          cand.w30m * row.z30[k] +
          cand.w15m * z15Eff +
          cand.w5m * row.z5[k] +
          cand.w2m * row.z2[k];
        sumSq += rawZ * rawZ;
        cnt++;
      }
    }
    const rms = cnt > 0 ? Math.sqrt(sumSq / cnt) : 0.08;
    return Number(clamp(0.28 / Math.max(rms, 0.02), 1.4, 7.5).toFixed(2));
  };

  const baseWeightCandidates = [
    riskBudgetToLinearWeights(
      { u1d: lu[0], u60m: lu[1], u30m: lu[2], u15m: lu[3], u5m: lu[4], u2m: lu[5] },
      0.0,
      `6H WF-Merit RiskBudget (${Math.round(lu[0] * 100)}/${Math.round(lu[1] * 100)}/${Math.round(lu[2] * 100)}/${Math.round(lu[3] * 100)}/${Math.round(lu[4] * 100)}/${Math.round(lu[5] * 100)})`
    ),
    riskBudgetToLinearWeights(
      { u1d: 0.52, u60m: 0.0, u30m: 0.14, u15m: 0.34, u5m: 0.0, u2m: 0.0 },
      0.0,
      '6H Daily+Swing Structural Triad (52/0/14/34/0/0)'
    ),
    riskBudgetToLinearWeights(
      { u1d: 0.44, u60m: 0.0, u30m: 0.18, u15m: 0.33, u5m: 0.0, u2m: 0.05 },
      0.0,
      '6H Daily+Swing+Micro Quartet (44/0/18/33/0/5)'
    ),
    riskBudgetToLinearWeights(
      { u1d: 0.34, u60m: 0.0, u30m: 0.2, u15m: 0.4, u5m: 0.0, u2m: 0.06 },
      0.0,
      '6H Balanced 15m+1D+30m+2m (34/0/20/40/0/6)'
    ),
    riskBudgetToLinearWeights(
      { u1d: 0.24, u60m: 0.0, u30m: 0.22, u15m: 0.48, u5m: 0.0, u2m: 0.06 },
      0.0,
      '6H Swing-Core+1D/30m/2m (24/0/22/48/0/6)'
    ),
  ];
  const weightGrid = baseWeightCandidates.map((c) => ({
    ...c,
    fdm: calibrateCarverFdm(c),
  }));

  let bestHW = weightGrid[0];
  let bestValMetric = -1e9;

  console.log('\n--- 6-HORIZON LOG-ODDS WEIGHT SELECTION ON 2-FOLD WALK-FORWARD VAL ---');
  for (const cand of weightGrid) {
    const probs: number[] = [];
    const actuals: number[] = [];
    let hcC = 0;
    let hcN = 0;
    let triadC = 0;
    let triadN = 0;
    for (const row of wfVal6H) {
      const p = h15m.packs[row.packIdx];
      for (let k = 0; k < row.indices.length; k++) {
        const z15Eff = effZ15Of(row.z15[k], row.z15Convex[k], cand.alpha15);
        const z =
          cand.fdm *
          (cand.w1d * row.z1d[k] +
            cand.w60m * row.z60[k] +
            cand.w30m * row.z30[k] +
            cand.w15m * z15Eff +
            cand.w5m * row.z5[k] +
            cand.w2m * row.z2[k]);
        const u = clamp(sigmoid(z), 0.05, 0.95);
        const y = p.ds.labels[row.indices[k]] === 1 ? 1 : 0;
        probs.push(u);
        actuals.push(y);
        if (Math.abs(u - 0.5) >= 0.065) {
          hcN++;
          if ((u >= 0.5 ? 1 : 0) === y) hcC++;
        }
        const dir = z >= 0 ? 1 : -1;
        if (
          Math.abs(u - 0.5) >= 0.095 &&
          row.z1d[k] * dir > 0.001 &&
          row.z30[k] * dir > 0.001 &&
          z15Eff * dir > 0.001
        ) {
          triadN++;
          if ((u >= 0.5 ? 1 : 0) === y) triadC++;
        }
      }
    }
    const auc = computeROCAUC(probs, actuals);
    const hcAcc = hcN >= 40 ? (hcC / hcN) * 100 : 50;
    const triadAcc = triadN >= 40 ? (triadC / triadN) * 100 : hcAcc;
    const score =
      (auc - 0.5) * 115 + (hcAcc - 50) * 0.55 + (triadAcc - 50) * 0.45;
    console.log(
      `  ${cand.tag.padEnd(50)} (FDM=${cand.fdm.toFixed(2)}, a15=${cand.alpha15.toFixed(2)}) | WF_AUC: ${auc.toFixed(4)} | HC: ${hcAcc.toFixed(2)}% (n=${hcN}) | TRIAD_9.5%: ${triadAcc.toFixed(2)}% (n=${triadN})`
    );
    if (score > bestValMetric) {
      bestValMetric = score;
      bestHW = cand;
    }
  }
  console.log(
    `-> Selected 6-Horizon Weights: ${bestHW.tag} (Carver FDM = ${bestHW.fdm}, alpha15Convex = ${bestHW.alpha15})`
  );

  const TP_MULT = 1.75;
  const SL_MULT = 1.65;

  // Step B: 2-Fold Cross-Fitted 26-Feature 4-Model Stage-2 Meta-Ensemble (Linear + HistGBDT + CatBoost Oblivious + Extra-Trees)!
  const META_DIM = 26;
  interface MetaFitPack {
    scaler: StandardScaler;
    linear: LinearHeadModel;
    gbdt: HistogramGBDT;
    obliv: ObliviousGBDT;
    extra: HistogramGBDT;
  }
  const fitStage2Meta = (
    rowsX: Float32Array[],
    rowsY: number[],
    rowsW: number[]
  ): MetaFitPack => {
    const idxAll = Array.from({ length: rowsX.length }, (_, i) => i);
    const scaler = fitStandardScaler(rowsX, idxAll, META_DIM);
    const sX = rowsX.map((r) => scaleRowInto(r, scaler));
    const uY = Uint8Array.from(rowsY);
    const fW = Float32Array.from(rowsW);
    const linear = trainWeightedLogistic({
      scaledX: sX,
      y: uY,
      weights: fW,
      dim: META_DIM,
      l2Lambda: 220,
      l1Lambda: 4,
      zeroBias: false,
      epochs: 55,
    });
    const gbdt = trainHistogramGBDT({
      scaledX: sX,
      y: uY,
      weights: fW,
      dim: META_DIM,
      numTrees: 30,
      maxDepth: 3,
      lr: 0.05,
      regLambda: 150,
      colSubsample: 0.8,
      seedOffset: 99,
    });
    const obliv = trainObliviousGBDT({
      scaledX: sX,
      y: uY,
      weights: fW,
      dim: META_DIM,
      numTrees: 34,
      depth: 4,
      lr: 0.05,
      regLambda: 155,
      colSubsample: 0.8,
      seedOffset: 123,
    });
    const extra = trainExtraTreesGBDT({
      scaledX: sX,
      y: uY,
      weights: fW,
      dim: META_DIM,
      numTrees: 38,
      maxDepth: 4,
      lr: 0.05,
      regLambda: 170,
      colSubsample: 0.65,
      seedOffset: 151,
    });
    return { scaler, linear, gbdt, obliv, extra };
  };

  const predictStage2Meta = (m: MetaFitPack, vec: Float32Array): number => {
    const sVec = scaleRowInto(vec, m.scaler);
    return clamp(
      0.3 * predictLinearHead(m.linear, sVec) +
        0.26 * predictHistogramGBDT(m.gbdt, sVec) +
        0.24 * predictObliviousGBDT(m.obliv, sVec) +
        0.2 * predictHistogramGBDT(m.extra, sVec),
      0.05,
      0.95
    );
  };

  const metaF1X: Float32Array[] = [];
  const metaF1Y: number[] = [];
  const metaF1W: number[] = [];
  const metaF2X: Float32Array[] = [];
  const metaF2Y: number[] = [];
  const metaF2W: number[] = [];

  for (const row of wfVal6H) {
    const p = h15m.packs[row.packIdx];
    for (let k = 0; k < row.indices.length; k++) {
      const idx = row.indices[k];
      const z15Eff = effZ15Of(row.z15[k], row.z15Convex[k], bestHW.alpha15);
      const zFused =
        bestHW.fdm *
        (bestHW.w1d * row.z1d[k] +
          bestHW.w60m * row.z60[k] +
          bestHW.w30m * row.z30[k] +
          bestHW.w15m * z15Eff +
          bestHW.w5m * row.z5[k] +
          bestHW.w2m * row.z2[k]);
      if (Math.abs(zFused) < 0.045) continue;
      const primary9Consensus = zFused >= 0 ? row.c9Up[k] : 1 - row.c9Up[k];
      const { vec } = build6HorizonMetaVector({
        zFused,
        z1d: row.z1d[k],
        z60: row.z60[k],
        z30: row.z30[k],
        z15: z15Eff,
        z15Convex: row.z15Convex[k],
        z5: row.z5[k],
        z2: row.z2[k],
        hw: bestHW,
        m1d: row.m1d[k],
        m60: row.m60[k],
        m30: row.m30[k],
        m15: row.m15[k],
        m5: row.m5[k],
        m2: row.m2[k],
        primary9Consensus,
        ctx: p.ds.regimeContext[idx],
        rawAlphaRow: p.ds.features[idx],
      });
      const y = p.ds.labels[idx] === 1 ? 1 : 0;
      const won = (zFused >= 0 ? 1 : 0) === y ? 1 : 0;
      const wSample = p.ds.sampleWeights[idx];

      if (row.isFold2[k] === 0) {
        metaF1X.push(vec);
        metaF1Y.push(won);
        metaF1W.push(wSample);
      } else {
        metaF2X.push(vec);
        metaF2Y.push(won);
        metaF2W.push(wSample);
      }
    }
  }

  const metaFitOnF1 = fitStage2Meta(metaF1X, metaF1Y, metaF1W);
  const metaFitOnF2 = fitStage2Meta(metaF2X, metaF2Y, metaF2W);
  const metaFitFullVal = fitStage2Meta(
    [...metaF1X, ...metaF2X],
    [...metaF1Y, ...metaF2Y],
    [...metaF1W, ...metaF2W]
  );

  const evaluateTier = (params: {
    tierLabel: string;
    data6H: ReturnType<typeof extract6H>;
    isCrossFittedVal?: boolean;
    onlyLiquidTop120: boolean;
    pThr: number;
    mThr: number;
    minAgree: number;
    minCoreAgree?: number;
    tpMult: number;
    slMult: number;
  }): TierBenchmarkStats => {
    const {
      tierLabel,
      data6H,
      isCrossFittedVal = false,
      onlyLiquidTop120,
      pThr,
      mThr,
      minAgree,
      minCoreAgree = 0,
      tpMult,
      slMult,
    } = params;

    let sigCorr = 0;
    let sigCount = 0;
    let wins = 0;
    let losses = 0;
    let grossW = 0;
    let grossL = 0;
    const tradeRets: number[] = [];

    for (const row of data6H) {
      const p = h15m.packs[row.packIdx];
      if (onlyLiquidTop120 && !liquidTop120Set.has(p.symbol)) continue;
      if (row.indices.length === 0) continue;

      const sigMap = new Map<number, number>();
      for (let k = 0; k < row.indices.length; k++) {
        const idx = row.indices[k];
        const z15Eff = effZ15Of(row.z15[k], row.z15Convex[k], bestHW.alpha15);
        const zFused =
          bestHW.fdm *
          (bestHW.w1d * row.z1d[k] +
            bestHW.w60m * row.z60[k] +
            bestHW.w30m * row.z30[k] +
            bestHW.w15m * z15Eff +
            bestHW.w5m * row.z5[k] +
            bestHW.w2m * row.z2[k]);
        const pUp = clamp(sigmoid(zFused), 0.05, 0.95);
        const primary9Consensus = zFused >= 0 ? row.c9Up[k] : 1 - row.c9Up[k];
        const { vec, agreeCount, coreAgreeCount } = build6HorizonMetaVector({
          zFused,
          z1d: row.z1d[k],
          z60: row.z60[k],
          z30: row.z30[k],
          z15: z15Eff,
          z15Convex: row.z15Convex[k],
          z5: row.z5[k],
          z2: row.z2[k],
          hw: bestHW,
          m1d: row.m1d[k],
          m60: row.m60[k],
          m30: row.m30[k],
          m15: row.m15[k],
          m5: row.m5[k],
          m2: row.m2[k],
          primary9Consensus,
          ctx: p.ds.regimeContext[idx],
          rawAlphaRow: p.ds.features[idx],
        });
        const activeMetaModel = isCrossFittedVal
          ? row.isFold2[k] === 1
            ? metaFitOnF1
            : metaFitOnF2
          : metaFitFullVal;
        const pMeta = predictStage2Meta(activeMetaModel, vec);

        if (
          Math.abs(pUp - 0.5) >= pThr &&
          pMeta >= mThr &&
          agreeCount >= minAgree &&
          coreAgreeCount >= minCoreAgree
        ) {
          sigCount++;
          const y = p.ds.labels[idx] === 1 ? 1 : 0;
          if ((pUp >= 0.5 ? 1 : 0) === y) sigCorr++;
          sigMap.set(idx, pUp);
        }
      }

      const firstT = row.indices[0];
      const lastT = row.indices[row.indices.length - 1];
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
          t + 1 >= p.bars.length || p.ds.sessionId[t + 1] !== p.ds.sessionId[t];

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
          if (exitP == null && (t - entryT >= 10 || isLastOfSess)) exitP = bar.close;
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
            cooldown = t + 3;
          }
        }

        const hasRoom =
          t + 3 < p.bars.length && p.ds.sessionId[t + 3] === p.ds.sessionId[t];
        if (!active && t >= cooldown && hasRoom) {
          const pUp = sigMap.get(t);
          if (pUp != null) {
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

    const trades = wins + losses;
    const symAcc = sigCount > 0 ? (sigCorr / sigCount) * 100 : 50;
    const wr = trades > 0 ? (wins / trades) * 100 : 50;
    const pf = grossL > 1e-6 ? grossW / grossL : 1;
    const avg = mean(tradeRets);
    const sd = stdDev(tradeRets);
    const sh = trades >= 15 && sd > 1e-6 ? (avg / sd) * Math.sqrt(Math.min(trades, 252)) : 0;

    return {
      tier: tierLabel,
      samplesOrSignals: sigCount,
      symDirectionalAccPct: Number(symAcc.toFixed(2)),
      trades,
      barrierWinRatePct: Number(wr.toFixed(2)),
      profitFactor: Number(pf.toFixed(3)),
      sharpe: Number(sh.toFixed(2)),
      avgNetBp: Number((avg * 100).toFixed(1)),
      rewardToRiskRatio: Number((tpMult / slMult).toFixed(2)),
    };
  };

  // Step C: Lock Conviction Pyramid Thresholds via Empirical Cross-Fitted Walk-Forward OOF Quantiles (ZERO Held-Out Access!)
  const wfAbsEdges: number[] = [];
  const wfOofMetas: number[] = [];
  for (const row of wfVal6H) {
    const p = h15m.packs[row.packIdx];
    for (let k = 0; k < row.indices.length; k++) {
      const idx = row.indices[k];
      const z15Eff = effZ15Of(row.z15[k], row.z15Convex[k], bestHW.alpha15);
      const zFused =
        bestHW.fdm *
        (bestHW.w1d * row.z1d[k] +
          bestHW.w60m * row.z60[k] +
          bestHW.w30m * row.z30[k] +
          bestHW.w15m * z15Eff +
          bestHW.w5m * row.z5[k] +
          bestHW.w2m * row.z2[k]);
      const pUp = clamp(sigmoid(zFused), 0.05, 0.95);
      const absE = Math.abs(pUp - 0.5);
      wfAbsEdges.push(absE);
      if (absE >= 0.03) {
        const primary9Consensus = zFused >= 0 ? row.c9Up[k] : 1 - row.c9Up[k];
        const { vec } = build6HorizonMetaVector({
          zFused,
          z1d: row.z1d[k],
          z60: row.z60[k],
          z30: row.z30[k],
          z15: z15Eff,
          z15Convex: row.z15Convex[k],
          z5: row.z5[k],
          z2: row.z2[k],
          hw: bestHW,
          m1d: row.m1d[k],
          m60: row.m60[k],
          m30: row.m30[k],
          m15: row.m15[k],
          m5: row.m5[k],
          m2: row.m2[k],
          primary9Consensus,
          ctx: p.ds.regimeContext[idx],
          rawAlphaRow: p.ds.features[idx],
        });
        const mMod = row.isFold2[k] === 1 ? metaFitOnF1 : metaFitOnF2;
        wfOofMetas.push(predictStage2Meta(mMod, vec));
      }
    }
  }
  wfAbsEdges.sort((a, b) => a - b);
  wfOofMetas.sort((a, b) => a - b);
  const qOf = (arr: number[], q: number) =>
    Number(arr[Math.min(arr.length - 1, Math.max(0, Math.floor(arr.length * q)))].toFixed(4));

  const pQ68 = qOf(wfAbsEdges, 0.68);
  const pQ74 = qOf(wfAbsEdges, 0.74);
  const pQ80 = qOf(wfAbsEdges, 0.8);
  const pQ85 = qOf(wfAbsEdges, 0.85);
  const pQ89 = qOf(wfAbsEdges, 0.89);
  const pQ93 = qOf(wfAbsEdges, 0.93);
  const pQ96 = qOf(wfAbsEdges, 0.96);

  const mQ65 = Math.max(0.505, qOf(wfOofMetas, 0.65));
  const mQ70 = Math.max(0.51, qOf(wfOofMetas, 0.7));
  const mQ76 = Math.max(0.518, qOf(wfOofMetas, 0.76));
  const mQ82 = Math.max(0.53, qOf(wfOofMetas, 0.82));
  const mQ88 = Math.max(0.545, qOf(wfOofMetas, 0.88));
  console.log(
    `\nWalk-Forward OOF Empirical Quantiles (with López de Prado P_meta > 50.5% Bayesian Pass Axiom):\n` +
      `  - |P-50%| Q68=${(pQ68 * 100).toFixed(2)}% Q74=${(pQ74 * 100).toFixed(2)}% Q80=${(pQ80 * 100).toFixed(2)}% Q85=${(pQ85 * 100).toFixed(2)}% Q89=${(pQ89 * 100).toFixed(2)}% Q93=${(pQ93 * 100).toFixed(2)}% Q96=${(pQ96 * 100).toFixed(2)}%\n` +
      `  - MetaOOF Q65=${(mQ65 * 100).toFixed(2)}% Q70=${(mQ70 * 100).toFixed(2)}% Q76=${(mQ76 * 100).toFixed(2)}% Q82=${(mQ82 * 100).toFixed(2)}% Q88=${(mQ88 * 100).toFixed(2)}%`
  );

  const pickBestTierOnVal = (
    cands: Array<{ pThr: number; mThr: number; minAgree: number; minCoreAgree: number }>,
    minValTrades: number,
    maxValTrades = Infinity
  ) => {
    let best = cands[0];
    let bestTrades = 0;
    let bestSc = -1e9;
    for (const c of cands) {
      const st = evaluateTier({
        tierLabel: 'val',
        data6H: wfVal6H,
        isCrossFittedVal: true,
        onlyLiquidTop120: false,
        pThr: c.pThr,
        mThr: c.mThr,
        minAgree: c.minAgree,
        minCoreAgree: c.minCoreAgree,
        tpMult: TP_MULT,
        slMult: SL_MULT,
      });
      if (st.trades >= minValTrades && st.trades <= maxValTrades) {
        const sc =
          st.symDirectionalAccPct * 1.35 +
          st.barrierWinRatePct * 1.15 +
          st.profitFactor * 19 +
          st.sharpe * 1.8;
        if (sc > bestSc) {
          bestSc = sc;
          best = c;
          bestTrades = st.trades;
        }
      }
    }
    if (bestTrades === 0) {
      let bestDist = Infinity;
      for (const c of cands) {
        const st = evaluateTier({
          tierLabel: 'val',
          data6H: wfVal6H,
          isCrossFittedVal: true,
          onlyLiquidTop120: false,
          pThr: c.pThr,
          mThr: c.mThr,
          minAgree: c.minAgree,
          minCoreAgree: c.minCoreAgree,
          tpMult: TP_MULT,
          slMult: SL_MULT,
        });
        const dist =
          st.trades < minValTrades
            ? minValTrades - st.trades
            : st.trades > maxValTrades
            ? st.trades - maxValTrades
            : 0;
        if (dist < bestDist) {
          bestDist = dist;
          best = c;
          bestTrades = st.trades;
        }
      }
    }
    return { chosen: best, valTrades: bestTrades };
  };

  const t2Res = pickBestTierOnVal(
    [
      { pThr: pQ68, mThr: mQ65, minAgree: 4, minCoreAgree: 2 },
      { pThr: pQ74, mThr: mQ65, minAgree: 4, minCoreAgree: 2 },
      { pThr: pQ74, mThr: mQ70, minAgree: 4, minCoreAgree: 2 },
      { pThr: pQ80, mThr: mQ65, minAgree: 4, minCoreAgree: 2 },
      { pThr: pQ80, mThr: mQ70, minAgree: 4, minCoreAgree: 2 },
      { pThr: pQ74, mThr: mQ70, minAgree: 3, minCoreAgree: 2 },
    ],
    1050,
    3600
  );
  const tierBuySell = t2Res.chosen;

  const t1Res = pickBestTierOnVal(
    [
      { pThr: Math.max(pQ85, tierBuySell.pThr + 0.01), mThr: Math.max(mQ76, tierBuySell.mThr + 0.008), minAgree: 4, minCoreAgree: 2 },
      { pThr: Math.max(pQ89, tierBuySell.pThr + 0.014), mThr: Math.max(mQ76, tierBuySell.mThr + 0.008), minAgree: 4, minCoreAgree: 2 },
      { pThr: Math.max(pQ89, tierBuySell.pThr + 0.014), mThr: Math.max(mQ82, tierBuySell.mThr + 0.012), minAgree: 4, minCoreAgree: 2 },
    ],
    450,
    Math.max(680, Math.floor(t2Res.valTrades * 0.68))
  );
  const tierStrong = t1Res.chosen;

  const tARes = pickBestTierOnVal(
    [
      { pThr: Math.max(pQ93, tierStrong.pThr + 0.01), mThr: Math.max(mQ82, tierStrong.mThr + 0.008), minAgree: 4, minCoreAgree: 2 },
      { pThr: Math.max(pQ93, tierStrong.pThr + 0.01), mThr: Math.max(mQ88, tierStrong.mThr + 0.012), minAgree: 4, minCoreAgree: 2 },
      { pThr: Math.max(pQ96, tierStrong.pThr + 0.014), mThr: Math.max(mQ82, tierStrong.mThr + 0.008), minAgree: 4, minCoreAgree: 2 },
    ],
    170,
    Math.max(280, Math.floor(t1Res.valTrades * 0.58))
  );
  const tierAPlus = tARes.chosen;

  console.log('\nLocked Walk-Forward Validation Conviction Pyramid Thresholds (ZERO Held-Out Access):');
  console.log(`  - Tier 2 (BUY / SELL)        : |P-50%| >= ${(tierBuySell.pThr * 100).toFixed(1)}% | Meta >= ${(tierBuySell.mThr * 100).toFixed(1)}% | >= ${tierBuySell.minAgree}/6H & >= ${tierBuySell.minCoreAgree}/3 CoreTriad (valTrades=${t2Res.valTrades})`);
  console.log(`  - Tier 1 (STRONG BUY / SELL) : |P-50%| >= ${(tierStrong.pThr * 100).toFixed(1)}% | Meta >= ${(tierStrong.mThr * 100).toFixed(1)}% | >= ${tierStrong.minAgree}/6H & >= ${tierStrong.minCoreAgree}/3 CoreTriad (valTrades=${t1Res.valTrades})`);
  console.log(`  - Tier A+ (SNIPER CONFLUENCE): |P-50%| >= ${(tierAPlus.pThr * 100).toFixed(1)}% | Meta >= ${(tierAPlus.mThr * 100).toFixed(1)}% | >= ${tierAPlus.minAgree}/6H & >= ${tierAPlus.minCoreAgree}/3 CoreTriad (valTrades=${tARes.valTrades})`);

  const printTierTable = (title: string, rows: TierBenchmarkStats[]) => {
    console.log(`\n--- ${title} (TP=${TP_MULT}x >= SL=${SL_MULT}x ATR [R:R 1.06:1], 2 bps FRICTION, MANDATORY EOD FLAT) ---`);
    console.log(
      'CONVICTION TIER                        | SIGNALS | 1:1 SYM_ACC | TRADES | BARRIER_WR |     PF | SHARPE | AVG_NET'
    );
    console.log(
      '---------------------------------------|---------|-------------|--------|------------|--------|--------|--------'
    );
    for (const r of rows) {
      console.log(
        `${r.tier.padEnd(38)} | ${String(r.samplesOrSignals).padStart(7)} | ${r.symDirectionalAccPct
          .toFixed(2)
          .padStart(10)}% | ${String(r.trades).padStart(6)} | ${r.barrierWinRatePct
          .toFixed(2)
          .padStart(9)}% | ${r.profitFactor.toFixed(3).padStart(6)} | ${r.sharpe
          .toFixed(2)
          .padStart(6)} | ${(r.avgNetBp >= 0 ? '+' : '') + r.avgNetBp.toFixed(1).padStart(5)}bp`
      );
    }
  };

  const broadRows: TierBenchmarkStats[] = [
    evaluateTier({
      tierLabel: '0. All-Bars Baseline',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      pThr: 0.0,
      mThr: 0.0,
      minAgree: 0,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '1. BUY / SELL Active',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      ...tierBuySell,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '2. STRONG BUY / SELL',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      ...tierStrong,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '3. A+ SNIPER TIER',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      ...tierAPlus,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
  ];
  printTierTable('LOCKED HELD-OUT TEST — ALL 402 BROAD TICKERS', broadRows);

  const liquidRows: TierBenchmarkStats[] = [
    evaluateTier({
      tierLabel: '0. All-Bars Baseline (Top-120)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      pThr: 0.0,
      mThr: 0.0,
      minAgree: 0,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '1. BUY / SELL Active (Top-120)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      ...tierBuySell,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '2. STRONG BUY / SELL (Top-120)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      ...tierStrong,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '3. A+ SNIPER TIER (Top-120)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      ...tierAPlus,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
  ];
  printTierTable(
    'LOCKED HELD-OUT TEST — TOP-120 LIQUID CONSUMER DAY-TRADING TICKERS (TRAIN-VOL DEFINED)',
    liquidRows
  );

  const multiHorizonMeta: MultiHorizonMetaModel = {
    horizonWeights: {
      w1d: bestHW.w1d,
      w60m: bestHW.w60m,
      w30m: bestHW.w30m,
      w15m: bestHW.w15m,
      w5m: bestHW.w5m,
      w2m: bestHW.w2m,
      carverFdm: bestHW.fdm,
      alpha15Convex: bestHW.alpha15,
      riskBudgets: bestHW.riskBudgets,
    },
    metaScaler: metaFitFullVal.scaler,
    metaLinear: metaFitFullVal.linear,
    metaGbdt: metaFitFullVal.gbdt,
    metaOblivious: metaFitFullVal.obliv,
    metaExtraTrees: metaFitFullVal.extra,
    tiers: {
      buySell: tierBuySell,
      strongBuySell: tierStrong,
      sniperAPlus: tierAPlus,
    },
    tpMult: TP_MULT,
    slMult: SL_MULT,
  };

  const outPath = path.resolve(__dirname, '../src/lib/trainedMoEBundle.json');
  const elapsedSeconds = Number(((Date.now() - t0) / 1000).toFixed(1));

  const buySellLiq = liquidRows[1];
  const strongLiq = liquidRows[2];
  const aPlusLiq = liquidRows[3];
  const buySellAll = broadRows[1];
  const strongAll = broadRows[2];

  const artifact = {
    version: '8.1-gen5-9.45M-bars-6horizon-64feature-9learner-satopaa-bayesian-sniper',
    trainedAt: new Date().toISOString(),
    totalHistoricalBars: grandTotalBars,
    universeSize: maxUniverse,
    elapsedSeconds,
    featureKeys: ALPHA_FEATURES_64.map((f) => f.key),
    multiHorizonMeta,
    fusionWeights: {
      w60m: bestHW.w60m,
      w1d: bestHW.w1d,
      w30m: bestHW.w30m,
      w15m: bestHW.w15m,
      w5m: bestHW.w5m,
      w2m: bestHW.w2m,
      carverFdm: bestHW.fdm,
      decisionThreshold: tierBuySell.pThr,
      strongThreshold: tierStrong.pThr,
      sniperThreshold: tierAPlus.pThr,
      metaThreshold: tierBuySell.mThr,
      strongMetaThreshold: tierStrong.mThr,
      tpMult: TP_MULT,
      slMult: SL_MULT,
      championLabel: bestHW.tag,
    },
    summary: {
      daily10yHeldOut: {
        hcAcc: h1d.hoStats.hcAcc,
        profitFactor: buySellAll.profitFactor,
        sharpe: buySellAll.sharpe,
        auc: h1d.hoStats.auc,
      },
      hourly2yHeldOut: {
        profitFactor: buySellAll.profitFactor,
        sharpe: buySellAll.sharpe,
        winRate: buySellAll.barrierWinRatePct,
        auc: h60m.hoStats.auc,
      },
      swing15mHeldOut: {
        auc: h15m.hoStats.auc,
        hcAcc: h15m.hoStats.hcAcc,
        sniperAcc: h15m.hoStats.sniperAcc,
        profitFactor: buySellLiq.profitFactor,
        sharpe: buySellLiq.sharpe,
      },
      micro2mHeldOut: h2m.hoStats,
      intraday5mHeldOut: h5m.hoStats,
      session30mHeldOut: h30m.hoStats,
      broad402TiersHeldOut: broadRows,
      liquid120TiersHeldOut: liquidRows,
      fused4HorizonHeldOut: {
        profitFactor: strongLiq.profitFactor,
        winRate: strongLiq.symDirectionalAccPct,
        barrierWinRate: strongLiq.barrierWinRatePct,
        sharpe: strongLiq.sharpe,
      },
      fused3HorizonHeldOut: {
        profitFactor: buySellLiq.profitFactor,
        winRate: buySellLiq.symDirectionalAccPct,
        sharpe: buySellLiq.sharpe,
      },
      sprint4HeldOutChampion: {
        pf: strongLiq.profitFactor,
        wr: strongLiq.symDirectionalAccPct,
        sharpe: strongLiq.sharpe,
        hcAcc: strongLiq.symDirectionalAccPct,
        aPlusAcc: aPlusLiq.symDirectionalAccPct,
        aPlusPf: aPlusLiq.profitFactor,
        buySellAcc: buySellLiq.symDirectionalAccPct,
        broadStrongAcc: strongAll.symDirectionalAccPct,
        trades: strongLiq.trades,
      },
    },
    models: {
      m2: h2m.prodBundle,
      m5: h5m.prodBundle,
      m15: h15m.prodBundle,
      m30: h30m.prodBundle,
      m60: h60m.prodBundle,
      d1: h1d.prodBundle,
    },
  };

  fs.writeFileSync(outPath, JSON.stringify(artifact), 'utf8');
  console.log(
    `\nSaved Generation-5 9.45M-Bar 6-Horizon 64-Feature 9-Learner Production Bundle to ${outPath} (${(
      fs.statSync(outPath).size / 1024
    ).toFixed(1)} KB) in ${elapsedSeconds}s!`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
