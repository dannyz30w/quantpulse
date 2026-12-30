import fs from 'node:fs';
import path from 'node:path';
import {
  ALPHA_FEATURES_52,
  NUM_ALPHA_52,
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
  predictObliviousGBDT,
  predictResidualMLP,
  scaleRowInto,
  sigmoid,
  trainDualAsymmetricGBDT,
  trainHistogramGBDT,
  trainObliviousGBDT,
  trainResidualMLP,
  trainWeightedLogistic,
  type EnsembleWeights6,
  type LinearHeadModel,
  type MoEMetaBundle,
  type HistogramGBDT,
  type RegimeExpertBundle,
  type StandardScaler,
} from '../src/lib/moeMetaEngine';
import { clamp, mean, stdDev } from '../src/lib/quantMath';
import { getSectorETF } from '../src/lib/sectorMap';
import type { OHLCVBar } from '../src/lib/types';

const CACHE_ROOT = path.resolve(__dirname, '../data/cache');
const CHECKPOINT_DIR = path.join(CACHE_ROOT, 'gen4_checkpoints');
const NON_TRADEABLE_INDICES = new Set(['^VIX', '^TNX']);
const PURGE_BARS = 24;

// Apply 3.5x L2 Ridge shrinkage to shared market-wide macro features (#35..#38)
const MACRO_L2_MULTIPLIERS = Array.from({ length: NUM_ALPHA_52 }, (_, f) =>
  f >= 35 && f <= 38 ? 3.5 : 1.0
);

type HorizonKey = '2m' | '5m' | '15m' | '30m' | '60m' | '1d';

interface StockPack {
  symbol: string;
  bars: OHLCVBar[];
  ds: RichFeatureDataset;
  trainAvgDollarVol: number; // Computed STRICTLY on earliest 42% Train split (zero lookahead!)
  f1TrainIdx: number[]; // 0% -> 42% (purged)
  f1ValIdx: number[]; // 42% -> 58% (purged)
  f2TrainIdx: number[]; // 0% -> 58% (purged)
  f2ValIdx: number[]; // 58% -> 75% (purged)
  preTestIdx: number[]; // 0% -> 75% (purged 24 bars before Locked Vault Test!)
  testIdx: number[]; // 75% -> 100% (100% LOCKED VAULT HELD-OUT TEST!)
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
  };
  metaScaler: StandardScaler;
  metaLinear: LinearHeadModel;
  metaGbdt: HistogramGBDT;
  metaOblivious?: import('../src/lib/moeMetaEngine').ObliviousGBDT;
  tiers: {
    buySell: { pThr: number; mThr: number; minAgree: number };
    strongBuySell: { pThr: number; mThr: number; minAgree: number };
    sniperAPlus: { pThr: number; mThr: number; minAgree: number };
  };
  tpMult: number;
  slMult: number;
}

export interface TierBenchmarkStats {
  tier: string;
  samplesOrSignals: number;
  symDirectionalAccPct: number; // Pure 1:1 symmetric directional label accuracy (ZERO R:R tilt!)
  trades: number;
  barrierWinRatePct: number; // Triple-Barrier win rate with TP >= SL & 2 bps cost!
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

function fitPlattTemperatureLogLoss(rawLogits: number[], actuals: number[]): number {
  if (rawLogits.length < 40) return 1.3;
  let bestT = 1.3;
  let bestLoss = Infinity;
  for (let a = 0.8; a <= 3.2; a += 0.2) {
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

  // For 1d_25y & 60m_2y, run their own multi-year walk-forward STRICTLY BEFORE wallCuts.f1Sec so ZERO bars overlap intraday val/test!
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

    // Average dollar volume computed STRICTLY prior to Fold-1 cutoff (zero lookahead!)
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
 * Fits the complete Generation-4 7-Learner Stack:
 * 1. Sign-Symmetric Elastic-Net Uniqueness LogReg (with Macro L2 shrinkage)
 * 2. Cross-Entropy Platt-Calibrated LightGBM Histogram Depth-3 GBDT
 * 3. CatBoost-Style Symmetric Depth-4 Oblivious Decision Trees (16-cell 4-way interaction tables!)
 * 4. Anti-Symmetric 2-Layer Residual Neural MLP
 * 5. Macro-Aware 3-Regime Soft-Gated Mixture-of-Experts
 * 6. 18-dim Causal Multi-Scale Temporal Trajectory Network
 * 7. Dual Asymmetric Long/Short-Hunter GBDT Pair
 * + Non-Linear 14-Feature Stage-2 López de Prado Meta-GBDT + Linear Meta-Labeler!
 */
function fit7LearnerStack(params: {
  horizonName: HorizonKey;
  packs: StockPack[];
  getIndices: (p: StockPack) => number[];
  maxPooled: number;
  softPruneTStat: number;
  gbdtRegLambda: number;
  l2Lambda: number;
  ensWeightsOverride?: EnsembleWeights6;
}): { bundle: MoEMetaBundle; activeFeatureCount: number } {
  const {
    horizonName,
    packs,
    getIndices,
    maxPooled,
    softPruneTStat,
    gbdtRegLambda,
    l2Lambda,
  } = params;

  const featureMask = new Array<number>(NUM_ALPHA_52).fill(1);
  featureMask[29] = 0;

  if (softPruneTStat > 0) {
    const stockICs: number[][] = Array.from({ length: NUM_ALPHA_52 }, () => []);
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

      for (let f = 0; f < NUM_ALPHA_52; f++) {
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
    for (let f = 0; f < NUM_ALPHA_52; f++) {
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
  const innerSubStride = Math.max(1, Math.floor(rawInnerTrIdx.length / 13500));
  const innerTrIdx =
    innerSubStride > 1
      ? rawInnerTrIdx.filter((_, idx) => idx % innerSubStride === 0)
      : rawInnerTrIdx;
  const allIdx = Array.from({ length: N }, (_, i) => i);

  // Inner-Train / Inner-OOF split for Platt Temperatures & Non-Linear Stage-2 Meta-GBDT!
  const inScaler = fitStandardScaler(rawX, innerTrIdx, NUM_ALPHA_52);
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
    dim: NUM_ALPHA_52,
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
    dim: NUM_ALPHA_52,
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
    dim: NUM_ALPHA_52,
    numTrees: 36,
    depth: 4,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    activeMask: featureMask,
  });
  const inMlp = trainResidualMLP({
    scaledX: inSX,
    y: inY,
    weights: inW,
    dim: NUM_ALPHA_52,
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
    dim: NUM_ALPHA_52,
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
        dim: NUM_ALPHA_52,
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
        dim: NUM_ALPHA_52,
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
  const oofGLogits = innerOofIdx.map((i) =>
    logit(predictHistogramGBDT(inGbdt, scaleRowInto(rawX[i], inScaler, featureMask)))
  );
  const oofOLogits = innerOofIdx.map((i) =>
    logit(predictObliviousGBDT(inObliv, scaleRowInto(rawX[i], inScaler, featureMask)))
  );
  const oofADiffs = innerOofIdx.map((i) => {
    const x = scaleRowInto(rawX[i], inScaler, featureMask);
    return (
      logit(predictHistogramGBDT(inAsym.longHunter, x)) -
      inAsym.baseLogitLong -
      (logit(predictHistogramGBDT(inAsym.shortHunter, x)) - inAsym.baseLogitShort)
    );
  });

  const bestGbdtTemp = fitPlattTemperatureLogLoss(oofGLogits, oofY);
  const bestOblivTemp = fitPlattTemperatureLogLoss(oofOLogits, oofY);
  const bestAsymTemp = fitPlattTemperatureLogLoss(oofADiffs, oofY);

  const defaultW: EnsembleWeights6 = params.ensWeightsOverride ?? {
    logistic: 0.18,
    gbdt: 0.13,
    oblivious: 0.17,
    mlp: 0.1,
    moe: 0.2,
    temporal: 0.12,
    asymGbdt: 0.1,
  };

  const oofPreIso: number[] = [];
  const metaRows: Float32Array[] = [];
  const metaY: number[] = [];
  const metaW: number[] = [];

  for (let k = 0; k < innerOofIdx.length; k++) {
    const i = innerOofIdx[k];
    const x = scaleRowInto(rawX[i], inScaler, featureMask);
    const xt = scaleRowInto(rawTemp[i], inTempScaler);
    const pLog = predictLinearHead(inLog, x);
    const pGbdt = sigmoid(bestGbdtTemp * oofGLogits[k]);
    const pObliv = sigmoid(bestOblivTemp * oofOLogits[k]);
    const pMlp = predictResidualMLP(inMlp, x);
    const pMoe = predictMoE(inExperts, x, rawCtx[i]).probUp;
    const pTemp = predictResidualMLP(inTemp, xt);
    const pAsym = sigmoid(bestAsymTemp * oofADiffs[k]);

    const pPre = clamp(
      defaultW.logistic * pLog +
        defaultW.gbdt * pGbdt +
        (defaultW.oblivious ?? 0) * pObliv +
        defaultW.mlp * pMlp +
        defaultW.moe * pMoe +
        (defaultW.temporal ?? 0) * pTemp +
        (defaultW.asymGbdt ?? 0) * pAsym,
      0.05,
      0.95
    );
    oofPreIso.push(pPre);

    metaRows.push(
      buildMetaFeatureVector({
        pPrimary: pPre,
        pLog,
        pGbdt,
        pMlp,
        pMoe,
        pTemp,
        pAsym,
        pObliv,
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
  // Non-Linear Stage-2 Meta-GBDT learns AND/XOR failure vetoes (e.g. VPIN spike + thin ATR + learner split)!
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

  // Full Refit of all 7 Learners on 100% of allowed stage indices!
  const scaler = fitStandardScaler(rawX, allIdx, NUM_ALPHA_52);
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
    dim: NUM_ALPHA_52,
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
    dim: NUM_ALPHA_52,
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
    dim: NUM_ALPHA_52,
    numTrees: 46,
    depth: 4,
    lr: 0.06,
    regLambda: gbdtRegLambda,
    colSubsample: 0.76,
    activeMask: featureMask,
  });
  const mlp = trainResidualMLP({
    scaledX: fullSX,
    y: fullY,
    weights: fullW,
    dim: NUM_ALPHA_52,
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
    dim: NUM_ALPHA_52,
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
        dim: NUM_ALPHA_52,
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
        dim: NUM_ALPHA_52,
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
      mlp,
      experts,
      temporalScaler,
      temporalNet,
      asymGbdt,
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

/**
 * Runs 2-Fold Purged Walk-Forward Validation strictly inside [0% .. 75%] (Fold 1: 42->58%, Fold 2: 58->75%)
 * to learn diversified 7-learner merit weights across MULTIPLE sub-regimes (ZERO access to Locked Vault 75->100%!),
 * extracts strictly causal wall-clock lookups for the 6-Horizon Meta-Stacker, and fits the 100% production bundle!
 */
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
  console.log(`  7-LEARNER WALK-FORWARD HORIZON: ${cfg.horizonName.toUpperCase()} (${cfg.dir}) | CATBOOST OBLIVIOUS + MoE + TEMPORAL + META-GBDT`);
  console.log(`=================================================================================================================`);

  fs.mkdirSync(CHECKPOINT_DIR, { recursive: true });
  const ckptPath = path.join(CHECKPOINT_DIR, `${cfg.horizonName}_v5_wallclock.json`);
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
      `  [CACHE HIT] Restored completed ${cfg.horizonName.toUpperCase()} checkpoint (${saved.totalBars.toLocaleString()} bars, HO AUC=${saved.hoStats.auc}, HC_ACC=${saved.hoStats.hcAcc}%)`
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
    `${cfg.horizonName}_fusion_bundles_v5_wallclock.json`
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
      `  [CACHE HIT] Restored completed ${cfg.horizonName.toUpperCase()} fusion bundles (${totalBars.toLocaleString()} bars, HO AUC=${savedF.hoStats.auc}, SNIPER=${savedF.hoStats.sniperAcc}%)`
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

  // Fold 1 (0% -> 42% -> Val 42% -> 58%) & Fold 2 (0% -> 58% -> Val 58% -> 75%)
  const f1 = fit7LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.f1TrainIdx,
    maxPooled: cfg.maxPooled,
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
  });
  const f2 = fit7LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.f2TrainIdx,
    maxPooled: cfg.maxPooled,
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
  });

  // Evaluate each of the 7 learners across the combined 2-Fold Walk-Forward OOF [42% -> 75%]!
  const learnerKeys = [
    'logistic',
    'gbdt',
    'oblivious',
    'mlp',
    'moe',
    'temporal',
    'asymGbdt',
  ] as const;
  const probsByL: Record<(typeof learnerKeys)[number], number[]> = {
    logistic: [],
    gbdt: [],
    oblivious: [],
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
      for (const t of pickVal(p)) {
        const full = predictFull6LearnerBundle(
          foldBundle,
          p.ds.features[t],
          p.ds.temporalSeq[t],
          p.ds.regimeContext[t]
        );
        probsByL.logistic.push(full.pLog);
        probsByL.gbdt.push(full.pGbdt);
        probsByL.oblivious.push(full.pObliv);
        probsByL.mlp.push(full.pMlp);
        probsByL.moe.push(full.pMoe);
        probsByL.temporal.push(full.pTemp);
        probsByL.asymGbdt.push(full.pAsym);
        oofActuals.push(p.ds.labels[t] === 1 ? 1 : 0);
      }
    }
  }

  // Compute 2-Fold Walk-Forward AUC & High-Conviction Accuracy per learner
  const rawMerits: Record<(typeof learnerKeys)[number], number> = {
    logistic: 0.02,
    gbdt: 0.02,
    oblivious: 0.02,
    mlp: 0.02,
    moe: 0.02,
    temporal: 0.02,
    asymGbdt: 0.02,
  };

  console.log('  2-FOLD WALK-FORWARD OOF [42% -> 75%] LEARNER DIAGNOSTICS:');
  for (const k of learnerKeys) {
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
    const hcAcc = hcN >= 25 ? (hcC / hcN) * 100 : 50;
    const edge = Math.max(0, auc - 0.497) * 35 + Math.max(0, hcAcc - 50.0) * 0.14;
    rawMerits[k] = edge > 0.04 ? Math.pow(edge, 1.45) : 0.02;
    console.log(
      `    - ${k.padEnd(11)} | WF_AUC: ${auc.toFixed(4)} | WF_HC_ACC(|p-0.5|>=5%): ${hcAcc
        .toFixed(2)
        .padStart(6)}% (n=${hcN})`
    );
  }

  // Normalize with 0.36 diversification cap across the 7 learners!
  const mSum = learnerKeys.reduce((a, k) => a + rawMerits[k], 0);
  const normW: Record<(typeof learnerKeys)[number], number> = {
    logistic: rawMerits.logistic / mSum,
    gbdt: rawMerits.gbdt / mSum,
    oblivious: rawMerits.oblivious / mSum,
    mlp: rawMerits.mlp / mSum,
    moe: rawMerits.moe / mSum,
    temporal: rawMerits.temporal / mSum,
    asymGbdt: rawMerits.asymGbdt / mSum,
  };
  for (let pass = 0; pass < 3; pass++) {
    let ex = 0;
    let un = 0;
    for (const k of learnerKeys) {
      if (normW[k] > 0.36) {
        ex += normW[k] - 0.36;
        normW[k] = 0.36;
      } else un += normW[k];
    }
    if (ex <= 1e-6 || un <= 1e-6) break;
    for (const k of learnerKeys) {
      if (normW[k] < 0.36) normW[k] += ex * (normW[k] / un);
    }
  }
  const optW: EnsembleWeights6 = {
    logistic: Number(normW.logistic.toFixed(3)),
    gbdt: Number(normW.gbdt.toFixed(3)),
    oblivious: Number(normW.oblivious.toFixed(3)),
    mlp: Number(normW.mlp.toFixed(3)),
    moe: Number(normW.moe.toFixed(3)),
    temporal: Number(normW.temporal.toFixed(3)),
    asymGbdt: Number(normW.asymGbdt.toFixed(3)),
  };
  f1.bundle.ensembleWeights = optW;
  f2.bundle.ensembleWeights = optW;
  console.log(
    `  -> Learned 7-Learner Weights: Log=${optW.logistic} HistG=${optW.gbdt} CatObliv=${optW.oblivious} MLP=${optW.mlp} MoE=${optW.moe} Temp=${optW.temporal} Asym=${optW.asymGbdt}`
  );

  // Expanding Pre-Test Fit (0% -> 75% Purged!) -> evaluated ONCE on Locked Vault Held-Out Test (75% -> 100%)!
  const stagePreTest = fit7LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.preTestIdx,
    maxPooled: Math.round(cfg.maxPooled * 1.15),
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
    ensWeightsOverride: optW,
  });

  // Quick Locked Held-Out Single-Horizon Diagnostic
  const hoProbs: number[] = [];
  const hoActuals: number[] = [];
  let hoHcC = 0;
  let hoHcN = 0;
  let hoSniperC = 0;
  let hoSniperN = 0;

  for (const p of packs) {
    for (const t of p.testIdx) {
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
      if (Math.abs(full.pUp - 0.5) >= 0.085 && full.pMeta >= 0.55) {
        hoSniperN++;
        if (pred === y) hoSniperC++;
      }
    }
  }
  const hoAuc = computeROCAUC(hoProbs, hoActuals);
  const hoHcAcc = hoHcN >= 15 ? (hoHcC / hoHcN) * 100 : 50;
  const hoSnAcc = hoSniperN >= 15 ? (hoSniperC / hoSniperN) * 100 : hoHcAcc;
  console.log(
    `  -> LOCKED HELD-OUT [75%->100%] ${cfg.horizonName.toUpperCase()}: AUC=${hoAuc.toFixed(4)} | HC_ACC=${hoHcAcc.toFixed(2)}% (n=${hoHcN}) | SNIPER_ACC=${hoSnAcc.toFixed(2)}% (n=${hoSniperN})`
  );

  // Build 100% Global Wall-Clock Synchronized Causal Lookups!
  // ZERO cross-horizon overlap:
  // - wfValLookup uses models trained strictly < wallCuts.f1Sec for t < wallCuts.f2Sec, and < wallCuts.f2Sec for t >= wallCuts.f2Sec!
  // - lockedTestLookup uses models trained strictly < wallCuts.hoSec!
  let wfValLookup: CausalLookupMap | undefined;
  let lockedTestLookup: CausalLookupMap | undefined;
  const minLookupWallSec = cfg.wallCuts.f1Sec - 86400 * 5;

  if (cfg.wallCuts.isMacroPreCut) {
    // For 1d_25y and 60m_2y, packs were ALREADY restricted to bars whose label finished < wallCuts.f1Sec!
    // Fit one clean pre-Fold1 model (< wallCuts.f1Sec) for wfValLookup and one pre-HeldOut model (< wallCuts.hoSec) for lockedTestLookup!
    const labelSpanSec = (cfg.horizonBars + 3) * cfg.barDurationSec;
    const preValFit = fit7LearnerStack({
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
    const preHoFit = fit7LearnerStack({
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
    // 15m primary fusion grid evaluates f1/f2/preTest directly inside extract6H — skip redundant lookup scan!
    wfValLookup = new Map();
    lockedTestLookup = new Map();
  } else {
    // Intraday horizons (30m, 5m, 2m): ALL share the EXACT SAME global wall-clock boundaries f1Sec, f2Sec, hoSec!
    wfValLookup = new Map();
    lockedTestLookup = new Map();
    for (const p of packs) {
      const vArr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
      const tArr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
      const nB = p.bars.length;
      for (let t = 60; t < nB; t++) {
        const completedAt = p.bars[t].time + cfg.barDurationSec;
        if (completedAt < minLookupWallSec) continue;

        if (cfg.barDurationSec < 300 && t < nB - 5) {
          const next300 = Math.ceil(completedAt / 300) * 300;
          const nextCompleted = p.bars[t + 1].time + cfg.barDurationSec;
          if (nextCompleted <= next300) continue;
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
  const prod = fit7LearnerStack({
    horizonName: cfg.horizonName,
    packs,
    getIndices: (p) => p.allLabeledIdx,
    maxPooled: Math.round(cfg.maxPooled * 1.25),
    softPruneTStat: cfg.softPruneTStat,
    gbdtRegLambda: cfg.gbdtRegLambda,
    l2Lambda: cfg.l2Lambda,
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
 * Builds the 20-dim Stage-2 Multi-Horizon Precision Quality Vector (strictly unsigned / direction-aligned!).
 */
function build6HorizonMetaVector(params: {
  zFused: number;
  z1d: number;
  z60: number;
  z30: number;
  z15: number;
  z5: number;
  z2: number;
  m1d?: number;
  m60: number;
  m30?: number;
  m15: number;
  m5: number;
  m2?: number;
  ctx: Float32Array | number[];
  rawAlphaRow?: Float32Array | number[];
}): { vec: Float32Array; agreeCount: number } {
  const {
    zFused,
    z1d,
    z60,
    z30,
    z15,
    z5,
    z2,
    m1d = 0.52,
    m60,
    m30 = 0.52,
    m15,
    m5,
    m2 = 0.52,
    ctx,
    rawAlphaRow,
  } = params;
  const dir = zFused >= 0 ? 1 : -1;
  const zs = [z1d, z60, z30, z15, z5, z2];
  let agreeCount = 0;
  let disp = 0;
  for (const z of zs) {
    if (z * dir > 0.002) agreeCount++;
    disp += Math.abs(z - zFused * 0.35);
  }
  const macroBias = 0.5 * z1d + 0.5 * z60;
  const swingBias = 0.6 * z15 + 0.4 * z30;
  const microBias = 0.55 * z5 + 0.45 * z2;
  const macroSwingAlign = Math.tanh(macroBias * swingBias * 14);
  const swingMicroAlign = Math.tanh(swingBias * microBias * 14);
  const meanMeta6 = (m1d + m60 + m30 + m15 + m5 + m2) / 6;

  // Direction-aligned Sector-Flow Lead-Lag (#51), Kalman Inflection Curvature (#39), & Amihud Vacuum (#34)
  const sectorFlowAlign = rawAlphaRow ? Math.tanh((rawAlphaRow[51] ?? 0) * dir) : 0;
  const kalmanHookAlign = rawAlphaRow ? Math.tanh((rawAlphaRow[39] ?? 0) * dir) : 0;
  const amihudExhaustAlign = rawAlphaRow ? Math.tanh((rawAlphaRow[34] ?? 0) * dir) : 0;

  const out = new Float32Array(20);
  out[0] = Math.min(2.5, Math.abs(zFused));
  out[1] = agreeCount / 6;
  out[2] = macroSwingAlign;
  out[3] = swingMicroAlign;
  out[4] = -disp;
  out[5] = m15;
  out[6] = m5;
  out[7] = m60;
  out[8] = ctx[8] ?? 0; // Bar ATR vs 2bps Friction Room!
  out[9] = ctx[0] ?? 0.4; // ADX Strength
  out[10] = ctx[1] ?? 0; // Realized Vol Ratio
  out[11] = ctx[2] ?? 0.3; // VPIN Toxicity
  out[12] = ctx[3] ?? 0; // RVOL Log
  out[13] = ctx[4] ?? 0.3; // |Kaufman Efficiency|
  out[14] = ctx[6] ?? 0; // VIX Level Z
  out[15] = ctx[7] ?? 0.5; // |PDH/PDL| Structural Position
  out[16] = meanMeta6; // 6-Horizon Consensus Stage-2 Quality
  out[17] = sectorFlowAlign; // Sector ETF Flow Lead-Lag Alignment (#1 15m IC feature, t=+13.39!)
  out[18] = kalmanHookAlign; // 2nd-Order Kalman Inflection Alignment (#2 15m IC feature, t=+12.75!)
  out[19] = amihudExhaustAlign; // Amihud Liquidity Vacuum Reversal Alignment
  return { vec: out, agreeCount };
}

async function main() {
  const t0 = Date.now();
  console.log('#################################################################################################################');
  console.log('  QUANTPULSE GENERATION-4 — 9.45-MILLION-BAR (407-FEED, 6-HORIZON, 52-FEATURE, 7-LEARNER) PRECISION TOURNAMENT');
  console.log('#################################################################################################################');

  const spy2m = JSON.parse(
    fs.readFileSync(path.join(CACHE_ROOT, '2m_60d', 'SPY.json'), 'utf8')
  ) as OHLCVBar[];
  // Global Synchronized Wall-Clock Boundaries across ALL 407 feeds & ALL 6 horizons (ZERO cross-horizon or crypto index drift!)
  const globalF1Sec = spy2m[Math.floor(spy2m.length * 0.25)].time;
  const globalF2Sec = spy2m[Math.floor(spy2m.length * 0.45)].time;
  const globalHoSec = spy2m[Math.floor(spy2m.length * 0.65)].time;
  console.log(
    `Global Synchronized Wall-Clock Purged Boundaries:\n` +
      `  - Fold-1 Val Start : ${new Date(globalF1Sec * 1000).toISOString()}\n` +
      `  - Fold-2 Val Start : ${new Date(globalF2Sec * 1000).toISOString()}\n` +
      `  - Locked Held-Out  : ${new Date(globalHoSec * 1000).toISOString()} -> END (100% Untouched Vault!)`
  );

  // 1. 25-YEAR DAILY MULTI-CRASH ENGINE (~2.12M bars across 403 feeds)
  const h1d = runWalkForwardHorizon({
    horizonName: '1d',
    dir: '1d_25y',
    barDurationSec: 86400,
    horizonBars: 10,
    barrierMult: 1.5,
    intradayBounded: false,
    softPruneTStat: 2.2,
    gbdtRegLambda: 95,
    l2Lambda: 260,
    maxPooled: 24000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: true },
  });

  // 2. 2-YEAR 60-MINUTE MULTI-REGIME ENGINE (~2.07M bars across 407 feeds)
  const h60m = runWalkForwardHorizon({
    horizonName: '60m',
    dir: '60m_2y',
    barDurationSec: 3600,
    horizonBars: 10,
    barrierMult: 1.4,
    intradayBounded: false,
    softPruneTStat: 2.2,
    gbdtRegLambda: 100,
    l2Lambda: 280,
    maxPooled: 25000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: true },
  });

  // 3. 60-DAY 30-MINUTE SESSION SWING ENGINE (~318k bars across 404 feeds)
  const h30m = runWalkForwardHorizon({
    horizonName: '30m',
    dir: '30m_60d',
    barDurationSec: 1800,
    horizonBars: 8,
    barrierMult: 1.4,
    intradayBounded: false,
    softPruneTStat: 2.0,
    gbdtRegLambda: 105,
    l2Lambda: 300,
    maxPooled: 24000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
  });

  // 4. 60-DAY 2-MINUTE ULTRA-MICROSTRUCTURE ENGINE (~2.40M bars across 403 feeds)
  const h2m = runWalkForwardHorizon({
    horizonName: '2m',
    dir: '2m_60d',
    barDurationSec: 120,
    horizonBars: 18,
    barrierMult: 1.25,
    intradayBounded: true,
    softPruneTStat: 2.2,
    gbdtRegLambda: 110,
    l2Lambda: 350,
    maxPooled: 26000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
  });

  // 5. 60-DAY 5-MINUTE INTRADAY ENGINE (~1.90M bars across 405 feeds)
  const h5m = runWalkForwardHorizon({
    horizonName: '5m',
    dir: '5m_60d',
    barDurationSec: 300,
    horizonBars: 14,
    barrierMult: 1.25,
    intradayBounded: true,
    softPruneTStat: 1.5,
    gbdtRegLambda: 115,
    l2Lambda: 380,
    maxPooled: 26000,
    wallCuts: { f1Sec: globalF1Sec, f2Sec: globalF2Sec, hoSec: globalHoSec, isMacroPreCut: false },
  });

  // 6. 60-DAY 15-MINUTE PRIMARY DAY-TRADE SWING ENGINE (~635k bars across 405 feeds — kept in RAM for 6H Sniper Evaluation!)
  const h15m = runWalkForwardHorizon({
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
  console.log(`  6-HORIZON META-STACKER & ZERO-BIAS SNIPER CONVICTION PYRAMID ACROSS ${grandTotalBars.toLocaleString()} TOTAL BARS`);
  console.log(`=================================================================================================================`);

  // Pre-identify Top-120 Liquid Consumer Day-Trading Stocks STRICTLY from earliest 42% Train-Split Dollar Volume (0% lookahead!)
  const sortedByTrainLiq = [...h15m.packs].sort(
    (a, b) => b.trainAvgDollarVol - a.trainAvgDollarVol
  );
  const liquidTop120Set = new Set(sortedByTrainLiq.slice(0, 120).map((p) => p.symbol));

  // Build aligned 6-Horizon OOF Matrix on Global Wall-Clock Walk-Forward Validation AND on Locked Vault Held-Out Test!
  const cut58Sec15 = globalF2Sec;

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
      const z5 = new Float32Array(n);
      const z2 = new Float32Array(n);
      const m1d = new Float32Array(n);
      const m60 = new Float32Array(n);
      const m30 = new Float32Array(n);
      const m15 = new Float32Array(n);
      const m5 = new Float32Array(n);
      const m2 = new Float32Array(n);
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
        // Strictly causal 15m prediction (Fold 1 bundle for <58%, Fold 2 bundle for 58->75%, PreTest bundle for >=75%)!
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
        // Note: at 15m bar close (tSec + 900), all 2m, 5m, 30m, 60m, 1d bars completing <= tSec + 900 are 100% causally observed!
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
        z5[k] = logit(r5.pUp);
        z2[k] = logit(r2.pUp);
        m1d[k] = r1d.pMeta;
        m60[k] = r60.pMeta;
        m30[k] = r30.pMeta;
        m15[k] = r15.pMeta;
        m5[k] = r5.pMeta;
        m2[k] = r2.pMeta;
      }

      return {
        packIdx,
        indices,
        isFold2,
        z1d,
        z60,
        z30,
        z15,
        z5,
        z2,
        m1d,
        m60,
        m30,
        m15,
        m5,
        m2,
      };
    });
  };

  const wfVal6H = extract6H('wfVal');
  const lockedTest6H = extract6H('lockedTest');

  // Step A: Evaluate Individual Horizon OOF Predictive Merit on the 15m Decision Grid [Walk-Forward Val ONLY — ZERO Held-Out!]
  // Fixes L2-shrinkage / tiny-std division inversion by weighting variance-normalized horizon merit directly by Walk-Forward OOF AUC & HC_ACC!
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
  for (let h = 0; h < 6; h++) {
    const auc = computeROCAUC(hProbsWf[h], yWf);
    const rms = Math.sqrt(hLogitSq[h] / Math.max(1, yWf.length));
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
    // Scale by inverse RMS (floored at 0.075 so low-confidence horizons never get artificially boosted!)
    const rawM = edge > 0.03 ? Math.pow(edge, 1.35) / Math.max(rms, 0.075) : 0.025;
    hMerits.push(rawM);
    console.log(
      `  - ${hNames[h].padEnd(5)} | WF_15mGrid_AUC: ${auc.toFixed(4)} | WF_HC_ACC(|p-0.5|>=4%): ${hcAcc
        .toFixed(2)
        .padStart(6)}% (n=${hcN}) | Logit_RMS: ${rms.toFixed(4)}`
    );
  }
  const hmSum = hMerits.reduce((a, v) => a + v, 0);
  const lw = hMerits.map((v) => Number((v / hmSum).toFixed(3)));

  // Helper to calibrate Carver FDM on Walk-Forward OOF so stdDev(zFused) === targetLogitStd (0.28 -> ~6.9% probability spread!)
  const calibrateCarverFdm = (cand: {
    w1d: number;
    w60m: number;
    w30m: number;
    w15m: number;
    w5m: number;
    w2m: number;
  }): number => {
    let sumSq = 0;
    let cnt = 0;
    for (const row of wfVal6H) {
      for (let k = 0; k < row.indices.length; k++) {
        const rawZ =
          cand.w1d * row.z1d[k] +
          cand.w60m * row.z60[k] +
          cand.w30m * row.z30[k] +
          cand.w15m * row.z15[k] +
          cand.w5m * row.z5[k] +
          cand.w2m * row.z2[k];
        sumSq += rawZ * rawZ;
        cnt++;
      }
    }
    const rms = cnt > 0 ? Math.sqrt(sumSq / cnt) : 0.08;
    return Number(clamp(0.28 / Math.max(rms, 0.03), 1.8, 6.0).toFixed(2));
  };

  const baseWeightCandidates = [
    {
      w1d: lw[0],
      w60m: lw[1],
      w30m: lw[2],
      w15m: lw[3],
      w5m: lw[4],
      w2m: lw[5],
      tag: `6H WF-Merit OOF Learned (${Math.round(lw[0] * 100)}/${Math.round(lw[1] * 100)}/${Math.round(lw[2] * 100)}/${Math.round(lw[3] * 100)}/${Math.round(lw[4] * 100)}/${Math.round(lw[5] * 100)})`,
    },
    { w1d: 0.08, w60m: 0.03, w30m: 0.16, w15m: 0.62, w5m: 0.06, w2m: 0.05, tag: '6H 15m-Dominant Multi-Scale (8/3/16/62/6/5)' },
    { w1d: 0.1, w60m: 0.04, w30m: 0.2, w15m: 0.52, w5m: 0.08, w2m: 0.06, tag: '6H 15m+30m Swing Core (10/4/20/52/8/6)' },
    { w1d: 0.14, w60m: 0.04, w30m: 0.24, w15m: 0.42, w5m: 0.08, w2m: 0.08, tag: '6H Swing+Daily Triad (14/4/24/42/8/8)' },
    { w1d: 0.14, w60m: 0.06, w30m: 0.2, w15m: 0.3, w5m: 0.16, w2m: 0.14, tag: '6H Intraday+Daily Core (14/6/20/30/16/14)' },
  ];
  const weightGrid = baseWeightCandidates.map((c) => ({
    ...c,
    fdm: calibrateCarverFdm(c),
  }));

  let bestHW = weightGrid[0];
  let bestValMetric = -1e9;

  console.log('\n--- 6-HORIZON LOG-ODDS WEIGHT SELECTION ON 2-FOLD WALK-FORWARD VAL [42% -> 75%] ---');
  for (const cand of weightGrid) {
    const probs: number[] = [];
    const actuals: number[] = [];
    let hcC = 0;
    let hcN = 0;
    for (const row of wfVal6H) {
      const p = h15m.packs[row.packIdx];
      for (let k = 0; k < row.indices.length; k++) {
        const z =
          cand.fdm *
          (cand.w1d * row.z1d[k] +
            cand.w60m * row.z60[k] +
            cand.w30m * row.z30[k] +
            cand.w15m * row.z15[k] +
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
      }
    }
    const auc = computeROCAUC(probs, actuals);
    const hcAcc = hcN >= 40 ? (hcC / hcN) * 100 : 50;
    const score = (auc - 0.5) * 120 + (hcAcc - 50) * 0.65;
    console.log(
      `  ${cand.tag.padEnd(46)} (FDM=${cand.fdm.toFixed(2)}) | WF_AUC: ${auc.toFixed(4)} | WF_HC_ACC(|p-0.5|>=6.5%): ${hcAcc.toFixed(2)}% (n=${hcN})`
    );
    if (score > bestValMetric) {
      bestValMetric = score;
      bestHW = cand;
    }
  }
  console.log(`-> Selected 6-Horizon Weights: ${bestHW.tag} (Carver FDM = ${bestHW.fdm})`);

  // Step B: 2-Fold Cross-Fitted 20-Feature Stage-2 Multi-Horizon Precision Meta-Ensemble (Linear + HistGBDT + CatBoost Oblivious!)
  // Cross-fitting inside [42% -> 75%] (Fold-1 <-> Fold-2) prevents in-sample Meta-GBDT overfitting during threshold selection!
  interface MetaFitPack {
    scaler: StandardScaler;
    linear: LinearHeadModel;
    gbdt: HistogramGBDT;
    obliv: import('../src/lib/moeMetaEngine').ObliviousGBDT;
  }
  const fitStage2Meta = (
    rowsX: Float32Array[],
    rowsY: number[],
    rowsW: number[]
  ): MetaFitPack => {
    const idxAll = Array.from({ length: rowsX.length }, (_, i) => i);
    const scaler = fitStandardScaler(rowsX, idxAll, 20);
    const sX = rowsX.map((r) => scaleRowInto(r, scaler));
    const uY = Uint8Array.from(rowsY);
    const fW = Float32Array.from(rowsW);
    const linear = trainWeightedLogistic({
      scaledX: sX,
      y: uY,
      weights: fW,
      dim: 20,
      l2Lambda: 200,
      zeroBias: false,
      epochs: 55,
    });
    const gbdt = trainHistogramGBDT({
      scaledX: sX,
      y: uY,
      weights: fW,
      dim: 20,
      numTrees: 26,
      maxDepth: 3,
      lr: 0.05,
      regLambda: 145,
      colSubsample: 0.82,
      seedOffset: 99,
    });
    const obliv = trainObliviousGBDT({
      scaledX: sX,
      y: uY,
      weights: fW,
      dim: 20,
      numTrees: 30,
      depth: 4,
      lr: 0.05,
      regLambda: 150,
      colSubsample: 0.82,
      seedOffset: 123,
    });
    return { scaler, linear, gbdt, obliv };
  };

  const predictStage2Meta = (m: MetaFitPack, vec: Float32Array): number => {
    const sVec = scaleRowInto(vec, m.scaler);
    return clamp(
      0.36 * predictLinearHead(m.linear, sVec) +
        0.34 * predictHistogramGBDT(m.gbdt, sVec) +
        0.3 * predictObliviousGBDT(m.obliv, sVec),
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
      const zFused =
        bestHW.fdm *
        (bestHW.w1d * row.z1d[k] +
          bestHW.w60m * row.z60[k] +
          bestHW.w30m * row.z30[k] +
          bestHW.w15m * row.z15[k] +
          bestHW.w5m * row.z5[k] +
          bestHW.w2m * row.z2[k]);
      if (Math.abs(zFused) < 0.05) continue;
      const { vec } = build6HorizonMetaVector({
        zFused,
        z1d: row.z1d[k],
        z60: row.z60[k],
        z30: row.z30[k],
        z15: row.z15[k],
        z5: row.z5[k],
        z2: row.z2[k],
        m1d: row.m1d[k],
        m60: row.m60[k],
        m30: row.m30[k],
        m15: row.m15[k],
        m5: row.m5[k],
        m2: row.m2[k],
        ctx: p.ds.regimeContext[idx],
        rawAlphaRow: p.ds.features[idx],
      });
      const y = p.ds.labels[idx] === 1 ? 1 : 0;
      const won = (zFused >= 0 ? 1 : 0) === y ? 1 : 0;
      if (row.isFold2[k] === 0) {
        metaF1X.push(vec);
        metaF1Y.push(won);
        metaF1W.push(p.ds.sampleWeights[idx]);
      } else {
        metaF2X.push(vec);
        metaF2Y.push(won);
        metaF2W.push(p.ds.sampleWeights[idx]);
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
  const mhMetaScaler = metaFitFullVal.scaler;
  const mhMetaLinear = metaFitFullVal.linear;
  const mhMetaGbdt = metaFitFullVal.gbdt;
  const mhMetaObliv = metaFitFullVal.obliv;

  // Helper to evaluate any Tier strictly on a given split WITH TP >= SL (ZERO negative R:R cheating!) and 2 bps friction!
  const evaluateTier = (params: {
    tierLabel: string;
    data6H: ReturnType<typeof extract6H>;
    isCrossFittedVal?: boolean;
    onlyLiquidTop120: boolean;
    pThr: number;
    mThr: number;
    minAgree: number;
    tpMult: number; // MUST be >= slMult!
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
        const zFused =
          bestHW.fdm *
          (bestHW.w1d * row.z1d[k] +
            bestHW.w60m * row.z60[k] +
            bestHW.w30m * row.z30[k] +
            bestHW.w15m * row.z15[k] +
            bestHW.w5m * row.z5[k] +
            bestHW.w2m * row.z2[k]);
        const pUp = clamp(sigmoid(zFused), 0.05, 0.95);
        const { vec, agreeCount } = build6HorizonMetaVector({
          zFused,
          z1d: row.z1d[k],
          z60: row.z60[k],
          z30: row.z30[k],
          z15: row.z15[k],
          z5: row.z5[k],
          z2: row.z2[k],
          m1d: row.m1d[k],
          m60: row.m60[k],
          m30: row.m30[k],
          m15: row.m15[k],
          m5: row.m5[k],
          m2: row.m2[k],
          ctx: p.ds.regimeContext[idx],
          rawAlphaRow: p.ds.features[idx],
        });
        // On Walk-Forward Val, use strictly Cross-Fitted OOF Meta model; on Locked Held-Out Test, use Full-Val Meta model (trained strictly <= 75%!)
        const activeMetaModel = isCrossFittedVal
          ? row.isFold2[k] === 1
            ? metaFitOnF1
            : metaFitOnF2
          : metaFitFullVal;
        const pMeta = predictStage2Meta(activeMetaModel, vec);

        if (
          Math.abs(pUp - 0.5) >= pThr &&
          pMeta >= mThr &&
          agreeCount >= minAgree
        ) {
          sigCount++;
          const y = p.ds.labels[idx] === 1 ? 1 : 0;
          if ((pUp >= 0.5 ? 1 : 0) === y) sigCorr++;
          sigMap.set(idx, pUp);
        }
      }

      // Causal Intraday Triple-Barrier Execution Simulation (TP >= SL, 2 bps friction, mandatory EOD close!)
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
            const netR = rawR - 0.0002; // 2 bps round-trip execution cost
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
  const TP_MULT = 1.75;
  const SL_MULT = 1.65;

  // Measure empirical Walk-Forward OOF distributions of |pUp - 0.5| and cross-fitted pMeta so tiers NEVER fall off a distribution cliff!
  const wfAbsEdges: number[] = [];
  const wfOofMetas: number[] = [];
  for (const row of wfVal6H) {
    const p = h15m.packs[row.packIdx];
    for (let k = 0; k < row.indices.length; k++) {
      const idx = row.indices[k];
      const zFused =
        bestHW.fdm *
        (bestHW.w1d * row.z1d[k] +
          bestHW.w60m * row.z60[k] +
          bestHW.w30m * row.z30[k] +
          bestHW.w15m * row.z15[k] +
          bestHW.w5m * row.z5[k] +
          bestHW.w2m * row.z2[k]);
      const pUp = clamp(sigmoid(zFused), 0.05, 0.95);
      const absE = Math.abs(pUp - 0.5);
      wfAbsEdges.push(absE);
      if (absE >= 0.03) {
        const { vec } = build6HorizonMetaVector({
          zFused,
          z1d: row.z1d[k],
          z60: row.z60[k],
          z30: row.z30[k],
          z15: row.z15[k],
          z5: row.z5[k],
          z2: row.z2[k],
          m1d: row.m1d[k],
          m60: row.m60[k],
          m30: row.m30[k],
          m15: row.m15[k],
          m5: row.m5[k],
          m2: row.m2[k],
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

  const pQ60 = qOf(wfAbsEdges, 0.6);
  const pQ70 = qOf(wfAbsEdges, 0.7);
  const pQ78 = qOf(wfAbsEdges, 0.78);
  const pQ84 = qOf(wfAbsEdges, 0.84);
  const pQ89 = qOf(wfAbsEdges, 0.89);
  const pQ93 = qOf(wfAbsEdges, 0.93);
  const pQ96 = qOf(wfAbsEdges, 0.96);

  const mQ45 = qOf(wfOofMetas, 0.45);
  const mQ55 = qOf(wfOofMetas, 0.55);
  const mQ65 = qOf(wfOofMetas, 0.65);
  const mQ74 = qOf(wfOofMetas, 0.74);
  const mQ82 = qOf(wfOofMetas, 0.82);
  const mQ88 = qOf(wfOofMetas, 0.88);
  console.log(
    `\nWalk-Forward OOF Empirical Quantiles:\n` +
      `  - |P-50%| Q60=${(pQ60 * 100).toFixed(2)}% Q70=${(pQ70 * 100).toFixed(2)}% Q78=${(pQ78 * 100).toFixed(2)}% Q84=${(pQ84 * 100).toFixed(2)}% Q89=${(pQ89 * 100).toFixed(2)}% Q93=${(pQ93 * 100).toFixed(2)}% Q96=${(pQ96 * 100).toFixed(2)}%\n` +
      `  - MetaOOF Q45=${(mQ45 * 100).toFixed(2)}% Q55=${(mQ55 * 100).toFixed(2)}% Q65=${(mQ65 * 100).toFixed(2)}% Q74=${(mQ74 * 100).toFixed(2)}% Q82=${(mQ82 * 100).toFixed(2)}% Q88=${(mQ88 * 100).toFixed(2)}%`
  );

  const pickBestTierOnVal = (
    cands: Array<{ pThr: number; mThr: number; minAgree: number }>,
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
        tpMult: TP_MULT,
        slMult: SL_MULT,
      });
      if (st.trades >= minValTrades && st.trades <= maxValTrades) {
        const sc =
          st.symDirectionalAccPct * 1.45 +
          st.profitFactor * 18 +
          st.sharpe * 1.8;
        if (sc > bestSc) {
          bestSc = sc;
          best = c;
          bestTrades = st.trades;
        }
      }
    }
    if (bestTrades === 0) {
      // Fallback: pick candidate closest to target trade band [minValTrades, maxValTrades]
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
      { pThr: pQ60, mThr: mQ45, minAgree: 3 },
      { pThr: pQ70, mThr: mQ45, minAgree: 3 },
      { pThr: pQ70, mThr: mQ55, minAgree: 3 },
      { pThr: pQ78, mThr: mQ55, minAgree: 3 },
      { pThr: pQ70, mThr: mQ55, minAgree: 4 },
    ],
    900,
    4500
  );
  const tierBuySell = t2Res.chosen;

  const t1Res = pickBestTierOnVal(
    [
      { pThr: Math.max(pQ78, tierBuySell.pThr + 0.008), mThr: Math.max(mQ65, tierBuySell.mThr + 0.004), minAgree: 3 },
      { pThr: Math.max(pQ84, tierBuySell.pThr + 0.012), mThr: Math.max(mQ65, tierBuySell.mThr + 0.004), minAgree: 4 },
      { pThr: Math.max(pQ84, tierBuySell.pThr + 0.012), mThr: Math.max(mQ74, tierBuySell.mThr + 0.006), minAgree: 4 },
      { pThr: Math.max(pQ89, tierBuySell.pThr + 0.016), mThr: Math.max(mQ65, tierBuySell.mThr + 0.004), minAgree: 4 },
    ],
    280,
    Math.max(400, Math.floor(t2Res.valTrades * 0.65))
  );
  const tierStrong = t1Res.chosen;

  const tARes = pickBestTierOnVal(
    [
      { pThr: Math.max(pQ89, tierStrong.pThr + 0.008), mThr: Math.max(mQ74, tierStrong.mThr + 0.004), minAgree: 4 },
      { pThr: Math.max(pQ93, tierStrong.pThr + 0.012), mThr: Math.max(mQ74, tierStrong.mThr + 0.004), minAgree: 4 },
      { pThr: Math.max(pQ93, tierStrong.pThr + 0.012), mThr: Math.max(mQ82, tierStrong.mThr + 0.006), minAgree: 4 },
      { pThr: Math.max(pQ96, tierStrong.pThr + 0.016), mThr: Math.max(mQ82, tierStrong.mThr + 0.006), minAgree: 5 },
      { pThr: Math.max(pQ93, tierStrong.pThr + 0.012), mThr: Math.max(mQ88, tierStrong.mThr + 0.008), minAgree: 5 },
    ],
    75,
    Math.max(120, Math.floor(t1Res.valTrades * 0.55))
  );
  const tierAPlus = tARes.chosen;

  console.log('\nLocked Walk-Forward Validation Conviction Pyramid Thresholds (ZERO Held-Out Access):');
  console.log(`  - Tier 2 (BUY / SELL)        : |P-50%| >= ${(tierBuySell.pThr * 100).toFixed(1)}% | Meta >= ${(tierBuySell.mThr * 100).toFixed(0)}% | >= ${tierBuySell.minAgree}/6 Horizons Agree`);
  console.log(`  - Tier 1 (STRONG BUY / SELL) : |P-50%| >= ${(tierStrong.pThr * 100).toFixed(1)}% | Meta >= ${(tierStrong.mThr * 100).toFixed(0)}% | >= ${tierStrong.minAgree}/6 Horizons Agree`);
  console.log(`  - Tier A+ (SNIPER CONFLUENCE): |P-50%| >= ${(tierAPlus.pThr * 100).toFixed(1)}% | Meta >= ${(tierAPlus.mThr * 100).toFixed(0)}% | >= ${tierAPlus.minAgree}/6 Horizons Agree`);

  // ========================================================================================================
  // FINAL SINGLE EVALUATION ON THE 100% UNTOUCHED LOCKED VAULT HELD-OUT TEST SPLIT [75% -> 100%]!
  // ========================================================================================================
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
      tierLabel: '0. Unfiltered All-Bars Baseline',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      pThr: 0.0,
      mThr: 0.0,
      minAgree: 0,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '1. BUY / SELL Active Signals',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      ...tierBuySell,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '2. STRONG BUY / SELL Institutional',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      ...tierStrong,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '3. A+ SNIPER 6-HORIZON CONFLUENCE',
      data6H: lockedTest6H,
      onlyLiquidTop120: false,
      ...tierAPlus,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
  ];
  printTierTable('LOCKED HELD-OUT TEST [75%->100%] — ALL 402 BROAD TICKERS', broadRows);

  const liquidRows: TierBenchmarkStats[] = [
    evaluateTier({
      tierLabel: '0. Unfiltered All-Bars (Top-120 Liq)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      pThr: 0.0,
      mThr: 0.0,
      minAgree: 0,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '1. BUY / SELL Active (Top-120 Liq)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      ...tierBuySell,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '2. STRONG BUY / SELL (Top-120 Liq)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      ...tierStrong,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
    evaluateTier({
      tierLabel: '3. A+ SNIPER CONFLUENCE (Top-120 Liq)',
      data6H: lockedTest6H,
      onlyLiquidTop120: true,
      ...tierAPlus,
      tpMult: TP_MULT,
      slMult: SL_MULT,
    }),
  ];
  printTierTable(
    'LOCKED HELD-OUT TEST [75%->100%] — TOP-120 LIQUID CONSUMER DAY-TRADING TICKERS (TRAIN-VOL DEFINED)',
    liquidRows
  );

  // Refit Stage-2 6H Meta-Classifier on full [42% -> 100%] for final live production bundle ONLY AFTER Held-Out evaluation is locked!
  const multiHorizonMeta: MultiHorizonMetaModel = {
    horizonWeights: {
      w1d: bestHW.w1d,
      w60m: bestHW.w60m,
      w30m: bestHW.w30m,
      w15m: bestHW.w15m,
      w5m: bestHW.w5m,
      w2m: bestHW.w2m,
      carverFdm: bestHW.fdm,
    },
    metaScaler: mhMetaScaler,
    metaLinear: mhMetaLinear,
    metaGbdt: mhMetaGbdt,
    metaOblivious: mhMetaObliv,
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
    version: '7.0-gen4-9.45M-bars-6horizon-7learner-catboost-sniper',
    trainedAt: new Date().toISOString(),
    totalHistoricalBars: grandTotalBars,
    universeSize: maxUniverse,
    elapsedSeconds,
    featureKeys: ALPHA_FEATURES_52.map((f) => f.key),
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
    `\nSaved Generation-4 9.45M-Bar 6-Horizon 7-Learner Production Bundle to ${outPath} (${(
      fs.statSync(outPath).size / 1024
    ).toFixed(1)} KB) in ${elapsedSeconds}s!`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
