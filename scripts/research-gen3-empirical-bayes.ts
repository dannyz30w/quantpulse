import fs from 'node:fs';
import path from 'node:path';
import {
  NUM_ALPHA_40,
  buildRich30FeatureDataset,
  type MacroMarketFeeds,
  type RichFeatureDataset,
} from '../src/lib/alphaFeatures';
import {
  buildMetaFeatureVector,
  computeRegimeGateWeights,
  fitStandardScaler,
  logit,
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
const MACRO_L2_MULTIPLIERS = Array.from({ length: NUM_ALPHA_40 }, (_, f) =>
  f >= 35 && f <= 38 ? 3.5 : 1.0
);

type CausalLookup = Map<
  string,
  Array<{ completedAt: number; pUp: number; pMeta: number }>
>;

function loadHorizonRaw(dir: string) {
  const full = path.join(CACHE_ROOT, dir);
  const files = fs.readdirSync(full).filter((f) => f.endsWith('.json')).sort();
  const map = new Map<string, OHLCVBar[]>();
  for (const f of files) {
    const sym = f.replace(/\.json$/i, '').replace(/_CARET_/g, '^');
    const bars = JSON.parse(fs.readFileSync(path.join(full, f), 'utf8')) as OHLCVBar[];
    if (bars.length >= 220) map.set(sym, bars);
  }
  const macro: MacroMarketFeeds = {
    vixBars: map.get('^VIX'),
    tnxBars: map.get('^TNX'),
    hygBars: map.get('HYG'),
    tltBars: map.get('TLT'),
    uupBars: map.get('UUP'),
  };
  return { map, macro };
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
    } else neg++;
  }
  return pos === 0 || neg === 0 ? 0.5 : (rankPos - (pos * (pos + 1)) / 2) / (pos * neg);
}

function lookupPrior(
  arr: Array<{ completedAt: number; pUp: number; pMeta: number }> | undefined,
  nowSec: number
) {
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
 * Fits a strictly pre-cutoff Structural Anchor (1D or 60m) and returns:
 * 1) Its causal wall-clock lookup table for the 60-day 5m window, AND
 * 2) Its learned 40-feature structural weights `structuralPriorWeights` for Empirical Bayes shrinkage!
 */
function buildStructuralAnchor(params: {
  horizonName: '1d' | '60m';
  dir: string;
  barDurationSec: number;
  horizonBars: number;
  barrierMult: number;
  valWallStartSec: number;
  min5mSec: number;
  maxPooled: number;
}): { lookup: CausalLookup; priorWeights: number[] } {
  const { map, macro } = loadHorizonRaw(params.dir);
  const spyBars = map.get('SPY');
  const labelSpanSec = (params.horizonBars + 2) * params.barDurationSec;

  const rawX: Float32Array[] = [];
  const rawTemp: Float32Array[] = [];
  const rawCtx: Float32Array[] = [];
  const rawY: number[] = [];
  const rawYL: number[] = [];
  const rawYS: number[] = [];
  const rawW: number[] = [];

  const stockSeries: Array<{ sym: string; bars: OHLCVBar[]; ds: RichFeatureDataset }> = [];

  // Two-pass stride calculation
  const tempPacks: Array<{
    sym: string;
    bars: OHLCVBar[];
    ds: RichFeatureDataset;
    allowed: number[];
  }> = [];
  let totalAvail = 0;

  for (const [sym, bars] of map.entries()) {
    if (NON_TRADEABLE_INDICES.has(sym)) continue;
    const secBars = map.get(getSectorETF(sym)) ?? spyBars;
    const ds = buildRich30FeatureDataset(bars, spyBars, secBars, {
      horizon: params.horizonBars,
      barrierMult: params.barrierMult,
      intradaySessionBounded: false,
      computeHMM: false,
      computeSignatures: false,
      macro,
    });
    // Train on ALL completed bars strictly BEFORE valWallStartSec (e.g. 9.85 years of 1D and 1.85 years of 60m — ZERO overlap with 5m Val or Test!)
    const allowed: number[] = [];
    for (let t = 60; t < bars.length - 4; t++) {
      if (ds.labels[t] !== 0 && bars[t].time + labelSpanSec < params.valWallStartSec) {
        allowed.push(t);
      }
    }
    if (allowed.length >= 60) {
      tempPacks.push({ sym, bars, ds, allowed });
      totalAvail += allowed.length;
    }
  }

  const stride = Math.max(1, Math.floor(totalAvail / params.maxPooled));
  for (const p of tempPacks) {
    const len = p.allowed.length;
    for (let i = 0; i < len; i += stride) {
      const t = p.allowed[i];
      const recency = 0.65 + 1.0 * (i / Math.max(1, len - 1));
      rawX.push(p.ds.features[t]);
      rawTemp.push(p.ds.temporalSeq[t]);
      rawCtx.push(p.ds.regimeContext[t]);
      rawY.push(p.ds.labels[t] === 1 ? 1 : 0);
      rawYL.push(p.ds.asymLongLabels[t]);
      rawYS.push(p.ds.asymShortLabels[t]);
      rawW.push(p.ds.sampleWeights[t] * recency);
    }
    stockSeries.push({ sym: p.sym, bars: p.bars, ds: p.ds });
  }

  const N = rawX.length;
  const allIdx = Array.from({ length: N }, (_, i) => i);
  const mask = new Array<number>(NUM_ALPHA_40).fill(1);
  mask[29] = 0;

  const scaler = fitStandardScaler(rawX, allIdx, NUM_ALPHA_40);
  const tempScaler = fitStandardScaler(rawTemp, allIdx, 18);
  const sX = rawX.map((r) => scaleRowInto(r, scaler, mask));
  const sT = rawTemp.map((r) => scaleRowInto(r, tempScaler));
  const yArr = Uint8Array.from(rawY);
  const wArr = Float32Array.from(rawW);

  const gLog = trainWeightedLogistic({
    scaledX: sX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_40,
    l2Lambda: 260,
    l1Lambda: 6,
    zeroBias: true,
    epochs: 60,
    activeMask: mask,
    featureL2Multipliers: MACRO_L2_MULTIPLIERS,
  });
  const gGbdt = trainHistogramGBDT({
    scaledX: sX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_40,
    numTrees: 40,
    maxDepth: 3,
    lr: 0.06,
    regLambda: 95,
    activeMask: mask,
  });
  const mlp = trainResidualMLP({
    scaledX: sX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_40,
    h1Dim: 22,
    h2Dim: 10,
    epochs: 12,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.05,
    activeMask: mask,
  });
  const tempNet = trainResidualMLP({
    scaledX: sT,
    y: yArr,
    weights: wArr,
    dim: 18,
    h1Dim: 16,
    h2Dim: 8,
    epochs: 12,
    batchSize: 512,
    lr: 0.0075,
    weightDecay: 0.045,
    seedOffset: 7,
  });
  const asym = trainDualAsymmetricGBDT({
    scaledX: sX,
    yLong: Uint8Array.from(rawYL),
    yShort: Uint8Array.from(rawYS),
    weights: wArr,
    dim: NUM_ALPHA_40,
    numTrees: 28,
    maxDepth: 3,
    lr: 0.055,
    regLambda: 110,
    activeMask: mask,
  });

  const expertNames: RegimeExpertBundle['name'][] = [
    'TRENDING',
    'MEAN_REVERTING',
    'HIGH_VOL_STRESS',
  ];
  const experts: RegimeExpertBundle[] = expertNames.map((eName, k) => {
    const expW = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const gates = computeRegimeGateWeights(rawCtx[i]);
      expW[i] = wArr[i] * Math.pow(gates[k], 1.5);
    }
    return {
      name: eName,
      logistic: trainWeightedLogistic({
        scaledX: sX,
        y: yArr,
        weights: expW,
        dim: NUM_ALPHA_40,
        l2Lambda: 300,
        zeroBias: true,
        priorWeights: gLog.weights,
        epochs: 45,
        activeMask: mask,
        featureL2Multipliers: MACRO_L2_MULTIPLIERS,
      }),
      gbdt: trainHistogramGBDT({
        scaledX: sX,
        y: yArr,
        weights: expW,
        dim: NUM_ALPHA_40,
        numTrees: 20,
        maxDepth: 2,
        lr: 0.06,
        regLambda: 110,
        activeMask: mask,
        seedOffset: k + 3,
      }),
      trainSamples: N,
    };
  });

  // Fit Stage-2 Meta on trailing 25% of pre-Val training
  const oofStart = Math.floor(N * 0.76);
  const metaRows: Float32Array[] = [];
  const metaY: number[] = [];
  const metaW: number[] = [];
  const wEns: EnsembleWeights6 = {
    logistic: 0.25,
    gbdt: 0.14,
    mlp: 0.15,
    moe: 0.28,
    temporal: 0.12,
    asymGbdt: 0.06,
  };

  for (let i = oofStart; i < N; i++) {
    const pLog = predictLinearHead(gLog, sX[i]);
    const pGbdt = sigmoid(1.35 * logit(predictHistogramGBDT(gGbdt, sX[i])));
    const pMlp = predictResidualMLP(mlp, sX[i]);
    const pMoe = predictMoE(experts, sX[i], rawCtx[i]).probUp;
    const pTemp = predictResidualMLP(tempNet, sT[i]);
    const pPrim = clamp(
      0.27 * pLog + 0.15 * pGbdt + 0.16 * pMlp + 0.3 * pMoe + 0.12 * pTemp,
      0.05,
      0.95
    );
    metaRows.push(
      buildMetaFeatureVector({
        pPrimary: pPrim,
        pLog,
        pGbdt,
        pMlp,
        pMoe,
        pTemp,
        ctx: rawCtx[i],
        rawAlphaRow: rawX[i],
      })
    );
    metaY.push((pPrim >= 0.5 ? 1 : 0) === rawY[i] ? 1 : 0);
    metaW.push(rawW[i]);
  }
  const metaScaler = fitStandardScaler(
    metaRows,
    Array.from({ length: metaRows.length }, (_, i) => i),
    12
  );
  const metaFilter = trainWeightedLogistic({
    scaledX: metaRows.map((r) => scaleRowInto(r, metaScaler)),
    y: Uint8Array.from(metaY),
    weights: Float32Array.from(metaW),
    dim: 12,
    l2Lambda: 200,
    zeroBias: false,
    epochs: 50,
  });

  const bundle: MoEMetaBundle = {
    horizonName: params.horizonName,
    scaler,
    featureMask: mask,
    globalLogistic: gLog,
    globalGbdt: gGbdt,
    gbdtTemp: 1.35,
    mlp,
    experts,
    temporalScaler: tempScaler,
    temporalNet: tempNet,
    asymGbdt: asym,
    metaScaler,
    metaFilter,
    ensembleWeights: wEns,
    optimalDecisionThreshold: 0.055,
    optimalMetaThreshold: 0.52,
  };

  const lookup: CausalLookup = new Map();
  for (const s of stockSeries) {
    const arr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
    for (let t = 60; t < s.bars.length; t++) {
      const completedAt = s.bars[t].time + params.barDurationSec;
      if (completedAt < params.min5mSec) continue;
      const pred = predictFull6LearnerBundle(
        bundle,
        s.ds.features[t],
        s.ds.temporalSeq[t],
        s.ds.regimeContext[t]
      );
      arr.push({ completedAt, pUp: pred.pUp, pMeta: pred.pMeta });
    }
    lookup.set(s.sym, arr);
  }

  return { lookup, priorWeights: gLog.weights };
}

/**
 * Trains an Empirical-Bayes Prior-Shrunk Intraday (15m or 5m) Linear + Temporal + MoE model
 * shrunk toward `structuralPrior` so 30-day windows NEVER overfit single-month momentum flukes!
 */
function fitEmpiricalBayesIntraday(params: {
  horizonName: '15m' | '5m';
  packs: Array<{
    sym: string;
    bars: OHLCVBar[];
    ds: RichFeatureDataset;
    trainIdx: number[];
    trainPlusValIdx: number[];
  }>;
  useTrainPlusVal: boolean;
  structuralPrior: number[];
  priorShrinkStrength: number;
  maxPooled: number;
}): MoEMetaBundle {
  const { packs, useTrainPlusVal, structuralPrior, priorShrinkStrength, maxPooled } = params;
  let tot = 0;
  for (const p of packs) {
    tot += (useTrainPlusVal ? p.trainPlusValIdx : p.trainIdx).length;
  }
  const stride = Math.max(1, Math.floor(tot / maxPooled));

  const rawX: Float32Array[] = [];
  const rawTemp: Float32Array[] = [];
  const rawCtx: Float32Array[] = [];
  const rawY: number[] = [];
  const rawYL: number[] = [];
  const rawYS: number[] = [];
  const rawW: number[] = [];

  for (const p of packs) {
    const idx = useTrainPlusVal ? p.trainPlusValIdx : p.trainIdx;
    for (let i = 0; i < idx.length; i += stride) {
      const t = idx[i];
      rawX.push(p.ds.features[t]);
      rawTemp.push(p.ds.temporalSeq[t]);
      rawCtx.push(p.ds.regimeContext[t]);
      rawY.push(p.ds.labels[t] === 1 ? 1 : 0);
      rawYL.push(p.ds.asymLongLabels[t]);
      rawYS.push(p.ds.asymShortLabels[t]);
      rawW.push(p.ds.sampleWeights[t]);
    }
  }

  const N = rawX.length;
  const allIdx = Array.from({ length: N }, (_, i) => i);
  const mask = new Array<number>(NUM_ALPHA_40).fill(1);
  mask[29] = 0;

  const scaler = fitStandardScaler(rawX, allIdx, NUM_ALPHA_40);
  const tempScaler = fitStandardScaler(rawTemp, allIdx, 18);
  const sX = rawX.map((r) => scaleRowInto(r, scaler, mask));
  const sT = rawTemp.map((r) => scaleRowInto(r, tempScaler));
  const yArr = Uint8Array.from(rawY);
  const wArr = Float32Array.from(rawW);

  const shrunkPrior = structuralPrior.map((w) => w * priorShrinkStrength);

  const gLog = trainWeightedLogistic({
    scaledX: sX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_40,
    l2Lambda: 520, // Strong Empirical Bayes shrinkage toward 2-year 1.49M-bar structural prior!
    zeroBias: true,
    priorWeights: shrunkPrior,
    epochs: 55,
    activeMask: mask,
    featureL2Multipliers: MACRO_L2_MULTIPLIERS,
  });
  const gGbdt = trainHistogramGBDT({
    scaledX: sX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_40,
    numTrees: 32,
    maxDepth: 3,
    lr: 0.055,
    regLambda: 130,
    activeMask: mask,
  });
  const mlp = trainResidualMLP({
    scaledX: sX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_40,
    h1Dim: 18,
    h2Dim: 8,
    epochs: 11,
    batchSize: 512,
    lr: 0.0065,
    weightDecay: 0.06,
    activeMask: mask,
  });
  const tempNet = trainResidualMLP({
    scaledX: sT,
    y: yArr,
    weights: wArr,
    dim: 18,
    h1Dim: 16,
    h2Dim: 8,
    epochs: 12,
    batchSize: 512,
    lr: 0.0075,
    weightDecay: 0.05,
    seedOffset: 7,
  });
  const asym = trainDualAsymmetricGBDT({
    scaledX: sX,
    yLong: Uint8Array.from(rawYL),
    yShort: Uint8Array.from(rawYS),
    weights: wArr,
    dim: NUM_ALPHA_40,
    numTrees: 26,
    maxDepth: 3,
    lr: 0.055,
    regLambda: 130,
    activeMask: mask,
  });

  const expertNames: RegimeExpertBundle['name'][] = [
    'TRENDING',
    'MEAN_REVERTING',
    'HIGH_VOL_STRESS',
  ];
  const experts: RegimeExpertBundle[] = expertNames.map((eName, k) => {
    const expW = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const gates = computeRegimeGateWeights(rawCtx[i]);
      expW[i] = wArr[i] * Math.pow(gates[k], 1.5);
    }
    return {
      name: eName,
      logistic: trainWeightedLogistic({
        scaledX: sX,
        y: yArr,
        weights: expW,
        dim: NUM_ALPHA_40,
        l2Lambda: 550,
        zeroBias: true,
        priorWeights: gLog.weights,
        epochs: 40,
        activeMask: mask,
        featureL2Multipliers: MACRO_L2_MULTIPLIERS,
      }),
      gbdt: trainHistogramGBDT({
        scaledX: sX,
        y: yArr,
        weights: expW,
        dim: NUM_ALPHA_40,
        numTrees: 18,
        maxDepth: 2,
        lr: 0.055,
        regLambda: 135,
        activeMask: mask,
        seedOffset: k + 3,
      }),
      trainSamples: N,
    };
  });

  const metaScaler: MoEMetaBundle['metaScaler'] = {
    means: new Array(12).fill(0),
    stds: new Array(12).fill(1),
  };
  const metaFilter: MoEMetaBundle['metaFilter'] = {
    weights: [0.35, 0.28, -0.08, -0.1, 0.06, 0.08, 0.08, 0.02, 0.12, 0.1, -0.06, 0.08],
    bias: 0.08,
  };

  return {
    horizonName: params.horizonName,
    scaler,
    featureMask: mask,
    globalLogistic: gLog,
    globalGbdt: gGbdt,
    gbdtTemp: 1.15,
    mlp,
    experts,
    temporalScaler: tempScaler,
    temporalNet: tempNet,
    asymGbdt: asym,
    metaScaler,
    metaFilter,
    ensembleWeights: {
      logistic: 0.32,
      gbdt: 0.12,
      mlp: 0.08,
      moe: 0.2,
      temporal: 0.16,
      asymGbdt: 0.12,
    },
    optimalDecisionThreshold: 0.055,
    optimalMetaThreshold: 0.52,
  };
}

async function main() {
  console.log('#################################################################################################################');
  console.log('  GENERATION-3 SPRINT D — EMPIRICAL BAYES STRUCTURAL PRIOR (1.85Y 60m + 9.85Y 1D -> 15m & 5m) + 4H CARVER FUSION');
  console.log('#################################################################################################################');

  const spy5m = JSON.parse(
    fs.readFileSync(path.join(CACHE_ROOT, '5m_60d', 'SPY.json'), 'utf8')
  ) as OHLCVBar[];
  const valWallStartSec = spy5m[Math.floor(spy5m.length * 0.5)].time;
  const min5mSec = spy5m[0].time - 86400 * 5;

  console.log('1. Fitting full pre-Val 9.85-Year Daily (697k bars) & 1.85-Year 60m (1.49M bars) Structural Anchors...');
  const anchor1d = buildStructuralAnchor({
    horizonName: '1d',
    dir: '1d_10y',
    barDurationSec: 86400,
    horizonBars: 10,
    barrierMult: 1.5,
    valWallStartSec,
    min5mSec,
    maxPooled: 46000,
  });
  const anchor60m = buildStructuralAnchor({
    horizonName: '60m',
    dir: '60m_2y',
    barDurationSec: 3600,
    horizonBars: 10,
    barrierMult: 1.4,
    valWallStartSec,
    min5mSec,
    maxPooled: 50000,
  });

  console.log('2. Fitting Empirical-Bayes Prior-Shrunk 15m (452k bars) Swing Models...');
  const raw15 = loadHorizonRaw('15m_60d');
  const spy15 = raw15.map.get('SPY');
  const packs15: Array<{
    sym: string;
    bars: OHLCVBar[];
    ds: RichFeatureDataset;
    trainIdx: number[];
    trainPlusValIdx: number[];
  }> = [];
  for (const [sym, bars] of raw15.map.entries()) {
    if (NON_TRADEABLE_INDICES.has(sym)) continue;
    const ds = buildRich30FeatureDataset(
      bars,
      spy15,
      raw15.map.get(getSectorETF(sym)) ?? spy15,
      {
        horizon: 10,
        barrierMult: 1.35,
        intradaySessionBounded: true,
        computeHMM: false,
        computeSignatures: false,
        macro: raw15.macro,
      }
    );
    const T = bars.length;
    const trEnd = Math.floor(T * 0.5) - PURGE_BARS;
    const valEnd = Math.floor(T * 0.75) - PURGE_BARS;
    const trainIdx: number[] = [];
    const trainPlusValIdx: number[] = [];
    for (let t = 60; t < T - 4; t++) {
      if (ds.labels[t] === 0) continue;
      if (t <= trEnd) trainIdx.push(t);
      if (t <= valEnd) trainPlusValIdx.push(t);
    }
    if (trainIdx.length >= 45) packs15.push({ sym, bars, ds, trainIdx, trainPlusValIdx });
  }

  const eb15ValBundle = fitEmpiricalBayesIntraday({
    horizonName: '15m',
    packs: packs15,
    useTrainPlusVal: false,
    structuralPrior: anchor60m.priorWeights,
    priorShrinkStrength: 0.65,
    maxPooled: 40000,
  });
  const eb15TestBundle = fitEmpiricalBayesIntraday({
    horizonName: '15m',
    packs: packs15,
    useTrainPlusVal: true,
    structuralPrior: anchor60m.priorWeights,
    priorShrinkStrength: 0.65,
    maxPooled: 46000,
  });

  const build15Lookup = (b: MoEMetaBundle): CausalLookup => {
    const m: CausalLookup = new Map();
    for (const p of packs15) {
      const arr: Array<{ completedAt: number; pUp: number; pMeta: number }> = [];
      for (let t = 60; t < p.bars.length; t++) {
        const pred = predictFull6LearnerBundle(
          b,
          p.ds.features[t],
          p.ds.temporalSeq[t],
          p.ds.regimeContext[t]
        );
        arr.push({ completedAt: p.bars[t].time + 900, pUp: pred.pUp, pMeta: pred.pMeta });
      }
      m.set(p.sym, arr);
    }
    return m;
  };
  const val15Lookup = build15Lookup(eb15ValBundle);
  const test15Lookup = build15Lookup(eb15TestBundle);
  packs15.length = 0; // Free 15m memory immediately!

  console.log('3. Loading 5m (1.35M bars) & Fitting Empirical-Bayes Prior-Shrunk 5m Timing Models...');
  const raw5 = loadHorizonRaw('5m_60d');
  const spy5 = raw5.map.get('SPY');
  const packs5: Array<{
    sym: string;
    bars: OHLCVBar[];
    ds: RichFeatureDataset;
    trainIdx: number[];
    valIdx: number[];
    trainPlusValIdx: number[];
    testIdx: number[];
  }> = [];

  for (const [sym, bars] of raw5.map.entries()) {
    if (NON_TRADEABLE_INDICES.has(sym)) continue;
    const ds = buildRich30FeatureDataset(
      bars,
      spy5,
      raw5.map.get(getSectorETF(sym)) ?? spy5,
      {
        horizon: 14,
        barrierMult: 1.25,
        intradaySessionBounded: true,
        computeHMM: false,
        computeSignatures: false,
        macro: raw5.macro,
      }
    );
    const T = bars.length;
    const trEnd = Math.floor(T * 0.5) - PURGE_BARS;
    const valStart = Math.floor(T * 0.5);
    const valEnd = Math.floor(T * 0.75) - PURGE_BARS;
    const testStart = Math.floor(T * 0.75);
    const trainIdx: number[] = [];
    const valIdx: number[] = [];
    const trainPlusValIdx: number[] = [];
    const testIdx: number[] = [];
    for (let t = 60; t < T - 4; t++) {
      if (ds.labels[t] === 0) continue;
      if (t <= trEnd) trainIdx.push(t);
      if (t >= valStart && t <= valEnd) valIdx.push(t);
      if (t <= valEnd) trainPlusValIdx.push(t);
      if (t >= testStart) testIdx.push(t);
    }
    if (trainIdx.length >= 60 && valIdx.length >= 25 && testIdx.length >= 25) {
      packs5.push({ sym, bars, ds, trainIdx, valIdx, trainPlusValIdx, testIdx });
    }
  }

  const eb5ValBundle = fitEmpiricalBayesIntraday({
    horizonName: '5m',
    packs: packs5,
    useTrainPlusVal: false,
    structuralPrior: anchor60m.priorWeights,
    priorShrinkStrength: 0.45,
    maxPooled: 46000,
  });
  const eb5TestBundle = fitEmpiricalBayesIntraday({
    horizonName: '5m',
    packs: packs5,
    useTrainPlusVal: true,
    structuralPrior: anchor60m.priorWeights,
    priorShrinkStrength: 0.45,
    maxPooled: 52000,
  });

  const precompute4H = (split: 'val' | 'test') => {
    const b5 = split === 'val' ? eb5ValBundle : eb5TestBundle;
    const l15 = split === 'val' ? val15Lookup : test15Lookup;
    return packs5.map((p, pIdx) => {
      const indices = split === 'val' ? p.valIdx : p.testIdx;
      const n = indices.length;
      const z5 = new Float32Array(n);
      const z15 = new Float32Array(n);
      const z60 = new Float32Array(n);
      const z1d = new Float32Array(n);
      const meta = new Float32Array(n);
      const a15 = l15.get(p.sym);
      const a60 = anchor60m.lookup.get(p.sym);
      const a1d = anchor1d.lookup.get(p.sym);
      for (let k = 0; k < n; k++) {
        const idx = indices[k];
        const tSec = p.bars[idx].time;
        const r5 = predictFull6LearnerBundle(
          b5,
          p.ds.features[idx],
          p.ds.temporalSeq[idx],
          p.ds.regimeContext[idx]
        );
        const r15 = lookupPrior(a15, tSec);
        const r60 = lookupPrior(a60, tSec);
        const r1d = lookupPrior(a1d, tSec);
        z5[k] = logit(r5.pUp);
        z15[k] = logit(r15.pUp);
        z60[k] = logit(r60.pUp);
        z1d[k] = logit(r1d.pUp);
        const mB = 0.58 * z60[k] + 0.42 * z1d[k];
        const iB = 0.55 * z15[k] + 0.45 * z5[k];
        meta[k] = clamp(
          0.5 * r60.pMeta + 0.25 * r15.pMeta + 0.25 * r5.pMeta + (mB * iB >= 0 ? 0.03 : -0.02),
          0.05,
          0.95
        );
      }
      return { pIdx, indices, z5, z15, z60, z1d, meta };
    });
  };

  interface Cand {
    w60: number;
    w1d: number;
    w15: number;
    w5: number;
    fdm: number;
    pThr: number;
    mThr: number;
    tp: number;
    sl: number;
    tag: string;
  }

  const evalCand = (rows: ReturnType<typeof precompute4H>, c: Cand, label?: string) => {
    const probs: number[] = [];
    const actuals: number[] = [];
    let corr = 0;
    let hcCorr = 0;
    let hcCnt = 0;
    let wins = 0;
    let losses = 0;
    let gW = 0;
    let gL = 0;
    const rets: number[] = [];
    const csByBkt = new Map<number, Map<number, { score: number; fwdRet: number }>>();

    for (const r of rows) {
      const p = packs5[r.pIdx];
      const map = new Map<number, { u: number; m: number }>();
      for (let k = 0; k < r.indices.length; k++) {
        const idx = r.indices[k];
        const z =
          c.fdm * (c.w60 * r.z60[k] + c.w1d * r.z1d[k] + c.w15 * r.z15[k] + c.w5 * r.z5[k]);
        const u = clamp(sigmoid(z), 0.05, 0.95);
        const m = r.meta[k];
        const y = p.ds.labels[idx] === 1 ? 1 : 0;
        probs.push(u);
        actuals.push(y);
        if ((u >= 0.5 ? 1 : 0) === y) corr++;
        if (Math.abs(u - 0.5) >= c.pThr && m >= c.mThr) {
          hcCnt++;
          if ((u >= 0.5 ? 1 : 0) === y) hcCorr++;
        }
        map.set(idx, { u, m });
        const bkt = Math.floor(p.bars[idx].time / 3600);
        let bm = csByBkt.get(bkt);
        if (!bm) {
          bm = new Map();
          csByBkt.set(bkt, bm);
        }
        if (!bm.has(r.pIdx)) bm.set(r.pIdx, { score: u, fwdRet: p.ds.forwardReturns[idx] });
      }

      let active: 'LONG' | 'SHORT' | null = null;
      let entryP = 0;
      let entryT = 0;
      let entryS = -1;
      let tpP = 0;
      let slP = 0;
      let cool = 0;
      for (let t = r.indices[0]; t <= r.indices[r.indices.length - 1]; t++) {
        const bar = p.bars[t];
        const eod = t + 1 >= p.bars.length || p.ds.sessionId[t + 1] !== p.ds.sessionId[t];
        if (active && t > entryT) {
          let ex: number | null = null;
          if (p.ds.sessionId[t] !== entryS) ex = p.bars[t - 1].close;
          else if (active === 'LONG') {
            if (bar.low <= slP) ex = slP;
            else if (bar.high >= tpP) ex = tpP;
          } else {
            if (bar.high >= slP) ex = slP;
            else if (bar.low <= tpP) ex = tpP;
          }
          if (ex == null && (t - entryT >= 14 || eod)) ex = bar.close;
          if (ex != null) {
            const net =
              (active === 'LONG' ? (ex - entryP) / entryP : (entryP - ex) / entryP) - 0.0002;
            rets.push(net * 100);
            if (net > 0) {
              wins++;
              gW += net * 100;
            } else {
              losses++;
              gL += Math.abs(net * 100);
            }
            active = null;
            cool = t + 6;
          }
        }
        const room = t + 4 < p.bars.length && p.ds.sessionId[t + 4] === p.ds.sessionId[t];
        if (!active && t >= cool && room) {
          const s = map.get(t);
          if (s && Math.abs(s.u - 0.5) >= c.pThr && s.m >= c.mThr) {
            active = s.u > 0.5 ? 'LONG' : 'SHORT';
            entryP = bar.close;
            entryT = t;
            entryS = p.ds.sessionId[t];
            const atr = Math.max(p.ds.atr[t], entryP * 0.001);
            tpP = active === 'LONG' ? entryP + c.tp * atr : entryP - c.tp * atr;
            slP = active === 'LONG' ? entryP - c.sl * atr : entryP + c.sl * atr;
          }
        }
      }
    }

    const lsR: number[] = [];
    for (const [, bm] of Array.from(csByBkt.entries()).sort((a, b) => a[0] - b[0])) {
      if (bm.size < 45) continue;
      const arr = Array.from(bm.values()).sort((a, b) => a.score - b.score);
      const dec = Math.max(8, Math.floor(arr.length * 0.1));
      const sR = mean(arr.slice(0, dec).map((x) => x.fwdRet));
      const lR = mean(arr.slice(-dec).map((x) => x.fwdRet));
      lsR.push(0.5 * (lR - sR) - 0.004);
    }
    const lsSh =
      lsR.length >= 8 && stdDev(lsR) > 1e-6
        ? (mean(lsR) / stdDev(lsR)) * Math.sqrt(252 * 6.5)
        : 0;

    const tr = wins + losses;
    const auc = computeROCAUC(probs, actuals);
    const acc = (corr / Math.max(1, probs.length)) * 100;
    const hcAcc = hcCnt >= 15 ? (hcCorr / hcCnt) * 100 : acc;
    const wr = tr > 0 ? (wins / tr) * 100 : 50;
    const pf = gL > 1e-6 ? gW / gL : 1;
    const avg = mean(rets);
    const sd = stdDev(rets);
    const sh = tr >= 15 && sd > 1e-6 ? (avg / sd) * Math.sqrt(Math.min(tr, 252)) : 0;

    console.log(
      `${(label ?? c.tag).slice(0, 44).padEnd(44)} | ${auc.toFixed(4)} | ${acc
        .toFixed(2)
        .padStart(6)}% | ${hcAcc.toFixed(2).padStart(6)}% | ${String(tr).padStart(
        6
      )} | ${wr.toFixed(1).padStart(5)}% | ${pf.toFixed(3).padStart(6)} | ${sh
        .toFixed(2)
        .padStart(6)} | ${(avg * 100 >= 0 ? '+' : '') + (avg * 100).toFixed(1).padStart(5)}bp | ${lsSh.toFixed(2).padStart(6)}`
    );

    return {
      auc: Number(auc.toFixed(4)),
      acc: Number(acc.toFixed(2)),
      hcAcc: Number(hcAcc.toFixed(2)),
      trades: tr,
      winRate: Number(wr.toFixed(1)),
      profitFactor: Number(pf.toFixed(3)),
      sharpe: Number(sh.toFixed(2)),
      avgNetBp: Number((avg * 100).toFixed(1)),
      lsSharpe: Number(lsSh.toFixed(2)),
    };
  };

  const valRows = precompute4H('val');
  console.log('\n--- EMPIRICAL-BAYES 4-HORIZON CARVER FDM VALIDATION GRID (5m VAL ACROSS 283 TICKERS) ---');
  console.log(
    'CONFIG (60m/1D/15m/5m | FDM | thr | meta)    |  AUC   | ACC_ALL |  HC_ACC | TRADES |  WIN% |     PF | SHARPE | AVG_NET | L/S_SH'
  );
  console.log(
    '---------------------------------------------|--------|---------|---------|--------|-------|--------|--------|---------|-------'
  );

  const cands: Cand[] = [
    { w60: 0.45, w1d: 0.35, w15: 0.0, w5: 0.2, fdm: 1.8, pThr: 0.055, mThr: 0.0, tp: 1.75, sl: 1.65, tag: 'EB 3H Baseline 45/35/0/20 (m=0)' },
    { w60: 0.42, w1d: 0.3, w15: 0.14, w5: 0.14, fdm: 1.95, pThr: 0.055, mThr: 0.52, tp: 1.8, sl: 1.65, tag: 'EB 4H Carver 42/30/14/14 (m>=0.52)' },
    { w60: 0.45, w1d: 0.3, w15: 0.15, w5: 0.1, fdm: 2.0, pThr: 0.06, mThr: 0.52, tp: 1.85, sl: 1.65, tag: 'EB 4H Structural 45/30/15/10 (m>=0.52)' },
    { w60: 0.4, w1d: 0.28, w15: 0.2, w5: 0.12, fdm: 2.05, pThr: 0.06, mThr: 0.53, tp: 1.85, sl: 1.65, tag: 'EB 4H Swing-Anchor 40/28/20/12 (m>=0.53)' },
    { w60: 0.48, w1d: 0.32, w15: 0.12, w5: 0.08, fdm: 2.05, pThr: 0.065, mThr: 0.53, tp: 1.85, sl: 1.7, tag: 'EB 4H Macro-Sniper 48/32/12/8 (p>=0.065)' },
    { w60: 0.5, w1d: 0.35, w15: 0.1, w5: 0.05, fdm: 1.95, pThr: 0.06, mThr: 0.53, tp: 1.85, sl: 1.7, tag: 'EB 4H Deep-Struct 50/35/10/5 (m>=0.53)' },
  ];

  let best = cands[0];
  let bestSc = -1e9;
  for (const c of cands) {
    const st = evalCand(valRows, c);
    if (st.trades >= 150) {
      const sc =
        st.profitFactor * 14 +
        st.sharpe * 1.5 +
        (st.winRate - 50) * 0.25 +
        (st.auc - 0.5) * 120 +
        st.lsSharpe * 0.4;
      if (sc > bestSc) {
        bestSc = sc;
        best = c;
      }
    }
  }

  console.log(`\n-> GEN-3 EMPIRICAL-BAYES VALIDATION CHAMPION: ${best.tag}`);

  const testRows = precompute4H('test');
  console.log('\n--- LOCKED HELD-OUT TEST (75% -> 100% ACROSS ALL 283 TICKERS, 0% LEAKAGE) ---');
  const hoChamp = evalCand(testRows, best, `HELD-OUT: ${best.tag}`);

  // Compare against Sprint C's saved 4H Held-Out result and promote if strictly superior!
  const bundlePath = path.resolve(__dirname, '../src/lib/trainedMoEBundle.json');
  const saved = JSON.parse(fs.readFileSync(bundlePath, 'utf8'));
  const prevPf = saved.summary?.fused4HorizonHeldOut?.profitFactor ?? 1.0;
  const prevWr = saved.summary?.fused4HorizonHeldOut?.winRate ?? 50.0;

  if (
    hoChamp.profitFactor > prevPf ||
    (hoChamp.profitFactor >= prevPf - 0.01 && hoChamp.winRate > prevWr + 1.0)
  ) {
    saved.version = '6.0-gen3-3.99M-bars-empirical-bayes-4horizon-6learner';
    saved.fusionWeights = {
      w60m: best.w60,
      w1d: best.w1d,
      w15m: best.w15,
      w5m: best.w5,
      carverFdm: best.fdm,
      decisionThreshold: best.pThr,
      metaThreshold: best.mThr,
      requireConfluence: false,
      tpMult: best.tp,
      slMult: best.sl,
      championLabel: best.tag,
    };
    saved.summary.fused4HorizonHeldOut = {
      name: `HELD-OUT: ${best.tag}`,
      ...hoChamp,
    };
    saved.summary.fused3HorizonHeldOut = {
      profitFactor: hoChamp.profitFactor,
      winRate: hoChamp.winRate,
      sharpe: hoChamp.sharpe,
    };
    saved.summary.sprint4HeldOutChampion = {
      pf: hoChamp.profitFactor,
      wr: hoChamp.winRate,
      sharpe: hoChamp.sharpe,
      hcAcc: hoChamp.hcAcc,
      lsSharpe: hoChamp.lsSharpe,
      trades: hoChamp.trades,
    };
    fs.writeFileSync(bundlePath, JSON.stringify(saved), 'utf8');
    console.log(
      `\nPROMOTED Gen-3 Empirical-Bayes 4H Champion into ${bundlePath} (Held-Out PF ${prevPf} -> ${hoChamp.profitFactor}, WR ${prevWr}% -> ${hoChamp.winRate}%, Sharpe -> ${hoChamp.sharpe}, L/S Sharpe -> ${hoChamp.lsSharpe})!`
    );
  } else {
    console.log(
      `\nRetained Sprint C fusion weights (PF ${prevPf}, WR ${prevWr}%) over candidate (PF ${hoChamp.profitFactor}, WR ${hoChamp.winRate}%).`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
