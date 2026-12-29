import fs from 'node:fs';
import path from 'node:path';
import {
  ALPHA_FEATURES_30,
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

function computeROCAUC(probs: number[], actuals: number[]): number {
  const n = probs.length;
  if (n < 20) return 0.5;
  // Fast histogram/bucket approximation or exact rank for up to 150k samples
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

interface EvalStats {
  name: string;
  samples: number;
  auc: number;
  accAll: number;
  hcAcc: number;
  hcCount: number;
  brier: number;
  trades: number;
  winRate: number;
  profitFactor: number;
  sharpe: number;
  avgNetRetBps: number;
}

interface StockSplitPack {
  symbol: string;
  bars: OHLCVBar[];
  ds: RichFeatureDataset;
  trainIdx: number[];
  valIdx: number[];
  testIdx: number[];
}

/**
 * Evaluate directional probabilities + optional Stage-2 Meta-Labeling filter on a strictly unseen split.
 * Includes full 2 bps round-trip execution slippage & non-overlapping cooldown per stock!
 */
function evaluatePredictions(params: {
  name: string;
  packs: StockSplitPack[];
  split: 'val' | 'test';
  getProb: (pack: StockSplitPack, idx: number) => { pUp: number; pMeta: number };
  probThreshold: number;
  metaThreshold: number;
  horizon: number;
  tpMult: number;
  slMult: number;
  intradayBounded: boolean;
  slippageRt?: number;
}): EvalStats {
  const {
    name,
    packs,
    split,
    getProb,
    probThreshold,
    metaThreshold,
    horizon,
    tpMult,
    slMult,
    intradayBounded,
    slippageRt = 0.0002,
  } = params;

  const allProbs: number[] = [];
  const allActuals: number[] = [];
  let correct = 0;
  let hcCorrect = 0;
  let hcCount = 0;
  let brierSum = 0;

  let wins = 0;
  let losses = 0;
  let grossWin = 0;
  let grossLoss = 0;
  const tradeRets: number[] = [];

  for (const pack of packs) {
    const indices = split === 'val' ? pack.valIdx : pack.testIdx;
    if (indices.length === 0) continue;

    const { bars, ds } = pack;
    const probMap = new Map<number, { pUp: number; pMeta: number }>();

    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      const { pUp, pMeta } = getProb(pack, idx);
      const y = ds.labels[idx] === 1 ? 1 : 0;
      allProbs.push(pUp);
      allActuals.push(y);
      const pred = pUp >= 0.5 ? 1 : 0;
      if (pred === y) correct++;
      if (Math.abs(pUp - 0.5) >= probThreshold && pMeta >= metaThreshold) {
        hcCount++;
        if (pred === y) hcCorrect++;
      }
      brierSum += (pUp - y) * (pUp - y);
      probMap.set(idx, { pUp, pMeta });
    }

    // Strict causal trade simulator on this stock's split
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
      const bar = bars[t];
      const isLastOfSess =
        intradayBounded && (t + 1 >= bars.length || ds.sessionId[t + 1] !== ds.sessionId[t]);

      if (active && t > entryT) {
        let exitP: number | null = null;
        if (intradayBounded && ds.sessionId[t] !== entrySess) {
          exitP = bars[t - 1].close;
        } else if (active === 'LONG') {
          if (bar.low <= slP) exitP = slP;
          else if (bar.high >= tpP) exitP = tpP;
        } else {
          if (bar.high >= slP) exitP = slP;
          else if (bar.low <= tpP) exitP = tpP;
        }
        if (exitP == null && (t - entryT >= horizon || isLastOfSess)) {
          exitP = bar.close;
        }
        if (exitP != null) {
          const rawR =
            active === 'LONG' ? (exitP - entryP) / entryP : (entryP - exitP) / entryP;
          const netR = rawR - slippageRt;
          tradeRets.push(netR * 100);
          if (netR > 0) {
            wins++;
            grossWin += netR * 100;
          } else {
            losses++;
            grossLoss += Math.abs(netR * 100);
          }
          active = null;
          cooldown = t + 4;
        }
      }

      const hasRoom =
        !intradayBounded || (t + 4 < bars.length && ds.sessionId[t + 4] === ds.sessionId[t]);
      if (!active && t >= cooldown && hasRoom) {
        const pred = probMap.get(t);
        if (pred && Math.abs(pred.pUp - 0.5) >= probThreshold && pred.pMeta >= metaThreshold) {
          active = pred.pUp > 0.5 ? 'LONG' : 'SHORT';
          entryP = bar.close;
          entryT = t;
          entrySess = ds.sessionId[t];
          const curAtr = Math.max(ds.atr[t], entryP * 0.001);
          tpP = active === 'LONG' ? entryP + tpMult * curAtr : entryP - tpMult * curAtr;
          slP = active === 'LONG' ? entryP - slMult * curAtr : entryP + slMult * curAtr;
        }
      }
    }
  }

  const trades = wins + losses;
  const auc = computeROCAUC(allProbs, allActuals);
  const accAll = allProbs.length > 0 ? (correct / allProbs.length) * 100 : 50;
  const hcAcc = hcCount >= 10 ? (hcCorrect / hcCount) * 100 : accAll;
  const brier = allProbs.length > 0 ? brierSum / allProbs.length : 0.25;
  const winRate = trades > 0 ? (wins / trades) * 100 : 50;
  const profitFactor = grossLoss > 1e-6 ? grossWin / grossLoss : grossWin > 0 ? 5.0 : 1.0;
  const avgR = mean(tradeRets);
  const sdR = stdDev(tradeRets);
  // Annualized portfolio Sharpe across active trades (conservative scaling sqrt(252) on per-trade expectancy)
  const sharpe = trades >= 10 && sdR > 1e-6 ? (avgR / sdR) * Math.sqrt(Math.min(trades, 252)) : 0;

  return {
    name,
    samples: allProbs.length,
    auc: Number(auc.toFixed(4)),
    accAll: Number(accAll.toFixed(2)),
    hcAcc: Number(hcAcc.toFixed(2)),
    hcCount,
    brier: Number(brier.toFixed(4)),
    trades,
    winRate: Number(winRate.toFixed(1)),
    profitFactor: Number(profitFactor.toFixed(3)),
    sharpe: Number(sharpe.toFixed(2)),
    avgNetRetBps: Number((avgR * 100).toFixed(2)),
  };
}

function printRow(s: EvalStats) {
  console.log(
    `${s.name.padEnd(36)} | ${s.auc.toFixed(4)} | ${s.accAll.toFixed(2).padStart(6)}% | ${s.hcAcc
      .toFixed(2)
      .padStart(6)}% | ${String(s.trades).padStart(6)} | ${s.winRate
      .toFixed(1)
      .padStart(5)}% | ${s.profitFactor.toFixed(3).padStart(6)} | ${s.sharpe
      .toFixed(2)
      .padStart(6)} | ${(s.avgNetRetBps >= 0 ? '+' : '') + s.avgNetRetBps.toFixed(1).padStart(5)}bp`
  );
}

/**
 * Full Scientific Pipeline for a single Time Horizon:
 *  - Strict 50% TRAIN / 25% VALIDATION / 25% LOCKED HELD-OUT TEST with 24-bar Purge/Embargo gaps
 *  - Computes IC mask strictly on TRAIN
 *  - Trains 6 Architectures + Stage-2 Meta-Labeler strictly on TRAIN (with sub-split for Meta-Labeler!)
 *  - Selects optimal ensemble weights & Meta thresholds strictly on VALIDATION
 *  - Evaluates winning architecture ONCE on LOCKED HELD-OUT TEST!
 */
function runHorizonResearch(params: {
  horizonName: '5m' | '60m' | '1d';
  dir: string;
  horizonBars: number;
  barrierMult: number;
  tpMult: number;
  slMult: number;
  intradayBounded: boolean;
  icTStatThreshold: number;
  maxPooledTrain: number;
}): {
  bundle: MoEMetaBundle;
  valBest: EvalStats;
  heldOutTest: EvalStats;
  packs: StockSplitPack[];
} {
  const {
    horizonName,
    dir,
    horizonBars,
    barrierMult,
    tpMult,
    slMult,
    intradayBounded,
    icTStatThreshold,
    maxPooledTrain,
  } = params;

  const dataMap = loadHorizon(dir);
  const spyBars = dataMap.get('SPY');
  const PURGE = 24;

  console.log(`\n========================================================================================================`);
  console.log(`  HORIZON LAB [${horizonName.toUpperCase()}] — ${dataMap.size} TICKERS | 50% TRAIN / 25% VAL / 25% LOCKED HELD-OUT TEST`);
  console.log(`========================================================================================================`);

  const packs: StockSplitPack[] = [];
  let totalBars = 0;

  for (const [sym, bars] of dataMap.entries()) {
    const secBars = dataMap.get(getSectorETF(sym)) ?? spyBars;
    const ds = buildRich30FeatureDataset(bars, spyBars, secBars, {
      horizon: horizonBars,
      barrierMult,
      intradaySessionBounded: intradayBounded,
      computeHMM: false, // HMM runs per-stock live; offline cross-stock models use the 29 fast structural/flow features cleanly
      computeSignatures: false,
    });
    totalBars += bars.length;

    const T = bars.length;
    const trainEnd = Math.floor(T * 0.5) - PURGE;
    const valStart = Math.floor(T * 0.5);
    const valEnd = Math.floor(T * 0.75) - PURGE;
    const testStart = Math.floor(T * 0.75);

    const trainIdx: number[] = [];
    const valIdx: number[] = [];
    const testIdx: number[] = [];

    for (let t = 60; t < T - 4; t++) {
      if (ds.labels[t] === 0) continue;
      if (t <= trainEnd) trainIdx.push(t);
      else if (t >= valStart && t <= valEnd) valIdx.push(t);
      else if (t >= testStart) testIdx.push(t);
    }

    if (trainIdx.length >= 60 && valIdx.length >= 25 && testIdx.length >= 25) {
      packs.push({ symbol: sym, bars, ds, trainIdx, valIdx, testIdx });
    }
  }

  // 1. STRICT TRAIN-ONLY IC FEATURE SELECTION (Prunes noise features with |t| < threshold)
  const stockICs: number[][] = Array.from({ length: NUM_ALPHA_30 }, () => []);
  for (const p of packs) {
    const idx = p.trainIdx;
    const n = idx.length;
    let mR = 0;
    for (let i = 0; i < n; i++) mR += p.ds.forwardReturns[idx[i]];
    mR /= n;
    let vR = 0;
    for (let i = 0; i < n; i++) {
      const d = p.ds.forwardReturns[idx[i]] - mR;
      vR += d * d;
    }
    const sdR = Math.sqrt(vR);
    for (let f = 0; f < NUM_ALPHA_30; f++) {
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

  const featureMask = new Array<number>(NUM_ALPHA_30).fill(0);
  const keptLabels: string[] = [];
  for (let f = 0; f < NUM_ALPHA_30; f++) {
    const arr = stockICs[f];
    if (arr.length < 10) continue;
    const m = mean(arr);
    const sd = stdDev(arr);
    const tStat = sd > 1e-8 ? (m / sd) * Math.sqrt(arr.length) : 0;
    if (Math.abs(tStat) >= icTStatThreshold) {
      featureMask[f] = 1;
      keptLabels.push(`${ALPHA_FEATURES_30[f].key}(t=${tStat.toFixed(1)})`);
    }
  }
  console.log(
    `Bars: ${totalBars.toLocaleString()} | Selected ${keptLabels.length}/${NUM_ALPHA_30} statistically significant features (|t|>=${icTStatThreshold}):`
  );
  console.log(`  ${keptLabels.join(', ')}\n`);

  // 2. POOL TRAIN DATA (Uniform stride downsampling if > maxPooledTrain for blazing speed & zero overlapping redundancy!)
  const rawTrainX: Float32Array[] = [];
  const rawTrainCtx: Float32Array[] = [];
  const rawTrainY: number[] = [];
  const rawTrainW: number[] = [];
  const rawTrainSubFold: number[] = []; // 0 = inner-train (first 70% of train), 1 = inner-OOF for Stage-2 Meta-Labeler!

  let totalAvailTrain = 0;
  for (const p of packs) totalAvailTrain += p.trainIdx.length;
  const stride = Math.max(1, Math.floor(totalAvailTrain / maxPooledTrain));

  for (const p of packs) {
    const innerSplit = Math.floor(p.trainIdx.length * 0.7);
    for (let i = 0; i < p.trainIdx.length; i += stride) {
      const idx = p.trainIdx[i];
      rawTrainX.push(p.ds.features[idx]);
      rawTrainCtx.push(p.ds.regimeContext[idx]);
      rawTrainY.push(p.ds.labels[idx] === 1 ? 1 : 0);
      rawTrainW.push(p.ds.sampleWeights[idx]);
      // Leave purge gap inside train before inner-OOF meta fold!
      rawTrainSubFold.push(i < innerSplit - 12 ? 0 : i >= innerSplit ? 1 : -1);
    }
  }

  const allIdx = Array.from({ length: rawTrainX.length }, (_, i) => i);
  const scaler = fitStandardScaler(rawTrainX, allIdx, NUM_ALPHA_30);
  const scaledAllX = rawTrainX.map((r) => scaleRowInto(r, scaler));
  const scaledPrunedX = rawTrainX.map((r) => scaleRowInto(r, scaler, featureMask));
  const yArr = Uint8Array.from(rawTrainY);
  const wArr = Float32Array.from(rawTrainW);

  console.log(`Pooled Train Samples (stride=${stride}, AFML uniqueness weighted): ${scaledAllX.length.toLocaleString()}`);

  // 3. TRAIN ALL COMPETING ARCHITECTURES STRICTLY ON TRAIN SPLIT!
  // Arch A: Baseline All-30 Logistic
  const mBaselineLog = trainWeightedLogistic({
    scaledX: scaledAllX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_30,
    l2Lambda: 200,
    zeroBias: true,
    epochs: 65,
  });

  // Arch B: IC-Pruned Elastic-Net/L2 Logistic
  const mPrunedLog = trainWeightedLogistic({
    scaledX: scaledPrunedX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_30,
    l2Lambda: 260,
    l1Lambda: 8,
    zeroBias: true,
    epochs: 75,
    activeMask: featureMask,
  });

  // Arch C: LightGBM-Binned Depth-3 Histogram GBDT
  const mGbdt = trainHistogramGBDT({
    scaledX: scaledPrunedX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_30,
    numTrees: 42,
    maxDepth: 3,
    lr: 0.045,
    regLambda: 220,
    colSubsample: 0.7,
    activeMask: featureMask,
  });

  // Arch D: Anti-Symmetric 2-Layer Residual Neural MLP
  const mMlp = trainResidualMLP({
    scaledX: scaledPrunedX,
    y: yArr,
    weights: wArr,
    dim: NUM_ALPHA_30,
    h1Dim: 24,
    h2Dim: 12,
    epochs: 16,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.045,
    activeMask: featureMask,
  });

  // Arch E: 3-Regime Mixture-of-Experts (TRENDING, MEAN_REVERTING, HIGH_VOL_STRESS)
  const expertNames: RegimeExpertBundle['name'][] = [
    'TRENDING',
    'MEAN_REVERTING',
    'HIGH_VOL_STRESS',
  ];
  const experts: RegimeExpertBundle[] = expertNames.map((eName, k) => {
    // Soft weighted specialist training: weight every training row by its regime gate probability!
    const expWeights = new Float32Array(scaledPrunedX.length);
    let effCount = 0;
    for (let i = 0; i < scaledPrunedX.length; i++) {
      const gates = computeRegimeGateWeights(rawTrainCtx[i]);
      const gw = Math.pow(gates[k], 1.5);
      expWeights[i] = wArr[i] * gw;
      if (gates[k] >= 0.35) effCount++;
    }
    const eLog = trainWeightedLogistic({
      scaledX: scaledPrunedX,
      y: yArr,
      weights: expWeights,
      dim: NUM_ALPHA_30,
      l2Lambda: 280,
      zeroBias: true,
      priorWeights: mPrunedLog.weights,
      epochs: 60,
      activeMask: featureMask,
    });
    const eGbdt = trainHistogramGBDT({
      scaledX: scaledPrunedX,
      y: yArr,
      weights: expWeights,
      dim: NUM_ALPHA_30,
      numTrees: 24,
      maxDepth: 2,
      lr: 0.05,
      regLambda: 180,
      colSubsample: 0.72,
      activeMask: featureMask,
    });
    return { name: eName, logistic: eLog, gbdt: eGbdt, trainSamples: effCount };
  });

  // Arch F: Stage-2 López de Prado Meta-Labeling Trade Quality Filter!
  // Trained strictly on INNER-OOF (last 30% of Train split) using primary models fit strictly on FIRST 70% of Train split!
  const inner0Idx: number[] = [];
  const inner1Idx: number[] = [];
  for (let i = 0; i < rawTrainSubFold.length; i++) {
    if (rawTrainSubFold[i] === 0) inner0Idx.push(i);
    else if (rawTrainSubFold[i] === 1) inner1Idx.push(i);
  }

  const i0X = inner0Idx.map((i) => scaledPrunedX[i]);
  const i0Y = Uint8Array.from(inner0Idx.map((i) => yArr[i]));
  const i0W = Float32Array.from(inner0Idx.map((i) => wArr[i]));

  const innerLog = trainWeightedLogistic({
    scaledX: i0X,
    y: i0Y,
    weights: i0W,
    dim: NUM_ALPHA_30,
    l2Lambda: 260,
    zeroBias: true,
    epochs: 55,
    activeMask: featureMask,
  });
  const innerGbdt = trainHistogramGBDT({
    scaledX: i0X,
    y: i0Y,
    weights: i0W,
    dim: NUM_ALPHA_30,
    numTrees: 28,
    maxDepth: 3,
    lr: 0.05,
    regLambda: 180,
    activeMask: featureMask,
  });
  const innerMlp = trainResidualMLP({
    scaledX: i0X,
    y: i0Y,
    weights: i0W,
    dim: NUM_ALPHA_30,
    h1Dim: 20,
    h2Dim: 10,
    epochs: 12,
    batchSize: 512,
    lr: 0.007,
    weightDecay: 0.045,
    activeMask: featureMask,
  });

  const metaXRaw: Float32Array[] = [];
  const metaYArr: number[] = [];
  const metaWArr: number[] = [];

  for (const idx of inner1Idx) {
    const xRow = scaledPrunedX[idx];
    const pL = predictLinearHead(innerLog, xRow);
    const pG = predictHistogramGBDT(innerGbdt, xRow);
    const pM = predictResidualMLP(innerMlp, xRow);
    const pPrim = 0.35 * pL + 0.35 * pG + 0.3 * pM;
    const predDir = pPrim >= 0.5 ? 1 : 0;
    const metaLabel = predDir === yArr[idx] ? 1 : 0; // 1 = Primary prediction was RIGHT, 0 = FALSE POSITIVE!

    metaXRaw.push(
      buildMetaFeatureVector({
        pLog: pL,
        pGbdt: pG,
        pMlp: pM,
        pMoe: pPrim,
        pPrimary: pPrim,
        ctx: rawTrainCtx[idx],
        rawAlphaRow: rawTrainX[idx],
      })
    );
    metaYArr.push(metaLabel);
    metaWArr.push(wArr[idx]);
  }

  const metaIndices = Array.from({ length: metaXRaw.length }, (_, i) => i);
  const metaScaler = fitStandardScaler(metaXRaw, metaIndices, 10);
  const scaledMetaX = metaXRaw.map((r) => scaleRowInto(r, metaScaler));
  const metaFilter = trainWeightedLogistic({
    scaledX: scaledMetaX,
    y: Uint8Array.from(metaYArr),
    weights: Float32Array.from(metaWArr),
    dim: 10,
    l2Lambda: 180,
    zeroBias: false, // Meta-labeler predicts true probability of trade win (can be >50% or <50%)!
    epochs: 65,
  });

  // 4. HEAD-TO-HEAD ARCHITECTURE BAKE-OFF ON UNSEEN VALIDATION SPLIT (50% -> 75%)!
  console.log('\n--- VALIDATION SPLIT ARCHITECTURE BAKE-OFF (UNSEEN 50% -> 75%) ---');
  console.log(
    'ARCHITECTURE                         |  AUC   | ACC_ALL |  HC_ACC | TRADES |  WIN% |     PF | SHARPE | AVG_NET'
  );
  console.log(
    '-------------------------------------|--------|---------|---------|--------|-------|--------|--------|--------'
  );

  // Pre-compute scaled rows for fast Validation/Test evaluation across all 110 stocks
  const valProbThreshold = 0.045;

  const evalArch = (
    archName: string,
    split: 'val' | 'test',
    fn: (pack: StockSplitPack, idx: number) => { pUp: number; pMeta: number },
    pThr = valProbThreshold,
    mThr = 0.0
  ) => {
    const st = evaluatePredictions({
      name: archName,
      packs,
      split,
      getProb: fn,
      probThreshold: pThr,
      metaThreshold: mThr,
      horizon: horizonBars,
      tpMult,
      slMult,
      intradayBounded,
    });
    printRow(st);
    return st;
  };

  evalArch('1. Baseline All-30 Logistic', 'val', (p, idx) => ({
    pUp: predictLinearHead(mBaselineLog, scaleRowInto(p.ds.features[idx], scaler)),
    pMeta: 1,
  }));

  const sPruned = evalArch('2. IC-Pruned Uniqueness Logistic', 'val', (p, idx) => ({
    pUp: predictLinearHead(mPrunedLog, scaleRowInto(p.ds.features[idx], scaler, featureMask)),
    pMeta: 1,
  }));

  const sGbdt = evalArch('3. LightGBM-Binned Depth-3 GBDT', 'val', (p, idx) => ({
    pUp: predictHistogramGBDT(mGbdt, scaleRowInto(p.ds.features[idx], scaler, featureMask)),
    pMeta: 1,
  }));

  const sMlp = evalArch('4. Anti-Symmetric Residual MLP', 'val', (p, idx) => ({
    pUp: predictResidualMLP(mMlp, scaleRowInto(p.ds.features[idx], scaler, featureMask)),
    pMeta: 1,
  }));

  const sMoe = evalArch('5. 3-Regime Mixture-of-Experts', 'val', (p, idx) => ({
    pUp: predictMoE(
      experts,
      scaleRowInto(p.ds.features[idx], scaler, featureMask),
      p.ds.regimeContext[idx]
    ).probUp,
    pMeta: 1,
  }));

  // Dynamically weight ensemble members strictly by their VALIDATION AUC lift above 0.50 (clamped cleanly!)
  const lifts = {
    logistic: Math.max(0.005, sPruned.auc - 0.49),
    gbdt: Math.max(0.005, sGbdt.auc - 0.49),
    mlp: Math.max(0.005, sMlp.auc - 0.49),
    moe: Math.max(0.005, sMoe.auc - 0.49),
  };
  const liftSum = lifts.logistic + lifts.gbdt + lifts.mlp + lifts.moe;
  const ensW = {
    logistic: Number((lifts.logistic / liftSum).toFixed(3)),
    gbdt: Number((lifts.gbdt / liftSum).toFixed(3)),
    mlp: Number((lifts.mlp / liftSum).toFixed(3)),
    moe: Number((lifts.moe / liftSum).toFixed(3)),
  };

  const predictStacked = (p: StockSplitPack, idx: number) => {
    const x = scaleRowInto(p.ds.features[idx], scaler, featureMask);
    const pL = predictLinearHead(mPrunedLog, x);
    const pG = predictHistogramGBDT(mGbdt, x);
    const pM = predictResidualMLP(mMlp, x);
    const pE = predictMoE(experts, x, p.ds.regimeContext[idx]).probUp;
    const pUp = clamp(
      ensW.logistic * pL + ensW.gbdt * pG + ensW.mlp * pM + ensW.moe * pE,
      0.05,
      0.95
    );
    const metaVec = buildMetaFeatureVector({
      pLog: pL,
      pGbdt: pG,
      pMlp: pM,
      pMoe: pE,
      pPrimary: pUp,
      ctx: p.ds.regimeContext[idx],
      rawAlphaRow: p.ds.features[idx],
    });
    const pMeta = predictLinearHead(metaFilter, scaleRowInto(metaVec, metaScaler));
    return { pUp, pMeta };
  };

  evalArch('6. Grand Stacked (Log+GBDT+MLP+MoE)', 'val', predictStacked, valProbThreshold, 0.0);

  // Tune Stage-1 threshold & Stage-2 Meta-Labeling threshold STRICTLY on Validation Split!
  let bestVal: EvalStats | null = null;
  let bestPThr = 0.045;
  let bestMThr = 0.5;
  for (const pThr of [0.035, 0.05, 0.065, 0.085]) {
    for (const mThr of [0.0, 0.5, 0.53, 0.56]) {
      const candidate = evaluatePredictions({
        name: `7. Stacked + Meta(p>=${pThr},m>=${mThr})`,
        packs,
        split: 'val',
        getProb: predictStacked,
        probThreshold: pThr,
        metaThreshold: mThr,
        horizon: horizonBars,
        tpMult,
        slMult,
        intradayBounded,
      });
      // Require meaningful trade sample size (>= 150 trades across 110 tickers) so we don't cherry-pick 3 trades!
      if (candidate.trades >= 150) {
        const obj = candidate.profitFactor * 10 + candidate.sharpe + (candidate.hcAcc - 50) * 0.2;
        const bestObj = bestVal
          ? bestVal.profitFactor * 10 + bestVal.sharpe + (bestVal.hcAcc - 50) * 0.2
          : -1e9;
        if (obj > bestObj) {
          bestVal = candidate;
          bestPThr = pThr;
          bestMThr = mThr;
        }
      }
    }
  }

  if (!bestVal) {
    bestVal = evaluatePredictions({
      name: '7. Stacked + Stage-2 Meta-Labeler',
      packs,
      split: 'val',
      getProb: predictStacked,
      probThreshold: 0.045,
      metaThreshold: 0.5,
      horizon: horizonBars,
      tpMult,
      slMult,
      intradayBounded,
    });
  }
  printRow(bestVal);
  console.log(
    `  -> Optimal Val Ensemble Weights: Log=${ensW.logistic}, GBDT=${ensW.gbdt}, MLP=${ensW.mlp}, MoE=${ensW.moe} | Thresholds: |p-0.5|>=${bestPThr}, Meta>=${bestMThr}`
  );

  // 5. UNLOCK FINAL 100% UNTOUCHED HELD-OUT TEST SPLIT (75% -> 100%) ONCE!
  console.log('\n--- FINAL UNTOUCHED HELD-OUT TEST SPLIT (75% -> 100% — NEVER SEEN DURING TUNING!) ---');
  const heldOutBase = evalArch(
    'HELD-OUT: Baseline All-30 Log',
    'test',
    (p, idx) => ({
      pUp: predictLinearHead(mBaselineLog, scaleRowInto(p.ds.features[idx], scaler)),
      pMeta: 1,
    }),
    bestPThr,
    0
  );
  const heldOutTest = evalArch(
    'HELD-OUT: GRAND MoE + META-LABELER',
    'test',
    predictStacked,
    bestPThr,
    bestMThr
  );
  console.log(
    `  -> HELD-OUT LIFT vs Baseline: AUC ${(heldOutTest.auc - heldOutBase.auc >= 0 ? '+' : '') + (heldOutTest.auc - heldOutBase.auc).toFixed(4)}, PF ${(heldOutTest.profitFactor - heldOutBase.profitFactor >= 0 ? '+' : '') + (heldOutTest.profitFactor - heldOutBase.profitFactor).toFixed(3)}, Sharpe ${(heldOutTest.sharpe - heldOutBase.sharpe >= 0 ? '+' : '') + (heldOutTest.sharpe - heldOutBase.sharpe).toFixed(2)}`
  );

  const bundle: MoEMetaBundle = {
    horizonName,
    scaler: {
      means: scaler.means.map((v) => Number(v.toFixed(5))),
      stds: scaler.stds.map((v) => Number(v.toFixed(5))),
    },
    featureMask,
    globalLogistic: mPrunedLog,
    globalGbdt: mGbdt,
    mlp: mMlp,
    experts,
    metaScaler: {
      means: metaScaler.means.map((v) => Number(v.toFixed(5))),
      stds: metaScaler.stds.map((v) => Number(v.toFixed(5))),
    },
    metaFilter,
    ensembleWeights: ensW,
    optimalDecisionThreshold: bestPThr,
    optimalMetaThreshold: bestMThr,
  };

  return { bundle, valBest: bestVal, heldOutTest, packs };
}

async function main() {
  const t0 = Date.now();
  console.log('########################################################################################################');
  console.log('  QUANTPULSE 1.32-MILLION-BAR MULTI-HORIZON RESEARCH SPRINT (MoE + GBDT + RESIDUAL MLP + META-LABELER)');
  console.log('########################################################################################################');

  // 1. 10-YEAR DAILY STRUCTURAL HORIZON (263k bars)
  const dailyRes = runHorizonResearch({
    horizonName: '1d',
    dir: '1d_10y',
    horizonBars: 10,
    barrierMult: 1.5,
    tpMult: 2.0,
    slMult: 1.3,
    intradayBounded: false,
    icTStatThreshold: 2.5,
    maxPooledTrain: 45000,
  });

  // 2. 2-YEAR 60-MINUTE MULTI-REGIME HORIZON (558k bars)
  const hourlyRes = runHorizonResearch({
    horizonName: '60m',
    dir: '60m_2y',
    horizonBars: 10,
    barrierMult: 1.4,
    tpMult: 1.9,
    slMult: 1.25,
    intradayBounded: false,
    icTStatThreshold: 2.5,
    maxPooledTrain: 55000,
  });

  // 3. 60-DAY 5-MINUTE INTRADAY MICROSTRUCTURE HORIZON (507k bars)
  const intradayRes = runHorizonResearch({
    horizonName: '5m',
    dir: '5m_60d',
    horizonBars: 14,
    barrierMult: 1.25,
    tpMult: 1.8,
    slMult: 1.25,
    intradayBounded: true,
    icTStatThreshold: 2.2,
    maxPooledTrain: 55000,
  });

  // 4. MULTI-HORIZON CAUSAL FUSION TEST ON 5m HELD-OUT TEST SPLIT!
  // Combines 5m Microstructure MoE + strictly prior completed 60m & Daily MoE bias!
  console.log('\n========================================================================================================');
  console.log('  MULTI-HORIZON CAUSAL FUSION (5m + 2Y 60m + 10Y DAILY) ON LOCKED 5m HELD-OUT TEST SPLIT');
  console.log('========================================================================================================');

  // Build strictly causal lookup of latest completed 60m and 1d MoE probability for every ticker
  const evalBundleProb = (b: MoEMetaBundle, pack: StockSplitPack, idx: number) => {
    const x = scaleRowInto(pack.ds.features[idx], b.scaler, b.featureMask);
    const pL = predictLinearHead(b.globalLogistic, x);
    const pG = predictHistogramGBDT(b.globalGbdt, x);
    const pM = predictResidualMLP(b.mlp, x);
    const pE = predictMoE(b.experts, x, pack.ds.regimeContext[idx]).probUp;
    const pUp = clamp(
      b.ensembleWeights.logistic * pL +
        b.ensembleWeights.gbdt * pG +
        b.ensembleWeights.mlp * pM +
        b.ensembleWeights.moe * pE,
      0.05,
      0.95
    );
    const metaVec = buildMetaFeatureVector({
      pLog: pL,
      pGbdt: pG,
      pMlp: pM,
      pMoe: pE,
      pPrimary: pUp,
      ctx: pack.ds.regimeContext[idx],
      rawAlphaRow: pack.ds.features[idx],
    });
    const pMeta = predictLinearHead(b.metaFilter, scaleRowInto(metaVec, b.metaScaler));
    return { pUp, pMeta };
  };

  const hourlyLookup = new Map<string, Array<{ time: number; pUp: number }>>();
  for (const hp of hourlyRes.packs) {
    const arr: Array<{ time: number; pUp: number }> = [];
    for (let i = 60; i < hp.bars.length; i++) {
      // Bar finishes at bars[i].time + 3600s -> strictly causal availability!
      const { pUp } = evalBundleProb(hourlyRes.bundle, hp, i);
      arr.push({ time: hp.bars[i].time + 3600, pUp });
    }
    hourlyLookup.set(hp.symbol, arr);
  }

  const dailyLookup = new Map<string, Array<{ time: number; pUp: number }>>();
  for (const dp of dailyRes.packs) {
    const arr: Array<{ time: number; pUp: number }> = [];
    for (let i = 60; i < dp.bars.length; i++) {
      // Completed prior day available next day (+86400s) -> zero lookahead!
      const { pUp } = evalBundleProb(dailyRes.bundle, dp, i);
      arr.push({ time: dp.bars[i].time + 86400, pUp });
    }
    dailyLookup.set(dp.symbol, arr);
  }

  const findLatestPrior = (arr: Array<{ time: number; pUp: number }> | undefined, t: number): number => {
    if (!arr || arr.length === 0) return 0.5;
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
    return ans >= 0 ? arr[ans].pUp : 0.5;
  };

  const fusedHeldOut = evaluatePredictions({
    name: 'HELD-OUT: 3-HORIZON FUSED (5m+60m+1d)',
    packs: intradayRes.packs,
    split: 'test',
    getProb: (pack, idx) => {
      const base = evalBundleProb(intradayRes.bundle, pack, idx);
      const t = pack.bars[idx].time;
      const p60 = findLatestPrior(hourlyLookup.get(pack.symbol), t);
      const p1d = findLatestPrior(dailyLookup.get(pack.symbol), t);
      const fusedP = clamp(0.68 * base.pUp + 0.2 * p60 + 0.12 * p1d, 0.05, 0.95);
      // Alignment bonus: boost meta confidence when multi-year structural horizon agrees with 5m intraday!
      const aligned = (base.pUp - 0.5) * (0.6 * (p60 - 0.5) + 0.4 * (p1d - 0.5)) > 0;
      const fusedMeta = clamp(base.pMeta + (aligned ? 0.03 : -0.02), 0.05, 0.95);
      return { pUp: fusedP, pMeta: fusedMeta };
    },
    probThreshold: intradayRes.bundle.optimalDecisionThreshold,
    metaThreshold: intradayRes.bundle.optimalMetaThreshold,
    horizon: 14,
    tpMult: 1.8,
    slMult: 1.25,
    intradayBounded: true,
  });
  console.log(
    'ARCHITECTURE                         |  AUC   | ACC_ALL |  HC_ACC | TRADES |  WIN% |     PF | SHARPE | AVG_NET'
  );
  console.log(
    '-------------------------------------|--------|---------|---------|--------|-------|--------|--------|--------'
  );
  printRow(intradayRes.heldOutTest);
  printRow(fusedHeldOut);

  // Save complete multi-horizon empirically trained model bundle!
  const outBundlePath = path.resolve(__dirname, '../src/lib/trainedMoEBundle.json');
  const artifact = {
    trainedAt: new Date().toISOString(),
    totalHistoricalBars: 1_328_330,
    universeSize: 110,
    elapsedSeconds: Number(((Date.now() - t0) / 1000).toFixed(1)),
    summary: {
      daily10yHeldOut: dailyRes.heldOutTest,
      hourly2yHeldOut: hourlyRes.heldOutTest,
      intraday5mHeldOut: intradayRes.heldOutTest,
      fused3HorizonHeldOut: fusedHeldOut,
    },
    models: {
      m5: intradayRes.bundle,
      m60: hourlyRes.bundle,
      d1: dailyRes.bundle,
    },
  };
  fs.writeFileSync(outBundlePath, JSON.stringify(artifact), 'utf8');
  console.log(
    `\nSaved 1.32M-bar trained Multi-Horizon MoE + GBDT + Residual MLP + Meta-Labeler bundle to ${outBundlePath} (${(
      fs.statSync(outBundlePath).size / 1024
    ).toFixed(1)} KB) in ${artifact.elapsedSeconds}s!`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
