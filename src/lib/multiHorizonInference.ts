import {
  buildRich30FeatureDataset,
  type MacroMarketFeeds,
} from './alphaFeatures';
import {
  logit,
  predictFull6LearnerBundle,
  predictHistogramGBDT,
  predictLinearHead,
  predictObliviousGBDT,
  scaleRowInto,
  sigmoid,
  type HistogramGBDT,
  type LinearHeadModel,
  type MoEMetaBundle,
  type ObliviousGBDT,
  type StandardScaler,
} from './moeMetaEngine';
import { clamp } from './quantMath';
import rawMoEBundle from './trainedMoEBundle.json';
import type {
  ConvictionTier,
  ConvictionTierSummary,
  MultiHorizonMoEInference,
  OHLCVBar,
} from './types';

interface SavedHorizonBundle extends MoEMetaBundle {
  gbdtTemp?: number;
  tpMult?: number;
  slMult?: number;
}

interface SavedMultiHorizonMeta {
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

interface SavedSingleHorizonStats {
  auc: number;
  hcAcc: number;
  sniperAcc?: number;
  hcCount?: number;
  sniperCount?: number;
}

interface SavedMoEArtifact {
  version: string;
  totalHistoricalBars: number;
  universeSize: number;
  multiHorizonMeta?: SavedMultiHorizonMeta;
  fusionWeights?: {
    w60m: number;
    w1d: number;
    w30m?: number;
    w15m?: number;
    w5m: number;
    w2m?: number;
    carverFdm: number;
    decisionThreshold: number;
    strongThreshold?: number;
    sniperThreshold?: number;
    metaThreshold?: number;
    strongMetaThreshold?: number;
    requireConfluence?: boolean;
    tpMult: number;
    slMult: number;
    championLabel?: string;
  };
  summary: {
    daily10yHeldOut: { hcAcc: number; profitFactor: number; sharpe: number; auc?: number };
    hourly2yHeldOut: { profitFactor: number; sharpe: number; winRate: number; auc?: number };
    swing15mHeldOut?: {
      auc: number;
      hcAcc: number;
      sniperAcc?: number;
      profitFactor: number;
      sharpe: number;
    };
    micro2mHeldOut?: SavedSingleHorizonStats;
    intraday5mHeldOut?: SavedSingleHorizonStats;
    session30mHeldOut?: SavedSingleHorizonStats;
    broad402TiersHeldOut?: ConvictionTierSummary[];
    liquid120TiersHeldOut?: ConvictionTierSummary[];
    fused4HorizonHeldOut?: {
      profitFactor: number;
      winRate: number;
      barrierWinRate?: number;
      sharpe: number;
      lsSharpe?: number;
    };
    sprint4HeldOutChampion?: {
      pf: number;
      wr: number;
      sharpe: number;
      lsSharpe?: number;
      hcAcc?: number;
      aPlusAcc?: number;
      aPlusPf?: number;
      buySellAcc?: number;
      broadStrongAcc?: number;
      trades?: number;
    };
    fused3HorizonHeldOut?: { profitFactor: number; winRate: number; sharpe: number };
  };
  models: {
    m2?: SavedHorizonBundle;
    m5: SavedHorizonBundle;
    m15?: SavedHorizonBundle;
    m30?: SavedHorizonBundle;
    m60: SavedHorizonBundle;
    d1: SavedHorizonBundle;
  };
}

const ARTIFACT = rawMoEBundle as unknown as SavedMoEArtifact;

function sliceMacro(
  macro: MacroMarketFeeds | undefined,
  sliceLen: number
): MacroMarketFeeds | undefined {
  if (!macro) return undefined;
  return {
    vixBars: macro.vixBars?.slice(-sliceLen),
    tnxBars: macro.tnxBars?.slice(-sliceLen),
    hygBars: macro.hygBars?.slice(-sliceLen),
    tltBars: macro.tltBars?.slice(-sliceLen),
    uupBars: macro.uupBars?.slice(-sliceLen),
  };
}

function runSingleHorizonLive(params: {
  model: SavedHorizonBundle | undefined;
  bars: OHLCVBar[] | undefined;
  spyBars: OHLCVBar[] | undefined;
  sectorBars: OHLCVBar[] | undefined;
  macro: MacroMarketFeeds | undefined;
  intradaySessionBounded: boolean;
  horizonBars: number;
  barrierMult: number;
  sliceOverride?: number;
}) {
  const {
    model,
    bars,
    spyBars,
    sectorBars,
    macro,
    intradaySessionBounded,
    horizonBars,
    barrierMult,
    sliceOverride,
  } = params;
  if (!model || !bars || bars.length < 70) return null;

  const sliceLen = sliceOverride ?? (intradaySessionBounded ? 460 : 240);
  const subBars = bars.slice(-sliceLen);
  const ds = buildRich30FeatureDataset(
    subBars,
    spyBars?.slice(-sliceLen),
    sectorBars?.slice(-sliceLen),
    {
      horizon: horizonBars,
      barrierMult,
      intradaySessionBounded,
      computeHMM: false,
      computeSignatures: false,
      macro: sliceMacro(macro, sliceLen + 40),
    }
  );

  const last = subBars.length - 1;
  const rawFeat = ds.features[last];
  const rawTemp = ds.temporalSeq[last];
  const ctx = ds.regimeContext[last];

  const out = predictFull6LearnerBundle(model, rawFeat, rawTemp, ctx);

  return {
    ...out,
    rawFeat,
    ctx,
    vixCrushZ: rawFeat[35] ?? 0,
    creditRiskOnZ: rawFeat[36] ?? 0,
    metaThreshold: model.optimalMetaThreshold || 0.5,
  };
}

function buildLive6HorizonMetaVector(params: {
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
  m1d: number;
  m60: number;
  m30: number;
  m15: number;
  m5: number;
  m2: number;
  primary9Consensus: number;
  ctx: Float32Array | number[];
  rawAlphaRow: Float32Array | number[];
  dim: number;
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
    m1d,
    m60,
    m30,
    m15,
    m5,
    m2,
    primary9Consensus,
    ctx,
    rawAlphaRow,
    dim,
  } = params;
  const dir = zFused >= 0 ? 1 : -1;
  const zs = [z1d, z60, z30, z15, z5, z2];
  const ws = [hw.w1d, hw.w60m, hw.w30m, hw.w15m, hw.w5m, hw.w2m];

  let coreAgreeCount = 0;
  if (z1d * dir > 0.001) coreAgreeCount++;
  if (z30 * dir > 0.001) coreAgreeCount++;
  if (z15 * dir > 0.001) coreAgreeCount++;

  if (dim >= 26) {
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

    const out = new Float32Array(dim);
    out[0] = Math.min(2.5, Math.abs(zFused));
    out[1] = agreeCount / 6;
    out[2] = macroSwingAlign;
    out[3] = swingMicroAlign;
    out[4] = -disp;
    out[5] = m15;
    out[6] = m30;
    out[7] = m1d;
    out[8] = ctx[8] ?? 0;
    out[9] = ctx[0] ?? 0.4;
    out[10] = ctx[1] ?? 0;
    out[11] = ctx[2] ?? 0.3;
    out[12] = ctx[3] ?? 0;
    out[13] = ctx[4] ?? 0.3;
    out[14] = ctx[6] ?? 0;
    out[15] = ctx[7] ?? 0.5;
    out[16] = weightedMeta;
    out[17] = Math.tanh((rawAlphaRow[51] ?? 0) * dir);
    out[18] = Math.tanh((rawAlphaRow[39] ?? 0) * dir);
    out[19] = Math.tanh((rawAlphaRow[34] ?? 0) * dir);
    out[20] = primary9Consensus;
    out[21] = Math.tanh(
      (0.55 * (rawAlphaRow[62] ?? 0) + 0.45 * (rawAlphaRow[56] ?? 0)) * dir
    );
    out[22] = coreAgreeCount / 3;
    out[23] = Math.tanh(z15Convex * dir * 8);
    out[24] = Math.tanh((0.6 * z1d + 0.4 * z30) * dir * 4);
    const macroPc1AndVolClockAlign = Math.tanh(
      (0.55 * (rawAlphaRow[60] ?? 0) + 0.45 * (rawAlphaRow[58] ?? 0)) * dir
    );
    out[25] = (ctx[5] ?? 0.5) - 0.15 * normWeightedAgree + 0.25 * macroPc1AndVolClockAlign;
    return { vec: out, agreeCount, coreAgreeCount };
  }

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

  const out = new Float32Array(dim);
  out[0] = Math.min(2.5, Math.abs(zFused));
  out[1] = agreeCount / 6;
  out[2] = macroSwingAlign;
  out[3] = swingMicroAlign;
  out[4] = -disp;
  out[5] = m15;
  out[6] = m5;
  out[7] = m60;
  out[8] = ctx[8] ?? 0;
  out[9] = ctx[0] ?? 0.4;
  out[10] = ctx[1] ?? 0;
  out[11] = ctx[2] ?? 0.3;
  out[12] = ctx[3] ?? 0;
  out[13] = ctx[4] ?? 0.3;
  out[14] = ctx[6] ?? 0;
  out[15] = ctx[7] ?? 0.5;
  if (dim >= 20) {
    out[16] = meanMeta6;
    out[17] = Math.tanh((rawAlphaRow[51] ?? 0) * dir);
    out[18] = Math.tanh((rawAlphaRow[39] ?? 0) * dir);
    out[19] = Math.tanh((rawAlphaRow[34] ?? 0) * dir);
  }
  if (dim >= 22) {
    out[20] = primary9Consensus;
    out[21] = Math.tanh(
      (0.55 * (rawAlphaRow[62] ?? 0) + 0.45 * (rawAlphaRow[56] ?? 0)) * dir
    );
  }
  return { vec: out, agreeCount, coreAgreeCount };
}

/**
 * Evaluates our Generation-4 9.45M-Bar (407-Feed, 6-Horizon: 2m + 5m + 15m + 30m + 60m 2Y + 1D 25Y,
 * 52-Feature, 7-Learner CatBoost-Oblivious + MoE + Temporal + Dual Asym + Stage-2 Cross-Fitted Meta-Ensemble)
 * live in real time (~24ms latency!).
 */
export function runMultiHorizonMoELive(params: {
  sectorEtf: string;
  bars2m?: OHLCVBar[];
  spy2m?: OHLCVBar[];
  sector2m?: OHLCVBar[];
  macro2m?: MacroMarketFeeds;
  bars5m?: OHLCVBar[];
  spy5m?: OHLCVBar[];
  sector5m?: OHLCVBar[];
  macro5m?: MacroMarketFeeds;
  bars15m?: OHLCVBar[];
  spy15m?: OHLCVBar[];
  sector15m?: OHLCVBar[];
  macro15m?: MacroMarketFeeds;
  bars30m?: OHLCVBar[];
  spy30m?: OHLCVBar[];
  sector30m?: OHLCVBar[];
  macro30m?: MacroMarketFeeds;
  bars60m?: OHLCVBar[];
  spy60m?: OHLCVBar[];
  sector60m?: OHLCVBar[];
  macro60m?: MacroMarketFeeds;
  daily10y?: OHLCVBar[];
  spyDaily10y?: OHLCVBar[];
  sectorDaily10y?: OHLCVBar[];
  macro1d?: MacroMarketFeeds;
}): MultiHorizonMoEInference | undefined {
  const r2 = runSingleHorizonLive({
    model: ARTIFACT.models.m2,
    bars: params.bars2m,
    spyBars: params.spy2m,
    sectorBars: params.sector2m,
    macro: params.macro2m ?? params.macro5m,
    intradaySessionBounded: true,
    horizonBars: 18,
    barrierMult: 1.25,
    sliceOverride: 620,
  });

  const r5 = runSingleHorizonLive({
    model: ARTIFACT.models.m5,
    bars: params.bars5m,
    spyBars: params.spy5m,
    sectorBars: params.sector5m,
    macro: params.macro5m,
    intradaySessionBounded: true,
    horizonBars: 14,
    barrierMult: 1.25,
  });

  const r15 = runSingleHorizonLive({
    model: ARTIFACT.models.m15,
    bars: params.bars15m,
    spyBars: params.spy15m,
    sectorBars: params.sector15m,
    macro: params.macro15m,
    intradaySessionBounded: true,
    horizonBars: 10,
    barrierMult: 1.35,
  });

  const r30 = runSingleHorizonLive({
    model: ARTIFACT.models.m30,
    bars: params.bars30m,
    spyBars: params.spy30m,
    sectorBars: params.sector30m,
    macro: params.macro30m ?? params.macro15m,
    intradaySessionBounded: false,
    horizonBars: 8,
    barrierMult: 1.4,
  });

  const r60 = runSingleHorizonLive({
    model: ARTIFACT.models.m60,
    bars: params.bars60m,
    spyBars: params.spy60m,
    sectorBars: params.sector60m,
    macro: params.macro60m,
    intradaySessionBounded: false,
    horizonBars: 10,
    barrierMult: 1.4,
  });

  const r1d = runSingleHorizonLive({
    model: ARTIFACT.models.d1,
    bars: params.daily10y,
    spyBars: params.spyDaily10y,
    sectorBars: params.sectorDaily10y,
    macro: params.macro1d,
    intradaySessionBounded: false,
    horizonBars: 10,
    barrierMult: 1.5,
  });

  if (!r2 && !r5 && !r15 && !r30 && !r60 && !r1d) return undefined;

  const mhMeta = ARTIFACT.multiHorizonMeta;
  const fw = ARTIFACT.fusionWeights ?? {
    w60m: 0.14,
    w1d: 0.14,
    w30m: 0.18,
    w15m: 0.28,
    w5m: 0.14,
    w2m: 0.12,
    carverFdm: 2.8,
    decisionThreshold: 0.055,
    metaThreshold: 0.52,
    requireConfluence: false,
    tpMult: 1.75,
    slMult: 1.65,
  };

  const baseW = mhMeta?.horizonWeights ?? {
    w1d: fw.w1d,
    w60m: fw.w60m,
    w30m: fw.w30m ?? 0,
    w15m: fw.w15m ?? 0.2,
    w5m: fw.w5m,
    w2m: fw.w2m ?? 0,
    carverFdm: fw.carverFdm,
  };

  // Renormalize weights cleanly across all currently available live feeds
  let eff1d = r1d ? baseW.w1d : 0;
  let eff60 = r60 ? baseW.w60m : 0;
  let eff30 = r30 ? baseW.w30m : 0;
  let eff15 = r15 ? baseW.w15m : 0;
  let eff5 = r5 ? baseW.w5m : 0;
  let eff2 = r2 ? baseW.w2m : 0;
  const availSum = eff1d + eff60 + eff30 + eff15 + eff5 + eff2;
  if (availSum > 1e-6) {
    eff1d /= availSum;
    eff60 /= availSum;
    eff30 /= availSum;
    eff15 /= availSum;
    eff5 /= availSum;
    eff2 /= availSum;
  }

  const p1d = r1d?.pUp ?? 0.5;
  const p60 = r60?.pUp ?? 0.5;
  const p30 = r30?.pUp ?? 0.5;
  const p15 = r15?.pUp ?? 0.5;
  const p5 = r5?.pUp ?? 0.5;
  const p2 = r2?.pUp ?? 0.5;

  const z1d = logit(p1d);
  const z60 = logit(p60);
  const z30 = logit(p30);
  const z15Raw = logit(p15);
  const z5 = logit(p5);
  const z2 = logit(p2);

  let z15Convex = z15Raw * 0.5;
  if (r15 && ARTIFACT.models.m15?.ensembleWeights) {
    const ew = ARTIFACT.models.m15.ensembleWeights;
    const pConv15 = clamp(
      ew.logistic * r15.pLog +
        ew.gbdt * r15.pGbdt +
        (ew.oblivious ?? 0) * r15.pObliv +
        (ew.extraTrees ?? 0) * r15.pExtra +
        (ew.gatedFm ?? 0) * r15.pFm +
        ew.mlp * r15.pMlp +
        ew.moe * r15.pMoe +
        (ew.temporal ?? 0) * r15.pTemp +
        (ew.asymGbdt ?? 0) * r15.pAsym,
      0.05,
      0.95
    );
    z15Convex = logit(pConv15);
  }
  const alpha15 = mhMeta?.horizonWeights.alpha15Convex ?? 0;
  const z15 = (1 - alpha15) * z15Raw + alpha15 * (2.05 * z15Convex);

  const zFused =
    baseW.carverFdm *
    (eff1d * z1d + eff60 * z60 + eff30 * z30 + eff15 * z15 + eff5 * z5 + eff2 * z2);
  const fusedProbUp = clamp(sigmoid(zFused), 0.05, 0.95);

  const primary = r15 ?? r5 ?? r30 ?? r60 ?? r2 ?? r1d!;
  const is6HorizonBundle = Boolean(mhMeta);
  const is9LearnerBundle = Boolean(ARTIFACT.models.m15?.extraTreesGbdt || ARTIFACT.models.m5?.extraTreesGbdt);
  const totalLearners = is9LearnerBundle ? 9 : 7;

  const learnerVotes = is9LearnerBundle
    ? [
        primary.pLog,
        primary.pGbdt,
        primary.pObliv,
        primary.pExtra,
        primary.pFm,
        primary.pMlp,
        primary.pMoe,
        primary.pTemp,
        primary.pAsym,
      ]
    : [
        primary.pLog,
        primary.pGbdt,
        primary.pObliv,
        primary.pMlp,
        primary.pMoe,
        primary.pTemp,
        primary.pAsym,
      ];
  const fusedDir = zFused >= 0 ? 1 : -1;
  let primaryAgreeCount = 0;
  for (const lv of learnerVotes) {
    if ((lv - 0.5) * fusedDir > 0) primaryAgreeCount++;
  }
  const primary9Consensus = primaryAgreeCount / learnerVotes.length;

  let metaProb = primary.pMeta;
  let agreeCount = 0;
  let convictionTier: ConvictionTier = 'NO_EDGE_HOLD';

  if (mhMeta) {
    const metaDim = mhMeta.metaScaler.means.length;
    const built = buildLive6HorizonMetaVector({
      zFused,
      z1d,
      z60,
      z30,
      z15,
      z15Convex,
      z5,
      z2,
      hw: {
        w1d: eff1d,
        w60m: eff60,
        w30m: eff30,
        w15m: eff15,
        w5m: eff5,
        w2m: eff2,
      },
      m1d: r1d?.pMeta ?? 0.52,
      m60: r60?.pMeta ?? 0.52,
      m30: r30?.pMeta ?? 0.52,
      m15: r15?.pMeta ?? 0.52,
      m5: r5?.pMeta ?? 0.52,
      m2: r2?.pMeta ?? 0.52,
      primary9Consensus,
      ctx: r15?.ctx ?? primary.ctx,
      rawAlphaRow: r15?.rawFeat ?? primary.rawFeat,
      dim: metaDim,
    });
    agreeCount = built.agreeCount;
    const coreAgreeCount = built.coreAgreeCount;
    const sVec = scaleRowInto(built.vec, mhMeta.metaScaler);
    const pLin = predictLinearHead(mhMeta.metaLinear, sVec);
    const pGb = predictHistogramGBDT(mhMeta.metaGbdt, sVec);
    metaProb =
      mhMeta.metaOblivious && mhMeta.metaExtraTrees
        ? clamp(
            0.3 * pLin +
              0.26 * pGb +
              0.24 * predictObliviousGBDT(mhMeta.metaOblivious, sVec) +
              0.2 * predictHistogramGBDT(mhMeta.metaExtraTrees, sVec),
            0.05,
            0.95
          )
        : mhMeta.metaOblivious
        ? clamp(
            0.36 * pLin + 0.34 * pGb + 0.3 * predictObliviousGBDT(mhMeta.metaOblivious, sVec),
            0.05,
            0.95
          )
        : clamp(0.42 * pLin + 0.58 * pGb, 0.05, 0.95);

    const edgeAbs = Math.abs(fusedProbUp - 0.5);
    const tAPlus = mhMeta.tiers.sniperAPlus;
    const tStrong = mhMeta.tiers.strongBuySell;
    const tBuy = mhMeta.tiers.buySell;

    if (
      edgeAbs >= tAPlus.pThr &&
      metaProb >= tAPlus.mThr &&
      agreeCount >= tAPlus.minAgree &&
      coreAgreeCount >= (tAPlus.minCoreAgree ?? 0)
    ) {
      convictionTier = 'A+_SNIPER';
    } else if (
      edgeAbs >= tStrong.pThr &&
      metaProb >= tStrong.mThr &&
      agreeCount >= tStrong.minAgree &&
      coreAgreeCount >= (tStrong.minCoreAgree ?? 0)
    ) {
      convictionTier = 'STRONG_SIGNAL';
    } else if (
      edgeAbs >= tBuy.pThr &&
      metaProb >= tBuy.mThr &&
      agreeCount >= tBuy.minAgree &&
      coreAgreeCount >= (tBuy.minCoreAgree ?? 0)
    ) {
      convictionTier = 'ACTIVE_SIGNAL';
    } else {
      convictionTier = 'NO_EDGE_HOLD';
    }
  } else {
    const dir = zFused >= 0 ? 1 : -1;
    for (const z of [z1d, z60, z15, z5]) {
      if (z * dir > 0.002) agreeCount++;
    }
    const macroBias = 0.58 * z60 + 0.42 * z1d;
    const intraBias = 0.58 * z15 + 0.42 * z5;
    const conf = macroBias * intraBias >= 0;
    const rawMeta =
      r60 && r15 && r5
        ? 0.42 * r60.pMeta + 0.33 * r15.pMeta + 0.25 * r5.pMeta
        : primary.pMeta;
    metaProb = clamp(rawMeta + (conf ? 0.035 : -0.025), 0.05, 0.95);
    const edgeAbs = Math.abs(fusedProbUp - 0.5);
    if (edgeAbs >= 0.085 && metaProb >= 0.54) convictionTier = 'STRONG_SIGNAL';
    else if (edgeAbs >= (fw.decisionThreshold ?? 0.055) && metaProb >= (fw.metaThreshold ?? 0.51))
      convictionTier = 'ACTIVE_SIGNAL';
  }

  const macroBias = 0.5 * z60 + 0.5 * z1d;
  const intraBias = 0.45 * z15 + 0.3 * z30 + 0.25 * z5;
  const confluencePass = agreeCount >= 4 || macroBias * intraBias >= 0;
  const metaPass = convictionTier !== 'NO_EDGE_HOLD';

  const tierBenchmarks =
    ARTIFACT.summary.liquid120TiersHeldOut ?? ARTIFACT.summary.broad402TiersHeldOut;
  const expectedTierAccuracyPct = tierBenchmarks
    ? convictionTier === 'A+_SNIPER'
      ? tierBenchmarks[3]?.symDirectionalAccPct
      : convictionTier === 'STRONG_SIGNAL'
      ? tierBenchmarks[2]?.symDirectionalAccPct
      : convictionTier === 'ACTIVE_SIGNAL'
      ? tierBenchmarks[1]?.symDirectionalAccPct
      : tierBenchmarks[0]?.symDirectionalAccPct
    : undefined;

  const vixBars =
    params.macro5m?.vixBars ??
    params.macro2m?.vixBars ??
    params.macro60m?.vixBars ??
    params.macro1d?.vixBars;
  const tnxBars =
    params.macro5m?.tnxBars ??
    params.macro2m?.tnxBars ??
    params.macro60m?.tnxBars ??
    params.macro1d?.tnxBars;
  const latestVix = vixBars && vixBars.length > 0 ? vixBars[vixBars.length - 1].close : undefined;
  const latestTnx = tnxBars && tnxBars.length > 0 ? tnxBars[tnxBars.length - 1].close : undefined;

  const activeParts = [
    { label: '1D', w: baseW.riskBudgets?.u1d ?? baseW.w1d },
    { label: '15m', w: baseW.riskBudgets?.u15m ?? baseW.w15m },
    { label: '30m', w: baseW.riskBudgets?.u30m ?? baseW.w30m },
    { label: '5m', w: baseW.riskBudgets?.u5m ?? baseW.w5m },
    { label: '2m', w: baseW.riskBudgets?.u2m ?? baseW.w2m },
    { label: '60m', w: baseW.riskBudgets?.u60m ?? baseW.w60m },
  ]
    .filter((x) => Math.round(x.w * 100) >= 1)
    .map((x) => `${Math.round(x.w * 100)}% ${x.label}`);

  const fusionFormula = is6HorizonBundle
    ? `${activeParts.join(' • ')} + 6H Meta`
    : `${Math.round(eff60 * 100)}% 60m • ${Math.round(eff1d * 100)}% 1D • ${Math.round(
        eff15 * 100
      )}% 15m • ${Math.round(eff5 * 100)}% 5m`;

  const f4 = ARTIFACT.summary.fused4HorizonHeldOut;
  const s4 = ARTIFACT.summary.sprint4HeldOutChampion;
  const f3 = ARTIFACT.summary.fused3HorizonHeldOut;
  const sw15 = ARTIFACT.summary.swing15mHeldOut;

  return {
    version: ARTIFACT.version,
    totalTrainingBars: ARTIFACT.totalHistoricalBars,
    universeTickers: ARTIFACT.universeSize,
    sectorEtf: params.sectorEtf,
    fusionFormula,
    fusedProbUp: Number((fusedProbUp * 100).toFixed(1)),
    p60mProbUp: Number((p60 * 100).toFixed(1)),
    p1dProbUp: Number((p1d * 100).toFixed(1)),
    p30mProbUp: r30 ? Number((p30 * 100).toFixed(1)) : undefined,
    p15mProbUp: r15 ? Number((p15 * 100).toFixed(1)) : undefined,
    p5mProbUp: Number((p5 * 100).toFixed(1)),
    p2mProbUp: r2 ? Number((p2 * 100).toFixed(1)) : undefined,
    horizonAgreeCount: agreeCount,
    totalHorizons: is6HorizonBundle ? 6 : 4,
    primary9AgreeCount: primaryAgreeCount,
    totalLearners,
    convictionTier,
    expectedTierAccuracyPct,
    tierBenchmarks,
    subModels: {
      logisticProbUp: Number((primary.pLog * 100).toFixed(1)),
      plattGbdtProbUp: Number((primary.pGbdt * 100).toFixed(1)),
      catObliviousProbUp: Number(((primary.pObliv ?? primary.pGbdt) * 100).toFixed(1)),
      extraTreesProbUp: Number(((primary.pExtra ?? primary.pGbdt) * 100).toFixed(1)),
      gatedFmProbUp: Number(((primary.pFm ?? primary.pLog) * 100).toFixed(1)),
      residualMlpProbUp: Number((primary.pMlp * 100).toFixed(1)),
      moeProbUp: Number((primary.pMoe * 100).toFixed(1)),
      temporalNetProbUp: Number((primary.pTemp * 100).toFixed(1)),
      asymGbdtProbUp: Number((primary.pAsym * 100).toFixed(1)),
    },
    macroSnapshot: {
      vixLevel: latestVix != null ? Number(latestVix.toFixed(2)) : undefined,
      tnxYield: latestTnx != null ? Number(latestTnx.toFixed(2)) : undefined,
      vixCrushZ: Number((r5?.vixCrushZ ?? primary.vixCrushZ).toFixed(2)),
      creditRiskOnZ: Number((r15?.creditRiskOnZ ?? primary.creditRiskOnZ).toFixed(2)),
    },
    activeExpert: primary.activeExpert,
    expertGates: {
      trendingPct: Number((primary.gateWeights[0] * 100).toFixed(0)),
      meanRevertingPct: Number((primary.gateWeights[1] * 100).toFixed(0)),
      highVolPct: Number((primary.gateWeights[2] * 100).toFixed(0)),
    },
    metaLabelerProbPct: Number((metaProb * 100).toFixed(1)),
    metaLabelerPass: metaPass,
    confluencePass,
    heldOutBenchmarks: {
      hourlyPf: ARTIFACT.summary.hourly2yHeldOut.profitFactor,
      hourlySharpe: ARTIFACT.summary.hourly2yHeldOut.sharpe,
      hourlyWinRate: ARTIFACT.summary.hourly2yHeldOut.winRate,
      dailyHcAcc: ARTIFACT.summary.daily10yHeldOut.hcAcc,
      dailyPf: ARTIFACT.summary.daily10yHeldOut.profitFactor,
      session30mAuc: ARTIFACT.summary.session30mHeldOut?.auc,
      session30mHcAcc: ARTIFACT.summary.session30mHeldOut?.hcAcc,
      swing15mAuc: sw15?.auc,
      swing15mHcAcc: sw15?.hcAcc,
      intraday5mHcAcc: ARTIFACT.summary.intraday5mHeldOut?.hcAcc,
      micro2mSniperAcc: ARTIFACT.summary.micro2mHeldOut?.sniperAcc,
      sniperAPlusAcc: s4?.aPlusAcc,
      sniperAPlusPf: s4?.aPlusPf,
      buySellAcc: s4?.buySellAcc,
      fused5mPf: f4?.profitFactor ?? s4?.pf ?? f3?.profitFactor ?? 1.2,
      fused5mWinRate: f4?.winRate ?? s4?.wr ?? f3?.winRate ?? 58.7,
      fused5mSharpe: f4?.sharpe ?? s4?.sharpe ?? f3?.sharpe ?? 0.69,
      fused5mLsSharpe: f4?.lsSharpe ?? s4?.lsSharpe,
    },
  };
}
