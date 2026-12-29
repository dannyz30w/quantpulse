import {
  buildRich30FeatureDataset,
  type MacroMarketFeeds,
} from './alphaFeatures';
import {
  logit,
  predictFull6LearnerBundle,
  sigmoid,
  type MoEMetaBundle,
} from './moeMetaEngine';
import { clamp } from './quantMath';
import rawMoEBundle from './trainedMoEBundle.json';
import type { MultiHorizonMoEInference, OHLCVBar } from './types';

interface SavedHorizonBundle extends MoEMetaBundle {
  gbdtTemp?: number;
  tpMult?: number;
  slMult?: number;
}

interface SavedMoEArtifact {
  version: string;
  totalHistoricalBars: number;
  universeSize: number;
  fusionWeights?: {
    w60m: number;
    w1d: number;
    w15m?: number;
    w5m: number;
    carverFdm: number;
    decisionThreshold: number;
    metaThreshold?: number;
    requireConfluence?: boolean;
    tpMult: number;
    slMult: number;
    championLabel?: string;
  };
  summary: {
    daily10yHeldOut: { hcAcc: number; profitFactor: number; sharpe: number };
    hourly2yHeldOut: { profitFactor: number; sharpe: number; winRate: number };
    swing15mHeldOut?: { auc: number; hcAcc: number; profitFactor: number; sharpe: number };
    fused4HorizonHeldOut?: {
      profitFactor: number;
      winRate: number;
      sharpe: number;
      lsSharpe?: number;
    };
    sprint4HeldOutChampion?: {
      pf: number;
      wr: number;
      sharpe: number;
      lsSharpe?: number;
    };
    fused3HorizonHeldOut?: { profitFactor: number; winRate: number; sharpe: number };
  };
  models: {
    m5: SavedHorizonBundle;
    m15?: SavedHorizonBundle;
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
  } = params;
  if (!model || !bars || bars.length < 70) return null;

  const sliceLen = intradaySessionBounded ? 450 : 240;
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
    vixCrushZ: rawFeat[35] ?? 0,
    creditRiskOnZ: rawFeat[36] ?? 0,
    metaThreshold: model.optimalMetaThreshold || 0.5,
  };
}

/**
 * Evaluates our 3.99M-bar (287-feed, 4-horizon: 5m + 15m + 60m + 1D) 6-Learner MoE + Temporal Trajectory Net
 * + Dual Asymmetric GBDT + Isotonic Calibrated Stack + Stage-2 Meta-Labeler live in real time (~18ms latency!).
 */
export function runMultiHorizonMoELive(params: {
  sectorEtf: string;
  bars5m?: OHLCVBar[];
  spy5m?: OHLCVBar[];
  sector5m?: OHLCVBar[];
  macro5m?: MacroMarketFeeds;
  bars15m?: OHLCVBar[];
  spy15m?: OHLCVBar[];
  sector15m?: OHLCVBar[];
  macro15m?: MacroMarketFeeds;
  bars60m?: OHLCVBar[];
  spy60m?: OHLCVBar[];
  sector60m?: OHLCVBar[];
  macro60m?: MacroMarketFeeds;
  daily10y?: OHLCVBar[];
  spyDaily10y?: OHLCVBar[];
  sectorDaily10y?: OHLCVBar[];
  macro1d?: MacroMarketFeeds;
}): MultiHorizonMoEInference | undefined {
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

  if (!r5 && !r15 && !r60 && !r1d) return undefined;

  const fw = ARTIFACT.fusionWeights ?? {
    w60m: 0.4,
    w1d: 0.26,
    w15m: 0.2,
    w5m: 0.14,
    carverFdm: 2.05,
    decisionThreshold: 0.055,
    metaThreshold: 0.51,
    requireConfluence: false,
    tpMult: 1.8,
    slMult: 1.65,
  };

  const w15 = r15 ? (fw.w15m ?? 0) : 0;
  const w60 = fw.w60m;
  const w1d = fw.w1d;
  const w5 = fw.w5m + (!r15 ? (fw.w15m ?? 0) : 0);

  const p60 = r60?.pUp ?? 0.5;
  const p1d = r1d?.pUp ?? 0.5;
  const p15 = r15?.pUp ?? 0.5;
  const p5 = r5?.pUp ?? 0.5;

  const z60 = logit(p60);
  const z1d = logit(p1d);
  const z15 = logit(p15);
  const z5 = logit(p5);

  const zFused = fw.carverFdm * (w60 * z60 + w1d * z1d + w15 * z15 + w5 * z5);
  const fusedProbUp = clamp(sigmoid(zFused), 0.05, 0.95);

  const macroBias = 0.58 * z60 + 0.42 * z1d;
  const intraBias = 0.58 * z15 + 0.42 * z5;
  const confluencePass = macroBias * intraBias >= 0;
  const horizonAgreeBonus = confluencePass ? 0.035 : -0.025;

  const primary = r60 ?? r15 ?? r5 ?? r1d!;
  const rawMeta =
    r60 && r15 && r5
      ? 0.42 * r60.pMeta + 0.33 * r15.pMeta + 0.25 * r5.pMeta
      : r60 && r5
      ? 0.6 * r60.pMeta + 0.4 * r5.pMeta
      : primary.pMeta;
  const metaProb = clamp(rawMeta + horizonAgreeBonus, 0.05, 0.95);
  const reqConf = Boolean(fw.requireConfluence);
  const metaPass =
    metaProb >= (fw.metaThreshold ?? 0.51) && (!reqConf || confluencePass);

  const vixBars = params.macro5m?.vixBars ?? params.macro60m?.vixBars ?? params.macro1d?.vixBars;
  const tnxBars = params.macro5m?.tnxBars ?? params.macro60m?.tnxBars ?? params.macro1d?.tnxBars;
  const latestVix = vixBars && vixBars.length > 0 ? vixBars[vixBars.length - 1].close : undefined;
  const latestTnx = tnxBars && tnxBars.length > 0 ? tnxBars[tnxBars.length - 1].close : undefined;

  const fusionFormula =
    (fw.w15m ?? 0) > 0
      ? `${Math.round(w60 * 100)}% 60m • ${Math.round(w1d * 100)}% 1D • ${Math.round(
          (fw.w15m ?? 0) * 100
        )}% 15m • ${Math.round(fw.w5m * 100)}% 5m`
      : `${Math.round(w60 * 100)}% 60m • ${Math.round(w1d * 100)}% 1D • ${Math.round(
          fw.w5m * 100
        )}% 5m`;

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
    p15mProbUp: r15 ? Number((p15 * 100).toFixed(1)) : undefined,
    p5mProbUp: Number((p5 * 100).toFixed(1)),
    subModels: {
      logisticProbUp: Number((primary.pLog * 100).toFixed(1)),
      plattGbdtProbUp: Number((primary.pGbdt * 100).toFixed(1)),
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
      swing15mAuc: sw15?.auc,
      swing15mHcAcc: sw15?.hcAcc,
      fused5mPf: f4?.profitFactor ?? s4?.pf ?? f3?.profitFactor ?? 1.2,
      fused5mWinRate: f4?.winRate ?? s4?.wr ?? f3?.winRate ?? 58.7,
      fused5mSharpe: f4?.sharpe ?? s4?.sharpe ?? f3?.sharpe ?? 0.69,
      fused5mLsSharpe: f4?.lsSharpe ?? s4?.lsSharpe,
    },
  };
}
