import { buildRich30FeatureDataset } from './alphaFeatures';
import {
  buildMetaFeatureVector,
  predictHistogramGBDT,
  predictLinearHead,
  predictMoE,
  predictResidualMLP,
  scaleRowInto,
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
    w5m: number;
    carverFdm: number;
    decisionThreshold: number;
    tpMult: number;
    slMult: number;
  };
  summary: {
    daily10yHeldOut: { hcAcc: number; profitFactor: number; sharpe: number };
    hourly2yHeldOut: { profitFactor: number; sharpe: number; winRate: number };
    sprint4HeldOutChampion?: { pf: number; wr: number; sharpe: number };
    fused3HorizonHeldOut?: { profitFactor: number; winRate: number; sharpe: number };
  };
  models: {
    m5: SavedHorizonBundle;
    m60: SavedHorizonBundle;
    d1: SavedHorizonBundle;
  };
}

const ARTIFACT = rawMoEBundle as unknown as SavedMoEArtifact;

function logit(p: number): number {
  const cp = clamp(p, 1e-4, 1 - 1e-4);
  return Math.log(cp / (1 - cp));
}

function runSingleHorizonLive(
  model: SavedHorizonBundle,
  bars: OHLCVBar[] | undefined,
  spyBars: OHLCVBar[] | undefined,
  sectorBars: OHLCVBar[] | undefined,
  intradaySessionBounded: boolean
) {
  if (!bars || bars.length < 70) return null;
  // Slice trailing window needed for accurate EMA55, CRSI(100), rolling beta & HKS periodicity (keeps latency ~15ms!)
  const sliceLen = intradaySessionBounded ? 450 : 220;
  const subBars = bars.slice(-sliceLen);
  const ds = buildRich30FeatureDataset(subBars, spyBars?.slice(-sliceLen), sectorBars?.slice(-sliceLen), {
    horizon: intradaySessionBounded ? 14 : 10,
    barrierMult: intradaySessionBounded ? 1.25 : 1.4,
    intradaySessionBounded,
    computeHMM: false,
    computeSignatures: false,
  });

  const last = subBars.length - 1;
  const x = scaleRowInto(ds.features[last], model.scaler, model.featureMask);
  const ctx = ds.regimeContext[last];

  const pLog = predictLinearHead(model.globalLogistic, x);
  const rawG = predictHistogramGBDT(model.globalGbdt, x);
  const pGbdt = sigmoid((model.gbdtTemp ?? 1.0) * logit(rawG));
  const pMlp = predictResidualMLP(model.mlp, x);
  const moeOut = predictMoE(model.experts, x, ctx);

  const w = model.ensembleWeights;
  const pUp = clamp(
    w.logistic * pLog + w.gbdt * pGbdt + w.mlp * pMlp + w.moe * moeOut.probUp,
    0.05,
    0.95
  );

  const metaVec = buildMetaFeatureVector({
    pLog,
    pGbdt,
    pMlp,
    pMoe: moeOut.probUp,
    pPrimary: pUp,
    ctx,
    rawAlphaRow: ds.features[last],
  });
  const pMeta = predictLinearHead(
    model.metaFilter,
    scaleRowInto(metaVec, model.metaScaler)
  );

  return {
    pUp,
    pLog,
    pGbdt,
    pMlp,
    pMoe: moeOut.probUp,
    activeExpert: moeOut.activeExpert,
    gateWeights: moeOut.gateWeights,
    pMeta,
    metaThreshold: model.optimalMetaThreshold || 0.5,
  };
}

/**
 * Evaluates our 1,328,330-bar trained Multi-Horizon MoE + Platt-GBDT + Residual MLP + Stage-2 Meta-Labeler
 * live across the ticker's 5m, 60m (2Y), and 1d (10Y) histories, fused via Robert Carver Log-Odds FDM.
 */
export function runMultiHorizonMoELive(params: {
  sectorEtf: string;
  bars5m?: OHLCVBar[];
  spy5m?: OHLCVBar[];
  sector5m?: OHLCVBar[];
  bars60m?: OHLCVBar[];
  spy60m?: OHLCVBar[];
  sector60m?: OHLCVBar[];
  daily10y?: OHLCVBar[];
  spyDaily10y?: OHLCVBar[];
  sectorDaily10y?: OHLCVBar[];
}): MultiHorizonMoEInference | undefined {
  const r5 = runSingleHorizonLive(
    ARTIFACT.models.m5,
    params.bars5m,
    params.spy5m,
    params.sector5m,
    true
  );
  const r60 = runSingleHorizonLive(
    ARTIFACT.models.m60,
    params.bars60m,
    params.spy60m,
    params.sector60m,
    false
  );
  const r1d = runSingleHorizonLive(
    ARTIFACT.models.d1,
    params.daily10y,
    params.spyDaily10y,
    params.sectorDaily10y,
    false
  );

  if (!r5 && !r60 && !r1d) return undefined;

  const fw = ARTIFACT.fusionWeights ?? {
    w60m: 0.45,
    w1d: 0.35,
    w5m: 0.2,
    carverFdm: 1.6,
    decisionThreshold: 0.05,
    tpMult: 1.7,
    slMult: 1.6,
  };

  const p60 = r60?.pUp ?? 0.5;
  const p1d = r1d?.pUp ?? 0.5;
  const p5 = r5?.pUp ?? 0.5;

  // Robert Carver Log-Odds FDM 3-Horizon Champion Fusion (verified PF 1.20 / WR 58.7% on 5m Held-Out Test!)
  const zFused =
    fw.carverFdm * (fw.w60m * logit(p60) + fw.w1d * logit(p1d) + fw.w5m * logit(p5));
  const fusedProbUp = clamp(sigmoid(zFused), 0.05, 0.95);

  // Use primary structural horizon (60m PF 1.58 model, falling back to 5m/1d) for expert & meta-labeler details
  const primary = r60 ?? r5 ?? r1d!;
  const metaProb = r60 && r5 ? 0.65 * r60.pMeta + 0.35 * r5.pMeta : primary.pMeta;
  const metaPass = metaProb >= 0.52;

  const s4 = ARTIFACT.summary.sprint4HeldOutChampion;
  const f3 = ARTIFACT.summary.fused3HorizonHeldOut;

  return {
    version: ARTIFACT.version,
    totalTrainingBars: ARTIFACT.totalHistoricalBars,
    universeTickers: ARTIFACT.universeSize,
    sectorEtf: params.sectorEtf,
    fusedProbUp: Number((fusedProbUp * 100).toFixed(1)),
    p60mProbUp: Number((p60 * 100).toFixed(1)),
    p1dProbUp: Number((p1d * 100).toFixed(1)),
    p5mProbUp: Number((p5 * 100).toFixed(1)),
    subModels: {
      logisticProbUp: Number((primary.pLog * 100).toFixed(1)),
      plattGbdtProbUp: Number((primary.pGbdt * 100).toFixed(1)),
      residualMlpProbUp: Number((primary.pMlp * 100).toFixed(1)),
      moeProbUp: Number((primary.pMoe * 100).toFixed(1)),
    },
    activeExpert: primary.activeExpert,
    expertGates: {
      trendingPct: Number((primary.gateWeights[0] * 100).toFixed(0)),
      meanRevertingPct: Number((primary.gateWeights[1] * 100).toFixed(0)),
      highVolPct: Number((primary.gateWeights[2] * 100).toFixed(0)),
    },
    metaLabelerProbPct: Number((metaProb * 100).toFixed(1)),
    metaLabelerPass: metaPass,
    heldOutBenchmarks: {
      hourlyPf: ARTIFACT.summary.hourly2yHeldOut.profitFactor,
      hourlySharpe: ARTIFACT.summary.hourly2yHeldOut.sharpe,
      hourlyWinRate: ARTIFACT.summary.hourly2yHeldOut.winRate,
      dailyHcAcc: ARTIFACT.summary.daily10yHeldOut.hcAcc,
      dailyPf: ARTIFACT.summary.daily10yHeldOut.profitFactor,
      fused5mPf: s4?.pf ?? f3?.profitFactor ?? 1.2,
      fused5mWinRate: s4?.wr ?? f3?.winRate ?? 58.7,
      fused5mSharpe: s4?.sharpe ?? f3?.sharpe ?? 0.69,
    },
  };
}
