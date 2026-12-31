import { calculateConnorsRSI } from './eliteIndicators';
import { fitGaussianHMMBaumWelch } from './mlPatternEngine';
import {
  calculateATR,
  calculateEMA,
  calculateKalmanFilter,
  calculateOrderFlowBVC,
  calculateSessionVWAP,
  clamp,
} from './quantMath';
import type { HMMDiagnostics, OHLCVBar } from './types';

export interface AlphaFeatureSpec {
  key: string;
  label: string;
  family:
    | 'FairValue'
    | 'CrossAsset'
    | 'OrderFlow'
    | 'Momentum'
    | 'MeanRev'
    | 'Volatility'
    | 'Seasonality'
    | 'Macro'
    | 'Regime';
  citation: string;
}

/**
 * 40 Strictly Causal Institutional Alpha Features (Generation-2 Research Engine).
 * Spans Microstructure, Cross-Asset Sector StatArb, Macro/VIX/Credit/Rates, Fractional Diff,
 * Good/Bad Semivariance, Amihud Vacuum Reversal, HKS Periodicity, and Baum-Welch HMM.
 */
export const ALPHA_FEATURES_40: AlphaFeatureSpec[] = [
  { key: 'vwapZ', label: 'VWAP Fair-Value Z', family: 'FairValue', citation: 'Session VWAP' },
  { key: 'vwapSlope', label: 'VWAP Acc. Slope', family: 'FairValue', citation: 'Institutional VWAP' },
  { key: 'kalmanZ', label: 'Kalman Innov. Z', family: 'FairValue', citation: 'Kalman 1960' },
  { key: 'kalmanVel', label: 'Kalman Drift Vel.', family: 'FairValue', citation: 'Kalman 1960' },
  { key: 'spySScore', label: 'PDT SPY s-Score', family: 'CrossAsset', citation: 'Avellaneda-Lee 2010' },
  { key: 'sectorSScore', label: 'PDT Sector s-Score', family: 'CrossAsset', citation: 'Avellaneda-Lee 2010' },
  { key: 'spyLeadLag', label: 'SPY Lead-Lag Gap', family: 'CrossAsset', citation: 'Hou 2007 / Lo-MacKinlay' },
  { key: 'sectorLeadLag', label: 'Sector Lead-Lag Gap', family: 'CrossAsset', citation: 'Hou 2007 Cross-Asset' },
  { key: 'sectorRelAlpha', label: 'Sector Res. Alpha', family: 'CrossAsset', citation: 'Two Sigma StatArb' },
  { key: 'ofiFast', label: 'BVC OFI (Fast 6b)', family: 'OrderFlow', citation: 'Easley-LdP-OHara 2012' },
  { key: 'ofiMed', label: 'BVC OFI (Med 18b)', family: 'OrderFlow', citation: 'Easley-LdP-OHara 2012' },
  { key: 'cvdDivergence', label: 'BVC CVD Divergence', family: 'OrderFlow', citation: 'Order Flow Absorption' },
  { key: 'signedVpin', label: 'Signed VPIN Flow', family: 'OrderFlow', citation: 'Easley-LdP-OHara 2012' },
  { key: 'clvAccum', label: 'Chaikin CLV Accum.', family: 'OrderFlow', citation: 'Microstructure Wick Flow' },
  { key: 'crsi', label: 'ConnorsRSI (CRSI)', family: 'MeanRev', citation: 'Larry Connors' },
  { key: 'emaSpread', label: 'EMA 9/21 Ribbon', family: 'Momentum', citation: 'Short Trend' },
  { key: 'emaSlowSpread', label: 'EMA 21/55 Trend', family: 'Momentum', citation: 'Macro Intraday Trend' },
  { key: 'adxSigned', label: 'Raschke ADX Bias', family: 'Momentum', citation: 'Linda Raschke' },
  { key: 'ret1', label: '1-Bar Micro Reversal', family: 'MeanRev', citation: 'HKS 2010 Micro Reversal' },
  { key: 'ret3', label: '3-Bar Short Mom.', family: 'MeanRev', citation: 'Short Horizon Return' },
  { key: 'ret12', label: '12-Bar Med. Trend', family: 'Momentum', citation: 'Medium Momentum' },
  { key: 'ret36', label: '36-Bar Session Trend', family: 'Momentum', citation: 'Session Persistence' },
  { key: 'signedVolCoil', label: 'Crabel/VCP Dir. Coil', family: 'Volatility', citation: 'Toby Crabel / Minervini' },
  { key: 'signedVolThrust', label: 'Signed Vol. Thrust', family: 'OrderFlow', citation: 'Institutional Participation' },
  { key: 'kaufmanDir', label: 'Kaufman Dir. Eff.', family: 'Momentum', citation: 'Fractal Path Efficiency' },
  { key: 'overnightGap', label: 'Overnight Gap %', family: 'Seasonality', citation: 'Lou-Polk-Skouras 2019 JFE' },
  { key: 'gaoFirst30m', label: 'Gao First-30m IMOM', family: 'Seasonality', citation: 'Gao-Han-Li-Zhou 2018 JFE' },
  { key: 'hksPeriodicity', label: 'HKS Same-Slot Cycle', family: 'Seasonality', citation: 'Heston-Korajczyk-Sadka 2010' },
  { key: 'raschkePullback', label: 'Raschke Trend×Dip', family: 'MeanRev', citation: 'Raschke / Connors' },
  { key: 'hmmBias', label: 'HMM Regime State', family: 'Regime', citation: 'Renaissance Baum-Welch' },
  // --- 10 Generation-2 Institutional Macro, Memory & Volatility-Asymmetry Alphas (#30-#39) ---
  { key: 'fracDiffZ', label: 'FracDiff Memory (d=0.4)', family: 'FairValue', citation: 'López de Prado AFML Ch.5' },
  { key: 'pdhPdlPos', label: 'PDH/PDL Liquidity Loc.', family: 'FairValue', citation: 'Prior-Session Liquidity Pools' },
  { key: 'squeezeMom', label: 'TTM Squeeze LinReg', family: 'Volatility', citation: 'Carter / Raschke Squeeze' },
  { key: 'semiVarAsym', label: 'Good/Bad Vol Asymmetry', family: 'Volatility', citation: 'Patton & Sheppard 2015' },
  { key: 'amihudVacuum', label: 'Amihud Vacuum Fade', family: 'OrderFlow', citation: 'Amihud 2002 Illiquidity' },
  { key: 'vixCrushImpulse', label: 'VIX Fear/Crush Impulse', family: 'Macro', citation: 'CBOE VIX Mean-Reversion' },
  { key: 'creditRiskOn', label: 'HYG/TLT Credit Risk-On', family: 'Macro', citation: 'Credit Spread Appetite' },
  { key: 'yieldBetaShock', label: '10Y Yield × Rate Beta', family: 'Macro', citation: 'Duration Rate Rotation' },
  { key: 'dollarTailwind', label: 'USD Liquidity Tailwind', family: 'Macro', citation: 'FX Macro Liquidity' },
  { key: 'kalmanAccel', label: 'Kalman Inflection Δ²', family: 'FairValue', citation: '2nd-Order Convexity' },
  // --- 12 Generation-4 Sector-Neutral StatArb & Microstructure Exhaustion Convexity Alphas (#40-#51) ---
  { key: 'relEmaSlow', label: 'Sector-Neut. EMA 21/55', family: 'CrossAsset', citation: 'PDT Sector Residual Trend' },
  { key: 'relCrsi', label: 'Sector-Neut. CRSI', family: 'CrossAsset', citation: 'Connors / PDT StatArb' },
  { key: 'relKalmanZ', label: 'Sector-Neut. Kalman Z', family: 'CrossAsset', citation: 'Relative State Spread' },
  { key: 'relKalmanInflect', label: 'Sector-Neut. Inflect Δ²', family: 'CrossAsset', citation: 'Idiosyncratic Convexity' },
  { key: 'relOfiFlow', label: 'Sector-Neut. BVC OFI', family: 'OrderFlow', citation: 'Idiosyncratic Block Flow' },
  { key: 'wickSweepReject', label: 'PTJ Wick Sweep Reject', family: 'OrderFlow', citation: 'Tudor Jones Stop-Run Pin' },
  { key: 'streakExhaustion', label: 'Connors Streak Rubber', family: 'MeanRev', citation: 'Connors Consecutive Run' },
  { key: 'rsiTermSpread', label: 'RSI(2)-RSI(14) Term', family: 'MeanRev', citation: 'Multi-Scale RSI Divergence' },
  { key: 'connorsTrendDip', label: 'Sector Trend × Dip', family: 'MeanRev', citation: 'Connors Uptrend Pullback' },
  { key: 'vwapHookTurn', label: '±1.5σ VWAP Turn Hook', family: 'FairValue', citation: 'Confirmed Band Inflection' },
  { key: 'gapFillMagnet', label: 'Unfilled Gap Magnet', family: 'Seasonality', citation: 'Opening Gap Reversion' },
  { key: 'sectorLeaderImpulse', label: 'Sector Flow Lead-Lag', family: 'CrossAsset', citation: 'Hou 2007 ETF Basket Lead' },
  // --- 12 Generation-5 Microstructure Variance-Ratio, Volume-Clock & Cross-Asset Rotation Alphas (#52-#63) ---
  { key: 'gkEfficiencyFade', label: 'Garman-Klass Churn Fade', family: 'Volatility', citation: 'Garman & Klass 1980' },
  { key: 'rollSerialBounce', label: 'Roll Bid-Ask Cov. Rev.', family: 'OrderFlow', citation: 'Roll 1984 Spread Model' },
  { key: 'kyleImpactFade', label: 'Kyle Thin-Book Impact', family: 'OrderFlow', citation: 'Kyle 1985 Lambda' },
  { key: 'vwapFlowInflect', label: 'VWAP × OFI Accel Hook', family: 'OrderFlow', citation: 'Easley-LdP Absorption' },
  { key: 'sectorVsSpyRotation', label: 'Sector-vs-SPY Rotation', family: 'CrossAsset', citation: 'Moskowitz-Grinblatt 1999' },
  { key: 'fracDiffVel', label: 'FracDiff Memory Vel.', family: 'FairValue', citation: 'López de Prado AFML Ch.5' },
  { key: 'volClockRet', label: 'Volume-Clock Return', family: 'OrderFlow', citation: 'Easley-LdP Volume Time' },
  { key: 'orbBreakoutRvol', label: 'ORB Breakout × RVOL', family: 'Momentum', citation: 'Zarattini-Barbon-Aziz 2024' },
  { key: 'macroRiskComposite', label: 'Macro Risk-On PC1', family: 'Macro', citation: 'VIX+HYG/TLT+10Y+USD' },
  { key: 'sessionExtremeAvwapZ', label: 'Session H/L Mid Fade', family: 'FairValue', citation: 'Intraday Auction Bounds' },
  { key: 'loMacKinlayRegimeSwitch', label: 'Lo-MacKinlay VR Switch', family: 'Regime', citation: 'Lo & MacKinlay 1988' },
  { key: 'clvStreakExhaust', label: 'CLV Climax Exhaustion', family: 'MeanRev', citation: 'Multi-Bar Wick Climax' },
];

// Keep backward-compatible alias exports so existing callers never break
export const ALPHA_FEATURES_64 = ALPHA_FEATURES_40;
export const ALPHA_FEATURES_52 = ALPHA_FEATURES_40;
export const ALPHA_FEATURES_30 = ALPHA_FEATURES_40;
export const NUM_ALPHA_64 = ALPHA_FEATURES_40.length;
export const NUM_ALPHA_52 = NUM_ALPHA_64;
export const NUM_ALPHA_40 = NUM_ALPHA_64;
export const NUM_ALPHA_30 = NUM_ALPHA_64;

export interface MacroMarketFeeds {
  vixBars?: OHLCVBar[];
  tnxBars?: OHLCVBar[];
  hygBars?: OHLCVBar[];
  tltBars?: OHLCVBar[];
  uupBars?: OHLCVBar[];
}

export interface RichFeatureDataset {
  features: Float32Array[]; // T x 40 directional alpha features
  temporalSeq: Float32Array[]; // T x 18 causal multi-scale lag trajectory for Temporal Kernel Net
  regimeContext: Float32Array[]; // T x 8 unsigned regime/macro indicators for MoE gating & Meta-Labeler
  labels: Int8Array; // Symmetric +1 (UP), -1 (DOWN), 0 (NEUTRAL/EOD)
  asymLongLabels: Uint8Array; // 1 if hits +1.15 ATR before -1.65 ATR (high-WR Long Hunter target!)
  asymShortLabels: Uint8Array; // 1 if hits -1.15 ATR before +1.65 ATR (high-WR Short Hunter target!)
  forwardReturns: Float64Array; // Realized horizon return (%)
  sampleWeights: Float32Array; // AFML Ch. 4 Average Uniqueness * Return Attribution
  signatures: Float32Array[]; // 16-dim normalized pattern signature for Analog KNN
  sessionId: Int32Array;
  atr: Float64Array;
  hmm: HMMDiagnostics;
}

export interface BuildFeatureOptions {
  horizon?: number;
  barrierMult?: number;
  intradaySessionBounded?: boolean;
  computeHMM?: boolean;
  computeSignatures?: boolean;
  macro?: MacroMarketFeeds;
}

// Precompute Fixed-Window Fractional Differentiation weights for d = 0.40 (16 lags, AFML Ch. 5)
const FRAC_D = 0.4;
const FRAC_LAGS = 16;
const FRAC_WEIGHTS = (() => {
  const w = new Float64Array(FRAC_LAGS);
  w[0] = 1.0;
  for (let k = 1; k < FRAC_LAGS; k++) {
    w[k] = -w[k - 1] * ((FRAC_D - k + 1) / k);
  }
  return w;
})();

interface PrecomputedBenchIndicators {
  emaSlow: Float32Array;
  crsiNorm: Float32Array;
  kalmanZ: Float32Array;
  kalmanAccel: Float32Array;
  ofiFast: Float32Array;
  ofiMed: Float32Array;
  ret3: Float32Array;
}

const benchIndicatorCache = new WeakMap<OHLCVBar[], PrecomputedBenchIndicators>();

function getPrecomputedBenchIndicators(benchBars: OHLCVBar[]): PrecomputedBenchIndicators {
  const cached = benchIndicatorCache.get(benchBars);
  if (cached) return cached;

  const M = benchBars.length;
  const closes = benchBars.map((b) => b.close);
  const atr = calculateATR(benchBars, 14);
  const ema21 = calculateEMA(closes, 21);
  const ema55 = calculateEMA(closes, 55);
  const crsi = calculateConnorsRSI(closes);
  const kf = calculateKalmanFilter(benchBars);
  const bvc = calculateOrderFlowBVC(benchBars).bvcVolume.map((v) => v.buyRatio);

  const prefNet = new Float64Array(M + 1);
  const prefVol = new Float64Array(M + 1);
  for (let i = 0; i < M; i++) {
    const v = Math.max(benchBars[i].volume, 1);
    prefNet[i + 1] = prefNet[i] + v * (2 * (bvc[i] ?? 0.5) - 1);
    prefVol[i + 1] = prefVol[i] + v;
  }

  const emaSlow = new Float32Array(M);
  const crsiNorm = new Float32Array(M);
  const kalmanZ = new Float32Array(M);
  const kalmanAccel = new Float32Array(M);
  const ofiFast = new Float32Array(M);
  const ofiMed = new Float32Array(M);
  const ret3 = new Float32Array(M);

  for (let i = 0; i < M; i++) {
    const c = closes[i];
    const curAtr = Math.max(atr[i] || c * 0.002, c * 0.0005);
    emaSlow[i] = clamp((ema21[i] - ema55[i]) / (curAtr * 1.8), -3, 3);
    crsiNorm[i] = clamp((crsi[i] - 50) / 50, -1, 1);
    kalmanZ[i] = clamp(kf[i]?.zScore ?? 0, -4, 4);
    const vel = clamp((kf[i]?.velocity ?? 0) / (curAtr * 0.4), -3, 3);
    const pVel =
      i >= 4 ? clamp((kf[i - 4]?.velocity ?? 0) / (curAtr * 0.4), -3, 3) : vel;
    kalmanAccel[i] = clamp(vel - pVel, -3, 3);

    const wF = Math.max(0, i - 5);
    const wM = Math.max(0, i - 17);
    const vF = prefVol[i + 1] - prefVol[wF];
    const vM = prefVol[i + 1] - prefVol[wM];
    ofiFast[i] = vF > 0 ? clamp((prefNet[i + 1] - prefNet[wF]) / vF, -1, 1) : 0;
    ofiMed[i] = vM > 0 ? clamp((prefNet[i + 1] - prefNet[wM]) / vM, -1, 1) : 0;
    ret3[i] = i >= 3 ? clamp((c - closes[i - 3]) / (curAtr * 1.3), -4, 4) : 0;
  }

  const res: PrecomputedBenchIndicators = {
    emaSlow,
    crsiNorm,
    kalmanZ,
    kalmanAccel,
    ofiFast,
    ofiMed,
    ret3,
  };
  benchIndicatorCache.set(benchBars, res);
  return res;
}

function alignBenchmarkIndices(bars: OHLCVBar[], benchBars?: OHLCVBar[]): Int32Array {
  const T = bars.length;
  const idxArr = new Int32Array(T).fill(-1);
  if (!benchBars || benchBars.length < 10) return idxArr;
  let j = 0;
  for (let t = 0; t < T; t++) {
    const targetTime = bars[t].time;
    while (j < benchBars.length && benchBars[j].time <= targetTime) j++;
    idxArr[t] = Math.max(0, j - 1);
  }
  return idxArr;
}

function alignBenchmarkCloses(bars: OHLCVBar[], benchBars?: OHLCVBar[]): Float64Array {
  const T = bars.length;
  const aligned = new Float64Array(T);
  if (!benchBars || benchBars.length < 10) return aligned;

  let j = 0;
  let lastVal = benchBars[0].close;
  // Fast O(T + M) two-pointer causal alignment (handles exact match OR latest strictly-prior timestamp!)
  for (let t = 0; t < T; t++) {
    const targetTime = bars[t].time;
    while (j < benchBars.length && benchBars[j].time <= targetTime) {
      if (benchBars[j].close > 0) lastVal = benchBars[j].close;
      j++;
    }
    aligned[t] = lastVal;
  }
  return aligned;
}

function computeRollingZAndDeltaZ(
  series: Float64Array,
  lookback = 30,
  deltaLag = 8,
  useLogDelta = true
): {
  levelZ: Float32Array;
  deltaZ: Float32Array;
} {
  const T = series.length;
  const levelZ = new Float32Array(T);
  const deltaZ = new Float32Array(T);
  if (T < 15) return { levelZ, deltaZ };

  let hasNonZero = false;
  for (let i = 0; i < T; i++) {
    if (Math.abs(series[i]) > 1e-12) {
      hasNonZero = true;
      break;
    }
  }
  if (!hasNonZero) return { levelZ, deltaZ };

  const deltas = new Float64Array(T);
  for (let t = deltaLag; t < T; t++) {
    if (useLogDelta) {
      deltas[t] =
        series[t] > 0 && series[t - deltaLag] > 0
          ? Math.log(series[t] / series[t - deltaLag])
          : 0;
    } else {
      deltas[t] = series[t] - series[t - deltaLag];
    }
  }

  let sumS = 0;
  let sumS2 = 0;
  let sumD = 0;
  let sumD2 = 0;

  for (let t = 0; t < T; t++) {
    const v = series[t];
    const d = deltas[t];
    sumS += v;
    sumS2 += v * v;
    sumD += d;
    sumD2 += d * d;

    if (t >= lookback) {
      const oldV = series[t - lookback];
      const oldD = deltas[t - lookback];
      sumS -= oldV;
      sumS2 -= oldV * oldV;
      sumD -= oldD;
      sumD2 -= oldD * oldD;
    }

    const cnt = Math.min(t + 1, lookback);
    if (cnt >= 10) {
      const mS = sumS / cnt;
      const sdS = Math.sqrt(Math.max(sumS2 / cnt - mS * mS, 1e-10));
      levelZ[t] = clamp((v - mS) / sdS, -4, 4);

      const mD = sumD / cnt;
      const sdD = Math.sqrt(Math.max(sumD2 / cnt - mD * mD, 1e-10));
      deltaZ[t] = clamp((d - mD) / sdD, -4, 4);
    }
  }
  return { levelZ, deltaZ };
}

function computeRollingResidualSeries(
  closes: number[],
  benchCloses: Float64Array,
  sessionId: Int32Array,
  resetOnSession: boolean
): {
  sScore: Float32Array;
  relAlpha: Float32Array;
  leadLag: Float32Array;
} {
  const T = closes.length;
  const sScore = new Float32Array(T);
  const relAlpha = new Float32Array(T);
  const leadLag = new Float32Array(T);

  if (benchCloses[0] <= 0) return { sScore, relAlpha, leadLag };

  const rStock = new Float64Array(T);
  const rBench = new Float64Array(T);
  for (let t = 1; t < T; t++) {
    if (resetOnSession && sessionId[t] !== sessionId[t - 1]) continue;
    rStock[t] = Math.log(Math.max(closes[t], 1e-6) / Math.max(closes[t - 1], 1e-6));
    rBench[t] = Math.log(Math.max(benchCloses[t], 1e-6) / Math.max(benchCloses[t - 1], 1e-6));
  }

  const cumRes = new Float64Array(T);
  let beta = 1.0;

  for (let t = 1; t < T; t++) {
    if (t >= 45 && t % 15 === 0) {
      const wStart = Math.max(1, t - 60);
      const cnt = t - wStart;
      let ms = 0;
      let mb = 0;
      for (let j = wStart; j < t; j++) {
        ms += rStock[j];
        mb += rBench[j];
      }
      ms /= cnt;
      mb /= cnt;
      let cov = 0;
      let varB = 0;
      for (let j = wStart; j < t; j++) {
        cov += (rStock[j] - ms) * (rBench[j] - mb);
        varB += (rBench[j] - mb) * (rBench[j] - mb);
      }
      if (varB > 1e-10) beta = clamp(cov / varB, -0.5, 3.0);
    }

    const eps = rStock[t] - beta * rBench[t];
    cumRes[t] =
      resetOnSession && sessionId[t] !== sessionId[t - 1] ? 0 : 0.93 * cumRes[t - 1] + eps;

    if (t >= 3 && (!resetOnSession || sessionId[t] === sessionId[t - 2])) {
      const benchImpulse = (rBench[t] + rBench[t - 1]) * beta;
      const stockMove = rStock[t] + rStock[t - 1];
      leadLag[t] = clamp((benchImpulse - stockMove) * 150, -4, 4);
    }

    if (t >= 35) {
      let sumR = 0;
      let sumR2 = 0;
      const w = 30;
      for (let j = t - w + 1; j <= t; j++) {
        sumR += cumRes[j];
        sumR2 += cumRes[j] * cumRes[j];
      }
      const mR = sumR / w;
      const vR = Math.max(sumR2 / w - mR * mR, 1e-10);
      sScore[t] = clamp((cumRes[t] - mR) / Math.sqrt(vR), -4, 4);
      relAlpha[t] = clamp((cumRes[t] - cumRes[t - 12]) * 100, -5, 5);
    }
  }

  return { sScore, relAlpha, leadLag };
}

export function buildRich30FeatureDataset(
  bars: OHLCVBar[],
  spyBars?: OHLCVBar[],
  sectorBars?: OHLCVBar[],
  opts?: BuildFeatureOptions
): RichFeatureDataset {
  const T = bars.length;
  const horizon = opts?.horizon ?? 14;
  const barrierMult = opts?.barrierMult ?? 1.25;
  const intradayBounded = opts?.intradaySessionBounded ?? true;
  const computeHMM = opts?.computeHMM ?? true;
  const computeSigs = opts?.computeSignatures ?? true;

  const closes = bars.map((b) => b.close);
  const logCloses = Float64Array.from(closes, (c) => Math.log(Math.max(c, 1e-6)));
  const atrArr = calculateATR(bars, 14);
  const atr = Float64Array.from(atrArr);
  const ema9 = calculateEMA(closes, 9);
  const ema20 = calculateEMA(closes, 20);
  const ema21 = calculateEMA(closes, 21);
  const ema55 = calculateEMA(closes, 55);
  const vwapData = calculateSessionVWAP(bars);
  const kalman = calculateKalmanFilter(bars);
  const orderFlow = calculateOrderFlowBVC(bars);
  const crsi = calculateConnorsRSI(closes);
  const bvcBuyRatios = orderFlow.bvcVolume.map((v) => v.buyRatio);

  const hmmRes = computeHMM
    ? fitGaussianHMMBaumWelch(bars, bvcBuyRatios)
    : {
        diagnostics: {
          currentState: 'EQUILIBRIUM_CHOP' as const,
          states: [],
          transitionMatrix: [
            [0.9, 0.08, 0.02],
            [0.05, 0.9, 0.05],
            [0.02, 0.08, 0.9],
          ],
          logLikelihood: 0,
          persistenceScore: 0.9,
        },
        causalBullMinusBear: new Array(T).fill(0),
      };

  // Session segmentation, Prior-Day High/Low (PDH/PDL), & HKS Same-Slot Periodicity
  const sessionId = new Int32Array(T);
  const barInSession = new Int32Array(T);
  const sessionGapPct = new Float64Array(T);
  const sessionFirst30mRet = new Float64Array(T);
  const hksPeriodicity = new Float32Array(T);
  const pdhSeries = new Float64Array(T);
  const pdlSeries = new Float64Array(T);
  const sessHighSeries = new Float64Array(T);
  const sessLowSeries = new Float64Array(T);
  const orHighSeries = new Float64Array(T);
  const orLowSeries = new Float64Array(T);

  const slotHistory: number[][] = Array.from({ length: 84 }, () => []);

  let curSess = 0;
  let sessStartIdx = 0;
  let prevSessClose = bars[0]?.open ?? 1;
  let curSessHigh = bars[0]?.high ?? 1;
  let curSessLow = bars[0]?.low ?? 1;
  let curOrHigh = curSessHigh;
  let curOrLow = curSessLow;
  let prevDayHigh = curSessHigh;
  let prevDayLow = curSessLow;
  let curGap = 0;
  let curFirst30 = 0;

  for (let t = 0; t < T; t++) {
    const isNewSession =
      t > 0 && (intradayBounded ? bars[t].time - bars[t - 1].time > 7200 : false);
    if (isNewSession) {
      curSess++;
      prevSessClose = bars[t - 1].close;
      prevDayHigh = curSessHigh;
      prevDayLow = curSessLow;
      curSessHigh = bars[t].high;
      curSessLow = bars[t].low;
      curOrHigh = bars[t].high;
      curOrLow = bars[t].low;
      sessStartIdx = t;
      curGap =
        prevSessClose > 0
          ? clamp(((bars[t].open - prevSessClose) / prevSessClose) * 100, -12, 12)
          : 0;
      curFirst30 = 0;
    } else {
      if (bars[t].high > curSessHigh) curSessHigh = bars[t].high;
      if (bars[t].low < curSessLow) curSessLow = bars[t].low;
    }

    sessionId[t] = curSess;
    const slot = Math.min(83, t - sessStartIdx);
    barInSession[t] = slot;
    sessionGapPct[t] = curGap;

    if (intradayBounded) {
      if (slot <= 3) {
        if (bars[t].high > curOrHigh) curOrHigh = bars[t].high;
        if (bars[t].low < curOrLow) curOrLow = bars[t].low;
      }
      sessHighSeries[t] = curSessHigh;
      sessLowSeries[t] = curSessLow;
      orHighSeries[t] = slot >= 4 ? curOrHigh : 0;
      orLowSeries[t] = slot >= 4 ? curOrLow : 0;
      pdhSeries[t] = prevDayHigh;
      pdlSeries[t] = prevDayLow;

      if (slot <= 5 && prevSessClose > 0) {
        curFirst30 = clamp(((bars[t].close - prevSessClose) / prevSessClose) * 100, -12, 12);
      }
      sessionFirst30mRet[t] = curFirst30;

      const hist = slotHistory[slot];
      if (hist.length >= 3) {
        let s = 0;
        for (let k = 0; k < hist.length; k++) s += hist[k];
        hksPeriodicity[t] = clamp((s / hist.length) * 120, -4, 4);
      }
      if (slot >= 6 && t >= 6 && sessionId[t] === sessionId[t - 6]) {
        const pastSlot = slot - 6;
        const pastRet = (bars[t].close - bars[t - 6].close) / Math.max(bars[t - 6].close, 1e-6);
        slotHistory[pastSlot].push(pastRet);
        if (slotHistory[pastSlot].length > 12) slotHistory[pastSlot].shift();
      }
    } else {
      // On 60m / 1d non-session-bounded bars, use strictly prior 20-bar structural high/low
      let pH = bars[Math.max(0, t - 1)].high;
      let pL = bars[Math.max(0, t - 1)].low;
      const sLook = Math.max(0, t - 20);
      for (let j = sLook; j < t; j++) {
        if (bars[j].high > pH) pH = bars[j].high;
        if (bars[j].low < pL) pL = bars[j].low;
      }
      pdhSeries[t] = pH;
      pdlSeries[t] = pL;
      sessHighSeries[t] = Math.max(pH, bars[t].high);
      sessLowSeries[t] = Math.min(pL, bars[t].low);
      if (t >= 8) {
        let oH = bars[t - 8].high;
        let oL = bars[t - 8].low;
        for (let j = t - 8; j < t - 2; j++) {
          if (bars[j].high > oH) oH = bars[j].high;
          if (bars[j].low < oL) oL = bars[j].low;
        }
        orHighSeries[t] = oH;
        orLowSeries[t] = oL;
      }

      if (t >= 1) {
        sessionGapPct[t] = clamp(
          ((bars[t].open - bars[t - 1].close) / Math.max(bars[t - 1].close, 1e-6)) * 100,
          -12,
          12
        );
      }
      sessionFirst30mRet[t] =
        t >= 6
          ? clamp(
              ((bars[t].close - bars[t - 6].close) / Math.max(bars[t - 6].close, 1e-6)) * 100,
              -15,
              15
            )
          : 0;
    }
  }

  // Fractional Differentiation (d = 0.40, López de Prado AFML Ch. 5) + Rolling Z-Score
  const fracRaw = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    let val = 0;
    for (let k = 0; k < FRAC_LAGS; k++) {
      val += FRAC_WEIGHTS[k] * logCloses[Math.max(0, t - k)];
    }
    fracRaw[t] = val;
  }
  const { levelZ: fracDiffZ } = computeRollingZAndDeltaZ(fracRaw, 35, 4, false);

  // Cross-Asset Alignment: SPY + Exact Sector ETF + Cached Benchmark Indicator Series + Macro
  const effSectorBars = sectorBars && sectorBars.length >= 20 ? sectorBars : spyBars;
  const secInd =
    effSectorBars && effSectorBars.length >= 20
      ? getPrecomputedBenchIndicators(effSectorBars)
      : null;
  const spyInd =
    spyBars && spyBars.length >= 20 ? getPrecomputedBenchIndicators(spyBars) : null;
  const secIdxMap = alignBenchmarkIndices(bars, effSectorBars);
  const spyIdxMap = alignBenchmarkIndices(bars, spyBars);

  const spyAligned = alignBenchmarkCloses(bars, spyBars);
  const secAligned = alignBenchmarkCloses(bars, effSectorBars);
  const spyRes = computeRollingResidualSeries(closes, spyAligned, sessionId, intradayBounded);
  const secRes = computeRollingResidualSeries(closes, secAligned, sessionId, intradayBounded);

  // Fast O(T) Wilder RSI(2), RSI(14) & Consecutive Signed Streak
  const rsi2NormArr = new Float32Array(T);
  const rsi14NormArr = new Float32Array(T);
  const streakArr = new Float32Array(T);
  let avgU2 = 0;
  let avgD2 = 0;
  let avgU14 = 0;
  let avgD14 = 0;
  let curStreak = 0;
  for (let t = 1; t < T; t++) {
    const d = closes[t] - closes[t - 1];
    const u = d > 0 ? d : 0;
    const dn = d < 0 ? -d : 0;
    avgU2 = (avgU2 + u) * 0.5;
    avgD2 = (avgD2 + dn) * 0.5;
    avgU14 = (avgU14 * 13 + u) / 14;
    avgD14 = (avgD14 * 13 + dn) / 14;
    const rsi2 = avgU2 + avgD2 > 1e-10 ? (100 * avgU2) / (avgU2 + avgD2) : 50;
    const rsi14 = avgU14 + avgD14 > 1e-10 ? (100 * avgU14) / (avgU14 + avgD14) : 50;
    rsi2NormArr[t] = clamp((rsi2 - 50) / 50, -1, 1);
    rsi14NormArr[t] = clamp((rsi14 - 50) / 50, -1, 1);

    if (intradayBounded && sessionId[t] !== sessionId[t - 1]) {
      curStreak = 0;
    } else if (d > 0) {
      curStreak = curStreak >= 0 ? Math.min(7, curStreak + 1) : 1;
    } else if (d < 0) {
      curStreak = curStreak <= 0 ? Math.max(-7, curStreak - 1) : -1;
    }
    streakArr[t] = curStreak;
  }

  const macro = opts?.macro;
  const vixAligned = alignBenchmarkCloses(bars, macro?.vixBars);
  const tnxAligned = alignBenchmarkCloses(bars, macro?.tnxBars);
  const hygAligned = alignBenchmarkCloses(bars, macro?.hygBars);
  const tltAligned = alignBenchmarkCloses(bars, macro?.tltBars);
  const uupAligned = alignBenchmarkCloses(bars, macro?.uupBars);

  const vixStats = computeRollingZAndDeltaZ(vixAligned, 36, 6);
  const tnxStats = computeRollingZAndDeltaZ(tnxAligned, 36, 8);
  const uupStats = computeRollingZAndDeltaZ(uupAligned, 36, 8);

  // Credit Risk-On Spread = log(HYG / sqrt(TLT)) rolling delta Z
  const creditRatio = new Float64Array(T);
  if (hygAligned[0] > 0 && tltAligned[0] > 0) {
    for (let t = 0; t < T; t++) {
      creditRatio[t] =
        hygAligned[t] / Math.sqrt(Math.max(tltAligned[t], 1e-4));
    }
  }
  const creditStats = computeRollingZAndDeltaZ(creditRatio, 36, 8);

  // Rolling Stock-to-10Y-Yield Sensitivity sign (causal 40-bar covariance)
  const yieldBetaShock = new Float32Array(T);
  if (tnxAligned[0] > 0) {
    let rateSens = 0;
    for (let t = 8; t < T; t++) {
      if (t >= 40 && t % 15 === 0) {
        let cov = 0;
        for (let j = t - 32; j < t; j++) {
          const rS = logCloses[j] - logCloses[j - 1];
          const rY =
            tnxAligned[j - 1] > 0
              ? Math.log(Math.max(tnxAligned[j], 1e-4) / Math.max(tnxAligned[j - 1], 1e-4))
              : 0;
          cov += rS * rY;
        }
        rateSens = clamp(cov * 2500, -1.5, 1.5);
      }
      yieldBetaShock[t] = clamp(rateSens * tnxStats.deltaZ[t], -3.5, 3.5);
    }
  }

  // Rolling Wilder ADX & directional bias
  const adxSigned = new Float32Array(T);
  const adxMag = new Float32Array(T);
  let sTR = 0;
  let sPlus = 0;
  let sMinus = 0;
  let smoothAdx = 18;
  for (let t = 1; t < T; t++) {
    const up = bars[t].high - bars[t - 1].high;
    const dn = bars[t - 1].low - bars[t].low;
    const pDM = up > dn && up > 0 ? up : 0;
    const mDM = dn > up && dn > 0 ? dn : 0;
    const tr = Math.max(
      bars[t].high - bars[t].low,
      Math.abs(bars[t].high - bars[t - 1].close),
      Math.abs(bars[t].low - bars[t - 1].close)
    );
    if (t <= 14) {
      sTR += tr;
      sPlus += pDM;
      sMinus += mDM;
    } else {
      sTR = sTR - sTR / 14 + tr;
      sPlus = sPlus - sPlus / 14 + pDM;
      sMinus = sMinus - sMinus / 14 + mDM;
    }
    const pDI = sTR > 0 ? (100 * sPlus) / sTR : 0;
    const mDI = sTR > 0 ? (100 * sMinus) / sTR : 0;
    const dx = pDI + mDI > 0 ? (100 * Math.abs(pDI - mDI)) / (pDI + mDI) : 0;
    smoothAdx = (smoothAdx * 13 + dx) / 14;
    const diBias = pDI + mDI > 0 ? (pDI - mDI) / (pDI + mDI) : 0;
    adxMag[t] = clamp(smoothAdx / 50, 0, 1.5);
    adxSigned[t] = clamp((smoothAdx / 40) * diBias, -2.5, 2.5);
  }

  // O(1) Prefix Sums for BVC OFI, VPIN, Chaikin CLV, Range Volatility, Abs Changes, Semivariance, Roll Cov & Lo-MacKinlay VR!
  const prefNetVol = new Float64Array(T + 1);
  const prefAbsNetVol = new Float64Array(T + 1);
  const prefVol = new Float64Array(T + 1);
  const prefClvVol = new Float64Array(T + 1);
  const prefRange = new Float64Array(T + 1);
  const prefAbsDiff = new Float64Array(T + 1);
  const prefUpVar = new Float64Array(T + 1);
  const prefDnVar = new Float64Array(T + 1);
  const prefRetProd = new Float64Array(T + 1);
  const prefVar1 = new Float64Array(T + 1);
  const prefVar4 = new Float64Array(T + 1);
  let prevNormR1 = 0;

  for (let t = 0; t < T; t++) {
    const b = bars[t];
    const v = Math.max(b.volume, 1);
    const signed = v * (2 * (bvcBuyRatios[t] ?? 0.5) - 1);
    const hl = Math.max(b.high - b.low, 1e-8);
    const clv = (b.close - b.low - (b.high - b.close)) / hl;
    const samePrev1 = t > 0 && (!intradayBounded || sessionId[t] === sessionId[t - 1]);
    const samePrev4 = t >= 4 && (!intradayBounded || sessionId[t] === sessionId[t - 4]);
    const lr = samePrev1 ? logCloses[t] - logCloses[t - 1] : 0;
    const lr4 = samePrev4 ? logCloses[t] - logCloses[t - 4] : 0;
    const curAtrB = Math.max(atr[t] || b.close * 0.002, b.close * 0.0005);
    const normR1 = samePrev1 ? clamp((closes[t] - closes[t - 1]) / curAtrB, -4, 4) : 0;
    const serialProd = samePrev1 ? normR1 * prevNormR1 : 0;
    prevNormR1 = normR1;

    prefNetVol[t + 1] = prefNetVol[t] + signed;
    prefAbsNetVol[t + 1] = prefAbsNetVol[t] + Math.abs(signed);
    prefVol[t + 1] = prefVol[t] + v;
    prefClvVol[t + 1] = prefClvVol[t] + clv * v;
    prefRange[t + 1] = prefRange[t] + (b.high - b.low) / Math.max(b.close, 1e-6);
    prefAbsDiff[t + 1] =
      prefAbsDiff[t] + (t > 0 ? Math.abs(closes[t] - closes[t - 1]) : 0);
    prefUpVar[t + 1] = prefUpVar[t] + (lr > 0 ? lr * lr : 0);
    prefDnVar[t + 1] = prefDnVar[t] + (lr < 0 ? lr * lr : 0);
    prefRetProd[t + 1] = prefRetProd[t] + serialProd;
    prefVar1[t + 1] = prefVar1[t] + lr * lr;
    prefVar4[t + 1] = prefVar4[t] + lr4 * lr4;
  }

  const features: Float32Array[] = new Array(T);
  const temporalSeq: Float32Array[] = new Array(T);
  const regimeContext: Float32Array[] = new Array(T);
  const signatures: Float32Array[] = new Array(T);

  for (let t = 0; t < T; t++) {
    const c = closes[t];
    const curAtr = Math.max(atr[t] || c * 0.002, c * 0.0005);

    const vwapVal = vwapData.vwap[t]?.value ?? c;
    const vwapStd = Math.max(
      Math.abs((vwapData.upper1[t]?.value ?? vwapVal) - vwapVal),
      c * 0.0008
    );
    const vwapZ = clamp((c - vwapVal) / vwapStd, -4, 4);
    const vwapPrev = vwapData.vwap[Math.max(0, t - 8)]?.value ?? vwapVal;
    const vwapSlope =
      !intradayBounded || sessionId[t] === sessionId[Math.max(0, t - 8)]
        ? clamp((vwapVal - vwapPrev) / (curAtr * 1.5), -3, 3)
        : 0;

    const kf = kalman[t];
    const kalmanZ = clamp(kf?.zScore ?? 0, -4, 4);
    const kalmanVel = clamp((kf?.velocity ?? 0) / (curAtr * 0.4), -3, 3);
    const prevKfVel =
      t >= 4 ? clamp((kalman[t - 4]?.velocity ?? 0) / (curAtr * 0.4), -3, 3) : kalmanVel;
    const kalmanAccel = clamp(kalmanVel - prevKfVel, -3, 3);

    const wFast = Math.max(0, t - 5);
    const wMed = Math.max(0, t - 17);
    const volFast = prefVol[t + 1] - prefVol[wFast];
    const volMed = prefVol[t + 1] - prefVol[wMed];
    const ofiFast =
      volFast > 0 ? clamp((prefNetVol[t + 1] - prefNetVol[wFast]) / volFast, -1, 1) : 0;
    const ofiMed =
      volMed > 0 ? clamp((prefNetVol[t + 1] - prefNetVol[wMed]) / volMed, -1, 1) : 0;
    const vpinProxy =
      volMed > 0 ? clamp((prefAbsNetVol[t + 1] - prefAbsNetVol[wMed]) / volMed, 0, 1) : 0.3;
    const clvAccum =
      volFast > 0 ? clamp((prefClvVol[t + 1] - prefClvVol[wFast]) / volFast, -1, 1) : 0;

    const sameS = (lag: number) =>
      t >= lag && (!intradayBounded || sessionId[t] === sessionId[t - lag]);
    const ret1 = sameS(1) ? clamp((c - closes[t - 1]) / curAtr, -4, 4) : 0;
    const ret3 = sameS(3) ? clamp((c - closes[t - 3]) / (curAtr * 1.3), -4, 4) : 0;
    const ret12 = sameS(12) ? clamp((c - closes[t - 12]) / (curAtr * 2.2), -4, 4) : 0;
    const ret36 = sameS(36) ? clamp((c - closes[t - 36]) / (curAtr * 3.2), -4, 4) : 0;

    const cvdDivergence = clamp(ofiMed * 1.8 - Math.tanh(ret12), -2.5, 2.5);
    const signedVpin = clamp(vpinProxy * ofiFast * 2.0, -2, 2);
    const crsiNorm = clamp((crsi[t] - 50) / 50, -1, 1);
    const emaSpread = clamp((ema9[t] - ema21[t]) / curAtr, -3, 3);
    const emaSlowSpread = clamp((ema21[t] - ema55[t]) / (curAtr * 1.8), -3, 3);

    const rShort = (prefRange[t + 1] - prefRange[Math.max(0, t - 5)]) / Math.min(6, t + 1);
    const rLong = (prefRange[t + 1] - prefRange[Math.max(0, t - 29)]) / Math.min(30, t + 1);
    const volRatioLog =
      rLong > 1e-8 ? clamp(Math.log(Math.max(rShort / rLong, 0.15)), -2, 2) : 0;
    const signedVolCoil = clamp(-volRatioLog * Math.tanh(emaSpread), -2.5, 2.5);

    const avgVol30 = (prefVol[t + 1] - prefVol[Math.max(0, t - 29)]) / Math.min(30, t + 1);
    const rvolRatio = Math.max(bars[t].volume, 1) / Math.max(avgVol30, 1);
    const rvolLog = clamp(Math.log(rvolRatio), -2.5, 2.5);
    const signedVolThrust = clamp(rvolLog * Math.tanh(ret1), -3, 3);

    // Amihud (2002) Liquidity-Vacuum Fade: strongly fades air-pocket moves on dry volume, turns off on high volume!
    const amihudVacuum = clamp(-ret3 * Math.exp(-Math.max(0, rvolRatio)), -3, 3);

    // Patton & Sheppard (2015) Good vs Bad Realized Semivariance Asymmetry
    const upV = prefUpVar[t + 1] - prefUpVar[Math.max(0, t - 15)];
    const dnV = prefDnVar[t + 1] - prefDnVar[Math.max(0, t - 15)];
    const semiVarAsym =
      upV + dnV > 1e-12 ? clamp((upV - dnV) / (upV + dnV), -1, 1) : 0;

    // Prior-Day High/Low (PDH/PDL) Structural Position
    const pdh = pdhSeries[t];
    const pdl = pdlSeries[t];
    const pdSpan = Math.max(pdh - pdl, curAtr * 1.5);
    const pdMid = 0.5 * (pdh + pdl);
    const pdhPdlPos = pdh > 0 ? clamp((c - pdMid) / (0.5 * pdSpan), -3, 3) : 0;

    // TTM Squeeze Momentum Vector (Carter / Raschke)
    let squeezeMom = 0;
    if (t >= 20) {
      let hh = -Infinity;
      let ll = Infinity;
      let sumSq = 0;
      let sumC = 0;
      for (let j = t - 19; j <= t; j++) {
        if (bars[j].high > hh) hh = bars[j].high;
        if (bars[j].low < ll) ll = bars[j].low;
        sumC += closes[j];
      }
      const sma20 = sumC / 20;
      for (let j = t - 19; j <= t; j++) sumSq += (closes[j] - sma20) ** 2;
      const bbSd = Math.sqrt(sumSq / 20);
      const isSqz = 2.0 * bbSd < 1.5 * curAtr;
      const midline = 0.5 * (0.5 * (hh + ll) + ema20[t]);
      squeezeMom = clamp(((c - midline) / (curAtr * 1.5)) * (isSqz ? 1.35 : 0.85), -3.5, 3.5);
    }

    let kaufmanDir = 0;
    if (sameS(10)) {
      const pathLen = Math.max(prefAbsDiff[t + 1] - prefAbsDiff[t - 9], curAtr * 0.25);
      kaufmanDir = clamp((c - closes[t - 10]) / pathLen, -1, 1);
    }

    const sessionClock = intradayBounded ? clamp(barInSession[t] / 78, 0, 1) : 0.5;
    const gaoFirst30m = clamp(
      (sessionClock >= 0.65 ? 1.35 : 0.45) * sessionFirst30mRet[t],
      -6,
      6
    );

    const macroBias = Math.tanh(0.5 * emaSlowSpread + 0.5 * vwapZ);
    const raschkePullback = clamp(macroBias * -crsiNorm * 2.0, -2.5, 2.5);

    // Cross-Asset Macro Signals (VIX Crush, Credit HYG/TLT, Yield*Beta, Dollar Tailwind)
    const vixCrushImpulse = clamp(
      -vixStats.deltaZ[t] * (1 + 0.4 * Math.max(0, vixStats.levelZ[t])),
      -4,
      4
    );
    const creditRiskOn = creditStats.deltaZ[t];
    const dollarTailwind = clamp(-uupStats.deltaZ[t], -4, 4);

    // 12 Generation-4 Sector-Neutral Stat-Arb & Exhaustion Convexity Alphas (#40-#51)
    const sIdx = secIdxMap[t];
    const secEmaSlow = secInd && sIdx >= 0 ? secInd.emaSlow[sIdx] : 0;
    const secCrsi = secInd && sIdx >= 0 ? secInd.crsiNorm[sIdx] : 0;
    const secKfZ = secInd && sIdx >= 0 ? secInd.kalmanZ[sIdx] : 0;
    const secKfAcc = secInd && sIdx >= 0 ? secInd.kalmanAccel[sIdx] : 0;
    const secOfiF = secInd && sIdx >= 0 ? secInd.ofiFast[sIdx] : 0;
    const secOfiM = secInd && sIdx >= 0 ? secInd.ofiMed[sIdx] : 0;
    const secRet3 = secInd && sIdx >= 0 ? secInd.ret3[sIdx] : 0;

    const relEmaSlow = clamp(emaSlowSpread - secEmaSlow, -3.5, 3.5);
    const relCrsi = clamp(crsiNorm - secCrsi, -1.5, 1.5);
    const relKalmanZ = clamp(kalmanZ - secKfZ, -4, 4);
    const relKalmanInflect = clamp(kalmanAccel - secKfAcc, -3.5, 3.5);
    const relOfiFlow = clamp((ofiMed - secOfiM) * 1.8, -2.5, 2.5);

    const bNow = bars[t];
    const bodyLow = Math.min(bNow.open, c);
    const bodyHigh = Math.max(bNow.open, c);
    const lowerWick = bodyLow - bNow.low;
    const upperWick = bNow.high - bodyHigh;
    const wickSweepReject = clamp(
      ((lowerWick - upperWick) / Math.max(bNow.high - bNow.low, curAtr * 0.15)) *
        Math.log(1 + Math.min(rvolRatio, 5)) *
        (0.6 + 0.35 * Math.abs(vwapZ)),
      -3,
      3
    );

    const streakExhaustion = clamp(
      (-streakArr[t] / 4) * (0.7 + 0.35 * Math.abs(kalmanZ)),
      -3,
      3
    );
    const rsiTermSpread = clamp((rsi2NormArr[t] - rsi14NormArr[t]) * 1.5, -2, 2);

    const secTrend = Math.tanh(secEmaSlow);
    const connorsTrendDip = clamp(
      secTrend * Math.max(0, -secTrend * relCrsi * 2.2),
      -2.5,
      2.5
    );

    const underHook =
      vwapZ < -1.1 ? (-vwapZ - 1.1) * Math.max(0, kalmanAccel + 0.15) : 0;
    const overHook =
      vwapZ > 1.1 ? (vwapZ - 1.1) * Math.max(0, -kalmanAccel + 0.15) : 0;
    const vwapHookTurn = clamp(underHook - overHook, -3, 3);

    const gapVal = sessionGapPct[t];
    const gapUpFade = gapVal > 0.6 ? Math.min(3, gapVal * 0.4) * Math.max(0, -ret3) : 0;
    const gapDnFill = gapVal < -0.6 ? Math.min(3, -gapVal * 0.4) * Math.max(0, ret3) : 0;
    const gapFillMagnet = clamp(gapDnFill - gapUpFade, -3, 3);

    const sectorLeaderImpulse = clamp(
      0.6 * secRet3 + 0.8 * secOfiF - 0.35 * ret3,
      -3,
      3
    );

    // --- 12 Generation-5 Microstructure Variance-Ratio, Volume-Clock & Cross-Asset Rotation Alphas (#52-#63) ---
    // #52 Garman-Klass Intrabar Churn vs Body Efficiency Fade
    const lnHL = bNow.low > 0 ? Math.log(Math.max(bNow.high / bNow.low, 1.0)) : 0;
    const lnCO = bNow.open > 0 ? Math.log(Math.max(c, 1e-6) / bNow.open) : 0;
    const gkVar = Math.max(0, 0.5 * lnHL * lnHL - 0.386294 * lnCO * lnCO);
    const bodyFloor = Math.max(Math.abs(lnCO), (curAtr / Math.max(c, 1e-6)) * 0.25);
    const churnRatio = Math.sqrt(gkVar) / Math.max(bodyFloor, 1e-6);
    const gkEfficiencyFade = clamp(
      -Math.tanh(ret3) * Math.tanh(Math.max(0, churnRatio - 1.15) * 0.65),
      -3,
      3
    );

    // #53 Roll (1984) Serial Return Covariance Bounce / Order-Splitting Continuation
    const covSpan = Math.min(16, t);
    const cov1 =
      covSpan >= 4
        ? (prefRetProd[t + 1] - prefRetProd[t + 1 - covSpan]) / covSpan
        : 0;
    const rollSerialBounce = clamp(ret1 * clamp(cov1 * 1.4, -1.5, 1.5), -3, 3);

    // #54 Kyle (1985) Thin-Book Price-Impact Spike Reversal
    const kyleImpactFade = clamp(
      -ret1 * Math.exp(-0.75 * rvolRatio) * Math.min(2.5, Math.abs(ret1)),
      -3,
      3
    );

    // #55 VWAP Band Stretch × Fast Order-Flow Acceleration Hook
    const ofiAccel = ofiFast - ofiMed;
    const vwapUnderAbsorb =
      vwapZ < -0.65 ? (-vwapZ - 0.65) * Math.max(0, ofiAccel + 0.05) : 0;
    const vwapOverDistrib =
      vwapZ > 0.65 ? (vwapZ - 0.65) * Math.max(0, -ofiAccel + 0.05) : 0;
    const vwapFlowInflect = clamp((vwapUnderAbsorb - vwapOverDistrib) * 2.1, -3, 3);

    // #56 Sector-vs-SPY Relative Rotation Lead (Moskowitz-Grinblatt / Hou)
    const spIdx = spyIdxMap[t];
    const spyRet3 = spyInd && spIdx >= 0 ? spyInd.ret3[spIdx] : 0;
    const spyOfiF = spyInd && spIdx >= 0 ? spyInd.ofiFast[spIdx] : 0;
    const sectorVsSpyRotation = clamp(
      0.65 * (secRet3 - spyRet3) + 0.75 * (secOfiF - spyOfiF) - 0.25 * (ret3 - secRet3),
      -3,
      3
    );

    // #57 Fractional Differentiation (d=0.40) Memory Velocity
    const fracDiffVel = clamp(fracDiffZ[t] - fracDiffZ[Math.max(0, t - 4)], -3.5, 3.5);

    // #58 Volume-Clock (Intrinsic Volume-Time) Return over 6 avg-volume buckets
    const targetVolSpan = 6.0 * Math.max(avgVol30, 1);
    let vcLo = Math.max(0, t - 42);
    let vcHi = t;
    let vcIdx = vcLo;
    while (vcLo <= vcHi) {
      const mid = (vcLo + vcHi) >> 1;
      if (prefVol[t + 1] - prefVol[mid] >= targetVolSpan) {
        vcIdx = mid;
        vcLo = mid + 1;
      } else {
        vcHi = mid - 1;
      }
    }
    const volClockRet =
      !intradayBounded || sessionId[t] === sessionId[vcIdx]
        ? clamp((c - closes[vcIdx]) / (curAtr * 1.8), -4, 4)
        : 0;

    // #59 Zarattini-Barbon-Aziz (2024) Opening Range Breakout × RVOL Thrust
    const orH = orHighSeries[t];
    const orL = orLowSeries[t];
    const rvolMult = clamp(0.65 + 0.45 * Math.max(0, rvolLog), 0.45, 2.0);
    let orbBreakoutRvol = 0;
    if (orH > 0 && orL > 0) {
      if (c > orH) orbBreakoutRvol = clamp(Math.tanh((c - orH) / curAtr) * rvolMult, -3, 3);
      else if (c < orL)
        orbBreakoutRvol = clamp(-Math.tanh((orL - c) / curAtr) * rvolMult, -3, 3);
    }

    // #60 Unified Cross-Asset Macro Risk-On First Principal Composite
    const macroRiskComposite = clamp(
      0.38 * vixCrushImpulse +
        0.3 * creditRiskOn +
        0.2 * yieldBetaShock[t] +
        0.12 * dollarTailwind,
      -4,
      4
    );

    // #61 Session High/Low Auction Midpoint Exhaustion Fade
    const sHi = sessHighSeries[t];
    const sLo = sessLowSeries[t];
    const sSpan = Math.max(sHi - sLo, curAtr * 1.5);
    const sPos = sHi > 0 ? clamp((c - 0.5 * (sHi + sLo)) / (0.5 * sSpan), -1.5, 1.5) : 0;
    const sessionExtremeAvwapZ = clamp(
      -sPos * (1.0 - 0.45 * Math.tanh(Math.max(0, rvolLog))),
      -2.5,
      2.5
    );

    // #62 Closed-Form Lo-MacKinlay (1988) Local Variance-Ratio Regime-Switching Signal
    const vrWin = Math.min(16, t);
    const v1Sum = vrWin >= 8 ? prefVar1[t + 1] - prefVar1[t + 1 - vrWin] : 0;
    const v4Sum = vrWin >= 8 ? prefVar4[t + 1] - prefVar4[t + 1 - vrWin] : 0;
    const vrLocal = v1Sum > 1e-12 ? v4Sum / (4.0 * v1Sum) : 1.0;
    const vrTilt = clamp(Math.log(Math.max(vrLocal, 0.3)), -1.2, 1.2);
    const ret6 = sameS(6) ? clamp((c - closes[t - 6]) / (curAtr * 1.7), -4, 4) : ret3;
    const loMacKinlayRegimeSwitch = clamp(vrTilt * ret6, -3.5, 3.5);

    // #63 Multi-Bar Close-Location-Value (CLV) Climax Exhaustion
    const clvStreakExhaust = clamp(
      -clvAccum * Math.max(0, Math.abs(kalmanZ) - 0.7) * 1.4,
      -3,
      3
    );

    const fVec = new Float32Array(NUM_ALPHA_64);
    fVec[0] = vwapZ;
    fVec[1] = vwapSlope;
    fVec[2] = kalmanZ;
    fVec[3] = kalmanVel;
    fVec[4] = spyRes.sScore[t];
    fVec[5] = secRes.sScore[t];
    fVec[6] = spyRes.leadLag[t];
    fVec[7] = secRes.leadLag[t];
    fVec[8] = secRes.relAlpha[t];
    fVec[9] = ofiFast;
    fVec[10] = ofiMed;
    fVec[11] = cvdDivergence;
    fVec[12] = signedVpin;
    fVec[13] = clvAccum;
    fVec[14] = crsiNorm;
    fVec[15] = emaSpread;
    fVec[16] = emaSlowSpread;
    fVec[17] = adxSigned[t];
    fVec[18] = ret1;
    fVec[19] = ret3;
    fVec[20] = ret12;
    fVec[21] = ret36;
    fVec[22] = signedVolCoil;
    fVec[23] = signedVolThrust;
    fVec[24] = kaufmanDir;
    fVec[25] = sessionGapPct[t];
    fVec[26] = gaoFirst30m;
    fVec[27] = hksPeriodicity[t];
    fVec[28] = raschkePullback;
    fVec[29] = hmmRes.causalBullMinusBear[t];
    fVec[30] = fracDiffZ[t];
    fVec[31] = pdhPdlPos;
    fVec[32] = squeezeMom;
    fVec[33] = semiVarAsym;
    fVec[34] = amihudVacuum;
    fVec[35] = vixCrushImpulse;
    fVec[36] = creditRiskOn;
    fVec[37] = yieldBetaShock[t];
    fVec[38] = dollarTailwind;
    fVec[39] = kalmanAccel;
    fVec[40] = relEmaSlow;
    fVec[41] = relCrsi;
    fVec[42] = relKalmanZ;
    fVec[43] = relKalmanInflect;
    fVec[44] = relOfiFlow;
    fVec[45] = wickSweepReject;
    fVec[46] = streakExhaustion;
    fVec[47] = rsiTermSpread;
    fVec[48] = connorsTrendDip;
    fVec[49] = vwapHookTurn;
    fVec[50] = gapFillMagnet;
    fVec[51] = sectorLeaderImpulse;
    fVec[52] = gkEfficiencyFade;
    fVec[53] = rollSerialBounce;
    fVec[54] = kyleImpactFade;
    fVec[55] = vwapFlowInflect;
    fVec[56] = sectorVsSpyRotation;
    fVec[57] = fracDiffVel;
    fVec[58] = volClockRet;
    fVec[59] = orbBreakoutRvol;
    fVec[60] = macroRiskComposite;
    fVec[61] = sessionExtremeAvwapZ;
    fVec[62] = loMacKinlayRegimeSwitch;
    fVec[63] = clvStreakExhaust;
    features[t] = fVec;

    // 18-dim Causal Multi-Scale Temporal Trajectory Vector (lags 0, 2, 6 across 6 core channels)
    // Channels: [kalmanZ, ofiMed, crsiNorm, emaSlowSpread, semiVarAsym, vixCrushImpulse]
    const tSeq = new Float32Array(18);
    const coreNow = [kalmanZ, ofiMed, crsiNorm, emaSlowSpread, semiVarAsym, vixCrushImpulse];
    const p2 = t >= 2 ? features[t - 2] : fVec;
    const p6 = t >= 6 ? features[t - 6] : fVec;
    const coreIdx = [2, 10, 14, 16, 33, 35];
    for (let cIdx = 0; cIdx < 6; cIdx++) {
      const fI = coreIdx[cIdx];
      const v0 = coreNow[cIdx];
      const v2 = p2[fI];
      const v6 = p6[fI];
      tSeq[cIdx * 3] = v0; // Current state
      tSeq[cIdx * 3 + 1] = clamp(v0 - v2, -3, 3); // Fast velocity
      tSeq[cIdx * 3 + 2] = clamp(v0 - 2 * v2 + v6, -3, 3); // Temporal curvature / inflection
    }
    temporalSeq[t] = tSeq;

    // Unsigned 9-dim Regime, Macro & Slippage-Room Context
    // [adxMag, volRatioLog, vpinProxy, rvolLog, |kaufmanDir|, sessionClock, vixLevelZ, |pdhPdlPos|, atrFrictionRoom]
    const atrBps = (curAtr / Math.max(c, 1e-6)) * 10000;
    const atrFrictionRoom = clamp(Math.log(Math.max(atrBps, 1.0) / 10.0), -2, 2.5);
    const ctx = new Float32Array(9);
    ctx[0] = adxMag[t];
    ctx[1] = volRatioLog;
    ctx[2] = vpinProxy;
    ctx[3] = rvolLog;
    ctx[4] = Math.abs(kaufmanDir);
    ctx[5] = sessionClock;
    ctx[6] = vixStats.levelZ[t];
    ctx[7] = Math.abs(pdhPdlPos);
    ctx[8] = atrFrictionRoom;
    regimeContext[t] = ctx;

    if (computeSigs && t >= 12 && (!intradayBounded || sessionId[t] === sessionId[t - 11])) {
      const baseP = closes[t - 11];
      const sig = new Float32Array(16);
      for (let j = 0; j < 12; j++) {
        sig[j] = clamp((closes[t - 11 + j] - baseP) / (curAtr * 2.5), -3, 3);
      }
      sig[12] = vwapZ * 0.45;
      sig[13] = ofiFast * 1.1;
      sig[14] = crsiNorm * 1.0;
      sig[15] = secRes.sScore[t] * 0.45;
      let normSq = 0;
      for (let d = 0; d < 16; d++) normSq += sig[d] * sig[d];
      const invN = normSq > 1e-8 ? 1 / Math.sqrt(normSq) : 0;
      for (let d = 0; d < 16; d++) sig[d] *= invN;
      signatures[t] = sig;
    } else {
      signatures[t] = new Float32Array(0);
    }
  }

  // Triple-Barrier Ground-Truth Labeling (Symmetric + Dual Asymmetric Long/Short Hunter Targets!)
  const labels = new Int8Array(T);
  const asymLongLabels = new Uint8Array(T);
  const asymShortLabels = new Uint8Array(T);
  const forwardReturns = new Float64Array(T);
  const labelEndIdx = new Int32Array(T);
  const concurrency = new Int32Array(T + 1);

  for (let t = 55; t < T - 4; t++) {
    let endK = 0;
    const curS = sessionId[t];
    for (let k = 1; k <= horizon && t + k < T; k++) {
      if (intradayBounded && sessionId[t + k] !== curS) break;
      endK = k;
    }
    if (endK < 4) continue;

    const entry = closes[t];
    const curAtr = Math.max(atr[t], entry * 0.0008);

    // 1. Symmetric directional barriers
    const upper = entry + barrierMult * curAtr;
    const lower = entry - barrierMult * curAtr;

    // 2. Asymmetric Long-Hunter (+1.15 ATR target before -1.65 ATR stop-hunt buffer!)
    const longTp = entry + 1.15 * barrierMult * curAtr;
    const longSl = entry - 1.45 * barrierMult * curAtr;

    // 3. Asymmetric Short-Hunter (-1.15 ATR target before +1.65 ATR stop-hunt buffer!)
    const shortTp = entry - 1.15 * barrierMult * curAtr;
    const shortSl = entry + 1.45 * barrierMult * curAtr;

    let hit: -1 | 0 | 1 = 0;
    let touchK = endK;
    let exitPrice = closes[t + endK];

    let hitLong: 0 | 1 | -1 = 0;
    let hitShort: 0 | 1 | -1 = 0;

    for (let k = 1; k <= endK; k++) {
      const b = bars[t + k];
      if (hit === 0) {
        const hitUp = b.high >= upper;
        const hitDn = b.low <= lower;
        if (hitUp && !hitDn) {
          hit = 1;
          touchK = k;
          exitPrice = upper;
        } else if (hitDn && !hitUp) {
          hit = -1;
          touchK = k;
          exitPrice = lower;
        } else if (hitUp && hitDn) {
          hit = b.close >= entry ? 1 : -1;
          touchK = k;
          exitPrice = hit === 1 ? upper : lower;
        }
      }
      if (hitLong === 0) {
        if (b.low <= longSl) hitLong = -1;
        else if (b.high >= longTp) hitLong = 1;
      }
      if (hitShort === 0) {
        if (b.high >= shortSl) hitShort = -1;
        else if (b.low <= shortTp) hitShort = 1;
      }
    }

    forwardReturns[t] = ((exitPrice - entry) / entry) * 100;
    if (hit === 0) {
      if (closes[t + endK] > entry + 0.3 * curAtr) hit = 1;
      else if (closes[t + endK] < entry - 0.3 * curAtr) hit = -1;
    }

    asymLongLabels[t] = hitLong === 1 || (hitLong === 0 && closes[t + endK] > entry + 0.25 * curAtr) ? 1 : 0;
    asymShortLabels[t] = hitShort === 1 || (hitShort === 0 && closes[t + endK] < entry - 0.25 * curAtr) ? 1 : 0;

    if (hit !== 0) {
      labels[t] = hit;
      labelEndIdx[t] = t + touchK;
      concurrency[t]++;
      concurrency[Math.min(T, t + touchK + 1)]--;
    }
  }

  let activeC = 0;
  const invConcPref = new Float64Array(T + 1);
  for (let t = 0; t < T; t++) {
    activeC += concurrency[t];
    invConcPref[t + 1] = invConcPref[t] + (activeC > 0 ? 1 / activeC : 0);
  }

  const sampleWeights = new Float32Array(T);
  for (let t = 55; t < T - 4; t++) {
    if (labels[t] === 0) continue;
    const endT = labelEndIdx[t];
    const span = Math.max(1, endT - t + 1);
    const avgUniqueness = (invConcPref[endT + 1] - invConcPref[t]) / span;
    const absRetAtr = Math.min(
      3.0,
      Math.abs(forwardReturns[t]) / Math.max((atr[t] / closes[t]) * 100, 0.05)
    );
    sampleWeights[t] = clamp(avgUniqueness * (0.5 + 0.5 * absRetAtr), 0.05, 3.0);
  }

  return {
    features,
    temporalSeq,
    regimeContext,
    labels,
    asymLongLabels,
    asymShortLabels,
    forwardReturns,
    sampleWeights,
    signatures,
    sessionId,
    atr,
    hmm: hmmRes.diagnostics,
  };
}
