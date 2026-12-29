import type {
  BVCVolumePoint,
  OHLCVBar,
  SupertrendPoint,
  TimeValuePoint,
  VolumeProfileBin,
  VolumeProfileData,
} from './types';

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function mean(arr: number[]): number {
  if (arr.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

export function stdDev(arr: number[], sample = true): number {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  let sumSq = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    sumSq += d * d;
  }
  const denom = sample ? arr.length - 1 : arr.length;
  return denom > 0 ? Math.sqrt(sumSq / denom) : 0;
}

/**
 * Standard Normal CDF Phi(x) via Abramowitz & Stegun (7.1.26)
 * Maximum absolute error < 7.5e-8.
 */
export function normalCDF(x: number): number {
  if (!Number.isFinite(x)) return 0.5;
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x) / Math.SQRT2;
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const erf =
    1.0 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * Math.exp(-ax * ax);
  return 0.5 * (1.0 + sign * erf);
}

/**
 * Fat-tailed Student-t CDF approximation (df = 4) for Bulk Volume Classification (BVC).
 * Easley, Lopez de Prado, O'Hara (2012) recommend fat-tailed CDF for intraday returns.
 * Exact closed-form for df = 4: F(t) = 0.5 + (3/8)*(t/sqrt(1+t^2/4))*(1 - (t^2)/(12*(1+t^2/4))) ...
 * Actually exact integral for df=4 is:
 *   F_4(x) = 0.5 + (x / (2 * sqrt(x^2 + 4))) * (1 + 2 / (x^2 + 4))
 * Let's verify: at x=0 => 0.5; as x->+inf => 0.5 + 0.5*(1) = 1.0; derivative = 12 / (x^2+4)^(5/2) / 2 ...
 * Let's double-check exact derivative of (1/2) * x / (x^2+4)^(1/2) * (1 + 2/(x^2+4))
 * = (1/2) [ x*(x^2+4)^(-1/2) + 2*x*(x^2+4)^(-3/2) ]
 * d/dx = (1/2) [ (x^2+4)^(-1/2) - x^2*(x^2+4)^(-3/2) + 2*(x^2+4)^(-3/2) - 6*x^2*(x^2+4)^(-5/2) ]
 *      = (1/2) [ 4*(x^2+4)^(-3/2) + 2*(x^2+4)^(-3/2) - 6*x^2*(x^2+4)^(-5/2) ]
 *      = (1/2) [ 6*(x^2+4) - 6*x^2 ] / (x^2+4)^(5/2) = 12 / (x^2+4)^(5/2).
 * PDF of Student-t(df=4): Gamma(2.5)/(sqrt(4*pi)*Gamma(2)) * (1 + x^2/4)^(-2.5)
 * = (3*sqrt(pi)/4) / (2*sqrt(pi)*1) * 32 / (x^2+4)^(2.5) = (3/8)*32 / (x^2+4)^(2.5) = 12 / (x^2+4)^(2.5).
 * EXACT ANALYTICAL CLOSED-FORM!
 */
export function studentT4CDF(x: number): number {
  if (!Number.isFinite(x)) return 0.5;
  const x2p4 = x * x + 4;
  return clamp(0.5 + (x / (2 * Math.sqrt(x2p4))) * (1 + 2 / x2p4), 0, 1);
}

export function calculateEMA(values: number[], period: number): number[] {
  if (values.length === 0) return [];
  const k = 2 / (period + 1);
  const out: number[] = new Array(values.length);
  out[0] = values[0];
  for (let i = 1; i < values.length; i++) {
    out[i] = values[i] * k + out[i - 1] * (1 - k);
  }
  return out;
}

export function calculateSMA(values: number[], period: number): number[] {
  const out: number[] = new Array(values.length);
  let running = 0;
  for (let i = 0; i < values.length; i++) {
    running += values[i];
    if (i >= period) running -= values[i - period];
    const count = Math.min(i + 1, period);
    out[i] = running / count;
  }
  return out;
}

export function calculateATR(bars: OHLCVBar[], period = 14): number[] {
  if (bars.length === 0) return [];
  const tr: number[] = new Array(bars.length);
  tr[0] = bars[0].high - bars[0].low;
  for (let i = 1; i < bars.length; i++) {
    const prevClose = bars[i - 1].close;
    tr[i] = Math.max(
      bars[i].high - bars[i].low,
      Math.abs(bars[i].high - prevClose),
      Math.abs(bars[i].low - prevClose)
    );
  }
  // Wilder's smoothing
  const atr: number[] = new Array(bars.length);
  let sum = 0;
  for (let i = 0; i < bars.length; i++) {
    if (i < period) {
      sum += tr[i];
      atr[i] = sum / (i + 1);
    } else {
      atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period;
    }
  }
  return atr;
}

export function calculateRSI(closes: number[], period = 14): number[] {
  if (closes.length === 0) return [];
  const rsi: number[] = new Array(closes.length).fill(50);
  if (closes.length <= 1) return rsi;

  let avgGain = 0;
  let avgLoss = 0;
  for (let i = 1; i < closes.length; i++) {
    const diff = closes[i] - closes[i - 1];
    const gain = diff > 0 ? diff : 0;
    const loss = diff < 0 ? -diff : 0;

    if (i <= period) {
      avgGain += gain / period;
      avgLoss += loss / period;
      if (i === period) {
        const rs = avgLoss === 0 ? 100 : avgGain / avgLoss;
        rsi[i] = avgLoss === 0 ? 100 : 100 - 100 / (1 + rs);
      } else {
        const partialRs = avgLoss === 0 ? (avgGain > 0 ? 100 : 1) : avgGain / avgLoss;
        rsi[i] = 100 - 100 / (1 + partialRs);
      }
    } else {
      avgGain = (avgGain * (period - 1) + gain) / period;
      avgLoss = (avgLoss * (period - 1) + loss) / period;
      if (avgLoss === 0) {
        rsi[i] = avgGain === 0 ? 50 : 100;
      } else {
        const rs = avgGain / avgLoss;
        rsi[i] = 100 - 100 / (1 + rs);
      }
    }
  }
  return rsi;
}

export function calculateMACD(
  closes: number[],
  fast = 12,
  slow = 26,
  signalPeriod = 9
): { macd: number[]; signal: number[]; histogram: number[] } {
  const emaFast = calculateEMA(closes, fast);
  const emaSlow = calculateEMA(closes, slow);
  const macd = closes.map((_, i) => emaFast[i] - emaSlow[i]);
  const signal = calculateEMA(macd, signalPeriod);
  const histogram = macd.map((v, i) => v - signal[i]);
  return { macd, signal, histogram };
}

export function calculateADX(
  bars: OHLCVBar[],
  period = 14
): { adx: number; plusDI: number; minusDI: number } {
  if (bars.length < period + 2) {
    return { adx: 18, plusDI: 20, minusDI: 20 };
  }

  const tr: number[] = [0];
  const plusDM: number[] = [0];
  const minusDM: number[] = [0];

  for (let i = 1; i < bars.length; i++) {
    const upMove = bars[i].high - bars[i - 1].high;
    const downMove = bars[i - 1].low - bars[i].low;
    plusDM.push(upMove > downMove && upMove > 0 ? upMove : 0);
    minusDM.push(downMove > upMove && downMove > 0 ? downMove : 0);
    tr.push(
      Math.max(
        bars[i].high - bars[i].low,
        Math.abs(bars[i].high - bars[i - 1].close),
        Math.abs(bars[i].low - bars[i - 1].close)
      )
    );
  }

  let sTR = 0;
  let sPlus = 0;
  let sMinus = 0;
  for (let i = 1; i <= period; i++) {
    sTR += tr[i];
    sPlus += plusDM[i];
    sMinus += minusDM[i];
  }

  const dxList: number[] = [];
  let lastPlusDI = 0;
  let lastMinusDI = 0;

  for (let i = period; i < bars.length; i++) {
    if (i > period) {
      sTR = sTR - sTR / period + tr[i];
      sPlus = sPlus - sPlus / period + plusDM[i];
      sMinus = sMinus - sMinus / period + minusDM[i];
    }
    const pDI = sTR > 0 ? (100 * sPlus) / sTR : 0;
    const mDI = sTR > 0 ? (100 * sMinus) / sTR : 0;
    lastPlusDI = pDI;
    lastMinusDI = mDI;
    const diSum = pDI + mDI;
    dxList.push(diSum > 0 ? (100 * Math.abs(pDI - mDI)) / diSum : 0);
  }

  if (dxList.length === 0) return { adx: 18, plusDI: lastPlusDI, minusDI: lastMinusDI };

  let adx = mean(dxList.slice(0, Math.min(period, dxList.length)));
  for (let i = period; i < dxList.length; i++) {
    adx = (adx * (period - 1) + dxList[i]) / period;
  }

  return { adx, plusDI: lastPlusDI, minusDI: lastMinusDI };
}

export function calculateSupertrend(
  bars: OHLCVBar[],
  period = 10,
  multiplier = 2.5
): SupertrendPoint[] {
  if (bars.length === 0) return [];
  const atr = calculateATR(bars, period);
  const out: SupertrendPoint[] = [];

  let finalUpper = 0;
  let finalLower = 0;
  let dir: 1 | -1 = 1;

  for (let i = 0; i < bars.length; i++) {
    const hl2 = (bars[i].high + bars[i].low) / 2;
    const basicUpper = hl2 + multiplier * atr[i];
    const basicLower = hl2 - multiplier * atr[i];

    if (i === 0) {
      finalUpper = basicUpper;
      finalLower = basicLower;
      dir = bars[i].close >= hl2 ? 1 : -1;
    } else {
      const prevClose = bars[i - 1].close;
      finalUpper =
        basicUpper < finalUpper || prevClose > finalUpper ? basicUpper : finalUpper;
      finalLower =
        basicLower > finalLower || prevClose < finalLower ? basicLower : finalLower;

      if (dir === 1 && bars[i].close < finalLower) {
        dir = -1;
      } else if (dir === -1 && bars[i].close > finalUpper) {
        dir = 1;
      }
    }

    out.push({
      time: bars[i].time,
      value: dir === 1 ? finalLower : finalUpper,
      dir,
    });
  }

  return out;
}

/**
 * 2-State Linear Kalman Filter (Level mu_t + Velocity v_t)
 * Dynamically estimates unobserved intraday fair value & instantaneous drift without MA lag.
 * State transition: x_t = F * x_{t-1} + w_t, F = [[1, 1], [0, 0.85]] (damped local linear trend)
 * Measurement: z_t = H * x_t + e_t, H = [1, 0]
 */
export interface KalmanPoint {
  time: number;
  level: number;
  velocity: number;
  innovationStd: number;
  zScore: number;
}

export function calculateKalmanFilter(bars: OHLCVBar[]): KalmanPoint[] {
  if (bars.length === 0) return [];
  const closes = bars.map((b) => b.close);

  // Estimate baseline bar-to-bar price variance for adaptive R
  const diffs: number[] = [];
  for (let i = 1; i < closes.length; i++) {
    diffs.push(closes[i] - closes[i - 1]);
  }
  const baseVar = Math.max(Math.pow(stdDev(diffs.slice(-40)) || closes[0] * 0.001, 2), 1e-8);

  const phi = 0.82; // velocity damping
  const qLevel = baseVar * 0.06;
  const qVel = baseVar * 0.015;

  // Initial state
  let x0 = closes[0];
  let x1 = 0;

  // Covariance matrix P = [[p00, p01], [p10, p11]]
  let p00 = baseVar;
  let p01 = 0;
  let p10 = 0;
  let p11 = baseVar * 0.1;

  const out: KalmanPoint[] = [];

  for (let i = 0; i < bars.length; i++) {
    // Adaptive measurement noise R_t from local rolling variance
    let localVar = baseVar;
    if (i >= 10) {
      const localSlice = diffs.slice(Math.max(0, i - 20), i);
      const sd = stdDev(localSlice);
      if (sd > 0) localVar = Math.max(sd * sd, 1e-8);
    }
    const R = localVar * 2.2;

    // Predict: x_pred = F * x
    const xp0 = x0 + x1;
    const xp1 = phi * x1;

    // Predict covariance: P_pred = F * P * F^T + Q
    const pp00 = p00 + p01 + p10 + p11 + qLevel;
    const pp01 = phi * (p01 + p11);
    const pp10 = phi * (p10 + p11);
    const pp11 = phi * phi * p11 + qVel;

    // Innovation
    const z = closes[i];
    const y = z - xp0;
    const S = Math.max(pp00 + R, 1e-10);
    const innStd = Math.sqrt(S);

    // Kalman Gain K = P_pred * H^T / S
    const k0 = pp00 / S;
    const k1 = pp10 / S;

    // Update state
    x0 = xp0 + k0 * y;
    x1 = xp1 + k1 * y;

    // Update covariance P = (I - K*H) * P_pred
    p00 = (1 - k0) * pp00;
    p01 = (1 - k0) * pp01;
    p10 = pp10 - k1 * pp00;
    p11 = pp11 - k1 * pp01;

    out.push({
      time: bars[i].time,
      level: x0,
      velocity: x1,
      innovationStd: innStd,
      zScore: clamp(y / innStd, -5, 5),
    });
  }

  return out;
}

/**
 * Session-Anchored VWAP & Volume-Weighted Standard Deviation Bands (±1σ, ±2σ).
 * Resets automatically on session boundary (gap > 2 hours or explicit sessionStart).
 */
export interface VWAPSeriesResult {
  vwap: TimeValuePoint[];
  upper1: TimeValuePoint[];
  lower1: TimeValuePoint[];
  upper2: TimeValuePoint[];
  lower2: TimeValuePoint[];
  latestVwap: number;
  latestStd: number;
  latestZScore: number;
  vwapSlope: number;
}

export function calculateSessionVWAP(
  bars: OHLCVBar[],
  sessionStartSec?: number | null
): VWAPSeriesResult {
  if (bars.length === 0) {
    return {
      vwap: [],
      upper1: [],
      lower1: [],
      upper2: [],
      lower2: [],
      latestVwap: 0,
      latestStd: 0,
      latestZScore: 0,
      vwapSlope: 0,
    };
  }

  let cumPV = 0;
  let cumP2V = 0;
  let cumVol = 0;
  let lastVwap = bars[0].close;
  let lastStd = 0;
  let sessionStarted = false;

  const vwap: TimeValuePoint[] = [];
  const upper1: TimeValuePoint[] = [];
  const lower1: TimeValuePoint[] = [];
  const upper2: TimeValuePoint[] = [];
  const lower2: TimeValuePoint[] = [];

  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];

    // Reset on new session day or explicit RTH open boundary
    const isNewDayGap = i > 0 && b.time - bars[i - 1].time > 7200;
    const hitSessionOpen =
      sessionStartSec != null &&
      !sessionStarted &&
      b.time >= sessionStartSec &&
      i > 0;

    if (isNewDayGap || hitSessionOpen) {
      cumPV = 0;
      cumP2V = 0;
      cumVol = 0;
      if (hitSessionOpen) sessionStarted = true;
    }

    const tp = (b.high + b.low + b.close) / 3;
    // Handle extended-hours bars where Yahoo reports 0 volume without breaking VWAP
    const effectiveVol = b.volume > 0 ? b.volume : cumVol === 0 ? 1 : 0;

    if (effectiveVol > 0) {
      cumPV += tp * effectiveVol;
      cumP2V += tp * tp * effectiveVol;
      cumVol += effectiveVol;
    }

    const curVwap = cumVol > 0 ? cumPV / cumVol : b.close;
    const variance = cumVol > 0 ? Math.max(cumP2V / cumVol - curVwap * curVwap, 0) : 0;
    // Floor std slightly so early first 3 bars don't blow up Z-score to infinity
    const minFloor = curVwap * 0.0008;
    const curStd = Math.max(Math.sqrt(variance), minFloor);

    lastVwap = curVwap;
    lastStd = curStd;

    vwap.push({ time: b.time, value: curVwap });
    upper1.push({ time: b.time, value: curVwap + curStd });
    lower1.push({ time: b.time, value: curVwap - curStd });
    upper2.push({ time: b.time, value: curVwap + 2 * curStd });
    lower2.push({ time: b.time, value: curVwap - 2 * curStd });
  }

  const lastClose = bars[bars.length - 1].close;
  const latestZScore = lastStd > 0 ? (lastClose - lastVwap) / lastStd : 0;

  // Slope of VWAP over last 10 bars normalized by price
  const lookbackIdx = Math.max(0, vwap.length - 11);
  const vwapSlope =
    vwap.length > 5 && lastVwap > 0
      ? ((lastVwap - vwap[lookbackIdx].value) / lastVwap) * 10000 // bps
      : 0;

  return {
    vwap,
    upper1,
    lower1,
    upper2,
    lower2,
    latestVwap: lastVwap,
    latestStd: lastStd,
    latestZScore,
    vwapSlope,
  };
}

/**
 * Hurst Exponent via Multi-Lag Variance Scaling + Rescaled Range (R/S) blend.
 * H < 0.45 => Mean Reverting (Anti-Persistent)
 * H ~ 0.50 => Random Walk
 * H > 0.55 => Trending (Persistent)
 */
export function calculateHurstExponent(closes: number[]): number {
  const n = closes.length;
  if (n < 30) return 0.5;

  const logPrices = closes.map((c) => Math.log(Math.max(c, 1e-8)));
  const maxLag = Math.min(20, Math.floor(n / 4));
  if (maxLag < 4) return 0.5;

  // 1. Variance scaling of log-price increments: Var(X_{t+tau} - X_t) ~ tau^(2H)
  const logLags: number[] = [];
  const logStds: number[] = [];

  for (let lag = 2; lag <= maxLag; lag++) {
    const diffs: number[] = [];
    for (let i = lag; i < n; i++) {
      diffs.push(logPrices[i] - logPrices[i - lag]);
    }
    const sd = stdDev(diffs);
    if (sd > 1e-12) {
      logLags.push(Math.log(lag));
      logStds.push(Math.log(sd));
    }
  }

  let hVar = 0.5;
  if (logLags.length >= 3) {
    const mx = mean(logLags);
    const my = mean(logStds);
    let num = 0;
    let den = 0;
    for (let i = 0; i < logLags.length; i++) {
      num += (logLags[i] - mx) * (logStds[i] - my);
      den += (logLags[i] - mx) * (logLags[i] - mx);
    }
    if (den > 0) hVar = num / den;
  }

  // 2. Rescaled Range (R/S) on log-returns across sub-window sizes
  const returns: number[] = [];
  for (let i = 1; i < n; i++) returns.push(logPrices[i] - logPrices[i - 1]);

  const rsLogN: number[] = [];
  const rsLogVal: number[] = [];
  const sizes = [8, 12, 16, 24, 32, 48, 64, 96].filter((s) => s <= Math.floor(returns.length / 2));

  for (const size of sizes) {
    const numChunks = Math.floor(returns.length / size);
    let rsSum = 0;
    let validChunks = 0;
    for (let c = 0; c < numChunks; c++) {
      const chunk = returns.slice(c * size, (c + 1) * size);
      const m = mean(chunk);
      const s = stdDev(chunk);
      if (s < 1e-12) continue;
      let cum = 0;
      let minC = 0;
      let maxC = 0;
      for (const r of chunk) {
        cum += r - m;
        if (cum < minC) minC = cum;
        if (cum > maxC) maxC = cum;
      }
      const range = maxC - minC;
      if (range > 0) {
        rsSum += range / s;
        validChunks++;
      }
    }
    if (validChunks > 0) {
      rsLogN.push(Math.log(size));
      rsLogVal.push(Math.log(rsSum / validChunks));
    }
  }

  let hRS = hVar;
  if (rsLogN.length >= 3) {
    const mx = mean(rsLogN);
    const my = mean(rsLogVal);
    let num = 0;
    let den = 0;
    for (let i = 0; i < rsLogN.length; i++) {
      num += (rsLogN[i] - mx) * (rsLogVal[i] - my);
      den += (rsLogN[i] - mx) * (rsLogN[i] - mx);
    }
    if (den > 0) hRS = num / den;
  }

  // Variance scaling is cleaner on small intraday samples (R/S has slight upward finite-sample bias ~0.04)
  const blended = 0.65 * hVar + 0.35 * (hRS - 0.03);
  return clamp(blended, 0.15, 0.85);
}

/**
 * Lo-MacKinlay (1988) Variance Ratio Test VR(q) with heteroskedasticity-robust Z* statistic.
 * VR(q) > 1 => positive autocorrelation (trending)
 * VR(q) < 1 => negative autocorrelation (mean reverting)
 */
export function calculateVarianceRatio(
  closes: number[],
  q = 5
): { vr: number; zStat: number } {
  const n = closes.length;
  if (n < q * 4) return { vr: 1, zStat: 0 };

  const r1: number[] = [];
  for (let i = 1; i < n; i++) {
    r1.push(Math.log(Math.max(closes[i], 1e-8) / Math.max(closes[i - 1], 1e-8)));
  }

  const N = r1.length;
  const mu = mean(r1);
  let var1 = 0;
  for (let i = 0; i < N; i++) {
    var1 += (r1[i] - mu) * (r1[i] - mu);
  }
  const sigma1Sq = var1 / (N - 1);
  if (sigma1Sq < 1e-14) return { vr: 1, zStat: 0 };

  let sumQ = 0;
  for (let i = q - 1; i < N; i++) {
    let rq = 0;
    for (let k = 0; k < q; k++) rq += r1[i - k];
    const diff = rq - q * mu;
    sumQ += diff * diff;
  }
  const m = q * (N - q + 1) * (1 - q / N);
  const sigmaQSq = m > 0 ? sumQ / m : sigma1Sq;
  const vr = sigmaQSq / sigma1Sq;

  // Heteroskedasticity-robust asymptotic variance (Lo & MacKinlay 1988)
  const denomSq = var1 * var1;
  let theta = 0;
  for (let j = 1; j < q; j++) {
    let numJ = 0;
    for (let t = j; t < N; t++) {
      const a = r1[t] - mu;
      const b = r1[t - j] - mu;
      numJ += a * a * b * b;
    }
    const deltaJ = denomSq > 0 ? (N * numJ) / denomSq : 0;
    const weight = (2 * (q - j)) / q;
    theta += weight * weight * deltaJ;
  }

  const zStat = theta > 1e-12 ? (vr - 1) / Math.sqrt(theta) : 0;
  return { vr: clamp(vr, 0.2, 2.5), zStat: clamp(zStat, -6, 6) };
}

/**
 * Ornstein-Uhlenbeck Half-Life of Mean Reversion (Ernie Chan, Algorithmic Trading).
 * Regresses delta_y_t = lambda * y_{t-1} + mu + eps_t via OLS.
 * Half-life = -ln(2) / lambda (when lambda < 0).
 */
export function calculateOUHalfLife(
  series: number[]
): { lambda: number; halfLifeBars: number | null } {
  if (series.length < 20) return { lambda: 0, halfLifeBars: null };

  const x: number[] = [];
  const y: number[] = [];
  for (let i = 1; i < series.length; i++) {
    x.push(series[i - 1]);
    y.push(series[i] - series[i - 1]);
  }

  const mx = mean(x);
  const my = mean(y);
  let num = 0;
  let den = 0;
  for (let i = 0; i < x.length; i++) {
    num += (x[i] - mx) * (y[i] - my);
    den += (x[i] - mx) * (x[i] - mx);
  }
  if (den < 1e-12) return { lambda: 0, halfLifeBars: null };

  const lambda = num / den;
  if (lambda >= -1e-4) {
    return { lambda, halfLifeBars: null };
  }
  const hl = -Math.LN2 / lambda;
  return {
    lambda,
    halfLifeBars: Number.isFinite(hl) && hl > 0 && hl < 500 ? hl : null,
  };
}

/**
 * Yang-Zhang (2000) Drift-Independent, Gap-Aware Volatility Estimator on Daily OHLC.
 * Returns annualized volatility (e.g. 0.42 = 42%).
 */
export function calculateYangZhangVolatility(dailyBars: OHLCVBar[], window = 20): number {
  const slice = dailyBars.slice(-(window + 1));
  if (slice.length < 6) return 0.25;

  const oRet: number[] = [];
  const cRet: number[] = [];
  const rsTerms: number[] = [];

  for (let i = 1; i < slice.length; i++) {
    const prevC = slice[i - 1].close;
    const { open, high, low, close } = slice[i];
    if (prevC <= 0 || open <= 0 || high <= 0 || low <= 0 || close <= 0) continue;

    const o = Math.log(open / prevC);
    const c = Math.log(close / open);
    const h = Math.log(high / open);
    const l = Math.log(low / open);

    oRet.push(o);
    cRet.push(c);
    rsTerms.push(h * (h - c) + l * (l - c));
  }

  const N = oRet.length;
  if (N < 4) return 0.25;

  const mo = mean(oRet);
  const mc = mean(cRet);
  const varO = oRet.reduce((acc, v) => acc + (v - mo) ** 2, 0) / (N - 1);
  const varC = cRet.reduce((acc, v) => acc + (v - mc) ** 2, 0) / (N - 1);
  const varRS = mean(rsTerms);

  const k = 0.34 / (1.34 + (N + 1) / (N - 1));
  const yzVar = Math.max(varO + k * varC + (1 - k) * varRS, 1e-8);
  return clamp(Math.sqrt(yzVar * 252), 0.05, 3.0);
}

/**
 * Garman-Klass Intraday Volatility Estimator scaled to annualized volatility.
 */
export function calculateIntradayGKVolatility(
  bars: OHLCVBar[],
  barsPerTradingDay: number
): number {
  const slice = bars.slice(-60);
  if (slice.length < 10) return 0.25;

  let sum = 0;
  let count = 0;
  const coeff = 2 * Math.LN2 - 1;

  for (const b of slice) {
    if (b.open <= 0 || b.high <= 0 || b.low <= 0 || b.close <= 0) continue;
    const hl = Math.log(b.high / b.low);
    const co = Math.log(b.close / b.open);
    const term = 0.5 * hl * hl - coeff * co * co;
    if (Number.isFinite(term) && term >= 0) {
      sum += term;
      count++;
    }
  }
  if (count === 0) return 0.25;
  const barVar = sum / count;
  return clamp(Math.sqrt(barVar * barsPerTradingDay * 252), 0.05, 3.5);
}

/**
 * Bulk Volume Classification (BVC) & VPIN (Easley, Lopez de Prado, O'Hara 2012).
 * Uses exact analytical Student-t(df=4) CDF on standardized price changes to classify
 * buyer-initiated vs seller-initiated volume, computes Cumulative Volume Delta (CVD),
 * rolling Order Flow Imbalance (OFI), and volume-bucketed VPIN toxicity [0, 1].
 */
export interface OrderFlowMetrics {
  bvcVolume: BVCVolumePoint[];
  cvd: TimeValuePoint[];
  ofiFast: number; // [-1, +1] last 10 bars
  ofiMedium: number; // [-1, +1] last 30 bars
  vpin: number; // [0, 1]
  cvdDivergence: number; // [-1, +1] positive = bullish absorption, negative = bearish distribution
}

export function calculateOrderFlowBVC(bars: OHLCVBar[]): OrderFlowMetrics {
  if (bars.length < 5) {
    return {
      bvcVolume: [],
      cvd: [],
      ofiFast: 0,
      ofiMedium: 0,
      vpin: 0.3,
      cvdDivergence: 0,
    };
  }

  const priceChanges: number[] = [0];
  for (let i = 1; i < bars.length; i++) {
    // Combine bar-to-bar close change and intrabar open-to-close body for rich OHLC BVC
    const dp = 0.65 * (bars[i].close - bars[i - 1].close) + 0.35 * (bars[i].close - bars[i].open);
    priceChanges.push(dp);
  }

  const bvcVolume: BVCVolumePoint[] = [];
  const cvd: TimeValuePoint[] = [];
  const buyVols: number[] = [];
  const sellVols: number[] = [];

  let cumDelta = 0;

  for (let i = 0; i < bars.length; i++) {
    const start = Math.max(1, i - 30);
    const localChanges = priceChanges.slice(start, Math.max(start + 2, i + 1));
    const sigma = Math.max(stdDev(localChanges), bars[i].close * 0.00015);
    const z = priceChanges[i] / sigma;
    const buyRatio = studentT4CDF(z);

    const vol = bars[i].volume;
    const vb = vol * buyRatio;
    const vs = vol - vb;

    buyVols.push(vb);
    sellVols.push(vs);
    cumDelta += vb - vs;

    bvcVolume.push({ time: bars[i].time, volume: vol, buyRatio });
    cvd.push({ time: bars[i].time, value: cumDelta });
  }

  // Rolling OFI = sum(Vb - Vs) / sum(Vb + Vs)
  const calcOFI = (lookback: number): number => {
    const s = Math.max(0, bars.length - lookback);
    let net = 0;
    let tot = 0;
    for (let i = s; i < bars.length; i++) {
      net += buyVols[i] - sellVols[i];
      tot += buyVols[i] + sellVols[i];
    }
    return tot > 0 ? clamp(net / tot, -1, 1) : 0;
  };

  const ofiFast = calcOFI(10);
  const ofiMedium = calcOFI(30);

  // Volume-Synchronized Buckets for VPIN (target ~25 buckets over active bars)
  const totalVol = bars.reduce((acc, b) => acc + b.volume, 0);
  let vpin = 0.32;
  if (totalVol > 0) {
    const numBucketsTarget = clamp(Math.floor(bars.length / 4), 10, 35);
    const bucketSize = totalVol / numBucketsTarget;
    const bucketImbalances: number[] = [];

    let accB = 0;
    let accS = 0;
    let accV = 0;

    for (let i = 0; i < bars.length; i++) {
      let remV = bars[i].volume;
      const ratio = bvcVolume[i].buyRatio;
      while (remV > 0) {
        const space = bucketSize - accV;
        const take = Math.min(remV, space);
        accB += take * ratio;
        accS += take * (1 - ratio);
        accV += take;
        remV -= take;

        if (accV >= bucketSize - 1e-6) {
          bucketImbalances.push(Math.abs(accB - accS) / bucketSize);
          accB = 0;
          accS = 0;
          accV = 0;
        }
      }
    }

    if (bucketImbalances.length >= 3) {
      const recentBuckets = bucketImbalances.slice(-15);
      vpin = clamp(mean(recentBuckets), 0.05, 0.98);
    }
  }

  // CVD-Price Divergence over last 20 bars
  let cvdDivergence = 0;
  const divLookback = Math.min(20, bars.length - 1);
  if (divLookback >= 8) {
    const pStart = bars[bars.length - 1 - divLookback].close;
    const pEnd = bars[bars.length - 1].close;
    const priceChg = pStart > 0 ? (pEnd - pStart) / pStart : 0;

    const cStart = cvd[cvd.length - 1 - divLookback].value;
    const cEnd = cvd[cvd.length - 1].value;
    const windowVol = bars
      .slice(-divLookback)
      .reduce((acc, b) => acc + b.volume, 0);
    const cvdNorm = windowVol > 0 ? (cEnd - cStart) / windowVol : 0;

    // Bullish divergence: price dropped/flat while CVD surged positively
    if (priceChg < -0.001 && cvdNorm > 0.08) {
      cvdDivergence = clamp(cvdNorm * 2.2, 0, 1);
    } else if (priceChg > 0.001 && cvdNorm < -0.08) {
      // Bearish divergence: price rose while CVD distributed negatively
      cvdDivergence = clamp(cvdNorm * 2.2, -1, 0);
    }
  }

  return { bvcVolume, cvd, ofiFast, ofiMedium, vpin, cvdDivergence };
}

/**
 * Intraday Volume Profile (Auction Market Theory)
 * Builds 36 price bins over RTH session, finds Point of Control (POC),
 * and expands symmetrically from POC until 70% of session volume is enclosed (VAH / VAL).
 */
export function calculateVolumeProfile(
  bars: OHLCVBar[],
  bvcBuyRatios?: number[],
  numBins = 36
): VolumeProfileData {
  if (bars.length === 0) {
    return { poc: 0, vah: 0, val: 0, totalVolume: 0, bins: [] };
  }

  let minP = Infinity;
  let maxP = -Infinity;
  for (const b of bars) {
    if (b.low < minP) minP = b.low;
    if (b.high > maxP) maxP = b.high;
  }

  if (!Number.isFinite(minP) || !Number.isFinite(maxP) || maxP <= minP) {
    const p = bars[bars.length - 1].close;
    return {
      poc: p,
      vah: p,
      val: p,
      totalVolume: bars.reduce((a, b) => a + b.volume, 0),
      bins: [],
    };
  }

  const step = (maxP - minP) / numBins;
  const bins: VolumeProfileBin[] = Array.from({ length: numBins }, (_, i) => ({
    priceLow: minP + i * step,
    priceHigh: minP + (i + 1) * step,
    price: minP + (i + 0.5) * step,
    totalVolume: 0,
    buyVolume: 0,
    sellVolume: 0,
    isValueArea: false,
    isPoc: false,
  }));

  let totalVolume = 0;

  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const vol = b.volume > 0 ? b.volume : 1;
    const buyRatio = bvcBuyRatios?.[i] ?? (b.close >= b.open ? 0.6 : 0.4);
    totalVolume += vol;

    const lowIdx = clamp(Math.floor((b.low - minP) / step), 0, numBins - 1);
    const highIdx = clamp(Math.floor((b.high - minP) / step), 0, numBins - 1);
    const span = highIdx - lowIdx + 1;
    const volPerBin = vol / span;

    for (let idx = lowIdx; idx <= highIdx; idx++) {
      bins[idx].totalVolume += volPerBin;
      bins[idx].buyVolume += volPerBin * buyRatio;
      bins[idx].sellVolume += volPerBin * (1 - buyRatio);
    }
  }

  // Find Point of Control (POC)
  let pocIdx = 0;
  for (let i = 1; i < bins.length; i++) {
    if (bins[i].totalVolume > bins[pocIdx].totalVolume) pocIdx = i;
  }
  bins[pocIdx].isPoc = true;
  bins[pocIdx].isValueArea = true;

  // Expand Value Area around POC until >= 70% of total session volume
  const targetVol = totalVolume * 0.7;
  let vaVol = bins[pocIdx].totalVolume;
  let lowerIdx = pocIdx;
  let upperIdx = pocIdx;

  while (vaVol < targetVol && (lowerIdx > 0 || upperIdx < numBins - 1)) {
    const downVol =
      (lowerIdx - 1 >= 0 ? bins[lowerIdx - 1].totalVolume : 0) +
      (lowerIdx - 2 >= 0 ? bins[lowerIdx - 2].totalVolume : 0);
    const upVol =
      (upperIdx + 1 < numBins ? bins[upperIdx + 1].totalVolume : 0) +
      (upperIdx + 2 < numBins ? bins[upperIdx + 2].totalVolume : 0);

    if (upVol >= downVol && upperIdx < numBins - 1) {
      upperIdx++;
      bins[upperIdx].isValueArea = true;
      vaVol += bins[upperIdx].totalVolume;
    } else if (lowerIdx > 0) {
      lowerIdx--;
      bins[lowerIdx].isValueArea = true;
      vaVol += bins[lowerIdx].totalVolume;
    } else {
      break;
    }
  }

  return {
    poc: bins[pocIdx].price,
    vah: bins[upperIdx].priceHigh,
    val: bins[lowerIdx].priceLow,
    totalVolume,
    bins,
  };
}

/**
 * Pearson correlation helper for Kakushadze Formulaic Alphas.
 */
export function pearsonCorrelation(x: number[], y: number[]): number {
  const n = Math.min(x.length, y.length);
  if (n < 3) return 0;
  const xs = x.slice(-n);
  const ys = y.slice(-n);
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const den = Math.sqrt(dx2 * dy2);
  return den > 1e-12 ? clamp(num / den, -1, 1) : 0;
}

/**
 * TTM Squeeze Detection: Bollinger Bands (20, 2.0) compressed inside Keltner Channels (20, 1.5*ATR).
 */
export function calculateBollingerAndSqueeze(
  bars: OHLCVBar[],
  period = 20
): { percentB: number; bandwidth: number; isSqueeze: boolean } {
  if (bars.length < period) {
    return { percentB: 0.5, bandwidth: 0.02, isSqueeze: false };
  }
  const slice = bars.slice(-period);
  const closes = slice.map((b) => b.close);
  const sma = mean(closes);
  const sd = stdDev(closes, false);
  const bbUpper = sma + 2.0 * sd;
  const bbLower = sma - 2.0 * sd;

  const atr = calculateATR(bars, period);
  const latestAtr = atr[atr.length - 1] || sd;
  const kcUpper = sma + 1.5 * latestAtr;
  const kcLower = sma - 1.5 * latestAtr;

  const lastClose = bars[bars.length - 1].close;
  const percentB = bbUpper > bbLower ? (lastClose - bbLower) / (bbUpper - bbLower) : 0.5;
  const bandwidth = sma > 0 ? (bbUpper - bbLower) / sma : 0;
  const isSqueeze = bbUpper < kcUpper && bbLower > kcLower;

  return { percentB, bandwidth, isSqueeze };
}
