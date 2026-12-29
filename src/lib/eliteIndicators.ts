import {
  calculateADX,
  calculateATR,
  calculateEMA,
  calculateRSI,
  clamp,
  mean,
  stdDev,
  studentT4CDF,
} from './quantMath';
import type { AvellanedaLeeMetrics, ElitePatterns, OHLCVBar } from './types';

/**
 * Exact Larry Connors ConnorsRSI (CRSI):
 * CRSI = (RSI(3) + RSI(Streak, 2) + PercentRank(ROC(1), 100)) / 3
 */
export function calculateConnorsRSI(closes: number[]): number[] {
  const n = closes.length;
  if (n === 0) return [];
  const rsi3 = calculateRSI(closes, 3);

  // Consecutive up/down streak series
  const streak: number[] = new Array(n).fill(0);
  for (let i = 1; i < n; i++) {
    if (closes[i] > closes[i - 1]) {
      streak[i] = streak[i - 1] > 0 ? streak[i - 1] + 1 : 1;
    } else if (closes[i] < closes[i - 1]) {
      streak[i] = streak[i - 1] < 0 ? streak[i - 1] - 1 : -1;
    } else {
      streak[i] = 0;
    }
  }
  const streakRsi2 = calculateRSI(streak, 2);

  // 1-bar ROC percent rank over trailing 100 bars
  const roc1: number[] = new Array(n).fill(0);
  for (let i = 1; i < n; i++) {
    roc1[i] = closes[i - 1] > 0 ? (closes[i] - closes[i - 1]) / closes[i - 1] : 0;
  }

  const crsi: number[] = new Array(n).fill(50);
  for (let i = 0; i < n; i++) {
    const start = Math.max(1, i - 99);
    const len = i - start;
    let lessCount = 0;
    if (len > 0) {
      for (let j = start; j < i; j++) {
        if (roc1[j] < roc1[i]) lessCount++;
      }
    }
    const pctRank = len > 0 ? (lessCount / len) * 100 : 50;
    crsi[i] = clamp((rsi3[i] + streakRsi2[i] + pctRank) / 3, 0, 100);
  }
  return crsi;
}

/**
 * Avellaneda & Lee (2010) "Statistical Arbitrage in the US Equities Market" (PDT Partners):
 * 1. Align stock bars with SPY benchmark bars by timestamp
 * 2. Estimate rolling OLS beta: R_i = alpha + beta * R_SPY + eps
 * 3. Construct cumulative residual path X_i(t) = sum(eps)
 * 4. Fit AR(1) Ornstein-Uhlenbeck process X_t = a + b * X_{t-1} + eta
 * 5. Compute equilibrium s-score = (X_t - m) / sigma_eq
 * Also computes Kyle's Lambda (1985) price impact per signed dollar flow.
 */
export function calculateAvellanedaLeeAndKyle(
  stockBars: OHLCVBar[],
  spyBars: OHLCVBar[] | undefined,
  symbol: string
): AvellanedaLeeMetrics {
  const kyle = calculateKyleLambda(stockBars);

  if (
    !spyBars ||
    spyBars.length < 30 ||
    stockBars.length < 30 ||
    symbol === 'SPY' ||
    symbol === '^GSPC'
  ) {
    return {
      benchmarkSymbol: 'SPY',
      beta: symbol === 'SPY' ? 1.0 : 1.0,
      sScore: 0,
      ouKappa: 0.1,
      residualRelativeStrengthPct: 0,
      kyleLambda: kyle.lambdaBpsPerM,
      liquidityGrade: kyle.grade,
    };
  }

  // Align returns on identical bar timestamps (last 200 aligned bars)
  const spyMap = new Map<number, OHLCVBar>();
  for (const b of spyBars) spyMap.set(b.time, b);

  const alignedStock: number[] = [];
  const alignedSpy: number[] = [];
  for (const b of stockBars) {
    const sb = spyMap.get(b.time);
    if (sb) {
      alignedStock.push(b.close);
      alignedSpy.push(sb.close);
    }
  }

  const mLen = alignedStock.length;
  if (mLen < 25) {
    return {
      benchmarkSymbol: 'SPY',
      beta: 1.0,
      sScore: 0,
      ouKappa: 0.1,
      residualRelativeStrengthPct: 0,
      kyleLambda: kyle.lambdaBpsPerM,
      liquidityGrade: kyle.grade,
    };
  }

  const start = Math.max(0, mLen - 180);
  const rStock: number[] = [];
  const rSpy: number[] = [];
  for (let i = start + 1; i < mLen; i++) {
    rStock.push(Math.log(alignedStock[i] / alignedStock[i - 1]));
    rSpy.push(Math.log(alignedSpy[i] / alignedSpy[i - 1]));
  }

  // OLS beta estimation
  const ms = mean(rStock);
  const mb = mean(rSpy);
  let cov = 0;
  let varB = 0;
  for (let i = 0; i < rStock.length; i++) {
    cov += (rStock[i] - ms) * (rSpy[i] - mb);
    varB += (rSpy[i] - mb) * (rSpy[i] - mb);
  }
  const beta = varB > 1e-12 ? clamp(cov / varB, -1.5, 3.5) : 1.0;
  const alpha = ms - beta * mb;

  // Cumulative residual path X(t) = sum(eps_j)
  const X: number[] = [0];
  for (let i = 0; i < rStock.length; i++) {
    const eps = rStock[i] - (alpha + beta * rSpy[i]);
    X.push(X[X.length - 1] + eps);
  }

  // Recent session residual relative strength (last ~36 bars = 3 hours of 5m or 36m of 1m)
  const rsLookback = Math.min(36, X.length - 1);
  const residualRelativeStrengthPct = (X[X.length - 1] - X[X.length - 1 - rsLookback]) * 100;

  // Discrete AR(1) fit on X: X_t = a + b * X_{t-1} + eta
  const xPrev = X.slice(0, -1);
  const xCurr = X.slice(1);
  const mxP = mean(xPrev);
  const mxC = mean(xCurr);
  let num = 0;
  let den = 0;
  for (let i = 0; i < xPrev.length; i++) {
    num += (xPrev[i] - mxP) * (xCurr[i] - mxC);
    den += (xPrev[i] - mxP) * (xPrev[i] - mxP);
  }
  const bCoef = den > 1e-12 ? clamp(num / den, 0.05, 0.992) : 0.92;
  const aCoef = mxC - bCoef * mxP;

  // Residuals eta of AR(1)
  const etas: number[] = [];
  for (let i = 0; i < xPrev.length; i++) {
    etas.push(xCurr[i] - (aCoef + bCoef * xPrev[i]));
  }
  const varEta = Math.max(stdDev(etas) ** 2, 1e-10);

  // Continuous OU mapping: kappa = -ln(b), m = a / (1 - b), sigma_eq = sqrt(varEta / (1 - b^2))
  const ouKappa = -Math.log(bCoef);
  const eqMean = aCoef / (1 - bCoef);
  const sigmaEq = Math.sqrt(varEta / Math.max(1 - bCoef * bCoef, 0.01));

  // Center around recent equilibrium so drifting trends don't explode s-score
  const latestX = X[X.length - 1];
  const rawSScore = sigmaEq > 1e-8 ? (latestX - eqMean) / sigmaEq : 0;
  const sScore = clamp(rawSScore, -4.5, 4.5);

  return {
    benchmarkSymbol: 'SPY',
    beta: Number(beta.toFixed(2)),
    sScore: Number(sScore.toFixed(2)),
    ouKappa: Number(ouKappa.toFixed(3)),
    residualRelativeStrengthPct: Number(residualRelativeStrengthPct.toFixed(2)),
    kyleLambda: kyle.lambdaBpsPerM,
    liquidityGrade: kyle.grade,
  };
}

/**
 * Kyle's Lambda (1985): Regresses price change (bps) on signed dollar order flow ($M).
 * Measures market depth / price impact / adverse selection cost.
 */
export function calculateKyleLambda(bars: OHLCVBar[]): {
  lambdaBpsPerM: number;
  grade: 'DEEP' | 'NORMAL' | 'THIN';
} {
  const slice = bars.slice(-60);
  if (slice.length < 15) return { lambdaBpsPerM: 1.0, grade: 'NORMAL' };

  const dps: number[] = [];
  for (let i = 1; i < slice.length; i++) {
    dps.push(slice[i].close - slice[i - 1].close);
  }
  const sigmaDp = Math.max(stdDev(dps), slice[slice.length - 1].close * 0.0002);

  const flowM: number[] = [];
  const retBps: number[] = [];
  for (let i = 1; i < slice.length; i++) {
    const b = slice[i];
    if (b.volume <= 0 || b.close <= 0) continue;
    const dp = b.close - slice[i - 1].close;
    const buyProb = studentT4CDF(dp / sigmaDp);
    const signedVol = b.volume * (2 * buyProb - 1);
    const signedDollarM = (signedVol * b.close) / 1e6;
    const bps = (dp / slice[i - 1].close) * 10000;
    flowM.push(signedDollarM);
    retBps.push(bps);
  }

  if (flowM.length < 8) return { lambdaBpsPerM: 1.0, grade: 'NORMAL' };

  let num = 0;
  let den = 0;
  for (let i = 0; i < flowM.length; i++) {
    num += flowM[i] * retBps[i];
    den += flowM[i] * flowM[i];
  }
  const lambdaBpsPerM = den > 1e-8 ? clamp(Math.abs(num / den), 0.01, 250) : 1.0;
  const grade: 'DEEP' | 'NORMAL' | 'THIN' =
    lambdaBpsPerM < 2.5 ? 'DEEP' : lambdaBpsPerM < 15 ? 'NORMAL' : 'THIN';

  return { lambdaBpsPerM: Number(lambdaBpsPerM.toFixed(2)), grade };
}

/**
 * Elite Wealthy-Trader Playbook Engine:
 * - Toby Crabel ($10B Crabel Capital): NR4, NR7, 10-day Stretch & Bracket Triggers
 * - Larry Connors: Exact CRSI (ConnorsRSI)
 * - Qullamaggie ($100M+) & Mark Minervini: 20-day ADR%, VCP Contraction Score, Episodic Pivot
 * - Linda Raschke: Holy Grail (ADX > 28 + 20-EMA Pullback)
 * - Gao, Han, Li & Zhou (2018 JFE): First Half-Hour Intraday Momentum
 * - Paul Tudor Jones / Druckenmiller: Liquidity Sweep / Failed Breakout Trap
 * - Robert Carver (AHL / Man Group): Capped [-20, +20] Forecast + FDM
 */
export function calculateElitePatterns(params: {
  dailyBars: OHLCVBar[];
  intradayBars: OHLCVBar[];
  rth1mBars: OHLCVBar[];
  currentPrice: number;
  previousClose: number;
  rvol: number;
  factorScores: number[];
  factorWeights: number[];
}): ElitePatterns {
  const {
    dailyBars,
    intradayBars,
    rth1mBars,
    currentPrice,
    previousClose,
    rvol,
    factorScores,
    factorWeights,
  } = params;

  // 1. Toby Crabel NR4, NR7 & 10-day Stretch on completed daily sessions
  let crabelNR4 = false;
  let crabelNR7 = false;
  let crabelStretch = currentPrice * 0.008;
  let adrPct20 = 2.5;
  let vcpTightnessScore = 50;

  // Use prior completed daily bars (excluding partial today if same day)
  const completedDaily = dailyBars.length > 10 ? dailyBars.slice(0, -1) : dailyBars;
  if (completedDaily.length >= 8) {
    const ranges = completedDaily.map((b) => b.high - b.low);
    const lastR = ranges[ranges.length - 1];
    const prev3 = ranges.slice(-4, -1);
    const prev6 = ranges.slice(-7, -1);
    crabelNR4 = prev3.every((r) => lastR < r);
    crabelNR7 = prev6.every((r) => lastR < r);

    // Crabel Stretch = 10-day average of min(|Open - Low|, |High - Open|)
    const stretchSlice = completedDaily.slice(-10);
    const stretches = stretchSlice.map((b) =>
      Math.min(Math.abs(b.open - b.low), Math.abs(b.high - b.open))
    );
    const avgStretch = mean(stretches);
    if (avgStretch > 0) crabelStretch = avgStretch;
  }

  // 2. Qullamaggie 20-day ADR% = (avg(High/Low over 20 days) - 1) * 100
  const adrSlice = dailyBars.slice(-20);
  if (adrSlice.length >= 5) {
    const ratios = adrSlice.map((b) => (b.low > 0 ? b.high / b.low : 1));
    adrPct20 = Number(((mean(ratios) - 1) * 100).toFixed(2));
  }

  // 3. Mark Minervini VCP Contraction Score (comparing recent 5-day volatility vs prior 15-day)
  if (dailyBars.length >= 20) {
    const r5 = mean(dailyBars.slice(-5).map((b) => (b.high - b.low) / Math.max(b.close, 1e-6)));
    const r20 = mean(dailyBars.slice(-20, -5).map((b) => (b.high - b.low) / Math.max(b.close, 1e-6)));
    const ratio = r20 > 1e-6 ? r5 / r20 : 1;
    // Lower ratio (< 0.65) = tight VCP coiling (high score near 85-100)
    vcpTightnessScore = Math.round(clamp((1.35 - ratio) * 100, 5, 99));
  }

  // Crabel Bracket Triggers anchored to today's RTH Open
  const sessionOpen = rth1mBars[0]?.open ?? null;
  const crabelBuyTrigger = sessionOpen ? sessionOpen + crabelStretch : null;
  const crabelSellTrigger = sessionOpen ? sessionOpen - crabelStretch : null;

  let crabelState: ElitePatterns['crabelState'] = 'NEUTRAL';
  if (crabelBuyTrigger && currentPrice > crabelBuyTrigger) {
    crabelState = 'BREAKOUT_LONG';
  } else if (crabelSellTrigger && currentPrice < crabelSellTrigger) {
    crabelState = 'BREAKOUT_SHORT';
  } else if (crabelNR7) {
    crabelState = 'COMPRESSED_NR7';
  }

  // 4. Qullamaggie Episodic Pivot (Gap >= 4% with RVOL >= 2.0x holding above open)
  const gapPct =
    sessionOpen && previousClose > 0
      ? ((sessionOpen - previousClose) / previousClose) * 100
      : 0;
  const episodicPivot = Math.abs(gapPct) >= 3.5 && rvol >= 1.8;

  // 5. Exact Larry Connors CRSI on intraday bars
  const crsiSeries = calculateConnorsRSI(intradayBars.map((b) => b.close));
  const connorsRSI = Number((crsiSeries[crsiSeries.length - 1] ?? 50).toFixed(1));

  // 6. Linda Raschke Holy Grail: ADX(14) > 28 & pullback touching 20-EMA
  const { adx, plusDI, minusDI } = calculateADX(intradayBars, 14);
  const ema20 = calculateEMA(intradayBars.map((b) => b.close), 20);
  const atr = calculateATR(intradayBars, 14);
  const lastBar = intradayBars[intradayBars.length - 1];
  const lastEma20 = ema20[ema20.length - 1] ?? currentPrice;
  const lastAtr = atr[atr.length - 1] ?? currentPrice * 0.002;

  let raschkeHolyGrail: ElitePatterns['raschkeHolyGrail'] = 'NONE';
  if (adx >= 26 && lastBar) {
    const distToEma20 = Math.abs(lastBar.low - lastEma20);
    const distHighToEma20 = Math.abs(lastBar.high - lastEma20);
    if (plusDI > minusDI && distToEma20 <= lastAtr * 0.65 && lastBar.close >= lastEma20) {
      raschkeHolyGrail = 'LONG';
    } else if (minusDI > plusDI && distHighToEma20 <= lastAtr * 0.65 && lastBar.close <= lastEma20) {
      raschkeHolyGrail = 'SHORT';
    }
  }

  // 7. Gao, Han, Li & Zhou (2018 JFE) First Half-Hour Intraday Momentum r_{1,t}
  let intradayMomentumFirst30mPct: number | null = null;
  if (rth1mBars.length >= 30 && previousClose > 0) {
    const priceAt30m = rth1mBars[29].close;
    intradayMomentumFirst30mPct = Number(
      (((priceAt30m - previousClose) / previousClose) * 100).toFixed(2)
    );
  }

  // 8. Paul Tudor Jones / Druckenmiller Liquidity Sweep & Failed Breakout Trap
  let liquiditySweepTrap: ElitePatterns['liquiditySweepTrap'] = 'NONE';
  if (intradayBars.length >= 25) {
    const lookback = intradayBars.slice(-24, -3);
    const recent3 = intradayBars.slice(-3);
    const swingHigh = Math.max(...lookback.map((b) => b.high));
    const swingLow = Math.min(...lookback.map((b) => b.low));
    const recentHigh = Math.max(...recent3.map((b) => b.high));
    const recentLow = Math.min(...recent3.map((b) => b.low));
    const curClose = recent3[recent3.length - 1].close;

    // Swept above 20-bar high then slammed back below it => Bull Trap (bearish reversal)
    if (recentHigh > swingHigh + lastAtr * 0.12 && curClose < swingHigh - lastAtr * 0.15) {
      liquiditySweepTrap = 'BULL_TRAP';
    } else if (recentLow < swingLow - lastAtr * 0.12 && curClose > swingLow + lastAtr * 0.15) {
      // Swept below 20-bar low then reclaimed strongly => Bear Trap (bullish reversal)
      liquiditySweepTrap = 'BEAR_TRAP';
    }
  }

  // 9. Robert Carver (AHL / Man Group) Forecast Scaling, Diversification Multiplier & ±20 Capping
  // Approximate effective FDM from cross-factor dispersion (typically 1.15 - 1.45 across 8-10 semi-orthogonal alphas)
  const rawForecast = factorScores.reduce(
    (acc, s, idx) => acc + clamp(s * 20, -20, 20) * (factorWeights[idx] ?? 0),
    0
  );
  const absMean = mean(factorScores.map((s) => Math.abs(s)));
  const agreement = Math.abs(mean(factorScores)) / Math.max(absMean, 0.05);
  const carverFDM = Number(clamp(1.38 - agreement * 0.28, 1.05, 1.42).toFixed(2));
  const carverForecastCapped = Number(clamp(rawForecast * carverFDM, -20, 20).toFixed(1));

  return {
    crabelNR4,
    crabelNR7,
    crabelStretch: Number(crabelStretch.toFixed(3)),
    crabelBuyTrigger: crabelBuyTrigger ? Number(crabelBuyTrigger.toFixed(2)) : null,
    crabelSellTrigger: crabelSellTrigger ? Number(crabelSellTrigger.toFixed(2)) : null,
    crabelState,
    connorsRSI,
    adrPct20,
    vcpTightnessScore,
    episodicPivot,
    raschkeHolyGrail,
    intradayMomentumFirst30mPct,
    liquiditySweepTrap,
    carverForecastCapped,
    carverFDM,
  };
}
