import {
  calculateAvellanedaLeeAndKyle,
  calculateElitePatterns,
} from './eliteIndicators';
import { runPurgedWalkForwardMLTraining } from './mlPatternEngine';
import { runMultiHorizonMoELive } from './multiHorizonInference';
import {
  calculateADX,
  calculateATR,
  calculateBollingerAndSqueeze,
  calculateEMA,
  calculateHurstExponent,
  calculateIntradayGKVolatility,
  calculateKalmanFilter,
  calculateMACD,
  calculateOrderFlowBVC,
  calculateOUHalfLife,
  calculateRSI,
  calculateSessionVWAP,
  calculateSupertrend,
  calculateVarianceRatio,
  calculateVolumeProfile,
  calculateYangZhangVolatility,
  clamp,
  mean,
  pearsonCorrelation,
  stdDev,
} from './quantMath';
import type {
  AlphaFactorId,
  AlphaFactorResult,
  BacktestSummary,
  BacktestTrade,
  MarketBundle,
  MTFEntry,
  OHLCVBar,
  ORBLevels,
  QuantAnalysisResult,
  RegimeDiagnostics,
  RegimeType,
  SignalMarker,
  SignalVerdict,
  TimeOfDayWindow,
  TradePlan,
} from './types';

const REGIME_WEIGHTS: Record<RegimeType, Record<AlphaFactorId, number>> = {
  TRENDING: {
    vwap_zscore: 0.11,
    kalman_fair_value: 0.1,
    orb_rvol: 0.14,
    ofi_cvd: 0.14,
    volume_profile: 0.06,
    mtf_trend: 0.14,
    kakushadze_alphas: 0.05,
    momentum_squeeze: 0.06,
    avellaneda_statarb: 0.08,
    ml_pattern_ensemble: 0.12,
  },
  MEAN_REVERTING: {
    vwap_zscore: 0.16,
    kalman_fair_value: 0.14,
    orb_rvol: 0.05,
    ofi_cvd: 0.11,
    volume_profile: 0.12,
    mtf_trend: 0.05,
    kakushadze_alphas: 0.07,
    momentum_squeeze: 0.07,
    avellaneda_statarb: 0.11,
    ml_pattern_ensemble: 0.12,
  },
  RANDOM_WALK: {
    vwap_zscore: 0.11,
    kalman_fair_value: 0.1,
    orb_rvol: 0.09,
    ofi_cvd: 0.13,
    volume_profile: 0.09,
    mtf_trend: 0.1,
    kakushadze_alphas: 0.08,
    momentum_squeeze: 0.08,
    avellaneda_statarb: 0.1,
    ml_pattern_ensemble: 0.12,
  },
};

function classifyTimeOfDay(
  barTimeSec: number,
  isCrypto: boolean
): TimeOfDayWindow {
  if (isCrypto) {
    return {
      label: '24/7 Continuous Spot',
      quality: 'OPTIMAL',
      multiplier: 1.0,
      note: 'Continuous global liquidity; no US equity auction gaps.',
    };
  }

  // Convert Unix timestamp to New York (America/New_York) hour/minute safely
  try {
    const dt = new Date(barTimeSec * 1000);
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/New_York',
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
    }).formatToParts(dt);
    const hour = Number(parts.find((p) => p.type === 'hour')?.value ?? 12);
    const minute = Number(parts.find((p) => p.type === 'minute')?.value ?? 0);
    const mins = hour * 60 + minute;

    // 09:30 = 570, 09:35 = 575, 11:30 = 690, 13:30 = 810, 15:45 = 945, 16:00 = 960
    if (mins >= 570 && mins < 575) {
      return {
        label: 'Opening Auction (9:30–9:35 ET)',
        quality: 'CAUTIOUS',
        multiplier: 0.8,
        note: 'MOO imbalance discovery; elevated spread & false-breakout risk.',
      };
    }
    if (mins >= 575 && mins < 690) {
      return {
        label: 'Prime Morning Session (9:35–11:30 ET)',
        quality: 'OPTIMAL',
        multiplier: 1.0,
        note: 'Peak institutional order flow & highest ORB/momentum SNR.',
      };
    }
    if (mins >= 690 && mins < 810) {
      return {
        label: 'Midday Liquidity Lull (11:30–13:30 ET)',
        quality: 'LOW_LIQUIDITY',
        multiplier: 0.86,
        note: 'Lunch-hour volume trough; range rotation dominates breakouts.',
      };
    }
    if (mins >= 810 && mins < 945) {
      return {
        label: 'Afternoon Power Session (13:30–15:45 ET)',
        quality: 'OPTIMAL',
        multiplier: 1.0,
        note: 'Institutional rebalancing & strong afternoon trend continuation.',
      };
    }
    if (mins >= 945 && mins <= 960) {
      return {
        label: 'MOC Imbalance Window (15:45–16:00 ET)',
        quality: 'CAUTIOUS',
        multiplier: 0.82,
        note: 'Market-on-Close auction flows; tighten intraday stops.',
      };
    }
    return {
      label: 'Extended Hours (Pre / Post Market)',
      quality: 'EXTENDED',
      multiplier: 0.78,
      note: 'Thinner order book outside RTH; use limit orders strictly.',
    };
  } catch {
    return {
      label: 'Regular Session',
      quality: 'OPTIMAL',
      multiplier: 1.0,
      note: 'Standard intraday execution window.',
    };
  }
}

function computeRVOL(
  rth1mBars: OHLCVBar[],
  priorRth1mSessions: OHLCVBar[][]
): { rvol: number; openingRvol: number } {
  const nToday = rth1mBars.length;
  if (nToday === 0) return { rvol: 1.0, openingRvol: 1.0 };

  const todayCumVol = rth1mBars.reduce((acc, b) => acc + b.volume, 0);
  const todayOpen5Vol = rth1mBars.slice(0, 5).reduce((acc, b) => acc + b.volume, 0);

  if (priorRth1mSessions.length > 0) {
    const priorSameElapsed: number[] = [];
    const priorOpen5: number[] = [];

    for (const sess of priorRth1mSessions) {
      if (sess.length < 5) continue;
      const matchedCount = Math.min(nToday, sess.length);
      const vMatched = sess.slice(0, matchedCount).reduce((a, b) => a + b.volume, 0);
      // Scale proportionally if prior session was slightly shorter
      const scaled = matchedCount > 0 ? (vMatched * nToday) / matchedCount : 0;
      if (scaled > 0) priorSameElapsed.push(scaled);

      const v5 = sess.slice(0, 5).reduce((a, b) => a + b.volume, 0);
      if (v5 > 0) priorOpen5.push(v5);
    }

    const avgPriorCum = priorSameElapsed.length > 0 ? mean(priorSameElapsed) : 0;
    const avgPriorOpen5 = priorOpen5.length > 0 ? mean(priorOpen5) : 0;

    const rvol = avgPriorCum > 0 ? clamp(todayCumVol / avgPriorCum, 0.1, 10.0) : 1.0;
    const openingRvol =
      avgPriorOpen5 > 0 ? clamp(todayOpen5Vol / avgPriorOpen5, 0.1, 12.0) : rvol;
    return { rvol, openingRvol };
  }

  // Fallback: recent 20-bar avg volume vs overall session avg volume
  const avgAll = todayCumVol / nToday;
  const recent = rth1mBars.slice(-20);
  const avgRecent =
    recent.length > 0 ? recent.reduce((a, b) => a + b.volume, 0) / recent.length : avgAll;
  const fallbackRvol = avgAll > 0 ? clamp(avgRecent / avgAll, 0.2, 6.0) : 1.0;
  return { rvol: fallbackRvol, openingRvol: fallbackRvol };
}

function computeORB(rth1mBars: OHLCVBar[], currentPrice: number): ORBLevels {
  if (rth1mBars.length < 5) {
    return {
      or5High: null,
      or5Low: null,
      or15High: null,
      or15Low: null,
      firstCandleDir: null,
      breakoutState: 'UNAVAILABLE',
    };
  }

  const first5 = rth1mBars.slice(0, 5);
  const or5High = Math.max(...first5.map((b) => b.high));
  const or5Low = Math.min(...first5.map((b) => b.low));
  const firstOpen = first5[0].open;
  const firstClose = first5[first5.length - 1].close;
  const bodyPct = firstOpen > 0 ? (firstClose - firstOpen) / firstOpen : 0;
  const firstCandleDir: 'BULL' | 'BEAR' | 'DOJI' =
    bodyPct > 0.0005 ? 'BULL' : bodyPct < -0.0005 ? 'BEAR' : 'DOJI';

  const first15 = rth1mBars.slice(0, Math.min(15, rth1mBars.length));
  const or15High = first15.length >= 10 ? Math.max(...first15.map((b) => b.high)) : null;
  const or15Low = first15.length >= 10 ? Math.min(...first15.map((b) => b.low)) : null;

  let breakoutState: ORBLevels['breakoutState'] = 'INSIDE_RANGE';
  if (currentPrice > or5High) breakoutState = 'ABOVE_ORH';
  else if (currentPrice < or5Low) breakoutState = 'BELOW_ORL';

  return {
    or5High,
    or5Low,
    or15High,
    or15Low,
    firstCandleDir,
    breakoutState,
  };
}

function evaluateMTFEntry(tfLabel: string, bars: OHLCVBar[]): MTFEntry {
  if (bars.length < 15) {
    return {
      tf: tfLabel,
      trend: 'FLAT',
      emaAlignment: 'Neutral',
      rsi: 50,
      supertrend: 'BULL',
    };
  }
  const closes = bars.map((b) => b.close);
  const ema9 = calculateEMA(closes, 9);
  const ema21 = calculateEMA(closes, 21);
  const ema50 = calculateEMA(closes, Math.min(50, bars.length));
  const rsi = calculateRSI(closes, 14);
  const st = calculateSupertrend(bars, 10, 2.5);

  const i = bars.length - 1;
  const p = closes[i];
  const e9 = ema9[i];
  const e21 = ema21[i];
  const e50 = ema50[i];
  const lastSt = st[st.length - 1];

  let score = 0;
  if (p > e9) score += 1;
  else score -= 1;
  if (e9 > e21) score += 1.5;
  else score -= 1.5;
  if (e21 > e50) score += 1;
  else score -= 1;
  if (lastSt.dir === 1) score += 1.5;
  else score -= 1.5;

  const trend: 'BULL' | 'BEAR' | 'FLAT' =
    score >= 2 ? 'BULL' : score <= -2 ? 'BEAR' : 'FLAT';

  let emaAlignment = 'Mixed';
  if (e9 > e21 && e21 > e50) emaAlignment = '9 > 21 > 50';
  else if (e9 < e21 && e21 < e50) emaAlignment = '9 < 21 < 50';
  else if (e9 > e21) emaAlignment = '9 > 21';
  else emaAlignment = '9 < 21';

  return {
    tf: tfLabel,
    trend,
    emaAlignment,
    rsi: Number(rsi[i].toFixed(1)),
    supertrend: lastSt.dir === 1 ? 'BULL' : 'BEAR',
  };
}

/**
 * Kakushadze (2015) "101 Formulaic Alphas" intraday OHLCV ensemble:
 * - Alpha #101: (close - open) / ((high - low) + 0.001) — candle body efficiency
 * - Alpha #2/#6: -1 * corr(delta(log(vol), 2), (close - open)/open, 10) — climax/exhaustion vs accumulation
 * - Alpha #42: (vwap - close) / (vwap + close) scaled by volatility — delay-0 compression
 */
function computeKakushadzeAlphas(
  bars: OHLCVBar[],
  vwapSeries: { value: number }[],
  regime: RegimeType
): { score: number; alpha101: number; alpha2: number; alpha42: number } {
  const n = bars.length;
  if (n < 15) return { score: 0, alpha101: 0, alpha2: 0, alpha42: 0 };

  // Alpha #101 smoothed over last 5 bars (intraday directional efficiency)
  const a101List: number[] = [];
  for (let i = Math.max(0, n - 5); i < n; i++) {
    const b = bars[i];
    const range = b.high - b.low;
    a101List.push((b.close - b.open) / (range + b.close * 0.0002));
  }
  const alpha101 = clamp(mean(a101List), -1, 1);

  // Alpha #2: -1 * corr(delta(log(vol), 2), (close - open)/open, 12)
  const dLogVol: number[] = [];
  const barRet: number[] = [];
  const start = Math.max(2, n - 12);
  for (let i = start; i < n; i++) {
    const vNow = Math.log(Math.max(bars[i].volume, 1));
    const vPrev = Math.log(Math.max(bars[i - 2].volume, 1));
    dLogVol.push(vNow - vPrev);
    barRet.push((bars[i].close - bars[i].open) / Math.max(bars[i].open, 1e-6));
  }
  const rawCorr = pearsonCorrelation(dLogVol, barRet);
  // In mean-reverting regimes, -corr captures exhaustion fade; in trending regimes, +corr captures volume-backed continuation
  const alpha2 = regime === 'TRENDING' ? rawCorr : -rawCorr;

  // Alpha #42: normalized (vwap - close) compression
  const lastClose = bars[n - 1].close;
  const lastVwap = vwapSeries[vwapSeries.length - 1]?.value ?? lastClose;
  const relSpread = lastVwap > 0 ? (lastVwap - lastClose) / lastVwap : 0;
  // In mean-reverting mode, positive (vwap - close) => price below vwap => bullish snap-back
  // In trending mode, price persistently above vwap => momentum continuation
  const alpha42Raw = Math.tanh(relSpread * 180);
  const alpha42 = regime === 'TRENDING' ? -alpha42Raw * 0.6 : alpha42Raw;

  const combined = clamp(0.45 * alpha101 + 0.3 * alpha2 + 0.25 * alpha42, -1, 1);
  return { score: combined, alpha101, alpha2, alpha42 };
}

/**
 * Strictly Causal In-Session Walk-Forward Triple-Barrier Backtester (Lopez de Prado).
 * Uses ONLY information available up to bar t (zero lookahead bias).
 * Barriers:
 *  - Upper Take-Profit: +/- 2.0 * ATR_t
 *  - Lower Stop-Loss:   -/+ 1.2 * ATR_t
 *  - Vertical Time Stop: 24 bars (or end of session)
 * Includes 2 bps round-trip execution slippage.
 */
function runCausalTripleBarrierBacktest(
  bars: OHLCVBar[],
  vwapData: { vwap: { value: number }[]; upper1: { value: number }[] },
  kalman: { level: number; velocity: number; zScore: number }[],
  ema9: number[],
  ema21: number[],
  supertrend: { dir: 1 | -1 }[],
  rsi14: number[],
  macdHist: number[],
  atr: number[],
  bvcBuyRatios: number[],
  orb: ORBLevels,
  regime: RegimeType
): BacktestSummary {
  const n = bars.length;
  const startIdx = Math.min(35, Math.floor(n * 0.2));
  const trades: BacktestTrade[] = [];
  const markers: SignalMarker[] = [];

  if (n < 45) {
    return {
      totalTrades: 0,
      wins: 0,
      losses: 0,
      timeouts: 0,
      winRate: 0,
      profitFactor: 1,
      totalReturnPct: 0,
      sharpeRatio: 0,
      maxDrawdownPct: 0,
      avgWinPct: 0,
      avgLossPct: 0,
      expectancyR: 0,
      equityCurve: bars.map((b) => ({ time: b.time, equity: 100 })),
      trades: [],
      markers: [],
    };
  }

  const SLIPPAGE_RT = 0.0002; // 2 bps round-trip spread/slippage
  const TP_MULT = 2.0;
  const SL_MULT = 1.3;
  const MAX_HOLD_BARS = 24;
  const ENTRY_THRESHOLD = 0.33;

  // Focus causal backtest on most recent session window (up to 390 bars) so markers stay clean & relevant
  const windowOffset = Math.max(0, n - 390);
  const effectiveStart = Math.max(startIdx, windowOffset + 30);

  let inTrade = false;
  let side: 'LONG' | 'SHORT' = 'LONG';
  let entryIdx = 0;
  let entryPrice = 0;
  let tpPrice = 0;
  let slPrice = 0;
  let riskUnit = 0;
  let entryScore = 0;
  let cooldownUntil = 0;

  let equity = 100;
  let peakEquity = 100;
  let maxDd = 0;
  const equityCurve: { time: number; equity: number }[] = [];

  for (let i = windowOffset; i < n; i++) {
    const bar = bars[i];

    // Check active trade exits first (causal intrabar High/Low check)
    if (inTrade && i > entryIdx) {
      let exitPrice: number | null = null;
      let exitReason: BacktestTrade['exitReason'] | null = null;

      if (side === 'LONG') {
        // Conservative ordering: check stop-loss before take-profit if both hit same bar
        if (bar.low <= slPrice) {
          exitPrice = slPrice;
          exitReason = 'SL_BARRIER';
        } else if (bar.high >= tpPrice) {
          exitPrice = tpPrice;
          exitReason = 'TP_BARRIER';
        }
      } else {
        if (bar.high >= slPrice) {
          exitPrice = slPrice;
          exitReason = 'SL_BARRIER';
        } else if (bar.low <= tpPrice) {
          exitPrice = tpPrice;
          exitReason = 'TP_BARRIER';
        }
      }

      if (!exitReason && i - entryIdx >= MAX_HOLD_BARS) {
        exitPrice = bar.close;
        exitReason = 'TIME_BARRIER';
      } else if (!exitReason && i === n - 1) {
        exitPrice = bar.close;
        exitReason = 'EOD_CLOSE';
      }

      if (exitReason && exitPrice != null) {
        const rawRet =
          side === 'LONG'
            ? (exitPrice - entryPrice) / entryPrice
            : (entryPrice - exitPrice) / entryPrice;
        const netRet = rawRet - SLIPPAGE_RT;
        const rMult =
          riskUnit > 0
            ? ((side === 'LONG' ? exitPrice - entryPrice : entryPrice - exitPrice) -
                entryPrice * SLIPPAGE_RT) /
              riskUnit
            : 0;

        equity *= 1 + netRet;
        if (equity > peakEquity) peakEquity = equity;
        const dd = peakEquity > 0 ? ((peakEquity - equity) / peakEquity) * 100 : 0;
        if (dd > maxDd) maxDd = dd;

        trades.push({
          entryTime: bars[entryIdx].time,
          exitTime: bar.time,
          side,
          entryPrice,
          exitPrice,
          returnPct: netRet * 100,
          rMultiple: rMult,
          exitReason,
          entryScore,
        });

        inTrade = false;
        cooldownUntil = i + 8; // prevent choppy micro-churn re-entry
      }
    }

    // Compute causal multi-factor score at bar i to evaluate new entry (skip thin zero-volume extended ticks)
    if (!inTrade && i >= effectiveStart && i >= cooldownUntil && i < n - 3 && !bar.isExtended) {
      const curPrice = bar.close;
      const curAtr = Math.max(atr[i], curPrice * 0.0006);
      const curVwap = vwapData.vwap[i]?.value ?? curPrice;
      const vwapStd = Math.max(
        Math.abs((vwapData.upper1[i]?.value ?? curVwap) - curVwap),
        curPrice * 0.0008
      );
      const vwapZ = (curPrice - curVwap) / vwapStd;

      // 1. Causal VWAP factor (regime-adapted)
      const fVwap =
        regime === 'MEAN_REVERTING'
          ? Math.tanh(-vwapZ * 0.75)
          : Math.tanh(vwapZ * 0.55) * (Math.abs(vwapZ) > 2.6 ? 0.3 : 1);

      // 2. Causal Kalman factor
      const kf = kalman[i];
      const kfVelNorm = curAtr > 0 ? kf.velocity / (curAtr * 0.35) : 0;
      const fKalman =
        regime === 'MEAN_REVERTING'
          ? Math.tanh(-kf.zScore * 0.65)
          : Math.tanh(kfVelNorm * 0.7 + kf.zScore * 0.25);

      // 3. Causal BVC Order Flow over last 8 bars
      let netFlow = 0;
      let totFlow = 0;
      for (let k = Math.max(0, i - 7); k <= i; k++) {
        const v = bars[k].volume || 1;
        const br = bvcBuyRatios[k] ?? 0.5;
        netFlow += v * (2 * br - 1);
        totFlow += v;
      }
      const fOfi = totFlow > 0 ? clamp(netFlow / totFlow, -1, 1) : 0;

      // 4. Causal Trend / Supertrend / EMA
      const emaSpread = curAtr > 0 ? (ema9[i] - ema21[i]) / curAtr : 0;
      const fTrend = clamp(
        0.5 * Math.tanh(emaSpread) + 0.5 * supertrend[i].dir,
        -1,
        1
      );

      // 5. Causal ORB (only after opening 5m established)
      let fOrb = 0;
      if (orb.or5High != null && orb.or5Low != null && i >= 10) {
        if (curPrice > orb.or5High) fOrb = Math.tanh((curPrice - orb.or5High) / curAtr);
        else if (curPrice < orb.or5Low)
          fOrb = -Math.tanh((orb.or5Low - curPrice) / curAtr);
      }

      // 6. Causal Momentum / Exhaustion (RSI + MACD)
      const macdNorm = curAtr > 0 ? macdHist[i] / (curAtr * 0.35) : 0;
      const rsiBias =
        regime === 'MEAN_REVERTING'
          ? clamp((50 - rsi14[i]) / 25, -1, 1)
          : clamp((rsi14[i] - 50) / 25, -1, 1);
      const fMom = clamp(0.55 * Math.tanh(macdNorm) + 0.45 * rsiBias, -1, 1);

      const causalScore =
        regime === 'TRENDING'
          ? 0.18 * fVwap +
            0.16 * fKalman +
            0.22 * fOfi +
            0.22 * fTrend +
            0.12 * fOrb +
            0.1 * fMom
          : regime === 'MEAN_REVERTING'
          ? 0.28 * fVwap +
            0.24 * fKalman +
            0.18 * fOfi +
            0.08 * fTrend +
            0.04 * fOrb +
            0.18 * fMom
          : 0.2 * fVwap +
            0.18 * fKalman +
            0.22 * fOfi +
            0.18 * fTrend +
            0.1 * fOrb +
            0.12 * fMom;

      // Meta-Labeling Consensus Gate: require order flow not strongly opposing primary direction
      const metaPass =
        (causalScore > 0 && fOfi > -0.15) || (causalScore < 0 && fOfi < 0.15);

      if (Math.abs(causalScore) >= ENTRY_THRESHOLD && metaPass) {
        inTrade = true;
        side = causalScore > 0 ? 'LONG' : 'SHORT';
        entryIdx = i;
        entryPrice = curPrice;
        riskUnit = SL_MULT * curAtr;
        tpPrice =
          side === 'LONG'
            ? curPrice + TP_MULT * curAtr
            : curPrice - TP_MULT * curAtr;
        slPrice =
          side === 'LONG'
            ? curPrice - SL_MULT * curAtr
            : curPrice + SL_MULT * curAtr;
        entryScore = Math.round(causalScore * 100);

        markers.push({
          time: bar.time,
          side,
          price: curPrice,
          score: entryScore,
        });
      }
    }

    equityCurve.push({ time: bar.time, equity: Number(equity.toFixed(3)) });
  }

  const wins = trades.filter((t) => t.returnPct > 0);
  const losses = trades.filter((t) => t.returnPct <= 0);
  const timeouts = trades.filter(
    (t) => t.exitReason === 'TIME_BARRIER' || t.exitReason === 'EOD_CLOSE'
  );

  const grossProfit = wins.reduce((a, t) => a + t.returnPct, 0);
  const grossLoss = Math.abs(losses.reduce((a, t) => a + t.returnPct, 0));
  const profitFactor =
    grossLoss > 0
      ? clamp(grossProfit / grossLoss, 0, 9.99)
      : grossProfit > 0
      ? 4.0
      : 1.0;

  const tradeReturns = trades.map((t) => t.returnPct);
  const avgRet = mean(tradeReturns);
  const sdRet = stdDev(tradeReturns);
  const sharpeRatio =
    trades.length >= 2 && sdRet > 1e-6
      ? clamp((avgRet / sdRet) * Math.sqrt(Math.min(trades.length * 4, 252)), -5, 8)
      : 0;

  const winRate = trades.length > 0 ? (wins.length / trades.length) * 100 : 0;
  const avgWinPct = wins.length > 0 ? grossProfit / wins.length : 0;
  const avgLossPct = losses.length > 0 ? grossLoss / losses.length : 0;
  const expectancyR = trades.length > 0 ? mean(trades.map((t) => t.rMultiple)) : 0;

  return {
    totalTrades: trades.length,
    wins: wins.length,
    losses: losses.length,
    timeouts: timeouts.length,
    winRate: Number(winRate.toFixed(1)),
    profitFactor: Number(profitFactor.toFixed(2)),
    totalReturnPct: Number((equity - 100).toFixed(2)),
    sharpeRatio: Number(sharpeRatio.toFixed(2)),
    maxDrawdownPct: Number(maxDd.toFixed(2)),
    avgWinPct: Number(avgWinPct.toFixed(3)),
    avgLossPct: Number(avgLossPct.toFixed(3)),
    expectancyR: Number(expectancyR.toFixed(2)),
    equityCurve,
    trades: trades.slice(-30).reverse(),
    markers,
  };
}

/**
 * Full Institutional Quantitative Analysis Pipeline.
 * Pure deterministic function — runs identically on server (REST/SSE) and client (Replay Mode).
 */
export function runQuantAnalysis(bundle: MarketBundle): QuantAnalysisResult {
  const {
    meta,
    timeframe,
    bars,
    rthBars,
    rth1mBars,
    priorRth1mSessions,
    bars1m,
    bars5m,
    bars15m,
    dailyBars,
    bars2m60d,
    spy2m60d,
    sector2m60d,
    bars5m60d,
    spy5m60d,
    sectorSymbol,
    sector5m60d,
    bars15m60d,
    spy15m60d,
    sector15m60d,
    bars30m60d,
    spy30m60d,
    sector30m60d,
    bars60m2y,
    spy60m2y,
    sector60m2y,
    daily10y,
    spyDaily10y,
    sectorDaily10y,
    macro2m,
    macro5m,
    macro15m,
    macro30m,
    macro60m,
    macro1d,
  } = bundle;

  const activeBars = bars.length >= 15 ? bars : rth1mBars;
  const sessionBars = rthBars.length >= 10 ? rthBars : activeBars;
  const lastBar = activeBars[activeBars.length - 1];
  const currentPrice = meta.currentPrice || lastBar.close;

  const closes = activeBars.map((b) => b.close);
  const sessionCloses = sessionBars.map((b) => b.close);

  const minutesPerBar = timeframe === '1m' ? 1 : timeframe === '5m' ? 5 : 15;
  const barsPerDay = Math.round(390 / minutesPerBar);

  // =========================================================================
  // STAGE 1: STATISTICAL REGIME DETECTION & MICROSTRUCTURE DIAGNOSTICS
  // =========================================================================

  // Use clean RTH 5-minute closes (or RTH session closes) to eliminate 1m/after-hours bid-ask bounce bias (Ernie Chan)
  const rth5mCloses = bars5m.filter((b) => !b.isExtended).map((b) => b.close);
  const regimeCloses =
    rth5mCloses.length >= 60
      ? rth5mCloses.slice(-120)
      : sessionCloses.length >= 45
      ? sessionCloses.slice(-150)
      : closes.slice(-120);
  const hurst = calculateHurstExponent(regimeCloses);
  const { vr: varianceRatio, zStat: varianceRatioZ } = calculateVarianceRatio(
    regimeCloses,
    5
  );

  // Kalman Filter on active bars
  const kalmanPoints = calculateKalmanFilter(activeBars);
  const latestKalman = kalmanPoints[kalmanPoints.length - 1];

  // OU Half-Life on Kalman residual spread (price - kalman_level) for stationarity
  const kalmanResiduals = activeBars
    .slice(-100)
    .map((b, idx) => b.close - kalmanPoints[kalmanPoints.length - Math.min(100, activeBars.length) + idx].level);
  const { lambda: ouLambda, halfLifeBars: ouHalfLifeBars } =
    calculateOUHalfLife(kalmanResiduals);
  const ouHalfLifeMinutes =
    ouHalfLifeBars != null ? Number((ouHalfLifeBars * minutesPerBar).toFixed(1)) : null;

  // ADX & ATR
  const { adx, plusDI, minusDI } = calculateADX(activeBars, 14);
  const atrSeries = calculateATR(activeBars, 14);
  const latestAtr = Math.max(atrSeries[atrSeries.length - 1] || currentPrice * 0.002, currentPrice * 0.0005);

  // Volatility Estimators (Yang-Zhang daily + Garman-Klass intraday)
  const yangZhangVolAnnual = calculateYangZhangVolatility(dailyBars, 20);
  const intradayVolAnnual = calculateIntradayGKVolatility(sessionBars, barsPerDay);
  const expectedDailyMovePct = (yangZhangVolAnnual / Math.sqrt(252)) * 100;

  const volRatio = yangZhangVolAnnual > 0 ? intradayVolAnnual / yangZhangVolAnnual : 1;
  const volatilityRegime: RegimeDiagnostics['volatilityRegime'] =
    volRatio < 0.72
      ? 'COMPRESSED'
      : volRatio < 1.25
      ? 'NORMAL'
      : volRatio < 1.75
      ? 'ELEVATED'
      : 'EXTREME';

  // Classify Regime
  let regime: RegimeType = 'RANDOM_WALK';
  if (hurst >= 0.54 || (hurst >= 0.5 && varianceRatio > 1.1 && adx >= 24)) {
    regime = 'TRENDING';
  } else if (hurst <= 0.46 || (hurst <= 0.5 && varianceRatio < 0.9 && adx < 23)) {
    regime = 'MEAN_REVERTING';
  }

  const hurstInterpretation =
    regime === 'TRENDING'
      ? `Persistent memory (H=${hurst.toFixed(2)}): breakouts & momentum have positive autocorrelation.`
      : regime === 'MEAN_REVERTING'
      ? `Anti-persistent (H=${hurst.toFixed(2)}): stretched moves statistically snap back to fair value.`
      : `Near random walk (H=${hurst.toFixed(2)}): noisy price discovery; elevated confluence required.`;

  // Session VWAP & Standard Deviation Bands
  const vwapResult = calculateSessionVWAP(activeBars, meta.regularStart);

  // Order Flow (Bulk Volume Classification, CVD, OFI, VPIN)
  const orderFlow = calculateOrderFlowBVC(activeBars);
  const sessionOrderFlow = calculateOrderFlowBVC(sessionBars);
  const vpin = sessionOrderFlow.vpin;
  const vpinToxicity: RegimeDiagnostics['vpinToxicity'] =
    vpin < 0.38
      ? 'LOW'
      : vpin < 0.58
      ? 'MODERATE'
      : vpin < 0.74
      ? 'HIGH'
      : 'EXTREME';

  // Volume Profile (POC / VAH / VAL) on RTH session
  const sessionBuyRatios = sessionOrderFlow.bvcVolume.map((v) => v.buyRatio);
  const volumeProfile = calculateVolumeProfile(sessionBars, sessionBuyRatios, 34);

  // True Time-of-Day RVOL & Opening Range Breakout (Zarattini, Barbon & Aziz 2024)
  const { rvol, openingRvol } = computeRVOL(rth1mBars, priorRth1mSessions);
  const orb = computeORB(rth1mBars, currentPrice);

  // Time-of-Day Microstructure Window
  const timeOfDayWindow = classifyTimeOfDay(
    lastBar.time,
    meta.sessionState === 'CRYPTO_24_7'
  );

  // Multi-Timeframe Confluence (1m / 5m / 15m / 1D)
  const mtfConfluence: MTFEntry[] = [
    evaluateMTFEntry('1m', bars1m),
    evaluateMTFEntry('5m', bars5m),
    evaluateMTFEntry('15m', bars15m),
    evaluateMTFEntry('1D', dailyBars),
  ];

  // Technical Overlays & Oscillators
  const ema9 = calculateEMA(closes, 9);
  const ema21 = calculateEMA(closes, 21);
  const ema50 = calculateEMA(closes, Math.min(50, closes.length));
  const supertrend = calculateSupertrend(activeBars, 10, 2.5);
  const rsi14 = calculateRSI(closes, 14);
  const rsi2 = calculateRSI(closes, 2);
  const macd = calculateMACD(closes, 12, 26, 9);
  const bbSqueeze = calculateBollingerAndSqueeze(activeBars, 20);

  // =========================================================================
  // STAGE 2: 10 ORTHOGONAL INSTITUTIONAL ALPHA FACTORS (EACH IN [-1, +1])
  // =========================================================================

  // --- Run Avellaneda-Lee PDT Sector-ETF/SPY StatArb + Kyle's Lambda ---
  const benchmarkSymbol = sectorSymbol && sectorSymbol !== meta.symbol ? sectorSymbol : 'SPY';
  const benchmark5m = sector5m60d && sector5m60d.length >= 60 ? sector5m60d : spy5m60d;
  const avellaneda = calculateAvellanedaLeeAndKyle(
    bars5m60d && bars5m60d.length >= 60 ? bars5m60d.slice(-220) : bars5m,
    benchmark5m ? benchmark5m.slice(-220) : undefined,
    meta.symbol
  );
  avellaneda.benchmarkSymbol = benchmarkSymbol;

  // --- Run Purged Walk-Forward Per-Stock ML + 1.32M-Bar 3-Horizon Carver-FDM MoE + Stage-2 Meta-Labeler ---
  const mlReport =
    bars5m60d && bars5m60d.length >= 250
      ? runPurgedWalkForwardMLTraining(meta.symbol, bars5m60d, spy5m60d)
      : undefined;

  const multiHorizonMoE = runMultiHorizonMoELive({
    sectorEtf: benchmarkSymbol,
    bars2m: bars2m60d,
    spy2m: spy2m60d,
    sector2m: sector2m60d,
    macro2m,
    bars5m: bars5m60d,
    spy5m: spy5m60d,
    sector5m: sector5m60d,
    macro5m,
    bars15m: bars15m60d ?? bars15m,
    spy15m: spy15m60d,
    sector15m: sector15m60d,
    macro15m,
    bars30m: bars30m60d,
    spy30m: spy30m60d,
    sector30m: sector30m60d,
    macro30m,
    bars60m: bars60m2y,
    spy60m: spy60m2y,
    sector60m: sector60m2y,
    macro60m,
    daily10y: daily10y ?? dailyBars,
    spyDaily10y,
    sectorDaily10y,
    macro1d,
  });

  if (mlReport && multiHorizonMoE) {
    mlReport.multiHorizonMoE = multiHorizonMoE;
  }

  // Dynamically calibrate ML weight by verified OOS edge + 9.45M-bar 6-Horizon 7-Learner Sniper Tier authority
  const baseWeights = { ...REGIME_WEIGHTS[regime] };
  if (mlReport) {
    const tierBoost =
      multiHorizonMoE?.convictionTier === 'A+_SNIPER'
        ? 0.12
        : multiHorizonMoE?.convictionTier === 'STRONG_SIGNAL'
        ? 0.08
        : multiHorizonMoE?.convictionTier === 'ACTIVE_SIGNAL' || multiHorizonMoE?.metaLabelerPass
        ? 0.045
        : 0;
    baseWeights.ml_pattern_ensemble = clamp(
      Math.max(mlReport.models.oosAuthorityWeight, multiHorizonMoE ? 0.15 : 0.06) + tierBoost,
      0.06,
      0.28
    );
  } else {
    baseWeights.ml_pattern_ensemble = 0;
  }
  const wSum = Object.values(baseWeights).reduce((a, v) => a + v, 0);
  const weights = Object.fromEntries(
    Object.entries(baseWeights).map(([k, v]) => [k, wSum > 0 ? v / wSum : 0.1])
  ) as Record<AlphaFactorId, number>;

  // --- Factor 1: VWAP Fair-Value Z-Score & Institutional Bands ---
  const vwapZ = vwapResult.latestZScore;
  let f1Score = 0;
  let f1Rationale = '';
  if (regime === 'MEAN_REVERTING') {
    // Mean-reverting mode: fade extreme extensions back toward session VWAP
    f1Score = Math.tanh(-vwapZ * 0.72);
    f1Rationale =
      vwapZ > 1.0
        ? `Price stretched +${vwapZ.toFixed(2)}σ above VWAP ($${vwapResult.latestVwap.toFixed(2)}) in mean-reverting regime — fade bias.`
        : vwapZ < -1.0
        ? `Price stretched ${vwapZ.toFixed(2)}σ below VWAP ($${vwapResult.latestVwap.toFixed(2)}) in mean-reverting regime — snap-back long bias.`
        : `Trading within ±1σ equilibrium around VWAP ($${vwapResult.latestVwap.toFixed(2)}).`;
  } else {
    // Trending / Random walk mode: institutional hold above rising VWAP is bullish, dampen blow-off > 2.6σ
    const slopeBoost = Math.tanh(vwapResult.vwapSlope / 12) * 0.35;
    const rawTrendVwap = Math.tanh(vwapZ * 0.55) + slopeBoost;
    const exhaustionDamper = Math.abs(vwapZ) > 2.6 ? 0.35 : 1.0;
    f1Score = clamp(rawTrendVwap * exhaustionDamper, -1, 1);
    f1Rationale =
      vwapZ >= 0
        ? `Holding +${vwapZ.toFixed(2)}σ above institutional VWAP ($${vwapResult.latestVwap.toFixed(2)}, slope ${vwapResult.vwapSlope >= 0 ? '+' : ''}${vwapResult.vwapSlope.toFixed(1)} bps).`
        : `Trading ${vwapZ.toFixed(2)}σ below institutional VWAP ($${vwapResult.latestVwap.toFixed(2)}) — sellers in control.`;
  }

  // --- Factor 2: Kalman State-Space Fair Value & Velocity ---
  const kfZ = latestKalman.zScore;
  const kfVelNorm = latestAtr > 0 ? latestKalman.velocity / (latestAtr * 0.32) : 0;
  let f2Score = 0;
  let f2Rationale = '';
  if (regime === 'MEAN_REVERTING') {
    f2Score = clamp(Math.tanh(-kfZ * 0.7) * 0.8 + Math.tanh(kfVelNorm) * 0.2, -1, 1);
    f2Rationale = `Kalman fair value at $${latestKalman.level.toFixed(2)} (spread Z=${kfZ >= 0 ? '+' : ''}${kfZ.toFixed(2)}). Anti-persistent regime favors reversion to state mean.`;
  } else {
    f2Score = clamp(0.65 * Math.tanh(kfVelNorm * 0.85) + 0.35 * Math.tanh(kfZ * 0.5), -1, 1);
    f2Rationale = `Kalman level $${latestKalman.level.toFixed(2)} with velocity ${latestKalman.velocity >= 0 ? '+' : ''}$${latestKalman.velocity.toFixed(3)}/bar (Z=${kfZ >= 0 ? '+' : ''}${kfZ.toFixed(2)}).`;
  }

  // --- Factor 3: Opening Range Breakout (ORB) + Relative Volume (Zarattini/Aziz 2024) ---
  let f3Score = 0;
  let f3Rationale = 'Opening range unavailable for current session.';
  if (orb.or5High != null && orb.or5Low != null) {
    const rvolGate = rvol >= 1.0 ? clamp(0.75 + (rvol - 1.0) * 0.25, 0.75, 1.3) : clamp(rvol * 0.65, 0.25, 0.7);
    if (orb.breakoutState === 'ABOVE_ORH') {
      const dist = (currentPrice - orb.or5High) / latestAtr;
      const alignBonus = orb.firstCandleDir === 'BULL' ? 1.15 : 0.85;
      f3Score = clamp(Math.tanh(0.45 + dist * 0.35) * rvolGate * alignBonus, -1, 1);
      f3Rationale = `Breakout above 5m ORH ($${orb.or5High.toFixed(2)}) with ${rvol.toFixed(2)}x RVOL (open RVOL ${openingRvol.toFixed(2)}x).`;
    } else if (orb.breakoutState === 'BELOW_ORL') {
      const dist = (orb.or5Low - currentPrice) / latestAtr;
      const alignBonus = orb.firstCandleDir === 'BEAR' ? 1.15 : 0.85;
      f3Score = clamp(-Math.tanh(0.45 + dist * 0.35) * rvolGate * alignBonus, -1, 1);
      f3Rationale = `Breakdown below 5m ORL ($${orb.or5Low.toFixed(2)}) with ${rvol.toFixed(2)}x RVOL (open RVOL ${openingRvol.toFixed(2)}x).`;
    } else {
      const rangePos =
        orb.or5High > orb.or5Low
          ? ((currentPrice - orb.or5Low) / (orb.or5High - orb.or5Low)) * 2 - 1
          : 0;
      f3Score = clamp(rangePos * 0.25, -0.3, 0.3);
      f3Rationale = `Consolidating inside 5m Opening Range ($${orb.or5Low.toFixed(2)} – $${orb.or5High.toFixed(2)}); RVOL ${rvol.toFixed(2)}x.`;
    }
  }

  // --- Factor 4: Order Flow Imbalance (OFI) & Bulk Volume Classification CVD ---
  const blendedOfi = 0.6 * orderFlow.ofiFast + 0.4 * orderFlow.ofiMedium;
  const f4Score = clamp(
    0.78 * Math.tanh(blendedOfi * 1.9) + 0.22 * orderFlow.cvdDivergence,
    -1,
    1
  );
  const f4Rationale =
    orderFlow.cvdDivergence > 0.2
      ? `Bullish BVC CVD absorption divergence detected (fast OFI ${(orderFlow.ofiFast * 100).toFixed(0)}%, VPIN ${(vpin * 100).toFixed(0)}%).`
      : orderFlow.cvdDivergence < -0.2
      ? `Bearish BVC CVD distribution divergence detected (fast OFI ${(orderFlow.ofiFast * 100).toFixed(0)}%, VPIN ${(vpin * 100).toFixed(0)}%).`
      : `BVC Net Order Flow ${(blendedOfi * 100).toFixed(1)}% (${blendedOfi >= 0 ? 'buyer-initiated' : 'seller-initiated'}), VPIN toxicity ${(vpin * 100).toFixed(0)}%.`;

  // --- Factor 5: Volume Profile Auction Structure (POC / VAH / VAL) ---
  let f5Score = 0;
  let f5Rationale = '';
  const vaWidth = Math.max(volumeProfile.vah - volumeProfile.val, latestAtr);
  if (currentPrice > volumeProfile.vah) {
    const ext = (currentPrice - volumeProfile.vah) / vaWidth;
    if (regime === 'MEAN_REVERTING') {
      f5Score = clamp(-Math.tanh(0.4 + ext * 1.4), -1, 1);
      f5Rationale = `Stretched above VAH ($${volumeProfile.vah.toFixed(2)}); rotational auction favors mean reversion toward POC ($${volumeProfile.poc.toFixed(2)}).`;
    } else {
      f5Score = clamp(Math.tanh(0.45 + ext * 0.9), -1, 1);
      f5Rationale = `Initiative acceptance above Value Area High ($${volumeProfile.vah.toFixed(2)}); POC support at $${volumeProfile.poc.toFixed(2)}.`;
    }
  } else if (currentPrice < volumeProfile.val) {
    const ext = (volumeProfile.val - currentPrice) / vaWidth;
    if (regime === 'MEAN_REVERTING') {
      f5Score = clamp(Math.tanh(0.4 + ext * 1.4), -1, 1);
      f5Rationale = `Stretched below VAL ($${volumeProfile.val.toFixed(2)}); auction discount favors bounce toward POC ($${volumeProfile.poc.toFixed(2)}).`;
    } else {
      f5Score = clamp(-Math.tanh(0.45 + ext * 0.9), -1, 1);
      f5Rationale = `Initiative breakdown below Value Area Low ($${volumeProfile.val.toFixed(2)}); POC resistance at $${volumeProfile.poc.toFixed(2)}.`;
    }
  } else {
    const pocDiff = (currentPrice - volumeProfile.poc) / vaWidth;
    f5Score = clamp(Math.tanh(pocDiff * 1.1) * (regime === 'MEAN_REVERTING' ? -0.5 : 0.65), -0.7, 0.7);
    f5Rationale = `Inside 70% Value Area ($${volumeProfile.val.toFixed(2)}–$${volumeProfile.vah.toFixed(2)}), POC gravity magnet at $${volumeProfile.poc.toFixed(2)}.`;
  }

  // --- Factor 6: Multi-Timeframe Trend & Supertrend/ADX Confluence ---
  const mtfWeights = [0.22, 0.33, 0.25, 0.2]; // 1m, 5m, 15m, 1D
  let mtfWeighted = 0;
  for (let i = 0; i < mtfConfluence.length; i++) {
    const v =
      mtfConfluence[i].trend === 'BULL'
        ? 1
        : mtfConfluence[i].trend === 'BEAR'
        ? -1
        : 0;
    mtfWeighted += v * mtfWeights[i];
  }
  const diBias = plusDI + minusDI > 0 ? (plusDI - minusDI) / (plusDI + minusDI) : 0;
  const adxBoost = clamp(adx / 30, 0.55, 1.25);
  const f6Score = clamp((0.68 * mtfWeighted + 0.32 * diBias) * adxBoost, -1, 1);
  const bullTfs = mtfConfluence.filter((m) => m.trend === 'BULL').length;
  const bearTfs = mtfConfluence.filter((m) => m.trend === 'BEAR').length;
  const f6Rationale = `MTF alignment ${bullTfs} Bull / ${bearTfs} Bear across 1m–1D; ADX ${adx.toFixed(1)} (+DI ${plusDI.toFixed(0)} / -DI ${minusDI.toFixed(0)}).`;

  // --- Factor 7: Kakushadze Formulaic Microstructure Alphas ---
  const kAlphas = computeKakushadzeAlphas(activeBars, vwapResult.vwap, regime);
  const f7Score = kAlphas.score;
  const f7Rationale = `WorldQuant ensemble: Alpha #101 body eff. ${(kAlphas.alpha101 * 100).toFixed(0)}%, Alpha #2 vol-ret corr ${(kAlphas.alpha2 * 100).toFixed(0)}%, Alpha #42 VWAP spread ${(kAlphas.alpha42 * 100).toFixed(0)}%.`;

  // --- Factor 8: Statistical Exhaustion & TTM Volatility Squeeze ---
  const lastRsi14 = rsi14[rsi14.length - 1];
  const lastRsi2 = rsi2[rsi2.length - 1];
  const lastMacdHist = macd.histogram[macd.histogram.length - 1];
  const prevMacdHist = macd.histogram[Math.max(0, macd.histogram.length - 2)];
  const macdNorm = latestAtr > 0 ? Math.tanh(lastMacdHist / (latestAtr * 0.3)) : 0;
  const macdAccel = lastMacdHist >= prevMacdHist ? 0.15 : -0.15;

  let f8Score = 0;
  if (regime === 'MEAN_REVERTING') {
    // Connors RSI-2 & Bollinger %B snapback
    const rsi2Signal = clamp((50 - lastRsi2) / 42, -1, 1);
    const pctBSignal = clamp((0.5 - bbSqueeze.percentB) * 1.8, -1, 1);
    f8Score = clamp(0.45 * rsi2Signal + 0.35 * pctBSignal + 0.2 * macdNorm, -1, 1);
  } else {
    const rsiMom = clamp((lastRsi14 - 50) / 28, -1, 1);
    const squeezeBoost = bbSqueeze.isSqueeze ? 1.15 : 1.0;
    f8Score = clamp((0.52 * macdNorm + 0.33 * rsiMom + macdAccel) * squeezeBoost, -1, 1);
  }
  const f8Rationale = `${bbSqueeze.isSqueeze ? 'TTM Volatility Squeeze ACTIVE! ' : ''}RSI(14)=${lastRsi14.toFixed(1)}, Connors RSI(2)=${lastRsi2.toFixed(0)}, BB %B=${(bbSqueeze.percentB * 100).toFixed(0)}%, MACD Hist=${lastMacdHist >= 0 ? '+' : ''}${lastMacdHist.toFixed(3)}.`;

  // --- Factor 9: Avellaneda-Lee PDT SPY-Beta Residual s-Score & Relative Alpha ---
  let f9Score = 0;
  let f9Rationale = '';
  if (meta.symbol === 'SPY' || !spy5m60d || spy5m60d.length < 30) {
    f9Score = 0;
    f9Rationale = `Benchmark asset (${meta.symbol}); Kyle's Lambda liquidity impact ${avellaneda.kyleLambda} bps/$1M (${avellaneda.liquidityGrade} book).`;
  } else if (regime === 'MEAN_REVERTING') {
    // Classic PDT Partners Avellaneda-Lee s-score mean reversion (s < -1.25 LONG, s > +1.25 SHORT)
    f9Score = clamp(Math.tanh(-avellaneda.sScore * 0.65), -1, 1);
    f9Rationale = `PDT s-score ${avellaneda.sScore >= 0 ? '+' : ''}${avellaneda.sScore.toFixed(2)} (${benchmarkSymbol} β=${avellaneda.beta.toFixed(2)}, κ=${avellaneda.ouKappa.toFixed(2)}): idiosyncratic spread ${Math.abs(avellaneda.sScore) >= 1.25 ? 'exceeds ±1.25 institutional reversion threshold' : 'near equilibrium'}.`;
  } else {
    // In trending regimes, persistent positive beta-adjusted relative strength vs Sector ETF signals institutional accumulation!
    f9Score = clamp(
      0.7 * Math.tanh(avellaneda.residualRelativeStrengthPct * 0.85) +
        0.3 * Math.tanh(-avellaneda.sScore * 0.25),
      -1,
      1
    );
    f9Rationale = `Beta-hedged alpha vs ${benchmarkSymbol} ${avellaneda.residualRelativeStrengthPct >= 0 ? '+' : ''}${avellaneda.residualRelativeStrengthPct.toFixed(2)}% (β=${avellaneda.beta.toFixed(2)}, s=${avellaneda.sScore.toFixed(2)}); Kyle's λ ${avellaneda.kyleLambda} bps/$M (${avellaneda.liquidityGrade}).`;
  }

  // --- Factor 10: 9.45M-Bar 6-Horizon 7-Learner CatBoost-Oblivious MoE + Purged Per-Stock ML + HMM ---
  let f10Score = 0;
  let f10Rationale = 'Historical multi-horizon dataset unavailable for live ML training.';
  if (mlReport) {
    const hmmBias =
      (mlReport.hmm.states[0]?.probability ?? 0.33) -
      (mlReport.hmm.states[2]?.probability ?? 0.33);
    const tierScale =
      multiHorizonMoE?.convictionTier === 'A+_SNIPER'
        ? 1.22
        : multiHorizonMoE?.convictionTier === 'STRONG_SIGNAL'
        ? 1.12
        : multiHorizonMoE?.metaLabelerPass
        ? 1.04
        : 0.68;
    const moeScore = multiHorizonMoE
      ? Math.tanh(((multiHorizonMoE.fusedProbUp - 50) / 50) * 3.9) * tierScale
      : mlReport.models.mlAlphaScore;
    f10Score = clamp(
      0.58 * moeScore + 0.28 * mlReport.models.mlAlphaScore + 0.14 * hmmBias,
      -1,
      1
    );
    const numH = multiHorizonMoE?.totalHorizons ?? 6;
    const barsLabel =
      multiHorizonMoE && multiHorizonMoE.totalTrainingBars >= 3_000_000
        ? `${(multiHorizonMoE.totalTrainingBars / 1_000_000).toFixed(2)}M-bar ${numH}-Horizon`
        : 'Multi-Horizon';
    const numL = multiHorizonMoE?.totalLearners ?? 9;
    f10Rationale = multiHorizonMoE
      ? `${barsLabel} ${numL}-Learner Stack (${multiHorizonMoE.fusedProbUp}% UP, ${multiHorizonMoE.horizonAgreeCount ?? 0}/${numH} Horizons & ${multiHorizonMoE.primary9AgreeCount ?? 0}/${numL} Learners Agree: 2m ${multiHorizonMoE.p2mProbUp ?? '—'}% | 5m ${multiHorizonMoE.p5mProbUp}% | 15m ${multiHorizonMoE.p15mProbUp ?? '—'}% | 30m ${multiHorizonMoE.p30mProbUp ?? '—'}% | 60m ${multiHorizonMoE.p60mProbUp}% | 1D ${multiHorizonMoE.p1dProbUp}%, Tier: ${(multiHorizonMoE.convictionTier ?? 'NO_EDGE_HOLD').replace(/_/g, ' ')}, Meta ${multiHorizonMoE.metaLabelerProbPct}%) + Per-Stock Purged OOS (${mlReport.models.ensembleProbUp}% UP, AUC ${mlReport.oosMetrics.rocAuc.toFixed(3)}).`
      : `Trained on ${mlReport.trainedBars.toLocaleString()} historical 5m bars (${mlReport.oosTestSamples} purged OOS tests, AUC ${mlReport.oosMetrics.rocAuc.toFixed(3)}, PF ${mlReport.oosMetrics.oosProfitFactor.toFixed(2)}). Stacked P(UP) ${mlReport.models.ensembleProbUp}%, HMM: ${mlReport.hmm.currentState.replace('_', ' ')}.`;
  }

  const toSignal = (s: number): 'BULLISH' | 'BEARISH' | 'NEUTRAL' =>
    s >= 0.16 ? 'BULLISH' : s <= -0.16 ? 'BEARISH' : 'NEUTRAL';

  const factors: AlphaFactorResult[] = [
    {
      id: 'vwap_zscore',
      name: 'VWAP Fair-Value & Bands',
      shortName: 'VWAP Z-Score',
      category: regime === 'MEAN_REVERTING' ? 'Mean Reversion' : 'Structure',
      rawValue: `${vwapZ >= 0 ? '+' : ''}${vwapZ.toFixed(2)}σ`,
      score: Number(f1Score.toFixed(3)),
      weight: weights.vwap_zscore,
      weightedContribution: Number((f1Score * weights.vwap_zscore * 100).toFixed(2)),
      signal: toSignal(f1Score),
      citation: 'Institutional Execution Fair-Value Benchmark',
      rationale: f1Rationale,
      metrics: {
        VWAP: `$${vwapResult.latestVwap.toFixed(2)}`,
        'Z-Score': `${vwapZ >= 0 ? '+' : ''}${vwapZ.toFixed(2)}σ`,
        Slope: `${vwapResult.vwapSlope >= 0 ? '+' : ''}${vwapResult.vwapSlope.toFixed(1)} bps`,
      },
    },
    {
      id: 'kalman_fair_value',
      name: 'Kalman State-Space Fair Value',
      shortName: 'Kalman Filter',
      category: 'Mean Reversion',
      rawValue: `$${latestKalman.level.toFixed(2)}`,
      score: Number(f2Score.toFixed(3)),
      weight: weights.kalman_fair_value,
      weightedContribution: Number((f2Score * weights.kalman_fair_value * 100).toFixed(2)),
      signal: toSignal(f2Score),
      citation: 'Recursive Linear State-Space Estimator (Kalman 1960 / Chan)',
      rationale: f2Rationale,
      metrics: {
        'Fair Value': `$${latestKalman.level.toFixed(2)}`,
        Velocity: `${latestKalman.velocity >= 0 ? '+' : ''}${latestKalman.velocity.toFixed(3)}`,
        'Innov. Z': `${kfZ >= 0 ? '+' : ''}${kfZ.toFixed(2)}`,
      },
    },
    {
      id: 'orb_rvol',
      name: 'Opening Range Breakout + RVOL',
      shortName: 'ORB + RVOL',
      category: 'Momentum',
      rawValue: `${rvol.toFixed(2)}x RVOL`,
      score: Number(f3Score.toFixed(3)),
      weight: weights.orb_rvol,
      weightedContribution: Number((f3Score * weights.orb_rvol * 100).toFixed(2)),
      signal: toSignal(f3Score),
      citation: 'Zarattini, Barbon & Aziz (2024 SSRN)',
      rationale: f3Rationale,
      metrics: {
        '5m ORH': orb.or5High ? `$${orb.or5High.toFixed(2)}` : 'N/A',
        '5m ORL': orb.or5Low ? `$${orb.or5Low.toFixed(2)}` : 'N/A',
        RVOL: `${rvol.toFixed(2)}x`,
      },
    },
    {
      id: 'ofi_cvd',
      name: 'Order Flow Imbalance & BVC CVD',
      shortName: 'Order Flow / OFI',
      category: 'Microstructure',
      rawValue: `${blendedOfi >= 0 ? '+' : ''}${(blendedOfi * 100).toFixed(0)}%`,
      score: Number(f4Score.toFixed(3)),
      weight: weights.ofi_cvd,
      weightedContribution: Number((f4Score * weights.ofi_cvd * 100).toFixed(2)),
      signal: toSignal(f4Score),
      citation: 'Easley, López de Prado & O’Hara (BVC / VPIN 2012)',
      rationale: f4Rationale,
      metrics: {
        'OFI (10b)': `${orderFlow.ofiFast >= 0 ? '+' : ''}${(orderFlow.ofiFast * 100).toFixed(0)}%`,
        'OFI (30b)': `${orderFlow.ofiMedium >= 0 ? '+' : ''}${(orderFlow.ofiMedium * 100).toFixed(0)}%`,
        VPIN: `${(vpin * 100).toFixed(0)}%`,
      },
    },
    {
      id: 'volume_profile',
      name: 'Volume Profile Auction Structure',
      shortName: 'Volume Profile',
      category: 'Structure',
      rawValue: `POC $${volumeProfile.poc.toFixed(2)}`,
      score: Number(f5Score.toFixed(3)),
      weight: weights.volume_profile,
      weightedContribution: Number((f5Score * weights.volume_profile * 100).toFixed(2)),
      signal: toSignal(f5Score),
      citation: 'Auction Market Theory (70% Value Area)',
      rationale: f5Rationale,
      metrics: {
        VAH: `$${volumeProfile.vah.toFixed(2)}`,
        POC: `$${volumeProfile.poc.toFixed(2)}`,
        VAL: `$${volumeProfile.val.toFixed(2)}`,
      },
    },
    {
      id: 'mtf_trend',
      name: 'Multi-Timeframe Trend & ADX',
      shortName: 'MTF Confluence',
      category: 'Momentum',
      rawValue: `ADX ${adx.toFixed(0)}`,
      score: Number(f6Score.toFixed(3)),
      weight: weights.mtf_trend,
      weightedContribution: Number((f6Score * weights.mtf_trend * 100).toFixed(2)),
      signal: toSignal(f6Score),
      citation: 'Multi-Horizon EMA Ribbon + ATR Supertrend + Wilder ADX',
      rationale: f6Rationale,
      metrics: {
        Alignment: `${bullTfs}B / ${bearTfs}S`,
        ADX: adx.toFixed(1),
        '+DI / -DI': `${plusDI.toFixed(0)} / ${minusDI.toFixed(0)}`,
      },
    },
    {
      id: 'kakushadze_alphas',
      name: 'Formulaic Microstructure Alphas',
      shortName: '101 Alphas',
      category: 'Microstructure',
      rawValue: `${(f7Score * 100).toFixed(0)} pts`,
      score: Number(f7Score.toFixed(3)),
      weight: weights.kakushadze_alphas,
      weightedContribution: Number((f7Score * weights.kakushadze_alphas * 100).toFixed(2)),
      signal: toSignal(f7Score),
      citation: 'Kakushadze (2015) "101 Formulaic Alphas" (#2, #42, #101)',
      rationale: f7Rationale,
      metrics: {
        'Alpha #101': `${(kAlphas.alpha101 * 100).toFixed(0)}%`,
        'Alpha #2': `${(kAlphas.alpha2 * 100).toFixed(0)}%`,
        'Alpha #42': `${(kAlphas.alpha42 * 100).toFixed(0)}%`,
      },
    },
    {
      id: 'momentum_squeeze',
      name: 'Oscillator & TTM Volatility Squeeze',
      shortName: 'Momentum / Squeeze',
      category: 'Momentum',
      rawValue: bbSqueeze.isSqueeze ? 'SQUEEZE' : `RSI ${lastRsi14.toFixed(0)}`,
      score: Number(f8Score.toFixed(3)),
      weight: weights.momentum_squeeze,
      weightedContribution: Number((f8Score * weights.momentum_squeeze * 100).toFixed(2)),
      signal: toSignal(f8Score),
      citation: 'ConnorsRSI + MACD + Bollinger/Keltner Squeeze',
      rationale: f8Rationale,
      metrics: {
        'RSI(14)': lastRsi14.toFixed(1),
        'RSI(2)': lastRsi2.toFixed(0),
        'BB %B': `${(bbSqueeze.percentB * 100).toFixed(0)}%`,
      },
    },
    {
      id: 'avellaneda_statarb',
      name: `${benchmarkSymbol}-Beta Residual s-Score & Kyle λ`,
      shortName: `PDT ${benchmarkSymbol} s-Score`,
      category: 'Mean Reversion',
      rawValue: `s=${avellaneda.sScore >= 0 ? '+' : ''}${avellaneda.sScore.toFixed(2)}`,
      score: Number(f9Score.toFixed(3)),
      weight: weights.avellaneda_statarb,
      weightedContribution: Number((f9Score * weights.avellaneda_statarb * 100).toFixed(2)),
      signal: toSignal(f9Score),
      citation: `Avellaneda & Lee (2010 PDT Partners vs ${benchmarkSymbol}) + Kyle (1985)`,
      rationale: f9Rationale,
      metrics: {
        's-Score': `${avellaneda.sScore >= 0 ? '+' : ''}${avellaneda.sScore.toFixed(2)}`,
        [`${benchmarkSymbol} β`]: avellaneda.beta.toFixed(2),
        'Res. Alpha': `${avellaneda.residualRelativeStrengthPct >= 0 ? '+' : ''}${avellaneda.residualRelativeStrengthPct.toFixed(2)}%`,
        'Kyle λ': `${avellaneda.kyleLambda} (${avellaneda.liquidityGrade})`,
      },
    },
    {
      id: 'ml_pattern_ensemble',
      name:
        multiHorizonMoE && multiHorizonMoE.totalTrainingBars >= 8_000_000
          ? `9.45M-Bar 6-Horizon ${multiHorizonMoE.totalLearners ?? 9}-Learner Sniper Stack`
          : 'Multi-Horizon MoE & HMM Patterns',
      shortName:
        multiHorizonMoE && (multiHorizonMoE.totalHorizons ?? 4) >= 6
          ? '6H 9L Sniper + HMM'
          : 'MoE + ML + HMM',
      category: 'Microstructure',
      rawValue: multiHorizonMoE
        ? `6H ${multiHorizonMoE.fusedProbUp}% UP`
        : mlReport
        ? `P(UP) ${mlReport.models.ensembleProbUp}%`
        : 'N/A',
      score: Number(f10Score.toFixed(3)),
      weight: weights.ml_pattern_ensemble,
      weightedContribution: Number((f10Score * weights.ml_pattern_ensemble * 100).toFixed(2)),
      signal: toSignal(f10Score),
      citation:
        '9.45M-Bar 6-Horizon 64-Feature 9-Learner (LogReg + HistGBDT + CatBoost + ExtraTrees + GatedFM + MLP + MoE + Temporal + Asym)',
      rationale: f10Rationale,
      metrics: multiHorizonMoE
        ? {
            '6H Fused': `${multiHorizonMoE.fusedProbUp}% UP`,
            'Agree': `${multiHorizonMoE.horizonAgreeCount ?? 0}/${multiHorizonMoE.totalHorizons ?? 6}`,
            'Meta Tier': (multiHorizonMoE.convictionTier ?? 'HOLD').replace('_SIGNAL', ''),
            Expert: multiHorizonMoE.activeExpert.split('_')[0],
          }
        : mlReport
        ? {
            'P(UP)': `${mlReport.models.ensembleProbUp}%`,
            'OOS AUC': mlReport.oosMetrics.rocAuc.toFixed(3),
            'OOS PF': mlReport.oosMetrics.oosProfitFactor.toFixed(2),
            HMM: mlReport.hmm.currentState.split('_')[0],
          }
        : { Status: 'Pending 60d History' },
    },
  ];

  // Elite Wealthy-Trader Pattern Diagnostics (Crabel NR7/Stretch, Connors CRSI, Qullamaggie ADR%/EP, Minervini VCP, Raschke Holy Grail, Gao IMOM, PTJ Trap, Carver ±20)
  const elitePatterns = calculateElitePatterns({
    dailyBars,
    intradayBars: activeBars,
    rth1mBars,
    currentPrice,
    previousClose: meta.previousClose,
    rvol,
    factorScores: factors.map((f) => f.score),
    factorWeights: factors.map((f) => f.weight),
  });

  // =========================================================================
  // STAGE 3: ENSEMBLE META-LABELING, CAUSAL BACKTEST & RISK ENGINE
  // =========================================================================

  const rawComposite = factors.reduce((acc, f) => acc + f.score * f.weight, 0) * 100;

  // Apply Regime & Microstructure Throttles (Random Walk damping, Time-of-Day, Extreme VPIN)
  const regimeDamper = regime === 'RANDOM_WALK' ? 0.78 : 1.0;
  const vpinDamper = vpin > 0.74 ? 0.82 : 1.0;
  const compositeScore = Number(
    clamp(
      rawComposite * regimeDamper * timeOfDayWindow.multiplier * vpinDamper,
      -100,
      100
    ).toFixed(1)
  );

  // Causal Walk-Forward Triple-Barrier Backtest
  const backtest = runCausalTripleBarrierBacktest(
    activeBars,
    vwapResult,
    kalmanPoints,
    ema9,
    ema21,
    supertrend,
    rsi14,
    macd.histogram,
    atrSeries,
    orderFlow.bvcVolume.map((v) => v.buyRatio),
    orb,
    regime
  );

  // Meta-Labeling Confidence Score (0 - 100%)
  const dirSign = compositeScore >= 0 ? 1 : -1;
  const alignedWeight = factors
    .filter((f) => f.score * dirSign > 0.08)
    .reduce((acc, f) => acc + f.weight, 0);
  const opposingWeight = factors
    .filter((f) => f.score * dirSign < -0.08)
    .reduce((acc, f) => acc + f.weight, 0);
  const consensusScore = clamp((alignedWeight - opposingWeight * 0.65) * 100, 10, 100);
  const regimeClarity = clamp(Math.abs(hurst - 0.5) * 420 + 35, 35, 95);
  const liquidityScore = clamp(50 + (rvol - 0.8) * 38, 35, 95);
  const backtestBonus =
    backtest.totalTrades >= 3
      ? clamp((backtest.winRate - 45) * 0.6, -10, 15)
      : 0;
  const vpinPenalty = vpin > 0.72 ? -14 : vpin > 0.6 ? -6 : 0;

  const confidence = Math.round(
    clamp(
      0.46 * consensusScore +
        0.24 * regimeClarity +
        0.18 * liquidityScore +
        0.12 * Math.min(Math.abs(compositeScore) * 1.4, 95) +
        backtestBonus +
        vpinPenalty,
      18,
      96
    )
  );

  // Final Actionable Signal Verdict — Anchored to 9.45M-Bar 6-Horizon Stage-2 Meta-Labeler Conviction Pyramid!
  let verdict: SignalVerdict = 'HOLD';
  if (multiHorizonMoE) {
    const tier = multiHorizonMoE.convictionTier ?? 'NO_EDGE_HOLD';
    const moeDir = multiHorizonMoE.fusedProbUp >= 50 ? 1 : -1;
    const moeAligned = compositeScore * moeDir > 0;
    const moeNeutral = Math.abs(multiHorizonMoE.fusedProbUp - 50) < 3.8;

    if (
      ((tier === 'A+_SNIPER' || tier === 'STRONG_SIGNAL') &&
        moeAligned &&
        compositeScore >= 24 &&
        confidence >= 55) ||
      (compositeScore >= 45 && confidence >= 60 && (moeAligned || moeNeutral))
    ) {
      verdict = 'STRONG BUY';
    } else if (
      ((tier === 'A+_SNIPER' || tier === 'STRONG_SIGNAL') &&
        moeAligned &&
        compositeScore <= -24 &&
        confidence >= 55) ||
      (compositeScore <= -45 && confidence >= 60 && (moeAligned || moeNeutral))
    ) {
      verdict = 'STRONG SELL';
    } else if (
      (tier !== 'NO_EDGE_HOLD' && moeAligned && compositeScore >= 14) ||
      (compositeScore >= 26 && confidence >= 56 && (moeAligned || moeNeutral))
    ) {
      verdict = 'BUY';
    } else if (
      (tier !== 'NO_EDGE_HOLD' && moeAligned && compositeScore <= -14) ||
      (compositeScore <= -26 && confidence >= 56 && (moeAligned || moeNeutral))
    ) {
      verdict = 'SELL';
    }
  } else {
    if (compositeScore >= 42 && confidence >= 58) {
      verdict = 'STRONG BUY';
    } else if (compositeScore >= 16) {
      verdict = 'BUY';
    } else if (compositeScore <= -42 && confidence >= 58) {
      verdict = 'STRONG SELL';
    } else if (compositeScore <= -16) {
      verdict = 'SELL';
    }
  }

  // Warnings for Trader Discipline
  const warnings: string[] = [];
  if (regime === 'RANDOM_WALK') {
    warnings.push(
      `Random-walk microstructure (H=${hurst.toFixed(2)}): signal strength dampened by 22% to avoid chop.`
    );
  }
  if (vpin >= 0.65) {
    warnings.push(
      `Elevated VPIN Order Flow Toxicity (${(vpin * 100).toFixed(0)}%): informed institutional flow active — high slippage/adverse-fill risk.`
    );
  }
  if (timeOfDayWindow.quality === 'LOW_LIQUIDITY' || timeOfDayWindow.quality === 'EXTENDED') {
    warnings.push(`${timeOfDayWindow.label}: ${timeOfDayWindow.note}`);
  }
  if (rvol < 0.75 && meta.sessionState !== 'CRYPTO_24_7') {
    warnings.push(
      `Below-average Relative Volume (${rvol.toFixed(2)}x RVOL): breakout conviction is statistically weaker below 1.0x RVOL.`
    );
  }
  if (bbSqueeze.isSqueeze) {
    warnings.push(
      `TTM Volatility Squeeze detected: Bollinger Bands compressed inside Keltner Channels — imminent range expansion likely.`
    );
  }
  if (elitePatterns.crabelNR7) {
    warnings.push(
      `Toby Crabel NR7 Setup Active: prior daily range was the narrowest in 7 sessions — explosive expansion breakout setup (Stretch ±$${elitePatterns.crabelStretch.toFixed(2)}).`
    );
  }
  if (elitePatterns.liquiditySweepTrap !== 'NONE') {
    warnings.push(
      `${elitePatterns.liquiditySweepTrap === 'BULL_TRAP' ? 'PTJ Liquidity Sweep / Bull Trap' : 'PTJ Liquidity Sweep / Bear Trap'}: price pierced recent swing extreme and violently rejected back inside range.`
    );
  }
  if (elitePatterns.raschkeHolyGrail !== 'NONE') {
    warnings.push(
      `Linda Raschke Holy Grail ${elitePatterns.raschkeHolyGrail} Pullback: ADX ${adx.toFixed(0)} trend touching 20-EMA structural support/resistance.`
    );
  }

  // =========================================================================
  // INSTITUTIONAL TRADE PLAN, ATR STOPS, HALF-KELLY & VOLATILITY TARGETING
  // =========================================================================

  const direction: TradePlan['direction'] =
    verdict === 'STRONG BUY' || verdict === 'BUY'
      ? 'LONG'
      : verdict === 'STRONG SELL' || verdict === 'SELL'
      ? 'SHORT'
      : 'FLAT';

  const stopMult = regime === 'MEAN_REVERTING' ? 1.5 : 1.9;
  const rawStopDist = Math.max(stopMult * latestAtr, currentPrice * 0.0025);

  const planDir = direction === 'FLAT' ? (compositeScore >= 0 ? 'LONG' : 'SHORT') : direction;

  const stopLoss =
    planDir === 'LONG' ? currentPrice - rawStopDist : currentPrice + rawStopDist;
  const optimalLimitEntry =
    planDir === 'LONG'
      ? Math.min(currentPrice, Math.max(latestKalman.level, currentPrice - 0.35 * latestAtr))
      : Math.max(currentPrice, Math.min(latestKalman.level, currentPrice + 0.35 * latestAtr));

  const takeProfit1 =
    planDir === 'LONG'
      ? currentPrice + rawStopDist * 1.5
      : currentPrice - rawStopDist * 1.5;
  const takeProfit2 =
    planDir === 'LONG'
      ? currentPrice + rawStopDist * 2.5
      : currentPrice - rawStopDist * 2.5;
  const takeProfit3 =
    planDir === 'LONG'
      ? currentPrice + rawStopDist * 3.8
      : currentPrice - rawStopDist * 3.8;

  // Bayesian-Shrunk Kelly Criterion (shrunk toward 52% prior to eliminate small-sample overbetting!)
  const priorWeight = 8;
  const empWins = backtest.wins;
  const empTrades = backtest.totalTrades;
  const signalEdgeLift = clamp(Math.abs(compositeScore) / 450, 0, 0.12);
  const pWin = clamp(
    (empWins + priorWeight * (0.51 + signalEdgeLift)) / (empTrades + priorWeight),
    0.42,
    0.72
  );
  const payoffRatio =
    backtest.avgLossPct > 0.01 && backtest.avgWinPct > 0.01 && empTrades >= 4
      ? clamp(backtest.avgWinPct / backtest.avgLossPct, 0.9, 3.0)
      : 1.65;

  const rawKelly = Math.max(0, pWin - (1 - pWin) / payoffRatio);
  const fullKellyPct = Number(clamp(rawKelly * 100, 0, 40).toFixed(1));
  const halfKellyPct = Number((fullKellyPct * 0.5).toFixed(1));
  const quarterKellyPct = Number((fullKellyPct * 0.25).toFixed(1));

  // Volatility Targeting: Target 15% annualized portfolio vol scaled against Yang-Zhang vol
  const TARGET_ANNUAL_VOL = 0.15;
  const volTargetScale = Number(
    clamp(TARGET_ANNUAL_VOL / Math.max(yangZhangVolAnnual, 0.08), 0.15, 1.5).toFixed(2)
  );
  const volTargetAllocPct = Number(clamp(volTargetScale * 25, 4, 30).toFixed(1));

  const recommendedAllocationPct =
    direction === 'FLAT'
      ? 0
      : Number(
          clamp(
            Math.min(Math.max(halfKellyPct, 3), volTargetAllocPct, 25),
            2,
            25
          ).toFixed(1)
        );

  const timeStopBars =
    ouHalfLifeBars != null && regime === 'MEAN_REVERTING'
      ? Math.round(clamp(ouHalfLifeBars * 1.8, 8, 30))
      : 20;

  const invalidationReason =
    planDir === 'LONG'
      ? `Thesis invalidates on 1m/5m close below $${stopLoss.toFixed(2)} (-${stopMult}x ATR) or if BVC Order Flow flips persistently negative below VWAP ($${vwapResult.latestVwap.toFixed(2)}).`
      : `Thesis invalidates on 1m/5m close above $${stopLoss.toFixed(2)} (+${stopMult}x ATR) or if institutional buyers reclaim VWAP ($${vwapResult.latestVwap.toFixed(2)}) on rising RVOL.`;

  const tradePlan: TradePlan = {
    direction,
    entryPrice: currentPrice,
    optimalLimitEntry,
    stopLoss,
    takeProfit1,
    takeProfit2,
    takeProfit3,
    atr: latestAtr,
    atrPct: currentPrice > 0 ? (latestAtr / currentPrice) * 100 : 0,
    stopDistance: rawStopDist,
    stopDistancePct: currentPrice > 0 ? (rawStopDist / currentPrice) * 100 : 0,
    riskRewardTP1: 1.5,
    riskRewardTP2: 2.5,
    fullKellyPct,
    halfKellyPct,
    quarterKellyPct,
    volTargetScale,
    recommendedAllocationPct,
    timeStopBars,
    invalidationReason,
  };

  // Plain-English Institutional Executive Thesis
  const sortedDrivers = [...factors].sort(
    (a, b) => Math.abs(b.weightedContribution) - Math.abs(a.weightedContribution)
  );
  const top1 = sortedDrivers[0];
  const top2 = sortedDrivers[1];
  const regimeLabel =
    regime === 'TRENDING'
      ? 'Trending'
      : regime === 'MEAN_REVERTING'
      ? 'Mean-Reverting'
      : 'Random-Walk';

  const thesis =
    verdict === 'HOLD'
      ? `${regimeLabel} microstructure (H=${hurst.toFixed(2)}, RVOL ${rvol.toFixed(2)}x) shows conflicting alpha factors (${top1.shortName}: ${top1.rawValue} vs ${top2.shortName}: ${top2.rawValue}). Capital preservation favored until price clears VWAP ($${vwapResult.latestVwap.toFixed(2)}) or Volume Profile bounds ($${volumeProfile.val.toFixed(2)}–$${volumeProfile.vah.toFixed(2)}) with Order Flow confirmation.`
      : `${verdict} triggered in ${regimeLabel} regime (H=${hurst.toFixed(2)}, ${confidence}% meta-confidence) driven primarily by ${top1.shortName} (${top1.rawValue}) and ${top2.shortName} (${top2.rawValue}) at ${rvol.toFixed(2)}x RVOL. Institutional structure anchors fair value near VWAP $${vwapResult.latestVwap.toFixed(2)} / POC $${volumeProfile.poc.toFixed(2)} with dynamic ${stopMult}x ATR risk boundary at $${stopLoss.toFixed(2)}.`;

  const regimeDiagnostics: RegimeDiagnostics = {
    regime,
    hurstExponent: Number(hurst.toFixed(3)),
    hurstInterpretation,
    varianceRatio: Number(varianceRatio.toFixed(3)),
    varianceRatioZ: Number(varianceRatioZ.toFixed(2)),
    ouHalfLifeBars: ouHalfLifeBars != null ? Number(ouHalfLifeBars.toFixed(1)) : null,
    ouHalfLifeMinutes,
    ouLambda: Number(ouLambda.toFixed(4)),
    yangZhangVolAnnual: Number((yangZhangVolAnnual * 100).toFixed(1)),
    intradayVolAnnual: Number((intradayVolAnnual * 100).toFixed(1)),
    expectedDailyMovePct: Number(expectedDailyMovePct.toFixed(2)),
    volatilityRegime,
    vpin: Number(vpin.toFixed(3)),
    vpinToxicity,
    rvol: Number(rvol.toFixed(2)),
    openingRvol: Number(openingRvol.toFixed(2)),
    adx: Number(adx.toFixed(1)),
    plusDI: Number(plusDI.toFixed(1)),
    minusDI: Number(minusDI.toFixed(1)),
    ttmSqueeze: bbSqueeze.isSqueeze,
    timeOfDayWindow,
    mtfConfluence,
  };

  return {
    symbol: meta.symbol,
    timeframe,
    timestamp: Date.now(),
    meta,
    verdict,
    compositeScore,
    rawCompositeScore: Number(rawComposite.toFixed(1)),
    confidence,
    thesis,
    warnings,
    factors,
    regime: regimeDiagnostics,
    volumeProfile,
    orb,
    tradePlan,
    backtest,
    bars: activeBars,
    overlays: {
      vwap: vwapResult.vwap,
      vwapUpper1: vwapResult.upper1,
      vwapLower1: vwapResult.lower1,
      vwapUpper2: vwapResult.upper2,
      vwapLower2: vwapResult.lower2,
      kalman: kalmanPoints.map((k) => ({ time: k.time, value: k.level })),
      ema9: activeBars.map((b, i) => ({ time: b.time, value: ema9[i] })),
      ema21: activeBars.map((b, i) => ({ time: b.time, value: ema21[i] })),
      supertrend,
      cvd: orderFlow.cvd,
      bvcVolume: orderFlow.bvcVolume,
    },
    avellaneda,
    elitePatterns,
    mlReport,
  };
}

/**
 * Pure client-compatible Replay Helper: slices full analysis bars causally up to `cursorIndex`
 * and re-runs the exact institutional quant engine in real-time!
 */
export function runReplayAnalysis(
  baseResult: QuantAnalysisResult,
  cursorIndex: number
): QuantAnalysisResult {
  const safeIdx = clamp(Math.floor(cursorIndex), 30, baseResult.bars.length);
  const slicedBars = baseResult.bars.slice(0, safeIdx);
  const lastBar = slicedBars[slicedBars.length - 1];
  const prevClose = baseResult.meta.previousClose || slicedBars[0].open;
  const change = lastBar.close - prevClose;
  const changePercent = prevClose > 0 ? (change / prevClose) * 100 : 0;

  const rthSliced = slicedBars.filter((b) => !b.isExtended);
  const activeRth = rthSliced.length >= 10 ? rthSliced : slicedBars;

  const syntheticBundle: MarketBundle = {
    meta: {
      ...baseResult.meta,
      currentPrice: lastBar.close,
      regularMarketPrice: lastBar.close,
      change,
      changePercent,
      dayHigh: Math.max(...activeRth.map((b) => b.high)),
      dayLow: Math.min(...activeRth.map((b) => b.low)),
      dayVolume: activeRth.reduce((a, b) => a + b.volume, 0),
      lastUpdated: lastBar.time * 1000,
    },
    timeframe: baseResult.timeframe,
    bars: slicedBars,
    rthBars: activeRth,
    rth1mBars: activeRth,
    priorRth1mSessions: [],
    bars1m: slicedBars,
    bars5m: slicedBars.filter((_, i) => i % 5 === 0 || i === slicedBars.length - 1),
    bars15m: slicedBars.filter((_, i) => i % 15 === 0 || i === slicedBars.length - 1),
    dailyBars: slicedBars.slice(-25),
  };

  const result = runQuantAnalysis(syntheticBundle);
  // Preserve causal pre-session daily Yang-Zhang volatility, daily MTF, Avellaneda & ML reference during Replay
  result.regime.yangZhangVolAnnual = baseResult.regime.yangZhangVolAnnual;
  result.regime.expectedDailyMovePct = baseResult.regime.expectedDailyMovePct;
  result.avellaneda = baseResult.avellaneda;
  result.mlReport = baseResult.mlReport;
  const dailyMtf = baseResult.regime.mtfConfluence.find((m) => m.tf === '1D');
  if (dailyMtf) {
    result.regime.mtfConfluence = result.regime.mtfConfluence.map((m) =>
      m.tf === '1D' ? dailyMtf : m
    );
  }
  return result;
}
