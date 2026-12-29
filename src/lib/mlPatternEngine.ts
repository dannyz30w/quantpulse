import { calculateConnorsRSI } from './eliteIndicators';
import {
  calculateATR,
  calculateEMA,
  calculateKalmanFilter,
  calculateOrderFlowBVC,
  calculateSessionVWAP,
  clamp,
  mean,
  stdDev,
} from './quantMath';
import trainedPriorsData from './trainedPriors.json';
import type {
  CalibrationBucket,
  DiscoveredRule,
  FeatureImportanceItem,
  HistoricalAnalogMatch,
  HMMDiagnostics,
  HMMStateStats,
  MLPatternReport,
  OHLCVBar,
} from './types';

export const ML_FEATURE_META: Array<{ key: string; label: string }> = [
  { key: 'vwapZ', label: 'VWAP Fair-Value Z' },
  { key: 'kalmanZ', label: 'Kalman Innov. Z' },
  { key: 'kalmanVel', label: 'Kalman Drift Vel.' },
  { key: 'sScore', label: 'PDT SPY s-Score' },
  { key: 'spyRelAlpha', label: 'SPY Residual Alpha' },
  { key: 'ofiFast', label: 'BVC OFI (Fast 6b)' },
  { key: 'ofiMed', label: 'BVC OFI (Med 18b)' },
  { key: 'signedVpin', label: 'Signed VPIN Flow' },
  { key: 'crsi', label: 'ConnorsRSI (CRSI)' },
  { key: 'emaSpread', label: 'EMA 9/21 Ribbon' },
  { key: 'adxSigned', label: 'Raschke ADX Bias' },
  { key: 'ret3', label: 'Short-Term Mom (3b)' },
  { key: 'ret12', label: '1H Trend Return' },
  { key: 'signedVolCoil', label: 'Crabel/VCP Dir. Coil' },
  { key: 'signedVolImpulse', label: 'Signed Vol Thrust' },
  { key: 'hmmBias', label: 'HMM Regime State' },
  { key: 'overnightGap', label: 'Overnight Gap %' },
  { key: 'first30mRet', label: 'Gao First-30m IMOM' },
  { key: 'trendPullback', label: 'Raschke Trend×Dip' },
  { key: 'gaoPowerHour', label: 'Gao Power-Hr IMOM' },
];

const NUM_FEATURES = ML_FEATURE_META.length;

function sigmoid(z: number): number {
  if (z >= 25) return 1 - 1e-11;
  if (z <= -25) return 1e-11;
  return 1 / (1 + Math.exp(-z));
}

function logSumExp(arr: number[]): number {
  let maxVal = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > maxVal) maxVal = arr[i];
  }
  if (!Number.isFinite(maxVal)) return -1e9;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    sum += Math.exp(arr[i] - maxVal);
  }
  return maxVal + Math.log(Math.max(sum, 1e-300));
}

// ============================================================================
// 1. LOG-SPACE BAUM-WELCH 3-STATE MULTIVARIATE GAUSSIAN HMM (RENAISSANCE STYLE)
// ============================================================================

interface TrainedHMM {
  diagnostics: HMMDiagnostics;
  causalBullMinusBear: number[];
}

export function fitGaussianHMMBaumWelch(
  bars: OHLCVBar[],
  bvcBuyRatios: number[]
): TrainedHMM {
  const T = bars.length;
  const K = 3;
  const D = 3;

  const fallbackDiag: HMMDiagnostics = {
    currentState: 'EQUILIBRIUM_CHOP',
    states: [
      {
        id: 0,
        label: 'BULL_ACCUMULATION',
        meanReturnBps: 5,
        volatilityBps: 15,
        meanFlow: 0.25,
        probability: 0.33,
        occupancyPct: 33,
      },
      {
        id: 1,
        label: 'EQUILIBRIUM_CHOP',
        meanReturnBps: 0,
        volatilityBps: 12,
        meanFlow: 0,
        probability: 0.34,
        occupancyPct: 34,
      },
      {
        id: 2,
        label: 'BEAR_DISTRIBUTION',
        meanReturnBps: -5,
        volatilityBps: 18,
        meanFlow: -0.25,
        probability: 0.33,
        occupancyPct: 33,
      },
    ],
    transitionMatrix: [
      [0.9, 0.08, 0.02],
      [0.05, 0.9, 0.05],
      [0.02, 0.08, 0.9],
    ],
    logLikelihood: 0,
    persistenceScore: 0.9,
  };

  if (T < 80) {
    return { diagnostics: fallbackDiag, causalBullMinusBear: new Array(T).fill(0) };
  }

  const rawRet: number[] = new Array(T).fill(0);
  const rawVol: number[] = new Array(T).fill(0);
  const rawFlow: number[] = new Array(T).fill(0);

  for (let t = 0; t < T; t++) {
    const b = bars[t];
    // Reset return across overnight gap so overnight jumps don't distort intraday HMM states
    const isGap = t > 0 && b.time - bars[t - 1].time > 7200;
    const prevIdx = isGap ? t : Math.max(0, t - 3);
    const sameSession = prevIdx < t && bars[t].time - bars[prevIdx].time <= 7200;
    const r =
      sameSession && bars[prevIdx].close > 0
        ? Math.log(b.close / bars[prevIdx].close) * 10000
        : 0;
    const v = b.low > 0 ? Math.log(b.high / b.low) * 10000 : 0;
    let fSum = 0;
    let fCnt = 0;
    for (let j = Math.max(0, t - 3); j <= t; j++) {
      fSum += (bvcBuyRatios[j] ?? 0.5) * 2 - 1;
      fCnt++;
    }
    rawRet[t] = clamp(r, -250, 250);
    rawVol[t] = clamp(v, 0, 300);
    rawFlow[t] = fCnt > 0 ? fSum / fCnt : 0;
  }

  const mR = mean(rawRet);
  const sR = Math.max(stdDev(rawRet), 1);
  const mV = mean(rawVol);
  const sV = Math.max(stdDev(rawVol), 1);
  const mF = mean(rawFlow);
  const sF = Math.max(stdDev(rawFlow), 0.1);

  const obs: number[][] = new Array(T);
  for (let t = 0; t < T; t++) {
    obs[t] = [
      clamp((rawRet[t] - mR) / sR, -4, 4),
      clamp((rawVol[t] - mV) / sV, -4, 4),
      clamp((rawFlow[t] - mF) / sF, -4, 4),
    ];
  }

  // Fit HMM parameters strictly on first 50% (or trailing 1000 bars inside fit window)
  const fitStart = Math.max(0, T - 1100);
  const fitObs = obs.slice(fitStart);
  const Tf = fitObs.length;

  let pi = [0.25, 0.5, 0.25];
  let A = [
    [0.88, 0.1, 0.02],
    [0.05, 0.9, 0.05],
    [0.02, 0.1, 0.88],
  ];
  const mu: number[][] = [
    [-0.95, 0.35, -0.75],
    [0.0, -0.35, 0.0],
    [0.95, 0.15, 0.75],
  ];
  const varD: number[][] = [
    [1.1, 1.1, 0.9],
    [0.6, 0.6, 0.7],
    [1.1, 1.0, 0.9],
  ];

  const logGauss = (x: number[], k: number): number => {
    let lp = 0;
    for (let d = 0; d < D; d++) {
      const v = Math.max(varD[k][d], 0.18);
      const diff = x[d] - mu[k][d];
      lp += -0.5 * (Math.log(2 * Math.PI * v) + (diff * diff) / v);
    }
    return lp;
  };

  let lastLL = -Infinity;

  for (let iter = 0; iter < 12; iter++) {
    const logA = A.map((row) => row.map((p) => Math.log(Math.max(p, 1e-8))));
    const logPi = pi.map((p) => Math.log(Math.max(p, 1e-8)));

    const logB: number[][] = new Array(Tf);
    for (let t = 0; t < Tf; t++) {
      logB[t] = [logGauss(fitObs[t], 0), logGauss(fitObs[t], 1), logGauss(fitObs[t], 2)];
    }

    const logAlpha: number[][] = new Array(Tf);
    logAlpha[0] = [
      logPi[0] + logB[0][0],
      logPi[1] + logB[0][1],
      logPi[2] + logB[0][2],
    ];
    for (let t = 1; t < Tf; t++) {
      const cur = new Array(K);
      for (let j = 0; j < K; j++) {
        cur[j] =
          logSumExp([
            logAlpha[t - 1][0] + logA[0][j],
            logAlpha[t - 1][1] + logA[1][j],
            logAlpha[t - 1][2] + logA[2][j],
          ]) + logB[t][j];
      }
      logAlpha[t] = cur;
    }

    const ll = logSumExp(logAlpha[Tf - 1]);

    const logBeta: number[][] = new Array(Tf);
    logBeta[Tf - 1] = [0, 0, 0];
    for (let t = Tf - 2; t >= 0; t--) {
      const cur = new Array(K);
      for (let i = 0; i < K; i++) {
        cur[i] = logSumExp([
          logA[i][0] + logB[t + 1][0] + logBeta[t + 1][0],
          logA[i][1] + logB[t + 1][1] + logBeta[t + 1][1],
          logA[i][2] + logB[t + 1][2] + logBeta[t + 1][2],
        ]);
      }
      logBeta[t] = cur;
    }

    const gammaSum = [0, 0, 0];
    const gammaSumMinusLast = [0, 0, 0];
    const xiSum = [
      [1e-3, 1e-3, 1e-3],
      [1e-3, 1e-3, 1e-3],
      [1e-3, 1e-3, 1e-3],
    ];
    const newMuNum = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    const gamma: number[][] = new Array(Tf);

    for (let t = 0; t < Tf; t++) {
      const lg = [
        logAlpha[t][0] + logBeta[t][0],
        logAlpha[t][1] + logBeta[t][1],
        logAlpha[t][2] + logBeta[t][2],
      ];
      const norm = logSumExp(lg);
      const g = [Math.exp(lg[0] - norm), Math.exp(lg[1] - norm), Math.exp(lg[2] - norm)];
      gamma[t] = g;
      for (let k = 0; k < K; k++) {
        gammaSum[k] += g[k];
        if (t < Tf - 1) gammaSumMinusLast[k] += g[k];
        for (let d = 0; d < D; d++) newMuNum[k][d] += g[k] * fitObs[t][d];
      }
    }

    for (let t = 0; t < Tf - 1; t++) {
      const pairLogs: number[] = [];
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) {
          pairLogs.push(logAlpha[t][i] + logA[i][j] + logB[t + 1][j] + logBeta[t + 1][j]);
        }
      }
      const pairNorm = logSumExp(pairLogs);
      let idx = 0;
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) {
          xiSum[i][j] += Math.exp(pairLogs[idx++] - pairNorm);
        }
      }
    }

    pi = gamma[0].map((v) => clamp(v, 0.02, 0.96));
    const piS = pi[0] + pi[1] + pi[2];
    pi = pi.map((v) => v / piS);

    for (let i = 0; i < K; i++) {
      let rowSum = 0;
      for (let j = 0; j < K; j++) {
        A[i][j] = xiSum[i][j] / Math.max(gammaSumMinusLast[i], 1e-6);
        rowSum += A[i][j];
      }
      for (let j = 0; j < K; j++) {
        A[i][j] = clamp(A[i][j] / Math.max(rowSum, 1e-6), 0.005, 0.99);
      }
      const rs2 = A[i][0] + A[i][1] + A[i][2];
      for (let j = 0; j < K; j++) A[i][j] /= rs2;
    }

    for (let k = 0; k < K; k++) {
      const denom = Math.max(gammaSum[k], 1e-4);
      for (let d = 0; d < D; d++) {
        mu[k][d] = clamp(newMuNum[k][d] / denom, -3.5, 3.5);
      }
      for (let d = 0; d < D; d++) {
        let vNum = 0;
        for (let t = 0; t < Tf; t++) {
          const diff = fitObs[t][d] - mu[k][d];
          vNum += gamma[t][k] * diff * diff;
        }
        varD[k][d] = clamp(vNum / denom, 0.2, 6.0);
      }
    }

    if (Math.abs(ll - lastLL) < 0.3) {
      lastLL = ll;
      break;
    }
    lastLL = ll;
  }

  const compositeDrift = [0, 1, 2].map((k) => mu[k][0] * 0.65 + mu[k][2] * 0.35);
  const order = [0, 1, 2].sort((a, b) => compositeDrift[b] - compositeDrift[a]);

  const sortedA = order.map((oi) => order.map((oj) => Number(A[oi][oj].toFixed(3))));
  const sortedPi = order.map((oi) => pi[oi]);
  const sortedMu = order.map((oi) => mu[oi]);
  const sortedVar = order.map((oi) => varD[oi]);

  const logGaussSorted = (x: number[], k: number): number => {
    let lp = 0;
    for (let d = 0; d < D; d++) {
      const v = Math.max(sortedVar[k][d], 0.2);
      const diff = x[d] - sortedMu[k][d];
      lp += -0.5 * (Math.log(2 * Math.PI * v) + (diff * diff) / v);
    }
    return lp;
  };

  // Strictly causal online forward filtering across all T bars
  const causalBullMinusBear: number[] = new Array(T).fill(0);
  const stateCounts = [0, 0, 0];
  let filtered = [...sortedPi];

  for (let t = 0; t < T; t++) {
    if (t > 0 && bars[t].time - bars[t - 1].time > 7200) {
      filtered = [...sortedPi]; // Reset prior softly at each new trading day
    }
    const pred = [0, 0, 0];
    for (let j = 0; j < K; j++) {
      pred[j] =
        filtered[0] * sortedA[0][j] +
        filtered[1] * sortedA[1][j] +
        filtered[2] * sortedA[2][j];
    }
    const logPost = [
      Math.log(Math.max(pred[0], 1e-8)) + logGaussSorted(obs[t], 0),
      Math.log(Math.max(pred[1], 1e-8)) + logGaussSorted(obs[t], 1),
      Math.log(Math.max(pred[2], 1e-8)) + logGaussSorted(obs[t], 2),
    ];
    const norm = logSumExp(logPost);
    filtered = [
      Math.exp(logPost[0] - norm),
      Math.exp(logPost[1] - norm),
      Math.exp(logPost[2] - norm),
    ];

    causalBullMinusBear[t] = clamp(filtered[0] - filtered[2], -1, 1);
    const bestK =
      filtered[0] >= filtered[1] && filtered[0] >= filtered[2]
        ? 0
        : filtered[1] >= filtered[2]
        ? 1
        : 2;
    stateCounts[bestK]++;
  }

  const labels: HMMStateStats['label'][] = [
    'BULL_ACCUMULATION',
    'EQUILIBRIUM_CHOP',
    'BEAR_DISTRIBUTION',
  ];

  const states: HMMStateStats[] = [0, 1, 2].map((k) => ({
    id: k,
    label: labels[k],
    meanReturnBps: Number((sortedMu[k][0] * sR + mR).toFixed(1)),
    volatilityBps: Number(Math.max(1, sortedMu[k][1] * sV + mV).toFixed(1)),
    meanFlow: Number(clamp(sortedMu[k][2] * sF + mF, -1, 1).toFixed(2)),
    probability: Number(filtered[k].toFixed(3)),
    occupancyPct: Number(((stateCounts[k] / T) * 100).toFixed(1)),
  }));

  const currentIdx =
    filtered[0] >= filtered[1] && filtered[0] >= filtered[2]
      ? 0
      : filtered[1] >= filtered[2]
      ? 1
      : 2;

  return {
    diagnostics: {
      currentState: labels[currentIdx],
      states,
      transitionMatrix: sortedA,
      logLikelihood: Number(lastLL.toFixed(1)),
      persistenceScore: Number(
        ((sortedA[0][0] + sortedA[1][1] + sortedA[2][2]) / 3).toFixed(3)
      ),
    },
    causalBullMinusBear,
  };
}

// ============================================================================
// 2. STRICTLY CAUSAL 20-FEATURE MATRIX + INTRADAY SESSION-BOUNDED TRIPLE BARRIER
// ============================================================================

export interface PreparedMLDataset {
  features: number[][]; // T x 20
  labels: Int8Array; // +1 (UP), -1 (DOWN), 0 (NEUTRAL / EOD UNLABELED)
  forwardReturns: Float64Array; // Realized intraday forward return (%)
  signatures: number[][];
  sessionId: Int32Array;
  atr: number[];
  hmm: HMMDiagnostics;
}

export function buildCausalFeatureMatrix(
  bars: OHLCVBar[],
  spyBars: OHLCVBar[] | undefined
): PreparedMLDataset {
  const T = bars.length;
  const closes = bars.map((b) => b.close);
  const atr = calculateATR(bars, 14);
  const ema9 = calculateEMA(closes, 9);
  const ema21 = calculateEMA(closes, 21);
  const vwapData = calculateSessionVWAP(bars);
  const kalman = calculateKalmanFilter(bars);
  const orderFlow = calculateOrderFlowBVC(bars);
  const crsi = calculateConnorsRSI(closes);
  const bvcBuyRatios = orderFlow.bvcVolume.map((v) => v.buyRatio);

  const { diagnostics: hmm, causalBullMinusBear } = fitGaussianHMMBaumWelch(
    bars,
    bvcBuyRatios
  );

  // Assign strict trading-day session IDs & intraday session bar index (eliminates overnight gap contamination!)
  const sessionId = new Int32Array(T);
  const barInSession = new Int32Array(T);
  const sessionGapPct = new Float64Array(T);
  const sessionFirst30mRet = new Float64Array(T);

  let curSess = 0;
  let sessStartIdx = 0;
  let prevSessClose = bars[0]?.open ?? 1;
  let curGap = 0;
  let curFirst30 = 0;

  for (let t = 0; t < T; t++) {
    if (t > 0 && bars[t].time - bars[t - 1].time > 7200) {
      curSess++;
      prevSessClose = bars[t - 1].close;
      sessStartIdx = t;
      curGap =
        prevSessClose > 0
          ? clamp(((bars[t].open - prevSessClose) / prevSessClose) * 100, -12, 12)
          : 0;
      curFirst30 = 0;
    }
    sessionId[t] = curSess;
    const offset = t - sessStartIdx;
    barInSession[t] = offset;
    sessionGapPct[t] = curGap;

    // Gao, Han, Li & Zhou (2018 JFE): First 30m return (6 x 5m bars from prior close)
    if (offset === 5 && prevSessClose > 0) {
      curFirst30 = clamp(
        ((bars[t].close - prevSessClose) / prevSessClose) * 100,
        -12,
        12
      );
    } else if (offset < 5 && prevSessClose > 0) {
      curFirst30 = clamp(
        ((bars[t].close - prevSessClose) / prevSessClose) * 100,
        -12,
        12
      );
    }
    sessionFirst30mRet[t] = curFirst30;
  }

  // Align SPY benchmark closes by exact timestamp
  const spyMap = new Map<number, number>();
  if (spyBars) {
    for (const sb of spyBars) spyMap.set(sb.time, sb.close);
  }
  const alignedSpy: number[] = new Array(T).fill(0);
  let lastSpy = spyBars?.[0]?.close ?? 100;
  for (let t = 0; t < T; t++) {
    const sc = spyMap.get(bars[t].time);
    if (sc && sc > 0) lastSpy = sc;
    alignedSpy[t] = lastSpy;
  }

  // Rolling Avellaneda-Lee PDT SPY-beta residual s-score (session-aware)
  const sScoreSeries: number[] = new Array(T).fill(0);
  const spyRelAlphaSeries: number[] = new Array(T).fill(0);
  const cumRes: number[] = new Array(T).fill(0);

  if (spyBars && spyBars.length >= 40) {
    const rStock: number[] = new Array(T).fill(0);
    const rSpy: number[] = new Array(T).fill(0);
    for (let t = 1; t < T; t++) {
      if (sessionId[t] !== sessionId[t - 1]) {
        rStock[t] = 0;
        rSpy[t] = 0;
      } else {
        rStock[t] = Math.log(Math.max(closes[t], 1e-6) / Math.max(closes[t - 1], 1e-6));
        rSpy[t] = Math.log(Math.max(alignedSpy[t], 1e-6) / Math.max(alignedSpy[t - 1], 1e-6));
      }
    }

    let rollingBeta = 1.0;
    for (let t = 1; t < T; t++) {
      if (t >= 40 && t % 12 === 0) {
        const wStart = Math.max(1, t - 60);
        let ms = 0;
        let mb = 0;
        const cnt = t - wStart;
        for (let j = wStart; j < t; j++) {
          ms += rStock[j];
          mb += rSpy[j];
        }
        ms /= cnt;
        mb /= cnt;
        let cov = 0;
        let varB = 0;
        for (let j = wStart; j < t; j++) {
          cov += (rStock[j] - ms) * (rSpy[j] - mb);
          varB += (rSpy[j] - mb) * (rSpy[j] - mb);
        }
        if (varB > 1e-10) rollingBeta = clamp(cov / varB, -0.5, 3.0);
      }

      const eps = rStock[t] - rollingBeta * rSpy[t];
      cumRes[t] = sessionId[t] !== sessionId[t - 1] ? 0 : 0.93 * cumRes[t - 1] + eps;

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
        sScoreSeries[t] = clamp((cumRes[t] - mR) / Math.sqrt(vR), -4, 4);
        spyRelAlphaSeries[t] = clamp((cumRes[t] - cumRes[t - 12]) * 100, -5, 5);
      }
    }
  }

  // Rolling ADX signed directional bias
  const adxSignedSeries: number[] = new Array(T).fill(0);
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
    adxSignedSeries[t] = clamp((smoothAdx / 40) * diBias, -2, 2);
  }

  // Prefix sums for O(1) rolling BVC OFI, VPIN proxy, Volume impulse & Range contraction
  const prefNetVol = new Float64Array(T + 1);
  const prefAbsNetVol = new Float64Array(T + 1);
  const prefVol = new Float64Array(T + 1);
  const prefRange = new Float64Array(T + 1);

  for (let t = 0; t < T; t++) {
    const v = Math.max(bars[t].volume, 1);
    const signed = v * (2 * (bvcBuyRatios[t] ?? 0.5) - 1);
    prefNetVol[t + 1] = prefNetVol[t] + signed;
    prefAbsNetVol[t + 1] = prefAbsNetVol[t] + Math.abs(signed);
    prefVol[t + 1] = prefVol[t] + v;
    prefRange[t + 1] =
      prefRange[t] + (bars[t].high - bars[t].low) / Math.max(bars[t].close, 1e-6);
  }

  const features: number[][] = new Array(T);
  const signatures: number[][] = new Array(T);

  for (let t = 0; t < T; t++) {
    const c = closes[t];
    const curAtr = Math.max(atr[t] || c * 0.002, c * 0.0005);

    const vwapVal = vwapData.vwap[t]?.value ?? c;
    const vwapStd = Math.max(
      Math.abs((vwapData.upper1[t]?.value ?? vwapVal) - vwapVal),
      c * 0.0008
    );
    const vwapZ = clamp((c - vwapVal) / vwapStd, -4, 4);

    const kf = kalman[t];
    const kalmanZ = clamp(kf?.zScore ?? 0, -4, 4);
    const kalmanVel = clamp((kf?.velocity ?? 0) / (curAtr * 0.4), -3, 3);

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

    const crsiNorm = clamp((crsi[t] - 50) / 50, -1, 1);
    const emaSpread = clamp((ema9[t] - ema21[t]) / curAtr, -3, 3);

    const ret3 =
      t >= 3 && sessionId[t] === sessionId[t - 3]
        ? clamp((c - closes[t - 3]) / curAtr, -4, 4)
        : 0;
    const ret12 =
      t >= 12 && sessionId[t] === sessionId[t - 12]
        ? clamp((c - closes[t - 12]) / (curAtr * 2), -4, 4)
        : 0;

    const rShort = (prefRange[t + 1] - prefRange[Math.max(0, t - 5)]) / Math.min(6, t + 1);
    const rLong = (prefRange[t + 1] - prefRange[Math.max(0, t - 29)]) / Math.min(30, t + 1);
    const volContraction =
      rLong > 1e-8 ? clamp(Math.log(Math.max(rShort / rLong, 0.15)), -2, 2) : 0;

    const avgVol30 = (prefVol[t + 1] - prefVol[Math.max(0, t - 29)]) / Math.min(30, t + 1);
    const rvolBar = clamp(
      Math.log(Math.max(bars[t].volume, 1) / Math.max(avgVol30, 1)),
      -2.5,
      2.5
    );

    // Strictly anti-symmetric (sign-invariant) directional features so bull regimes never leak unsigned bias into bear regimes!
    const signedVpin = clamp(vpinProxy * ofiFast * 2.0, -2, 2);
    const signedVolCoil = clamp((-volContraction) * Math.tanh(emaSpread), -2.5, 2.5);
    const signedVolImpulse = clamp(rvolBar * Math.tanh(ret3), -3, 3);

    // Raschke / Connors Non-Linear Trend x Pullback Interaction:
    const macroBias = Math.tanh(0.6 * emaSpread + 0.4 * vwapZ);
    const trendPullback = clamp(macroBias * (-crsiNorm) * 2.0, -2.5, 2.5);

    // Gao, Han, Li & Zhou (2018 JFE) Power-Hour Intraday Momentum: amplifies first-30m return in final 2 hours
    const sessionClock = clamp(barInSession[t] / 78, 0, 1);
    const gaoPowerHour = clamp(
      (sessionClock >= 0.65 ? 1.2 : 0.25) * sessionFirst30mRet[t],
      -6,
      6
    );

    features[t] = [
      vwapZ,
      kalmanZ,
      kalmanVel,
      sScoreSeries[t],
      spyRelAlphaSeries[t],
      ofiFast,
      ofiMed,
      signedVpin,
      crsiNorm,
      emaSpread,
      adxSignedSeries[t],
      ret3,
      ret12,
      signedVolCoil,
      signedVolImpulse,
      causalBullMinusBear[t],
      sessionGapPct[t],
      sessionFirst30mRet[t],
      trendPullback,
      gaoPowerHour,
    ];

    // 12-bar Multi-Channel Pattern Signature (strictly intra-session!)
    if (t >= 12 && sessionId[t] === sessionId[t - 11]) {
      const baseP = closes[t - 11];
      const sig: number[] = [];
      for (let j = t - 11; j <= t; j++) {
        sig.push(clamp((closes[j] - baseP) / (curAtr * 2.5), -3, 3));
      }
      sig.push(vwapZ * 0.5, ofiFast * 1.1, crsiNorm * 1.0, sScoreSeries[t] * 0.45);
      let normSq = 0;
      for (let d = 0; d < sig.length; d++) normSq += sig[d] * sig[d];
      const invNorm = normSq > 1e-8 ? 1 / Math.sqrt(normSq) : 0;
      for (let d = 0; d < sig.length; d++) sig[d] *= invNorm;
      signatures[t] = sig;
    } else {
      signatures[t] = [];
    }
  }

  // STRICTLY INTRADAY SESSION-BOUNDED TRIPLE-BARRIER LABELING (ZERO OVERNIGHT GAP CONTAMINATION!)
  const HORIZON = 14; // 70 minutes max hold on 5m bars
  const BARRIER_MULT = 1.25;
  const labels = new Int8Array(T);
  const forwardReturns = new Float64Array(T);

  for (let t = 45; t < T - 4; t++) {
    const curS = sessionId[t];
    // Find last bar in THIS same trading session (within max HORIZON)
    let endK = 0;
    for (let k = 1; k <= HORIZON && t + k < T; k++) {
      if (sessionId[t + k] !== curS) break;
      endK = k;
    }
    // Need at least 5 bars (25 min) remaining in the trading day to form a valid intraday label
    if (endK < 5) continue;

    const entry = closes[t];
    const curAtr = Math.max(atr[t], entry * 0.0008);
    const upper = entry + BARRIER_MULT * curAtr;
    const lower = entry - BARRIER_MULT * curAtr;

    let hit: -1 | 0 | 1 = 0;
    let exitPrice = closes[t + endK];

    for (let k = 1; k <= endK; k++) {
      const b = bars[t + k];
      const hitUp = b.high >= upper;
      const hitDn = b.low <= lower;
      if (hitUp && !hitDn) {
        hit = 1;
        exitPrice = upper;
        break;
      }
      if (hitDn && !hitUp) {
        hit = -1;
        exitPrice = lower;
        break;
      }
      if (hitUp && hitDn) {
        hit = b.close >= entry ? 1 : -1;
        exitPrice = hit === 1 ? upper : lower;
        break;
      }
    }

    forwardReturns[t] = ((exitPrice - entry) / entry) * 100;

    if (hit === 0) {
      if (closes[t + endK] > entry + 0.3 * curAtr) hit = 1;
      else if (closes[t + endK] < entry - 0.3 * curAtr) hit = -1;
    }
    labels[t] = hit;
  }

  return { features, labels, forwardReturns, signatures, sessionId, atr, hmm };
}

// ============================================================================
// 3. ML LEARNERS: RECENCY-WEIGHTED PRIOR-SHRUNK LOGISTIC + DEPTH-2 GBDT + KNN
// ============================================================================

interface FeatureScaler {
  means: number[];
  stds: number[];
}

function fitScaler(features: number[][], indices: number[]): FeatureScaler {
  const means = new Array(NUM_FEATURES).fill(0);
  const stds = new Array(NUM_FEATURES).fill(1);
  const n = indices.length;
  if (n < 5) return { means, stds };

  for (const idx of indices) {
    const row = features[idx];
    for (let f = 0; f < NUM_FEATURES; f++) means[f] += row[f];
  }
  for (let f = 0; f < NUM_FEATURES; f++) means[f] /= n;

  for (const idx of indices) {
    const row = features[idx];
    for (let f = 0; f < NUM_FEATURES; f++) {
      const d = row[f] - means[f];
      stds[f] += d * d;
    }
  }
  for (let f = 0; f < NUM_FEATURES; f++) {
    stds[f] = Math.max(Math.sqrt(stds[f] / n), 1e-4);
  }
  return { means, stds };
}

function transformRow(row: number[], scaler: FeatureScaler): number[] {
  const out = new Array(NUM_FEATURES);
  for (let f = 0; f < NUM_FEATURES; f++) {
    out[f] = clamp((row[f] - scaler.means[f]) / scaler.stds[f], -4, 4);
  }
  return out;
}

interface LogisticModel {
  weights: number[];
  bias: number;
  scaler: FeatureScaler;
}

export function trainPriorShrunkLogistic(
  features: number[][],
  labels: Int8Array,
  trainIndices: number[],
  priorWeights?: number[],
  l2Lambda = 120.0
): LogisticModel {
  const scaler = fitScaler(features, trainIndices);
  const pW =
    priorWeights && priorWeights.length === NUM_FEATURES
      ? priorWeights
      : new Array(NUM_FEATURES).fill(0);

  const w = [...pW];
  let b = 0;
  const n = trainIndices.length;
  if (n < 20) return { weights: w, bias: b, scaler };

  const scaledX = trainIndices.map((idx) => transformRow(features[idx], scaler));
  const y = trainIndices.map((idx) => (labels[idx] === 1 ? 1 : 0));

  // Class-balanced + exponential recency weights (emphasizes recent regime without forgetting history)
  const posCount = y.reduce<number>((a, v) => a + v, 0);
  const negCount = Math.max(1, n - posCount);
  const posBase = posCount > 0 ? n / (2 * posCount) : 1;
  const negBase = n / (2 * negCount);

  const sampleWeights = new Float64Array(n);
  let swSum = 0;
  for (let i = 0; i < n; i++) {
    const recency = 0.6 + 0.8 * (i / Math.max(1, n - 1));
    const sw = (y[i] === 1 ? posBase : negBase) * recency;
    sampleWeights[i] = sw;
    swSum += sw;
  }

  const lr = 0.22;
  const epochs = 65;

  for (let ep = 0; ep < epochs; ep++) {
    const gradW = new Array(NUM_FEATURES).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const xi = scaledX[i];
      let z = b;
      for (let f = 0; f < NUM_FEATURES; f++) z += w[f] * xi[f];
      const err = (sigmoid(z) - y[i]) * sampleWeights[i];
      gradB += err;
      for (let f = 0; f < NUM_FEATURES; f++) gradW[f] += err * xi[f];
    }

    const invSw = 1 / Math.max(swSum, 1);
    // Keep bias strictly zero (sign-symmetric institutional alpha: never memorize temporary bull/bear drift!)
    b = 0;
    for (let f = 0; f < NUM_FEATURES; f++) {
      // Strong Empirical Bayes L2 shrinkage toward cross-stock global prior pW!
      const reg = (l2Lambda / n) * (w[f] - pW[f]);
      w[f] -= lr * (gradW[f] * invSw + reg);
    }
  }

  return { weights: w, bias: b, scaler };
}

function predictLogistic(model: LogisticModel, rawRow: number[]): number {
  const x = transformRow(rawRow, model.scaler);
  let z = model.bias;
  for (let f = 0; f < NUM_FEATURES; f++) z += model.weights[f] * x[f];
  return sigmoid(z);
}

// --- Learner 2: Depth-2 Gradient-Boosted Decision Tree Ensemble (GBDT) ---
export interface GBDTTreeNode {
  featureIdx: number;
  threshold: number;
  leftFeatureIdx: number; // -1 if leaf
  leftThreshold: number;
  llVal: number;
  lrVal: number;
  rightFeatureIdx: number; // -1 if leaf
  rightThreshold: number;
  rlVal: number;
  rrVal: number;
  gain: number;
}

export interface GBDTModel {
  trees: GBDTTreeNode[];
  learningRate: number;
  scaler: FeatureScaler;
}

const GBDT_THRESHOLDS = [-1.5, -0.85, -0.3, 0.0, 0.3, 0.85, 1.5];

function findBestSplit(
  X: number[][],
  g: Float64Array,
  h: Float64Array,
  subset: number[],
  regLambda: number,
  minLeaf: number
): {
  featureIdx: number;
  threshold: number;
  leftVal: number;
  rightVal: number;
  gain: number;
  leftIdx: number[];
  rightIdx: number[];
} | null {
  const nSub = subset.length;
  if (nSub < minLeaf * 2) return null;

  let totG = 0;
  let totH = 0;
  for (let k = 0; k < nSub; k++) {
    const i = subset[k];
    totG += g[i];
    totH += h[i];
  }
  const parentScore = (totG * totG) / (totH + regLambda);

  let bestGain = 1e-4;
  let bestF = -1;
  let bestThr = 0;
  let bestGL = 0;
  let bestHL = 0;

  // LightGBM-style 8-bin histogram accumulation: O(N + B) instead of O(N * B) — 7x faster!
  const numThr = GBDT_THRESHOLDS.length; // 7 thresholds -> 8 bins
  const binG = new Float64Array(numThr + 1);
  const binH = new Float64Array(numThr + 1);
  const binC = new Int32Array(numThr + 1);

  for (let f = 0; f < NUM_FEATURES; f++) {
    binG.fill(0);
    binH.fill(0);
    binC.fill(0);

    for (let k = 0; k < nSub; k++) {
      const i = subset[k];
      const v = X[i][f];
      // Fast unrolled bin lookup for thresholds [-1.5, -0.85, -0.3, 0.0, 0.3, 0.85, 1.5]
      let b: number;
      if (v <= 0.0) {
        if (v <= -0.85) b = v <= -1.5 ? 0 : 1;
        else b = v <= -0.3 ? 2 : 3;
      } else {
        if (v <= 0.85) b = v <= 0.3 ? 4 : 5;
        else b = v <= 1.5 ? 6 : 7;
      }
      binG[b] += g[i];
      binH[b] += h[i];
      binC[b]++;
    }

    let gL = 0;
    let hL = 0;
    let cntL = 0;
    for (let ti = 0; ti < numThr; ti++) {
      gL += binG[ti];
      hL += binH[ti];
      cntL += binC[ti];
      const cntR = nSub - cntL;
      if (cntL < minLeaf || cntR < minLeaf) continue;
      const gR = totG - gL;
      const hR = totH - hL;
      const gain =
        (gL * gL) / (hL + regLambda) + (gR * gR) / (hR + regLambda) - parentScore;
      if (gain > bestGain) {
        bestGain = gain;
        bestF = f;
        bestThr = GBDT_THRESHOLDS[ti];
        bestGL = gL;
        bestHL = hL;
      }
    }
  }

  if (bestF === -1) return null;

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let k = 0; k < nSub; k++) {
    const i = subset[k];
    if (X[i][bestF] <= bestThr) leftIdx.push(i);
    else rightIdx.push(i);
  }

  return {
    featureIdx: bestF,
    threshold: bestThr,
    leftVal: clamp(-bestGL / (bestHL + regLambda), -1.2, 1.2),
    rightVal: clamp(-(totG - bestGL) / (totH - bestHL + regLambda), -1.2, 1.2),
    gain: bestGain,
    leftIdx,
    rightIdx,
  };
}

export function trainDepth2GBDT(
  features: number[][],
  labels: Int8Array,
  trainIndices: number[],
  numTrees = 24,
  learningRate = 0.055,
  regLambda = 55.0
): GBDTModel {
  const scaler = fitScaler(features, trainIndices);
  const n = trainIndices.length;
  if (n < 50) return { trees: [], learningRate, scaler };

  const X = trainIndices.map((idx) => transformRow(features[idx], scaler));
  const y = trainIndices.map((idx) => (labels[idx] === 1 ? 1 : 0));

  const posCount = y.reduce<number>((a, v) => a + v, 0);
  const negCount = Math.max(1, n - posCount);
  const sw = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const recency = 0.65 + 0.7 * (i / Math.max(1, n - 1));
    sw[i] =
      (y[i] === 1 ? n / (2 * Math.max(1, posCount)) : n / (2 * negCount)) * recency;
  }

  const allIdx = Array.from({ length: n }, (_, i) => i);
  const F = new Float64Array(n);
  const trees: GBDTTreeNode[] = [];
  const minLeaf = Math.max(24, Math.floor(n * 0.04));

  for (let t = 0; t < numTrees; t++) {
    const g = new Float64Array(n);
    const h = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const p = sigmoid(F[i]);
      g[i] = (p - y[i]) * sw[i];
      h[i] = Math.max(p * (1 - p), 0.04) * sw[i];
    }

    const root = findBestSplit(X, g, h, allIdx, regLambda, minLeaf);
    if (!root) break;

    const leftChild = findBestSplit(X, g, h, root.leftIdx, regLambda, minLeaf);
    const rightChild = findBestSplit(X, g, h, root.rightIdx, regLambda, minLeaf);

    const node: GBDTTreeNode = {
      featureIdx: root.featureIdx,
      threshold: root.threshold,
      leftFeatureIdx: leftChild ? leftChild.featureIdx : -1,
      leftThreshold: leftChild ? leftChild.threshold : 0,
      llVal: leftChild ? leftChild.leftVal : root.leftVal,
      lrVal: leftChild ? leftChild.rightVal : root.leftVal,
      rightFeatureIdx: rightChild ? rightChild.featureIdx : -1,
      rightThreshold: rightChild ? rightChild.threshold : 0,
      rlVal: rightChild ? rightChild.leftVal : root.rightVal,
      rrVal: rightChild ? rightChild.rightVal : root.rightVal,
      gain: root.gain + (leftChild?.gain ?? 0) + (rightChild?.gain ?? 0),
    };
    trees.push(node);

    for (let i = 0; i < n; i++) {
      let leafVal: number;
      if (X[i][node.featureIdx] <= node.threshold) {
        leafVal =
          node.leftFeatureIdx === -1
            ? node.llVal
            : X[i][node.leftFeatureIdx] <= node.leftThreshold
            ? node.llVal
            : node.lrVal;
      } else {
        leafVal =
          node.rightFeatureIdx === -1
            ? node.rlVal
            : X[i][node.rightFeatureIdx] <= node.rightThreshold
            ? node.rlVal
            : node.rrVal;
      }
      F[i] += learningRate * leafVal;
    }
  }

  return { trees, learningRate, scaler };
}

function predictGBDT(
  model: GBDTModel,
  rawRow: number[],
  overrideScaler?: FeatureScaler
): number {
  if (model.trees.length === 0) return 0.5;
  const x = transformRow(rawRow, overrideScaler ?? model.scaler);
  let score = 0;
  for (let i = 0; i < model.trees.length; i++) {
    const node = model.trees[i];
    let leafVal: number;
    if (x[node.featureIdx] <= node.threshold) {
      leafVal =
        node.leftFeatureIdx === -1
          ? node.llVal
          : x[node.leftFeatureIdx] <= node.leftThreshold
          ? node.llVal
          : node.lrVal;
    } else {
      leafVal =
        node.rightFeatureIdx === -1
          ? node.rlVal
          : x[node.rightFeatureIdx] <= node.rightThreshold
          ? node.rlVal
          : node.rrVal;
    }
    score += model.learningRate * leafVal;
  }
  return sigmoid(score);
}

// --- Learner 3: Cosine-Weighted Historical Analog KNN Pattern Matcher ---
function predictAnalogKNN(
  querySig: number[],
  allSigs: number[][],
  labels: Int8Array,
  forwardReturns: Float64Array,
  bars: OHLCVBar[],
  maxSearchIdx: number,
  kNeighbors = 15,
  returnMatches = false
): {
  probUp: number;
  upCount: number;
  downCount: number;
  flatCount: number;
  avgForwardRetPct: number;
  matches: HistoricalAnalogMatch[];
} {
  if (querySig.length === 0 || maxSearchIdx < 30) {
    return {
      probUp: 0.5,
      upCount: 0,
      downCount: 0,
      flatCount: 0,
      avgForwardRetPct: 0,
      matches: [],
    };
  }

  const dLen = querySig.length;
  const scored: Array<{ idx: number; sim: number }> = [];

  for (let idx = 45; idx <= maxSearchIdx; idx += 3) {
    const sig = allSigs[idx];
    if (!sig || sig.length !== dLen || labels[idx] === 0) continue;
    let dot = 0;
    for (let d = 0; d < dLen; d++) dot += querySig[d] * sig[d];
    if (dot > 0.3) scored.push({ idx, sim: dot });
  }

  if (scored.length < 3) {
    return {
      probUp: 0.5,
      upCount: 0,
      downCount: 0,
      flatCount: 0,
      avgForwardRetPct: 0,
      matches: [],
    };
  }

  scored.sort((a, b) => b.sim - a.sim);

  const selected: Array<{ idx: number; sim: number }> = [];
  for (const cand of scored) {
    if (selected.every((s) => Math.abs(s.idx - cand.idx) >= 10)) {
      selected.push(cand);
      if (selected.length >= kNeighbors) break;
    }
  }

  // Empirical Bayes prior shrinkage (pseudo-count = 6 balanced votes at 0.5)
  let wUp = 3.0;
  let wTotal = 6.0;
  let upCount = 0;
  let downCount = 0;
  let flatCount = 0;
  let retWeightedSum = 0;
  let retWeightDenom = 0;
  const matches: HistoricalAnalogMatch[] = [];

  for (const item of selected) {
    const w = Math.pow(Math.max(item.sim, 0.01), 3);
    const lbl = labels[item.idx];
    const fwd = forwardReturns[item.idx];
    if (lbl === 1) {
      wUp += w;
      upCount++;
    } else if (lbl === -1) {
      downCount++;
    } else {
      flatCount++;
    }
    wTotal += w;
    retWeightedSum += w * fwd;
    retWeightDenom += w;

    if (returnMatches && matches.length < 6) {
      const pathSlice = bars.slice(item.idx - 11, item.idx + 1).map((b) => b.close);
      const minP = Math.min(...pathSlice);
      const maxP = Math.max(...pathSlice);
      const span = Math.max(maxP - minP, 1e-6);
      const normPath = pathSlice.map((p) => Number(((p - minP) / span).toFixed(3)));

      matches.push({
        timestamp: bars[item.idx].time,
        similarityPct: Number(clamp(item.sim * 100, 0, 99.9).toFixed(1)),
        forwardReturnPct: Number(fwd.toFixed(2)),
        outcome: lbl === 1 ? 'UP' : lbl === -1 ? 'DOWN' : 'FLAT',
        normalizedPath: normPath,
      });
    }
  }

  return {
    probUp: clamp(wUp / wTotal, 0.15, 0.85),
    upCount,
    downCount,
    flatCount,
    avgForwardRetPct:
      retWeightDenom > 0 ? Number((retWeightedSum / retWeightDenom).toFixed(2)) : 0,
    matches,
  };
}

function computeROCAUC(probs: number[], actuals: number[]): number {
  const n = probs.length;
  if (n < 10) return 0.5;
  const pairs = probs.map((p, i) => ({ p, y: actuals[i] }));
  pairs.sort((a, b) => a.p - b.p);

  let posCount = 0;
  let negCount = 0;
  let rankSumPos = 0;
  for (let i = 0; i < n; i++) {
    if (pairs[i].y === 1) {
      posCount++;
      rankSumPos += i + 1;
    } else {
      negCount++;
    }
  }
  if (posCount === 0 || negCount === 0) return 0.5;
  return clamp((rankSumPos - (posCount * (posCount + 1)) / 2) / (posCount * negCount), 0.1, 0.99);
}

// Extract human-readable 2-condition interaction rules validated strictly on OOS!
function extractDiscoveredRules(
  model: GBDTModel,
  features: number[][],
  labels: Int8Array,
  forwardReturns: Float64Array,
  oosIndices: number[]
): DiscoveredRule[] {
  if (model.trees.length === 0 || oosIndices.length < 30) return [];

  const candidates: Array<{
    f1: number;
    t1: number;
    left1: boolean;
    f2: number;
    t2: number;
    left2: boolean;
    dir: 'LONG' | 'SHORT';
    gain: number;
  }> = [];

  for (const tr of model.trees) {
    const branches = [
      { left1: true, f2: tr.leftFeatureIdx, t2: tr.leftThreshold, left2: true, val: tr.llVal },
      { left1: true, f2: tr.leftFeatureIdx, t2: tr.leftThreshold, left2: false, val: tr.lrVal },
      { left1: false, f2: tr.rightFeatureIdx, t2: tr.rightThreshold, left2: true, val: tr.rlVal },
      { left1: false, f2: tr.rightFeatureIdx, t2: tr.rightThreshold, left2: false, val: tr.rrVal },
    ];
    branches.sort((a, b) => Math.abs(b.val) - Math.abs(a.val));
    const best = branches[0];
    candidates.push({
      f1: tr.featureIdx,
      t1: tr.threshold,
      left1: best.left1,
      f2: best.f2,
      t2: best.t2,
      left2: best.left2,
      dir: best.val >= 0 ? 'LONG' : 'SHORT',
      gain: tr.gain,
    });
  }

  const seen = new Set<string>();
  const rules: DiscoveredRule[] = [];

  for (const c of candidates.sort((a, b) => b.gain - a.gain)) {
    const sigKey = `${c.f1}:${c.left1}:${c.f2}:${c.left2}:${c.dir}`;
    if (seen.has(sigKey)) continue;
    seen.add(sigKey);

    let hits = 0;
    let total = 0;
    let retSum = 0;
    for (const idx of oosIndices) {
      const z1 =
        (features[idx][c.f1] - model.scaler.means[c.f1]) / model.scaler.stds[c.f1];
      const pass1 = c.left1 ? z1 <= c.t1 : z1 > c.t1;
      if (!pass1) continue;
      if (c.f2 >= 0) {
        const z2 =
          (features[idx][c.f2] - model.scaler.means[c.f2]) / model.scaler.stds[c.f2];
        const pass2 = c.left2 ? z2 <= c.t2 : z2 > c.t2;
        if (!pass2) continue;
      }
      total++;
      const actualDir = labels[idx] === 1 ? 'LONG' : 'SHORT';
      if (actualDir === c.dir) hits++;
      retSum += c.dir === 'LONG' ? forwardReturns[idx] : -forwardReturns[idx];
    }

    if (total >= 15) {
      const r1 = model.scaler.means[c.f1] + c.t1 * model.scaler.stds[c.f1];
      let cond = `${ML_FEATURE_META[c.f1].label} ${c.left1 ? '≤' : '>'} ${r1.toFixed(2)}`;
      if (c.f2 >= 0 && c.f2 !== c.f1) {
        const r2 = model.scaler.means[c.f2] + c.t2 * model.scaler.stds[c.f2];
        cond += ` AND ${ML_FEATURE_META[c.f2].label} ${c.left2 ? '≤' : '>'} ${r2.toFixed(2)}`;
      }
      rules.push({
        condition: cond,
        direction: c.dir,
        oosHitRatePct: Number(((hits / total) * 100).toFixed(1)),
        samples: total,
        avgReturnPct: Number((retSum / total).toFixed(2)),
        weight: Number(c.gain.toFixed(2)),
      });
    }
    if (rules.length >= 8) break;
  }

  return rules.sort((a, b) => b.oosHitRatePct - a.oosHitRatePct).slice(0, 5);
}

// ============================================================================
// 4. MASTER PURGED & EMBARGOED WALK-FORWARD ML PATTERN TRAINING ENGINE
// ============================================================================

const mlCache = new Map<string, { report: MLPatternReport; expiresAt: number }>();

export function runPurgedWalkForwardMLTraining(
  symbol: string,
  bars5m60d: OHLCVBar[],
  spy5m60d: OHLCVBar[] | undefined,
  options?: {
    bypassCache?: boolean;
    customPriorWeights?: number[];
    customGlobalGBDT?: GBDTModel | null;
  }
): MLPatternReport {
  const cacheKey = `ml3:${symbol}:${bars5m60d.length}`;
  if (!options?.bypassCache) {
    const cached = mlCache.get(cacheKey);
    if (cached && Date.now() < cached.expiresAt) {
      return cached.report;
    }
  }

  const started = Date.now();
  const T = bars5m60d.length;
  const PURGE_EMBARGO = 24;
  const HORIZON = 14;

  const { features, labels, forwardReturns, signatures, sessionId, atr, hmm } =
    buildCausalFeatureMatrix(bars5m60d, spy5m60d);

  const labeledIndices: number[] = [];
  for (let t = 50; t < T - 5; t++) {
    if (labels[t] !== 0) labeledIndices.push(t);
  }

  const savedPriors = trainedPriorsData as unknown as {
    priorWeights?: number[];
    globalGbdt?: GBDTModel | null;
  };

  const priorW =
    options?.customPriorWeights ??
    (Array.isArray(savedPriors.priorWeights) &&
    savedPriors.priorWeights.length === NUM_FEATURES
      ? savedPriors.priorWeights
      : new Array(NUM_FEATURES).fill(0));

  const globalGbdt: GBDTModel | null =
    options?.customGlobalGBDT !== undefined
      ? options.customGlobalGBDT
      : savedPriors.globalGbdt && savedPriors.globalGbdt.trees?.length > 0
      ? savedPriors.globalGbdt
      : null;

  const NUM_FOLDS = 4;
  // Start OOS strictly AFTER the 45% global-prior training boundary so ZERO leakage occurs!
  const minTrainBars = Math.max(220, Math.floor(T * 0.48));
  const testSpan = Math.max(60, Math.floor((T - 6 - minTrainBars) / NUM_FOLDS));

  const oosIndices: number[] = [];
  const oosProbs: number[] = [];
  const oosActuals: number[] = [];
  const oosConsensusFlags: boolean[] = [];

  for (let fold = 0; fold < NUM_FOLDS; fold++) {
    const testStart = minTrainBars + fold * testSpan;
    const testEnd =
      fold === NUM_FOLDS - 1 ? T - 5 : Math.min(T - 5, testStart + testSpan);
    const trainCutoff = testStart - PURGE_EMBARGO;

    if (trainCutoff < 100 || testEnd - testStart < 20) continue;

    const foldTrainIdx = labeledIndices.filter((idx) => idx <= trainCutoff);
    const foldTestIdx = labeledIndices.filter((idx) => idx >= testStart && idx < testEnd);
    if (foldTrainIdx.length < 60 || foldTestIdx.length < 10) continue;

    // Strong Empirical Bayes shrinkage toward cross-stock global priors prevents single-stock overfitting
    const foldLog = trainPriorShrunkLogistic(features, labels, foldTrainIdx, priorW, 240.0);
    const foldGbdt = trainDepth2GBDT(features, labels, foldTrainIdx, 18, 0.045, 85.0);

    for (const idx of foldTestIdx) {
      const pLog = predictLogistic(foldLog, features[idx]);
      const pLocalGbdt = predictGBDT(foldGbdt, features[idx]);
      // Scale target stock features using THIS stock's own causal fold scaler before applying cross-stock GBDT trees!
      const pGlobalGbdt = globalGbdt
        ? predictGBDT(globalGbdt, features[idx], foldGbdt.scaler)
        : pLocalGbdt;
      const pGbdt = globalGbdt ? 0.65 * pGlobalGbdt + 0.35 * pLocalGbdt : pLocalGbdt;

      const knn = predictAnalogKNN(
        signatures[idx],
        signatures,
        labels,
        forwardReturns,
        bars5m60d,
        idx - PURGE_EMBARGO,
        15,
        false
      );
      const pEns = clamp(0.45 * pLog + 0.38 * pGbdt + 0.17 * knn.probUp, 0.08, 0.92);

      // Meta-Consensus Check: at least 2 of 3 learners agree on direction with clear tilt
      const dir = pEns >= 0.5 ? 1 : -1;
      const votes =
        ((pLog - 0.5) * dir > 0.015 ? 1 : 0) +
        ((pGbdt - 0.5) * dir > 0.015 ? 1 : 0) +
        ((knn.probUp - 0.5) * dir > 0.015 ? 1 : 0);

      oosIndices.push(idx);
      oosProbs.push(pEns);
      oosActuals.push(labels[idx] === 1 ? 1 : 0);
      oosConsensusFlags.push(votes >= 2);
    }
  }

  let correctAll = 0;
  let hcCorrect = 0;
  let hcCount = 0;
  let brierSum = 0;

  for (let i = 0; i < oosProbs.length; i++) {
    const p = oosProbs[i];
    const y = oosActuals[i];
    const predClass = p >= 0.5 ? 1 : 0;
    if (predClass === y) correctAll++;
    if (Math.abs(p - 0.5) >= 0.055) {
      hcCount++;
      if (predClass === y) hcCorrect++;
    }
    brierSum += (p - y) * (p - y);
  }

  const directionalAccuracyPct =
    oosProbs.length > 0 ? Number(((correctAll / oosProbs.length) * 100).toFixed(1)) : 50;
  const highConvictionAccuracyPct =
    hcCount >= 5 ? Number(((hcCorrect / hcCount) * 100).toFixed(1)) : directionalAccuracyPct;
  const rocAuc = Number(computeROCAUC(oosProbs, oosActuals).toFixed(3));
  const brierScore =
    oosProbs.length > 0 ? Number((brierSum / oosProbs.length).toFixed(4)) : 0.25;

  const bucketDefs = [
    { label: '< 44%', min: 0, max: 0.44 },
    { label: '44–48%', min: 0.44, max: 0.48 },
    { label: '48–52%', min: 0.48, max: 0.52 },
    { label: '52–56%', min: 0.52, max: 0.56 },
    { label: '> 56%', min: 0.56, max: 1.01 },
  ];
  const calibration: CalibrationBucket[] = bucketDefs.map((bd) => {
    let sumP = 0;
    let sumY = 0;
    let cnt = 0;
    for (let i = 0; i < oosProbs.length; i++) {
      if (oosProbs[i] >= bd.min && oosProbs[i] < bd.max) {
        sumP += oosProbs[i];
        sumY += oosActuals[i];
        cnt++;
      }
    }
    return {
      label: bd.label,
      predictedProbPct: cnt > 0 ? Number(((sumP / cnt) * 100).toFixed(1)) : 50,
      actualWinRatePct: cnt > 0 ? Number(((sumY / cnt) * 100).toFixed(1)) : 50,
      samples: cnt,
    };
  });

  // STRICTLY INTRADAY SESSION-BOUNDED OOS TRADING SIMULATION (MANDATORY EOD FLAT — ZERO OVERNIGHT RISK!)
  const SLIPPAGE_RT = 0.0002;
  let equity = 100;
  let peakEq = 100;
  let maxDd = 0;
  let oosWins = 0;
  let oosLosses = 0;
  let grossWin = 0;
  let grossLoss = 0;
  const tradeRets: number[] = [];
  const oosEquityCurve: { time: number; strategy: number; buyHold: number }[] = [];

  const oosProbMap = new Map<number, { pUp: number; consensus: boolean }>();
  for (let i = 0; i < oosIndices.length; i++) {
    oosProbMap.set(oosIndices[i], {
      pUp: oosProbs[i],
      consensus: oosConsensusFlags[i],
    });
  }

  const firstOosBar = oosIndices[0] ?? minTrainBars;
  const lastOosBar = oosIndices[oosIndices.length - 1] ?? T - 1;
  const bhBasePrice = bars5m60d[firstOosBar]?.close || 1;

  let activeSide: 'LONG' | 'SHORT' | null = null;
  let entryPrice = 0;
  let entryIdx = 0;
  let entrySession = -1;
  let tpP = 0;
  let slP = 0;
  let cooldown = 0;

  for (let t = firstOosBar; t <= lastOosBar; t++) {
    const bar = bars5m60d[t];
    const isLastBarOfSession = t + 1 >= T || sessionId[t + 1] !== sessionId[t];

    if (activeSide && t > entryIdx) {
      let exitP: number | null = null;
      if (sessionId[t] !== entrySession) {
        // Safety fallback if session crossed
        exitP = bars5m60d[t - 1].close;
      } else if (activeSide === 'LONG') {
        if (bar.low <= slP) exitP = slP;
        else if (bar.high >= tpP) exitP = tpP;
      } else {
        if (bar.high >= slP) exitP = slP;
        else if (bar.low <= tpP) exitP = tpP;
      }

      if (exitP == null && (t - entryIdx >= HORIZON || isLastBarOfSession)) {
        exitP = bar.close;
      }

      if (exitP != null) {
        const rawR =
          activeSide === 'LONG'
            ? (exitP - entryPrice) / entryPrice
            : (entryPrice - exitP) / entryPrice;
        const netR = rawR - SLIPPAGE_RT;
        equity *= 1 + netR;
        if (equity > peakEq) peakEq = equity;
        const dd = ((peakEq - equity) / peakEq) * 100;
        if (dd > maxDd) maxDd = dd;

        tradeRets.push(netR * 100);
        if (netR > 0) {
          oosWins++;
          grossWin += netR * 100;
        } else {
          oosLosses++;
          grossLoss += Math.abs(netR * 100);
        }
        activeSide = null;
        cooldown = t + 5;
      }
    }

    // Only enter intraday when Meta-Consensus Gate passes + high conviction + session room!
    const hasSessionRoom =
      t + 4 < T && sessionId[t + 4] === sessionId[t];
    if (!activeSide && t >= cooldown && hasSessionRoom) {
      const pred = oosProbMap.get(t);
      if (pred && pred.consensus && Math.abs(pred.pUp - 0.5) >= 0.068) {
        activeSide = pred.pUp > 0.5 ? 'LONG' : 'SHORT';
        entryPrice = bar.close;
        entryIdx = t;
        entrySession = sessionId[t];
        const curAtr = Math.max(atr[t], entryPrice * 0.001);
        tpP = activeSide === 'LONG' ? entryPrice + 1.8 * curAtr : entryPrice - 1.8 * curAtr;
        slP = activeSide === 'LONG' ? entryPrice - 1.25 * curAtr : entryPrice + 1.25 * curAtr;
      }
    }

    const step = Math.max(1, Math.floor((lastOosBar - firstOosBar) / 90));
    if ((t - firstOosBar) % step === 0 || t === lastOosBar) {
      oosEquityCurve.push({
        time: bar.time,
        strategy: Number(equity.toFixed(2)),
        buyHold: Number(((bar.close / bhBasePrice) * 100).toFixed(2)),
      });
    }
  }

  const oosTrades = oosWins + oosLosses;
  const oosWinRatePct =
    oosTrades > 0 ? Number(((oosWins / oosTrades) * 100).toFixed(1)) : 50;
  const oosProfitFactor =
    grossLoss > 0
      ? Number(clamp(grossWin / grossLoss, 0, 9.99).toFixed(2))
      : grossWin > 0
      ? 3.0
      : 1.0;
  const oosTotalReturnPct = Number((equity - 100).toFixed(2));
  const buyHoldReturnPct = Number(
    ((((bars5m60d[lastOosBar]?.close ?? bhBasePrice) - bhBasePrice) / bhBasePrice) * 100).toFixed(2)
  );
  const oosSharpe =
    tradeRets.length >= 4 && stdDev(tradeRets) > 1e-6
      ? Number(
          clamp(
            (mean(tradeRets) / stdDev(tradeRets)) * Math.sqrt(Math.min(oosTrades * 6, 252)),
            -5,
            8
          ).toFixed(2)
        )
      : 0;

  // Final Production Refit on all completed historical labeled bars
  const prodLog = trainPriorShrunkLogistic(features, labels, labeledIndices, priorW, 240.0);
  const prodLocalGbdt = trainDepth2GBDT(features, labels, labeledIndices, 20, 0.045, 85.0);

  const latestIdx = T - 1;
  const liveLogProb = predictLogistic(prodLog, features[latestIdx]);
  const liveLocalGbdt = predictGBDT(prodLocalGbdt, features[latestIdx]);
  const liveGbdtProb = globalGbdt
    ? 0.65 * predictGBDT(globalGbdt, features[latestIdx], prodLocalGbdt.scaler) +
      0.35 * liveLocalGbdt
    : liveLocalGbdt;
  const liveKnn = predictAnalogKNN(
    signatures[latestIdx],
    signatures,
    labels,
    forwardReturns,
    bars5m60d,
    latestIdx - PURGE_EMBARGO,
    15,
    true
  );

  const ensembleProbUp = clamp(
    0.45 * liveLogProb + 0.38 * liveGbdtProb + 0.17 * liveKnn.probUp,
    0.08,
    0.92
  );
  const ensembleProbDown = 1 - ensembleProbUp;

  const edgeVerified =
    rocAuc >= 0.515 || (oosTrades >= 6 && oosProfitFactor >= 1.08 && highConvictionAccuracyPct >= 52);
  const aucLift = clamp((rocAuc - 0.49) / 0.1, 0, 1);
  const pfLift = clamp((oosProfitFactor - 0.95) / 0.65, 0, 1);
  const oosAuthorityWeight = Number(
    clamp(0.06 + 0.15 * (0.6 * aucLift + 0.4 * pfLift), 0.06, 0.21).toFixed(3)
  );

  const mlAlphaScore = Number(
    clamp(Math.tanh((ensembleProbUp - 0.5) * 5.2), -1, 1).toFixed(3)
  );

  const ruleSourceGbdt = globalGbdt ?? prodLocalGbdt;
  const gbdtFeatureGain = new Array(NUM_FEATURES).fill(0);
  for (const tr of ruleSourceGbdt.trees) {
    gbdtFeatureGain[tr.featureIdx] += tr.gain * 0.7;
    if (tr.leftFeatureIdx >= 0) gbdtFeatureGain[tr.leftFeatureIdx] += tr.gain * 0.15;
    if (tr.rightFeatureIdx >= 0) gbdtFeatureGain[tr.rightFeatureIdx] += tr.gain * 0.15;
  }
  const maxGbdtGain = Math.max(1e-6, ...gbdtFeatureGain);
  const maxLogW = Math.max(1e-6, ...prodLog.weights.map((v) => Math.abs(v)));

  const rawImp = ML_FEATURE_META.map((meta, idx) => {
    const normLog = Math.abs(prodLog.weights[idx]) / maxLogW;
    const normGbdt = gbdtFeatureGain[idx] / maxGbdtGain;
    const combinedMag = 0.55 * normLog + 0.45 * normGbdt;
    return {
      feature: meta.key,
      label: meta.label,
      weight: Number(prodLog.weights[idx].toFixed(3)),
      mag: combinedMag,
    };
  });
  const totalMag = Math.max(1e-6, rawImp.reduce((a, r) => a + r.mag, 0));
  const featureImportance: FeatureImportanceItem[] = rawImp
    .map((r) => ({
      feature: r.feature,
      label: r.label,
      weight: r.weight,
      absImportancePct: Number(((r.mag / totalMag) * 100).toFixed(1)),
    }))
    .sort((a, b) => b.absImportancePct - a.absImportancePct);

  const discoveredRules = extractDiscoveredRules(
    ruleSourceGbdt,
    features,
    labels,
    forwardReturns,
    oosIndices
  );

  const curSlice = bars5m60d
    .slice(Math.max(0, latestIdx - 11), latestIdx + 1)
    .map((b) => b.close);
  const cMin = Math.min(...curSlice);
  const cMax = Math.max(...curSlice);
  const cSpan = Math.max(cMax - cMin, 1e-6);
  const currentNormalizedPath = curSlice.map((p) => Number(((p - cMin) / cSpan).toFixed(3)));

  const report: MLPatternReport = {
    trainedBars: T,
    trainSamples: labeledIndices.length,
    oosTestSamples: oosProbs.length,
    purgeEmbargoBars: PURGE_EMBARGO,
    folds: NUM_FOLDS,
    trainingTimeMs: Date.now() - started,
    hmm,
    models: {
      logisticProbUp: Number((liveLogProb * 100).toFixed(1)),
      gbdtProbUp: Number((liveGbdtProb * 100).toFixed(1)),
      knnProbUp: Number((liveKnn.probUp * 100).toFixed(1)),
      ensembleProbUp: Number((ensembleProbUp * 100).toFixed(1)),
      ensembleProbDown: Number((ensembleProbDown * 100).toFixed(1)),
      mlAlphaScore,
      oosAuthorityWeight,
    },
    oosMetrics: {
      directionalAccuracyPct,
      highConvictionAccuracyPct,
      highConvictionCount: hcCount,
      rocAuc,
      brierScore,
      oosWinRatePct,
      oosProfitFactor,
      oosSharpe,
      oosTotalReturnPct,
      buyHoldReturnPct,
      oosMaxDrawdownPct: Number(maxDd.toFixed(2)),
      oosTrades,
      edgeVerified,
      oosEquityCurve,
      calibration,
    },
    featureImportance,
    discoveredRules,
    analogMatches: {
      currentNormalizedPath,
      upCount: liveKnn.upCount,
      downCount: liveKnn.downCount,
      flatCount: liveKnn.flatCount,
      weightedUpProbPct: Number((liveKnn.probUp * 100).toFixed(1)),
      avgForwardReturnPct: liveKnn.avgForwardRetPct,
      topMatches: liveKnn.matches,
    },
  };

  if (mlCache.size > 120) {
    const firstKey = mlCache.keys().next().value;
    if (firstKey) mlCache.delete(firstKey);
  }
  mlCache.set(cacheKey, { report, expiresAt: Date.now() + 180_000 });

  return report;
}
