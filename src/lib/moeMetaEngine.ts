import { clamp } from './quantMath';

export interface StandardScaler {
  means: number[];
  stds: number[];
}

export interface LinearHeadModel {
  weights: number[];
  bias: number;
  activeMask?: number[]; // 1 or 0 per feature (IC-pruned mask)
}

export interface TreeLeafOrSplit {
  f: number; // -1 if leaf
  thr: number;
  val: number; // leaf value
  l?: TreeLeafOrSplit;
  r?: TreeLeafOrSplit;
  gain: number;
}

export interface HistogramGBDT {
  trees: TreeLeafOrSplit[];
  lr: number;
  numFeatures: number;
}

export interface ResidualMLP {
  inDim: number;
  h1Dim: number;
  h2Dim: number;
  w1: number[]; // h1Dim * inDim
  b1: number[]; // h1Dim
  w2: number[]; // h2Dim * h1Dim
  b2: number[]; // h2Dim
  wOut: number[]; // h2Dim
  bOut: number;
  wSkip: number[]; // inDim residual linear skip connection
}

export interface DualAsymmetricGBDT {
  longHunter: HistogramGBDT;
  shortHunter: HistogramGBDT;
  baseLogitLong: number;
  baseLogitShort: number;
  temp: number;
}

export interface IsotonicCalibrator {
  xs: number[]; // Monotone knot inputs in [0.05, 0.95]
  ys: number[]; // PAVA monotone calibrated probabilities in [0.05, 0.95]
  blend: number; // Blend factor in [0, 1] between smooth parametric & PAVA curve
}

export interface RegimeExpertBundle {
  name: 'TRENDING' | 'MEAN_REVERTING' | 'HIGH_VOL_STRESS';
  logistic: LinearHeadModel;
  gbdt: HistogramGBDT;
  trainSamples: number;
}

export interface ObliviousTree {
  splits: Array<{ f: number; thr: number }>; // length = depth (e.g. 4)
  leaves: number[]; // length = 2^depth (e.g. 16)
}

export interface ObliviousGBDT {
  trees: ObliviousTree[];
  lr: number;
  depth: number;
}

export interface GatedFMModel {
  dim: number;
  rank: number;
  wLin: number[]; // dim
  uDir: number[]; // rank * dim (directional projection)
  vMag: number[]; // rank * dim (context magnitude gate on |x|)
}

export interface EnsembleWeights6 {
  logistic: number;
  gbdt: number;
  mlp: number;
  moe: number;
  temporal?: number;
  asymGbdt?: number;
  oblivious?: number;
  extraTrees?: number;
  gatedFm?: number;
}

export interface MoEMetaBundle {
  horizonName: '2m' | '5m' | '15m' | '30m' | '60m' | '1d';
  scaler: StandardScaler;
  featureMask: number[]; // 1 = statistically verified feature, 0 = pruned noise
  globalLogistic: LinearHeadModel;
  logisticTemp?: number;
  globalGbdt: HistogramGBDT;
  gbdtTemp?: number;
  mlp: ResidualMLP;
  mlpTemp?: number;
  experts: RegimeExpertBundle[]; // [TRENDING, MEAN_REVERTING, HIGH_VOL_STRESS]
  moeTemp?: number;
  temporalScaler?: StandardScaler;
  temporalNet?: ResidualMLP; // Learner 5: Causal 18-dim Multi-Scale Trajectory Network
  temporalTemp?: number;
  asymGbdt?: DualAsymmetricGBDT; // Learner 6: Dual Long-Hunter / Short-Hunter GBDT Pair
  obliviousGbdt?: ObliviousGBDT; // Learner 7: CatBoost-Style Symmetric Oblivious Interaction Trees
  obliviousTemp?: number;
  extraTreesGbdt?: HistogramGBDT; // Learner 8: Extremely Randomized Extra-Trees Boosted Ensemble (Geurts 2006)
  extraTreesTemp?: number;
  gatedFm?: GatedFMModel; // Learner 9: Anti-Symmetric Gated Factorization Machine (Rendle 2010)
  gatedFmTemp?: number;
  useSatopaaLogPool?: boolean; // Satopää et al. (2014) Bayesian Log-Odds Pooling over Platt-calibrated posteriors
  convexDiversificationScale?: number; // Gentle 9-learner convex diversification scale (preserves sparse tree shrinkage!)
  varEqConvexBlend?: number; // Tempered blend [0..1] between variance-equalized log-odds and shrinkage-preserving convex log-odds
  learnerLogitStds?: EnsembleWeights6; // Per-learner OOF logit RMS
  ensembleLogitScale?: number;
  isotonic?: IsotonicCalibrator; // PAVA Monotonic Probability Calibrator
  metaScaler: StandardScaler;
  metaFilter: LinearHeadModel; // Stage-2 López de Prado Linear Meta-Labeler
  metaGbdt?: HistogramGBDT; // Stage-2 López de Prado Non-Linear Meta-GBDT
  ensembleWeights: EnsembleWeights6;
  optimalDecisionThreshold: number;
  optimalStrongThreshold?: number;
  optimalMetaThreshold: number;
  optimalStrongMetaThreshold?: number;
  tpMult?: number;
  slMult?: number;
}

export function sigmoid(z: number): number {
  if (z >= 25) return 1 - 1e-11;
  if (z <= -25) return 1e-11;
  return 1 / (1 + Math.exp(-z));
}

export function logit(p: number): number {
  const cp = clamp(p, 1e-4, 1 - 1e-4);
  return Math.log(cp / (1 - cp));
}

export function fitStandardScaler(
  X: Array<Float32Array | number[]>,
  indices: number[],
  dim: number
): StandardScaler {
  const means = new Array<number>(dim).fill(0);
  const stds = new Array<number>(dim).fill(1);
  const n = indices.length;
  if (n < 5) return { means, stds };

  for (let i = 0; i < n; i++) {
    const row = X[indices[i]];
    for (let f = 0; f < dim; f++) means[f] += row[f] ?? 0;
  }
  for (let f = 0; f < dim; f++) means[f] /= n;

  for (let i = 0; i < n; i++) {
    const row = X[indices[i]];
    for (let f = 0; f < dim; f++) {
      const d = (row[f] ?? 0) - means[f];
      stds[f] += d * d;
    }
  }
  for (let f = 0; f < dim; f++) {
    stds[f] = Math.max(Math.sqrt(stds[f] / n), 1e-4);
    means[f] = Number(means[f].toFixed(6));
    stds[f] = Number(stds[f].toFixed(6));
  }
  return { means, stds };
}

export function scaleRowInto(
  row: Float32Array | number[],
  scaler: StandardScaler,
  mask?: number[]
): Float32Array {
  const dim = scaler.means.length;
  const out = new Float32Array(dim);
  for (let f = 0; f < dim; f++) {
    if (mask && mask[f] === 0) {
      out[f] = 0;
    } else {
      out[f] = clamp(((row[f] ?? 0) - scaler.means[f]) / scaler.stds[f], -4, 4);
    }
  }
  return out;
}

// ============================================================================
// 1. SIGN-SYMMETRIC / ELASTIC-NET L2 LOGISTIC REGRESSION (UNIQUENESS WEIGHTED)
// ============================================================================

export function trainWeightedLogistic(params: {
  scaledX: Float32Array[];
  y: Uint8Array;
  weights: Float32Array;
  dim: number;
  l2Lambda?: number;
  l1Lambda?: number;
  zeroBias?: boolean;
  priorWeights?: number[];
  epochs?: number;
  lr?: number;
  activeMask?: number[];
  featureL2Multipliers?: number[];
}): LinearHeadModel {
  const {
    scaledX,
    y,
    weights,
    dim,
    l2Lambda = 80,
    l1Lambda = 0,
    zeroBias = true,
    priorWeights,
    epochs = 70,
    lr = 0.25,
    activeMask,
    featureL2Multipliers,
  } = params;

  const n = scaledX.length;
  const pW =
    priorWeights && priorWeights.length === dim
      ? priorWeights
      : new Array<number>(dim).fill(0);
  const w = [...pW];
  let b = 0;
  if (n < 20) return { weights: w, bias: b, activeMask };

  // Class balance weighted by AFML Ch. 4 sample uniqueness
  let posW = 0;
  let negW = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) posW += weights[i];
    else negW += weights[i];
  }
  const posScale = posW > 1e-6 ? (posW + negW) / (2 * posW) : 1;
  const negScale = negW > 1e-6 ? (posW + negW) / (2 * negW) : 1;

  const effW = new Float32Array(n);
  let totalW = 0;
  for (let i = 0; i < n; i++) {
    effW[i] = weights[i] * (y[i] === 1 ? posScale : negScale);
    totalW += effW[i];
  }
  const invTotalW = 1 / Math.max(totalW, 1e-6);

  const velW = new Float64Array(dim);
  let velB = 0;
  const momentum = 0.72;

  for (let ep = 0; ep < epochs; ep++) {
    const gradW = new Float64Array(dim);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const xi = scaledX[i];
      let z = b;
      for (let f = 0; f < dim; f++) z += w[f] * xi[f];
      const err = (sigmoid(z) - y[i]) * effW[i];
      gradB += err;
      for (let f = 0; f < dim; f++) gradW[f] += err * xi[f];
    }

    const curLr = lr * (0.4 + 0.6 * (1 - ep / epochs));
    if (!zeroBias) {
      const gB = gradB * invTotalW + 0.02 * b;
      velB = momentum * velB + gB;
      b -= curLr * velB;
    }

    for (let f = 0; f < dim; f++) {
      if (activeMask && activeMask[f] === 0) {
        w[f] = 0;
        continue;
      }
      const l2Mult = featureL2Multipliers?.[f] ?? 1.0;
      const l2Term = ((l2Lambda * l2Mult) / Math.max(n, 1)) * (w[f] - pW[f]);
      const l1Term = l1Lambda > 0 ? (l1Lambda / Math.max(n, 1)) * Math.sign(w[f]) : 0;
      const gF = gradW[f] * invTotalW + l2Term + l1Term;
      velW[f] = momentum * velW[f] + gF;
      w[f] -= curLr * velW[f];
    }
  }

  return {
    weights: w.map((v) => Number(v.toFixed(5))),
    bias: Number(b.toFixed(5)),
    activeMask,
  };
}

export function predictLinearHead(
  model: LinearHeadModel,
  scaledRow: Float32Array | number[]
): number {
  let z = model.bias;
  const w = model.weights;
  const len = Math.min(w.length, scaledRow.length);
  for (let f = 0; f < len; f++) z += w[f] * scaledRow[f];
  return sigmoid(z);
}

// ============================================================================
// 2. LIGHTGBM-STYLE HISTOGRAM-BINNED DEPTH-2 / DEPTH-3 GBDT (WITH COL SUBSAMPLING)
// ============================================================================

const HIST_THRESHOLDS = [-1.6, -1.0, -0.45, 0.0, 0.45, 1.0, 1.6];

function buildHistogramNode(
  X: Float32Array[],
  g: Float64Array,
  h: Float64Array,
  subset: number[],
  dim: number,
  depth: number,
  maxDepth: number,
  regLambda: number,
  minLeaf: number,
  colMask: Uint8Array
): TreeLeafOrSplit {
  const nSub = subset.length;
  let totG = 0;
  let totH = 0;
  for (let k = 0; k < nSub; k++) {
    const i = subset[k];
    totG += g[i];
    totH += h[i];
  }
  const leafVal = clamp(-totG / (totH + regLambda), -1.1, 1.1);

  if (depth >= maxDepth || nSub < minLeaf * 2) {
    return { f: -1, thr: 0, val: Number(leafVal.toFixed(5)), gain: 0 };
  }

  const parentScore = (totG * totG) / (totH + regLambda);
  const numThr = HIST_THRESHOLDS.length;
  const binG = new Float64Array(numThr + 1);
  const binH = new Float64Array(numThr + 1);
  const binC = new Int32Array(numThr + 1);

  let bestGain = 1e-4;
  let bestF = -1;
  let bestThr = 0;

  for (let f = 0; f < dim; f++) {
    if (colMask[f] === 0) continue;
    binG.fill(0);
    binH.fill(0);
    binC.fill(0);

    for (let k = 0; k < nSub; k++) {
      const i = subset[k];
      const v = X[i][f];
      let b: number;
      if (v <= 0.0) {
        if (v <= -1.0) b = v <= -1.6 ? 0 : 1;
        else b = v <= -0.45 ? 2 : 3;
      } else {
        if (v <= 1.0) b = v <= 0.45 ? 4 : 5;
        else b = v <= 1.6 ? 6 : 7;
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
        bestThr = HIST_THRESHOLDS[ti];
      }
    }
  }

  if (bestF === -1) {
    return { f: -1, thr: 0, val: Number(leafVal.toFixed(5)), gain: 0 };
  }

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let k = 0; k < nSub; k++) {
    const i = subset[k];
    if (X[i][bestF] <= bestThr) leftIdx.push(i);
    else rightIdx.push(i);
  }

  const leftNode = buildHistogramNode(
    X,
    g,
    h,
    leftIdx,
    dim,
    depth + 1,
    maxDepth,
    regLambda,
    minLeaf,
    colMask
  );
  const rightNode = buildHistogramNode(
    X,
    g,
    h,
    rightIdx,
    dim,
    depth + 1,
    maxDepth,
    regLambda,
    minLeaf,
    colMask
  );

  return {
    f: bestF,
    thr: bestThr,
    val: Number(leafVal.toFixed(5)),
    l: leftNode,
    r: rightNode,
    gain: Number((bestGain + leftNode.gain + rightNode.gain).toFixed(4)),
  };
}

function evalTree(node: TreeLeafOrSplit, row: Float32Array | number[]): number {
  let cur: TreeLeafOrSplit = node;
  while (cur.f !== -1) {
    cur = (row[cur.f] ?? 0) <= cur.thr ? (cur.l ?? cur) : (cur.r ?? cur);
    if (!cur.l && !cur.r) break;
  }
  return cur.val;
}

export function trainHistogramGBDT(params: {
  scaledX: Float32Array[];
  y: Uint8Array;
  weights: Float32Array;
  dim: number;
  numTrees?: number;
  maxDepth?: number;
  lr?: number;
  regLambda?: number;
  colSubsample?: number;
  activeMask?: number[];
  seedOffset?: number;
}): HistogramGBDT {
  const {
    scaledX,
    y,
    weights,
    dim,
    numTrees = 36,
    maxDepth = 3,
    lr = 0.045,
    regLambda = 140,
    colSubsample = 0.72,
    activeMask,
    seedOffset = 0,
  } = params;

  const n = scaledX.length;
  if (n < 60) return { trees: [], lr, numFeatures: dim };

  let posW = 0;
  let negW = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) posW += weights[i];
    else negW += weights[i];
  }
  const posScale = posW > 1e-6 ? (posW + negW) / (2 * posW) : 1;
  const negScale = negW > 1e-6 ? (posW + negW) / (2 * negW) : 1;
  const effW = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    effW[i] = weights[i] * (y[i] === 1 ? posScale : negScale);
  }

  const allIdx = Array.from({ length: n }, (_, i) => i);
  const F = new Float64Array(n);
  const g = new Float64Array(n);
  const h = new Float64Array(n);
  const trees: TreeLeafOrSplit[] = [];
  const minLeaf = Math.max(30, Math.floor(n * 0.015));

  let seed = (1337 + seedOffset * 7919) >>> 0;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  for (let t = 0; t < numTrees; t++) {
    for (let i = 0; i < n; i++) {
      const p = sigmoid(F[i]);
      g[i] = (p - y[i]) * effW[i];
      h[i] = Math.max(p * (1 - p), 0.04) * effW[i];
    }

    const colMask = new Uint8Array(dim);
    let enabled = 0;
    for (let f = 0; f < dim; f++) {
      if (activeMask && activeMask[f] === 0) continue;
      if (nextRand() <= colSubsample) {
        colMask[f] = 1;
        enabled++;
      }
    }
    if (enabled < 3) {
      for (let f = 0; f < dim; f++) {
        if (!activeMask || activeMask[f] === 1) colMask[f] = 1;
      }
    }

    const tree = buildHistogramNode(
      scaledX,
      g,
      h,
      allIdx,
      dim,
      0,
      maxDepth,
      regLambda,
      minLeaf,
      colMask
    );
    if (tree.f === -1) break;
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      F[i] += lr * evalTree(tree, scaledX[i]);
    }
  }

  return { trees, lr, numFeatures: dim };
}

export function predictHistogramGBDT(
  model: HistogramGBDT,
  scaledRow: Float32Array | number[]
): number {
  if (!model || model.trees.length === 0) return 0.5;
  let score = 0;
  for (let i = 0; i < model.trees.length; i++) {
    score += model.lr * evalTree(model.trees[i], scaledRow);
  }
  return sigmoid(score);
}

// ============================================================================
// 3. RESIDUAL 2-LAYER NEURAL MLP & TEMPORAL TRAJECTORY NET (TANH + SKIP + ADAMW)
// ============================================================================

export function trainResidualMLP(params: {
  scaledX: Float32Array[];
  y: Uint8Array;
  weights: Float32Array;
  dim: number;
  h1Dim?: number;
  h2Dim?: number;
  epochs?: number;
  batchSize?: number;
  lr?: number;
  weightDecay?: number;
  activeMask?: number[];
  seedOffset?: number;
}): ResidualMLP {
  const {
    scaledX,
    y,
    weights,
    dim,
    h1Dim = 24,
    h2Dim = 12,
    epochs = 16,
    batchSize = 256,
    lr = 0.0075,
    weightDecay = 0.04,
    activeMask,
    seedOffset = 0,
  } = params;

  const n = scaledX.length;
  let seed = (2026 + seedOffset * 6151) >>> 0;
  const randn = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    const u1 = Math.max(1e-6, seed / 4294967296);
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    const u2 = seed / 4294967296;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  // Xavier initialization with zero biases -> strictly anti-symmetric odd function f(-x) = 1 - f(x)!
  const w1 = new Float64Array(h1Dim * dim);
  const b1 = new Float64Array(h1Dim);
  const w2 = new Float64Array(h2Dim * h1Dim);
  const b2 = new Float64Array(h2Dim);
  const wOut = new Float64Array(h2Dim);
  let bOut = 0;
  const wSkip = new Float64Array(dim);

  const s1 = Math.sqrt(1 / Math.max(1, dim));
  const s2 = Math.sqrt(1 / Math.max(1, h1Dim));
  const sOut = Math.sqrt(1 / Math.max(1, h2Dim));
  for (let i = 0; i < w1.length; i++) w1[i] = randn() * s1 * 0.5;
  for (let i = 0; i < w2.length; i++) w2[i] = randn() * s2 * 0.5;
  for (let i = 0; i < wOut.length; i++) wOut[i] = randn() * sOut * 0.3;

  if (n < 50) {
    return {
      inDim: dim,
      h1Dim,
      h2Dim,
      w1: Array.from(w1),
      b1: Array.from(b1),
      w2: Array.from(w2),
      b2: Array.from(b2),
      wOut: Array.from(wOut),
      bOut: 0,
      wSkip: Array.from(wSkip),
    };
  }

  let posW = 0;
  let negW = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) posW += weights[i];
    else negW += weights[i];
  }
  const posScale = posW > 1e-6 ? (posW + negW) / (2 * posW) : 1;
  const negScale = negW > 1e-6 ? (posW + negW) / (2 * negW) : 1;
  const effW = new Float32Array(n);
  for (let i = 0; i < n; i++) effW[i] = weights[i] * (y[i] === 1 ? posScale : negScale);

  const mW1 = new Float64Array(w1.length);
  const vW1 = new Float64Array(w1.length);
  const mW2 = new Float64Array(w2.length);
  const vW2 = new Float64Array(w2.length);
  const mWOut = new Float64Array(wOut.length);
  const vWOut = new Float64Array(wOut.length);
  const mWSkip = new Float64Array(wSkip.length);
  const vWSkip = new Float64Array(wSkip.length);

  const gW1 = new Float64Array(w1.length);
  const gW2 = new Float64Array(w2.length);
  const gWOut = new Float64Array(wOut.length);
  const gWSkip = new Float64Array(wSkip.length);

  const a1 = new Float64Array(h1Dim);
  const a2 = new Float64Array(h2Dim);
  const d2 = new Float64Array(h2Dim);
  const d1 = new Float64Array(h1Dim);

  const order = Array.from({ length: n }, (_, i) => i);
  let step = 0;

  const adamUpdate = (
    W: Float64Array,
    G: Float64Array,
    M: Float64Array,
    V: Float64Array,
    curLr: number,
    bc1: number,
    bc2: number
  ) => {
    for (let i = 0; i < W.length; i++) {
      M[i] = 0.9 * M[i] + 0.1 * G[i];
      V[i] = 0.999 * V[i] + 0.001 * G[i] * G[i];
      const mHat = M[i] / bc1;
      const vHat = V[i] / bc2;
      W[i] -= curLr * (mHat / (Math.sqrt(vHat) + 1e-8) + weightDecay * W[i]);
    }
  };

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = n - 1; i > 0; i--) {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      const j = seed % (i + 1);
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    const curLr = lr * (0.2 + 0.8 * 0.5 * (1 + Math.cos((Math.PI * ep) / epochs)));

    for (let start = 0; start < n; start += batchSize) {
      const end = Math.min(n, start + batchSize);
      gW1.fill(0);
      gW2.fill(0);
      gWOut.fill(0);
      gWSkip.fill(0);
      let wBatchSum = 0;

      for (let bi = start; bi < end; bi++) {
        const idx = order[bi];
        const x = scaledX[idx];
        const sw = effW[idx];
        wBatchSum += sw;

        for (let j = 0; j < h1Dim; j++) {
          let s = b1[j];
          const base = j * dim;
          for (let f = 0; f < dim; f++) s += w1[base + f] * x[f];
          a1[j] = Math.tanh(s);
        }

        for (let k = 0; k < h2Dim; k++) {
          let s = b2[k];
          const base = k * h1Dim;
          for (let j = 0; j < h1Dim; j++) s += w2[base + j] * a1[j];
          a2[k] = Math.tanh(s);
        }

        let z = bOut;
        for (let f = 0; f < dim; f++) z += wSkip[f] * x[f];
        for (let k = 0; k < h2Dim; k++) z += wOut[k] * a2[k];

        const err = (sigmoid(z) - y[idx]) * sw;

        for (let f = 0; f < dim; f++) {
          if (!activeMask || activeMask[f] === 1) gWSkip[f] += err * x[f];
        }
        for (let k = 0; k < h2Dim; k++) {
          gWOut[k] += err * a2[k];
          d2[k] = err * wOut[k] * (1 - a2[k] * a2[k]);
        }

        d1.fill(0);
        for (let k = 0; k < h2Dim; k++) {
          const dk = d2[k];
          const base = k * h1Dim;
          for (let j = 0; j < h1Dim; j++) {
            gW2[base + j] += dk * a1[j];
            d1[j] += dk * w2[base + j];
          }
        }
        for (let j = 0; j < h1Dim; j++) {
          const dj = d1[j] * (1 - a1[j] * a1[j]);
          const base = j * dim;
          for (let f = 0; f < dim; f++) {
            if (!activeMask || activeMask[f] === 1) gW1[base + f] += dj * x[f];
          }
        }
      }

      const invB = 1 / Math.max(wBatchSum, 1e-6);
      for (let i = 0; i < gW1.length; i++) gW1[i] *= invB;
      for (let i = 0; i < gW2.length; i++) gW2[i] *= invB;
      for (let i = 0; i < gWOut.length; i++) gWOut[i] *= invB;
      for (let i = 0; i < gWSkip.length; i++) gWSkip[i] *= invB;

      step++;
      const bc1 = 1 - Math.pow(0.9, step);
      const bc2 = 1 - Math.pow(0.999, step);

      adamUpdate(w1, gW1, mW1, vW1, curLr, bc1, bc2);
      adamUpdate(w2, gW2, mW2, vW2, curLr, bc1, bc2);
      adamUpdate(wOut, gWOut, mWOut, vWOut, curLr, bc1, bc2);
      adamUpdate(wSkip, gWSkip, mWSkip, vWSkip, curLr, bc1, bc2);
      bOut = 0;
    }
  }

  return {
    inDim: dim,
    h1Dim,
    h2Dim,
    w1: Array.from(w1, (v) => Number(v.toFixed(5))),
    b1: Array.from(b1, (v) => Number(v.toFixed(5))),
    w2: Array.from(w2, (v) => Number(v.toFixed(5))),
    b2: Array.from(b2, (v) => Number(v.toFixed(5))),
    wOut: Array.from(wOut, (v) => Number(v.toFixed(5))),
    bOut: 0,
    wSkip: Array.from(wSkip, (v) => Number(v.toFixed(5))),
  };
}

export function predictResidualMLP(
  mlp: ResidualMLP | undefined,
  scaledRow: Float32Array | number[]
): number {
  if (!mlp) return 0.5;
  const { inDim, h1Dim, h2Dim, w1, b1, w2, b2, wOut, bOut, wSkip } = mlp;
  const len = Math.min(inDim, scaledRow.length);
  const a1 = new Float64Array(h1Dim);
  for (let j = 0; j < h1Dim; j++) {
    let s = b1[j];
    const base = j * inDim;
    for (let f = 0; f < len; f++) s += w1[base + f] * scaledRow[f];
    a1[j] = Math.tanh(s);
  }
  let z = bOut;
  for (let f = 0; f < len; f++) z += wSkip[f] * scaledRow[f];
  for (let k = 0; k < h2Dim; k++) {
    let s = b2[k];
    const base = k * h1Dim;
    for (let j = 0; j < h1Dim; j++) s += w2[base + j] * a1[j];
    z += wOut[k] * Math.tanh(s);
  }
  return sigmoid(z);
}

// ============================================================================
// 4. DUAL ASYMMETRIC LONG-HUNTER / SHORT-HUNTER GBDT PAIR (LEARNER 6)
// ============================================================================

export function trainDualAsymmetricGBDT(params: {
  scaledX: Float32Array[];
  yLong: Uint8Array;
  yShort: Uint8Array;
  weights: Float32Array;
  dim: number;
  numTrees?: number;
  maxDepth?: number;
  lr?: number;
  regLambda?: number;
  activeMask?: number[];
}): DualAsymmetricGBDT {
  const {
    scaledX,
    yLong,
    yShort,
    weights,
    dim,
    numTrees = 32,
    maxDepth = 3,
    lr = 0.055,
    regLambda = 115,
    activeMask,
  } = params;

  const longHunter = trainHistogramGBDT({
    scaledX,
    y: yLong,
    weights,
    dim,
    numTrees,
    maxDepth,
    lr,
    regLambda,
    colSubsample: 0.72,
    activeMask,
    seedOffset: 11,
  });

  const shortHunter = trainHistogramGBDT({
    scaledX,
    y: yShort,
    weights,
    dim,
    numTrees,
    maxDepth,
    lr,
    regLambda,
    colSubsample: 0.72,
    activeMask,
    seedOffset: 29,
  });

  // Compute mean training logits so long-short differential has zero unconditional drift bias!
  const n = scaledX.length;
  let sumL = 0;
  let sumS = 0;
  if (n > 0) {
    for (let i = 0; i < n; i++) {
      sumL += logit(predictHistogramGBDT(longHunter, scaledX[i]));
      sumS += logit(predictHistogramGBDT(shortHunter, scaledX[i]));
    }
    sumL /= n;
    sumS /= n;
  }

  return {
    longHunter,
    shortHunter,
    baseLogitLong: Number(sumL.toFixed(5)),
    baseLogitShort: Number(sumS.toFixed(5)),
    temp: 0.75,
  };
}

export function predictDualAsymmetricGBDT(
  model: DualAsymmetricGBDT | undefined,
  scaledRow: Float32Array | number[]
): number {
  if (!model) return 0.5;
  const zL = logit(predictHistogramGBDT(model.longHunter, scaledRow)) - model.baseLogitLong;
  const zS = logit(predictHistogramGBDT(model.shortHunter, scaledRow)) - model.baseLogitShort;
  return sigmoid(model.temp * (zL - zS));
}

// ============================================================================
// 4B. CATBOOST-STYLE SYMMETRIC OBLIVIOUS DECISION TREES (LEARNER 7)
// ============================================================================

export function trainObliviousGBDT(params: {
  scaledX: Float32Array[];
  y: Uint8Array;
  weights: Float32Array;
  dim: number;
  numTrees?: number;
  depth?: number;
  lr?: number;
  regLambda?: number;
  colSubsample?: number;
  activeMask?: number[];
  seedOffset?: number;
}): ObliviousGBDT {
  const {
    scaledX,
    y,
    weights,
    dim,
    numTrees = 44,
    depth = 4,
    lr = 0.06,
    regLambda = 105,
    colSubsample = 0.76,
    activeMask,
    seedOffset = 41,
  } = params;

  const n = scaledX.length;
  if (n < 80) return { trees: [], lr, depth };

  let posW = 0;
  let negW = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) posW += weights[i];
    else negW += weights[i];
  }
  const posScale = posW > 1e-6 ? (posW + negW) / (2 * posW) : 1;
  const negScale = negW > 1e-6 ? (posW + negW) / (2 * negW) : 1;
  const effW = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    effW[i] = weights[i] * (y[i] === 1 ? posScale : negScale);
  }

  const F = new Float64Array(n);
  const g = new Float64Array(n);
  const h = new Float64Array(n);
  const bucket = new Int32Array(n);
  const trees: ObliviousTree[] = [];
  const numThr = HIST_THRESHOLDS.length;

  let seed = (4242 + seedOffset * 8191) >>> 0;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  for (let t = 0; t < numTrees; t++) {
    for (let i = 0; i < n; i++) {
      const p = sigmoid(F[i]);
      g[i] = (p - y[i]) * effW[i];
      h[i] = Math.max(p * (1 - p), 0.04) * effW[i];
    }

    const colMask = new Uint8Array(dim);
    let enabled = 0;
    for (let f = 0; f < dim; f++) {
      if (activeMask && activeMask[f] === 0) continue;
      if (nextRand() <= colSubsample) {
        colMask[f] = 1;
        enabled++;
      }
    }
    if (enabled < 4) {
      for (let f = 0; f < dim; f++) {
        if (!activeMask || activeMask[f] === 1) colMask[f] = 1;
      }
    }

    bucket.fill(0);
    const splits: Array<{ f: number; thr: number }> = [];

    for (let d = 0; d < depth; d++) {
      const numNodes = 1 << d;
      const totG = new Float64Array(numNodes);
      const totH = new Float64Array(numNodes);
      for (let i = 0; i < n; i++) {
        const nd = bucket[i];
        totG[nd] += g[i];
        totH[nd] += h[i];
      }
      let parentScore = 0;
      for (let nd = 0; nd < numNodes; nd++) {
        parentScore += (totG[nd] * totG[nd]) / (totH[nd] + regLambda);
      }

      const stride = numThr + 1;
      const binG = new Float64Array(numNodes * stride);
      const binH = new Float64Array(numNodes * stride);

      let bestGain = 1e-4;
      let bestF = -1;
      let bestThr = 0;

      for (let f = 0; f < dim; f++) {
        if (colMask[f] === 0) continue;
        // Avoid repeating exact same feature at multiple oblivious depths when alternatives exist
        if (splits.some((s) => s.f === f)) continue;

        binG.fill(0);
        binH.fill(0);
        for (let i = 0; i < n; i++) {
          const v = scaledX[i][f];
          let b: number;
          if (v <= 0.0) {
            if (v <= -1.0) b = v <= -1.6 ? 0 : 1;
            else b = v <= -0.45 ? 2 : 3;
          } else {
            if (v <= 1.0) b = v <= 0.45 ? 4 : 5;
            else b = v <= 1.6 ? 6 : 7;
          }
          const off = bucket[i] * stride + b;
          binG[off] += g[i];
          binH[off] += h[i];
        }

        const gL = new Float64Array(numNodes);
        const hL = new Float64Array(numNodes);
        for (let ti = 0; ti < numThr; ti++) {
          let splitScore = 0;
          for (let nd = 0; nd < numNodes; nd++) {
            const off = nd * stride + ti;
            gL[nd] += binG[off];
            hL[nd] += binH[off];
            const gR = totG[nd] - gL[nd];
            const hR = totH[nd] - hL[nd];
            splitScore +=
              (gL[nd] * gL[nd]) / (hL[nd] + regLambda) +
              (gR * gR) / (hR + regLambda);
          }
          const gain = splitScore - parentScore;
          if (gain > bestGain) {
            bestGain = gain;
            bestF = f;
            bestThr = HIST_THRESHOLDS[ti];
          }
        }
      }

      if (bestF === -1) break;
      splits.push({ f: bestF, thr: bestThr });
      for (let i = 0; i < n; i++) {
        bucket[i] = (bucket[i] << 1) | (scaledX[i][bestF] > bestThr ? 1 : 0);
      }
    }

    if (splits.length === 0) break;
    const numLeaves = 1 << splits.length;
    const lG = new Float64Array(numLeaves);
    const lH = new Float64Array(numLeaves);
    for (let i = 0; i < n; i++) {
      const lf = bucket[i];
      lG[lf] += g[i];
      lH[lf] += h[i];
    }
    const leaves = new Array<number>(numLeaves);
    for (let lf = 0; lf < numLeaves; lf++) {
      leaves[lf] = Number(clamp(-lG[lf] / (lH[lf] + regLambda), -1.1, 1.1).toFixed(5));
    }
    trees.push({ splits, leaves });

    for (let i = 0; i < n; i++) {
      F[i] += lr * leaves[bucket[i]];
    }
  }

  return { trees, lr, depth };
}

export function predictObliviousGBDT(
  model: ObliviousGBDT | undefined,
  scaledRow: Float32Array | number[]
): number {
  if (!model || model.trees.length === 0) return 0.5;
  let score = 0;
  for (let t = 0; t < model.trees.length; t++) {
    const tr = model.trees[t];
    let idx = 0;
    for (let d = 0; d < tr.splits.length; d++) {
      const sp = tr.splits[d];
      idx = (idx << 1) | ((scaledRow[sp.f] ?? 0) > sp.thr ? 1 : 0);
    }
    score += model.lr * (tr.leaves[idx] ?? 0);
  }
  return sigmoid(score);
}

// ============================================================================
// 4C. EXTREMELY RANDOMIZED EXTRA-TREES ENSEMBLE (LEARNER 8 — GEURTS ET AL. 2006)
// ============================================================================

function buildExtraTreeNode(
  X: Float32Array[],
  g: Float64Array,
  h: Float64Array,
  subset: number[],
  dim: number,
  depth: number,
  maxDepth: number,
  regLambda: number,
  minLeaf: number,
  activeMask: number[] | undefined,
  colSubsample: number,
  nextRand: () => number
): TreeLeafOrSplit {
  const nSub = subset.length;
  let totG = 0;
  let totH = 0;
  for (let k = 0; k < nSub; k++) {
    const i = subset[k];
    totG += g[i];
    totH += h[i];
  }
  const leafVal = clamp(-totG / (totH + regLambda), -1.1, 1.1);
  if (depth >= maxDepth || nSub < minLeaf * 2) {
    return { f: -1, thr: 0, val: Number(leafVal.toFixed(5)), gain: 0 };
  }

  const parentScore = (totG * totG) / (totH + regLambda);
  let bestGain = 1e-4;
  let bestF = -1;
  let bestThr = 0;

  for (let f = 0; f < dim; f++) {
    if (activeMask && activeMask[f] === 0) continue;
    if (nextRand() > colSubsample) continue;
    // Extra-Trees randomization: draw ONE random cut threshold in [-1.5, +1.5] per candidate feature!
    const randThr = Number(((nextRand() - 0.5) * 3.0).toFixed(3));
    let gL = 0;
    let hL = 0;
    let cntL = 0;
    for (let k = 0; k < nSub; k++) {
      const i = subset[k];
      if (X[i][f] <= randThr) {
        gL += g[i];
        hL += h[i];
        cntL++;
      }
    }
    const cntR = nSub - cntL;
    if (cntL < minLeaf || cntR < minLeaf) continue;
    const gR = totG - gL;
    const hR = totH - hL;
    const gain =
      (gL * gL) / (hL + regLambda) + (gR * gR) / (hR + regLambda) - parentScore;
    if (gain > bestGain) {
      bestGain = gain;
      bestF = f;
      bestThr = randThr;
    }
  }

  if (bestF === -1) {
    return { f: -1, thr: 0, val: Number(leafVal.toFixed(5)), gain: 0 };
  }

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let k = 0; k < nSub; k++) {
    const i = subset[k];
    if (X[i][bestF] <= bestThr) leftIdx.push(i);
    else rightIdx.push(i);
  }
  const lNode = buildExtraTreeNode(
    X,
    g,
    h,
    leftIdx,
    dim,
    depth + 1,
    maxDepth,
    regLambda,
    minLeaf,
    activeMask,
    colSubsample,
    nextRand
  );
  const rNode = buildExtraTreeNode(
    X,
    g,
    h,
    rightIdx,
    dim,
    depth + 1,
    maxDepth,
    regLambda,
    minLeaf,
    activeMask,
    colSubsample,
    nextRand
  );
  return {
    f: bestF,
    thr: bestThr,
    val: Number(leafVal.toFixed(5)),
    l: lNode,
    r: rNode,
    gain: Number((bestGain + lNode.gain + rNode.gain).toFixed(4)),
  };
}

export function trainExtraTreesGBDT(params: {
  scaledX: Float32Array[];
  y: Uint8Array;
  weights: Float32Array;
  dim: number;
  numTrees?: number;
  maxDepth?: number;
  lr?: number;
  regLambda?: number;
  colSubsample?: number;
  rowSubsample?: number;
  activeMask?: number[];
  seedOffset?: number;
}): HistogramGBDT {
  const {
    scaledX,
    y,
    weights,
    dim,
    numTrees = 52,
    maxDepth = 4,
    lr = 0.055,
    regLambda = 135,
    colSubsample = 0.45,
    rowSubsample = 0.65,
    activeMask,
    seedOffset = 83,
  } = params;

  const n = scaledX.length;
  if (n < 80) return { trees: [], lr, numFeatures: dim };

  let posW = 0;
  let negW = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) posW += weights[i];
    else negW += weights[i];
  }
  const posScale = posW > 1e-6 ? (posW + negW) / (2 * posW) : 1;
  const negScale = negW > 1e-6 ? (posW + negW) / (2 * negW) : 1;
  const effW = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    effW[i] = weights[i] * (y[i] === 1 ? posScale : negScale);
  }

  const F = new Float64Array(n);
  const g = new Float64Array(n);
  const h = new Float64Array(n);
  const trees: TreeLeafOrSplit[] = [];
  const minLeaf = Math.max(25, Math.floor(n * rowSubsample * 0.015));

  let seed = (9001 + seedOffset * 6997) >>> 0;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  for (let t = 0; t < numTrees; t++) {
    const subIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      const p = sigmoid(F[i]);
      g[i] = (p - y[i]) * effW[i];
      h[i] = Math.max(p * (1 - p), 0.04) * effW[i];
      if (nextRand() <= rowSubsample) subIdx.push(i);
    }
    if (subIdx.length < minLeaf * 3) continue;

    const tree = buildExtraTreeNode(
      scaledX,
      g,
      h,
      subIdx,
      dim,
      0,
      maxDepth,
      regLambda,
      minLeaf,
      activeMask,
      colSubsample,
      nextRand
    );
    if (tree.f === -1) continue;
    trees.push(tree);
    for (let i = 0; i < n; i++) {
      F[i] += lr * evalTree(tree, scaledX[i]);
    }
  }
  return { trees, lr, numFeatures: dim };
}

// ============================================================================
// 4D. ANTI-SYMMETRIC GATED FACTORIZATION MACHINE (LEARNER 9 — RENDLE 2010)
// ============================================================================

export function trainGatedFM(params: {
  scaledX: Float32Array[];
  y: Uint8Array;
  weights: Float32Array;
  dim: number;
  rank?: number;
  epochs?: number;
  batchSize?: number;
  lr?: number;
  weightDecay?: number;
  activeMask?: number[];
  seedOffset?: number;
}): GatedFMModel {
  const {
    scaledX,
    y,
    weights,
    dim,
    rank = 8,
    epochs = 11,
    batchSize = 512,
    lr = 0.008,
    weightDecay = 0.065,
    activeMask,
    seedOffset = 53,
  } = params;

  const n = scaledX.length;
  let seed = (7717 + seedOffset * 4099) >>> 0;
  const randn = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    const u1 = Math.max(1e-6, seed / 4294967296);
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    const u2 = seed / 4294967296;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const wLin = new Float64Array(dim);
  const uDir = new Float64Array(rank * dim);
  const vMag = new Float64Array(rank * dim);
  const initS = Math.sqrt(1 / Math.max(1, dim)) * 0.35;
  for (let i = 0; i < uDir.length; i++) {
    uDir[i] = randn() * initS;
    vMag[i] = randn() * initS;
  }

  if (n < 50) {
    return {
      dim,
      rank,
      wLin: Array.from(wLin),
      uDir: Array.from(uDir),
      vMag: Array.from(vMag),
    };
  }

  let posW = 0;
  let negW = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) posW += weights[i];
    else negW += weights[i];
  }
  const posScale = posW > 1e-6 ? (posW + negW) / (2 * posW) : 1;
  const negScale = negW > 1e-6 ? (posW + negW) / (2 * negW) : 1;
  const effW = new Float32Array(n);
  for (let i = 0; i < n; i++) effW[i] = weights[i] * (y[i] === 1 ? posScale : negScale);

  const mW = new Float64Array(dim);
  const vW = new Float64Array(dim);
  const mU = new Float64Array(uDir.length);
  const vU = new Float64Array(uDir.length);
  const mV = new Float64Array(vMag.length);
  const vV = new Float64Array(vMag.length);

  const gW = new Float64Array(dim);
  const gU = new Float64Array(uDir.length);
  const gV = new Float64Array(vMag.length);
  const dirProj = new Float64Array(rank);
  const gateAct = new Float64Array(rank);
  const absX = new Float32Array(dim);

  const order = Array.from({ length: n }, (_, i) => i);
  let step = 0;

  const adam = (
    P: Float64Array,
    G: Float64Array,
    M: Float64Array,
    V: Float64Array,
    curLr: number,
    bc1: number,
    bc2: number
  ) => {
    for (let i = 0; i < P.length; i++) {
      M[i] = 0.9 * M[i] + 0.1 * G[i];
      V[i] = 0.999 * V[i] + 0.001 * G[i] * G[i];
      P[i] -= curLr * (M[i] / bc1 / (Math.sqrt(V[i] / bc2) + 1e-8) + weightDecay * P[i]);
    }
  };

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = n - 1; i > 0; i--) {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      const j = seed % (i + 1);
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    const curLr = lr * (0.25 + 0.75 * 0.5 * (1 + Math.cos((Math.PI * ep) / epochs)));

    for (let start = 0; start < n; start += batchSize) {
      const end = Math.min(n, start + batchSize);
      gW.fill(0);
      gU.fill(0);
      gV.fill(0);
      let wSum = 0;

      for (let bi = start; bi < end; bi++) {
        const idx = order[bi];
        const x = scaledX[idx];
        const sw = effW[idx];
        wSum += sw;

        let z = 0;
        for (let f = 0; f < dim; f++) {
          const xf = x[f];
          absX[f] = Math.abs(xf);
          z += wLin[f] * xf;
        }
        for (let k = 0; k < rank; k++) {
          let dp = 0;
          let mp = 0;
          const base = k * dim;
          for (let f = 0; f < dim; f++) {
            dp += uDir[base + f] * x[f];
            mp += vMag[base + f] * absX[f];
          }
          const gt = Math.tanh(0.5 * mp);
          dirProj[k] = dp;
          gateAct[k] = gt;
          z += dp * gt;
        }

        const err = (sigmoid(z) - y[idx]) * sw;
        for (let f = 0; f < dim; f++) {
          if (!activeMask || activeMask[f] === 1) gW[f] += err * x[f];
        }
        for (let k = 0; k < rank; k++) {
          const base = k * dim;
          const gt = gateAct[k];
          const dGate = err * dirProj[k] * 0.5 * (1 - gt * gt);
          const dDir = err * gt;
          for (let f = 0; f < dim; f++) {
            if (!activeMask || activeMask[f] === 1) {
              gU[base + f] += dDir * x[f];
              gV[base + f] += dGate * absX[f];
            }
          }
        }
      }

      const invW = 1 / Math.max(wSum, 1e-6);
      for (let i = 0; i < dim; i++) gW[i] *= invW;
      for (let i = 0; i < gU.length; i++) {
        gU[i] *= invW;
        gV[i] *= invW;
      }
      step++;
      const bc1 = 1 - Math.pow(0.9, step);
      const bc2 = 1 - Math.pow(0.999, step);
      adam(wLin, gW, mW, vW, curLr, bc1, bc2);
      adam(uDir, gU, mU, vU, curLr, bc1, bc2);
      adam(vMag, gV, mV, vV, curLr, bc1, bc2);
    }
  }

  return {
    dim,
    rank,
    wLin: Array.from(wLin, (v) => Number(v.toFixed(5))),
    uDir: Array.from(uDir, (v) => Number(v.toFixed(5))),
    vMag: Array.from(vMag, (v) => Number(v.toFixed(5))),
  };
}

export function predictGatedFM(
  fm: GatedFMModel | undefined,
  scaledRow: Float32Array | number[]
): number {
  if (!fm) return 0.5;
  const { dim, rank, wLin, uDir, vMag } = fm;
  const len = Math.min(dim, scaledRow.length);
  let z = 0;
  for (let f = 0; f < len; f++) z += wLin[f] * scaledRow[f];
  for (let k = 0; k < rank; k++) {
    let dp = 0;
    let mp = 0;
    const base = k * dim;
    for (let f = 0; f < len; f++) {
      const xf = scaledRow[f];
      dp += uDir[base + f] * xf;
      mp += vMag[base + f] * Math.abs(xf);
    }
    z += dp * Math.tanh(0.5 * mp);
  }
  return sigmoid(z);
}

// ============================================================================
// 5. PAVA MONOTONIC ISOTONIC PROBABILITY CALIBRATOR
// ============================================================================

export function fitIsotonicCalibrator(
  probs: ArrayLike<number>,
  actuals: ArrayLike<number>,
  numBins = 18,
  blend = 0.45
): IsotonicCalibrator {
  const n = probs.length;
  if (n < 120) {
    return { xs: [0.05, 0.5, 0.95], ys: [0.05, 0.5, 0.95], blend: 0 };
  }

  // Sort (p, y) pairs and partition into equal-count quantile bins before running PAVA
  const pairs = new Array<{ p: number; y: number }>(n);
  for (let i = 0; i < n; i++) pairs[i] = { p: probs[i], y: actuals[i] };
  pairs.sort((a, b) => a.p - b.p);

  const bins = Math.min(numBins, Math.floor(n / 25));
  const binX: number[] = [];
  const binY: number[] = [];
  const binW: number[] = [];

  for (let b = 0; b < bins; b++) {
    const s = Math.floor((b * n) / bins);
    const e = Math.floor(((b + 1) * n) / bins);
    const cnt = e - s;
    if (cnt <= 0) continue;
    let sx = 0;
    let sy = 0;
    for (let i = s; i < e; i++) {
      sx += pairs[i].p;
      sy += pairs[i].y;
    }
    binX.push(sx / cnt);
    // Laplace smoothing (shrink slight finite-sample extremes gently toward binX)
    binY.push((sy + 2 * (sx / cnt)) / (cnt + 2));
    binW.push(cnt);
  }

  // Pool Adjacent Violators Algorithm (PAVA) enforcing strict non-decreasing monotonicity!
  interface Block {
    sumY: number;
    sumW: number;
    startIdx: number;
    endIdx: number;
  }
  const stack: Block[] = [];
  for (let b = 0; b < binY.length; b++) {
    stack.push({
      sumY: binY[b] * binW[b],
      sumW: binW[b],
      startIdx: b,
      endIdx: b,
    });
    while (stack.length >= 2) {
      const top = stack[stack.length - 1];
      const prev = stack[stack.length - 2];
      if (prev.sumY / prev.sumW > top.sumY / top.sumW) {
        prev.sumY += top.sumY;
        prev.sumW += top.sumW;
        prev.endIdx = top.endIdx;
        stack.pop();
      } else {
        break;
      }
    }
  }

  const monoY = new Array<number>(binY.length);
  for (const blk of stack) {
    const val = clamp(blk.sumY / blk.sumW, 0.05, 0.95);
    for (let k = blk.startIdx; k <= blk.endIdx; k++) monoY[k] = val;
  }

  return {
    xs: binX.map((v) => Number(v.toFixed(5))),
    ys: monoY.map((v) => Number(v.toFixed(5))),
    blend: Number(blend.toFixed(3)),
  };
}

export function applyIsotonicCalibrator(
  rawP: number,
  cal?: IsotonicCalibrator
): number {
  if (!cal || cal.blend <= 0 || cal.xs.length < 2) return clamp(rawP, 0.05, 0.95);
  const { xs, ys, blend } = cal;
  let isoP: number;
  if (rawP <= xs[0]) {
    isoP = ys[0];
  } else if (rawP >= xs[xs.length - 1]) {
    isoP = ys[ys.length - 1];
  } else {
    let lo = 0;
    let hi = xs.length - 2;
    let idx = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= rawP) {
        idx = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    const span = Math.max(xs[idx + 1] - xs[idx], 1e-6);
    const t = clamp((rawP - xs[idx]) / span, 0, 1);
    isoP = ys[idx] + t * (ys[idx + 1] - ys[idx]);
  }
  return clamp((1 - blend) * rawP + blend * isoP, 0.05, 0.95);
}

// ============================================================================
// 6. MACRO-AWARE REGIME-SPECIALIZED MIXTURE OF EXPERTS (MoE) SOFT GATING
// ============================================================================

/**
 * Computes soft gating weights [wTrending, wMeanRev, wHighVol] from 6-to-8-dim regimeContext:
 * ctx = [adxMag, volRatioLog, vpinProxy, rvolLog, |kaufmanDir|, sessionClock, vixLevelZ, |pdhPdlPos|]
 */
export function computeRegimeGateWeights(ctx: Float32Array | number[]): [number, number, number] {
  const adxMag = ctx[0] ?? 0.4;
  const volRatioLog = ctx[1] ?? 0;
  const vpin = ctx[2] ?? 0.3;
  const kaufmanAbs = ctx[4] ?? 0.3;
  const vixLevelZ = ctx[6] ?? 0;
  const pdhPdlAbs = ctx[7] ?? 0.5;

  // Softmax logits over the 3 market physics regimes (incorporating VIX stress & PDH/PDL breakout structure!)
  const zTrend =
    2.3 * (adxMag - 0.48) +
    2.1 * (kaufmanAbs - 0.35) +
    0.45 * Math.max(0, pdhPdlAbs - 0.95) -
    0.35 * Math.max(0, vixLevelZ - 1.2);
  const zHighVol =
    2.4 * (volRatioLog - 0.25) +
    2.3 * (vpin - 0.48) +
    0.85 * Math.max(0, vixLevelZ - 0.55);
  const zMeanRev =
    -1.6 * (adxMag - 0.45) -
    1.35 * Math.max(0, volRatioLog) -
    1.45 * (kaufmanAbs - 0.32) -
    0.45 * Math.max(0, vixLevelZ - 0.8);

  const m = Math.max(zTrend, zMeanRev, zHighVol);
  const eT = Math.exp(zTrend - m);
  const eM = Math.exp(zMeanRev - m);
  const eV = Math.exp(zHighVol - m);
  const sum = eT + eM + eV;
  return [eT / sum, eM / sum, eV / sum];
}

export function predictMoE(
  experts: RegimeExpertBundle[],
  scaledRow: Float32Array | number[],
  ctx: Float32Array | number[]
): { probUp: number; gateWeights: [number, number, number]; activeExpert: RegimeExpertBundle['name'] } {
  const gates = computeRegimeGateWeights(ctx);
  if (experts.length < 3) {
    return { probUp: 0.5, gateWeights: gates, activeExpert: 'MEAN_REVERTING' };
  }

  let prob = 0;
  for (let k = 0; k < 3; k++) {
    const pLog = predictLinearHead(experts[k].logistic, scaledRow);
    const pGbdt = predictHistogramGBDT(experts[k].gbdt, scaledRow);
    prob += gates[k] * (0.55 * pLog + 0.45 * pGbdt);
  }

  const bestK = gates[0] >= gates[1] && gates[0] >= gates[2] ? 0 : gates[1] >= gates[2] ? 1 : 2;
  return {
    probUp: clamp(prob, 0.05, 0.95),
    gateWeights: gates,
    activeExpert: experts[bestK].name,
  };
}

/**
 * Unified 9-Learner Prediction Helper (LogReg + Platt-HistGBDT + CatBoost-Oblivious + Extra-Trees + Gated-FM + Residual MLP + 3-Regime MoE + Temporal Net + Dual Asym GBDT)
 */
export function predictFull6LearnerBundle(
  bundle: MoEMetaBundle,
  rawFeatures: Float32Array | number[],
  rawTemporalSeq: Float32Array | number[] | undefined,
  ctx: Float32Array | number[]
) {
  const x = scaleRowInto(rawFeatures, bundle.scaler, bundle.featureMask);
  const rawLog = predictLinearHead(bundle.globalLogistic, x);
  const pLog =
    bundle.logisticTemp != null ? sigmoid(bundle.logisticTemp * logit(rawLog)) : rawLog;

  const rawG = predictHistogramGBDT(bundle.globalGbdt, x);
  const pGbdt = sigmoid((bundle.gbdtTemp ?? 1.0) * logit(rawG));

  const rawMlp = predictResidualMLP(bundle.mlp, x);
  const pMlp =
    bundle.mlpTemp != null ? sigmoid(bundle.mlpTemp * logit(rawMlp)) : rawMlp;

  const moeOut = predictMoE(bundle.experts, x, ctx);
  const pMoe =
    bundle.moeTemp != null
      ? sigmoid(bundle.moeTemp * logit(moeOut.probUp))
      : moeOut.probUp;

  const rawTemp =
    bundle.temporalNet && bundle.temporalScaler && rawTemporalSeq
      ? predictResidualMLP(
          bundle.temporalNet,
          scaleRowInto(rawTemporalSeq, bundle.temporalScaler)
        )
      : 0.5;
  const pTemp =
    bundle.temporalNet && bundle.temporalTemp != null
      ? sigmoid(bundle.temporalTemp * logit(rawTemp))
      : rawTemp;

  const pAsym = bundle.asymGbdt
    ? predictDualAsymmetricGBDT(bundle.asymGbdt, x)
    : 0.5;

  const rawObliv = bundle.obliviousGbdt
    ? predictObliviousGBDT(bundle.obliviousGbdt, x)
    : 0.5;
  const pObliv = bundle.obliviousGbdt
    ? sigmoid((bundle.obliviousTemp ?? 1.0) * logit(rawObliv))
    : 0.5;

  const rawExtra = bundle.extraTreesGbdt
    ? predictHistogramGBDT(bundle.extraTreesGbdt, x)
    : 0.5;
  const pExtra = bundle.extraTreesGbdt
    ? sigmoid((bundle.extraTreesTemp ?? 1.0) * logit(rawExtra))
    : 0.5;

  const rawFm = bundle.gatedFm ? predictGatedFM(bundle.gatedFm, x) : 0.5;
  const pFm =
    bundle.gatedFm && bundle.gatedFmTemp != null
      ? sigmoid(bundle.gatedFmTemp * logit(rawFm))
      : rawFm;

  const w = bundle.ensembleWeights;
  const wTemp = w.temporal ?? 0;
  const wAsym = w.asymGbdt ?? 0;
  const wObliv = w.oblivious ?? 0;
  const wExtra = w.extraTrees ?? 0;
  const wFm = w.gatedFm ?? 0;

  let pPreIso: number;
  if (bundle.useSatopaaLogPool) {
    // Satopää et al. (2014) Bayesian Log-Odds Pooling over Platt Log-Loss-Calibrated Posteriors:
    // Preserves sparse tree Bayesian shrinkage while compounding multi-learner consensus spikes!
    const zPool =
      w.logistic * logit(pLog) +
      w.gbdt * logit(pGbdt) +
      w.mlp * logit(pMlp) +
      w.moe * logit(pMoe) +
      wTemp * logit(pTemp) +
      wAsym * logit(pAsym) +
      wObliv * logit(pObliv) +
      wExtra * logit(pExtra) +
      wFm * logit(pFm);
    pPreIso = clamp(sigmoid((bundle.ensembleLogitScale ?? 1.65) * zPool), 0.05, 0.95);
  } else if (bundle.learnerLogitStds) {
    const s = bundle.learnerLogitStds;
    const normZ = (p: number, sd: number | undefined) =>
      clamp(logit(p) / Math.max(sd ?? 0.15, 0.035), -3.5, 3.5);
    const zComb =
      w.logistic * normZ(pLog, s.logistic) +
      w.gbdt * normZ(pGbdt, s.gbdt) +
      w.mlp * normZ(pMlp, s.mlp) +
      w.moe * normZ(pMoe, s.moe) +
      wTemp * normZ(pTemp, s.temporal) +
      wAsym * normZ(pAsym, s.asymGbdt) +
      wObliv * normZ(pObliv, s.oblivious) +
      wExtra * normZ(pExtra, s.extraTrees) +
      wFm * normZ(pFm, s.gatedFm);
    const zVarEq = (bundle.ensembleLogitScale ?? 0.24) * zComb;
    if (bundle.varEqConvexBlend != null && bundle.varEqConvexBlend < 0.999) {
      const pConv = clamp(
        w.logistic * pLog +
          w.gbdt * pGbdt +
          w.mlp * pMlp +
          w.moe * pMoe +
          wTemp * pTemp +
          wAsym * pAsym +
          wObliv * pObliv +
          wExtra * pExtra +
          wFm * pFm,
        0.05,
        0.95
      );
      const b = bundle.varEqConvexBlend;
      pPreIso = clamp(sigmoid(b * zVarEq + (1 - b) * (2.0 * logit(pConv))), 0.05, 0.95);
    } else {
      pPreIso = clamp(sigmoid(zVarEq), 0.05, 0.95);
    }
  } else {
    const pConv = clamp(
      w.logistic * pLog +
        w.gbdt * pGbdt +
        w.mlp * pMlp +
        w.moe * pMoe +
        wTemp * pTemp +
        wAsym * pAsym +
        wObliv * pObliv +
        wExtra * pExtra +
        wFm * pFm,
      0.05,
      0.95
    );
    pPreIso =
      bundle.convexDiversificationScale != null
        ? clamp(sigmoid(bundle.convexDiversificationScale * logit(pConv)), 0.05, 0.95)
        : pConv;
  }
  const pUp = applyIsotonicCalibrator(pPreIso, bundle.isotonic);

  const metaVec = buildMetaFeatureVector({
    pLog,
    pGbdt,
    pMlp,
    pMoe,
    pTemp,
    pAsym,
    pObliv,
    pExtra,
    pFm,
    pPrimary: pUp,
    ctx,
    rawAlphaRow: rawFeatures,
  });
  const scaledMetaVec = scaleRowInto(metaVec, bundle.metaScaler);
  const pMetaLog = predictLinearHead(bundle.metaFilter, scaledMetaVec);
  const pMeta = bundle.metaGbdt
    ? clamp(0.42 * pMetaLog + 0.58 * predictHistogramGBDT(bundle.metaGbdt, scaledMetaVec), 0.05, 0.95)
    : pMetaLog;

  return {
    pUp,
    pPreIso,
    pLog,
    pGbdt,
    pMlp,
    pMoe,
    pTemp,
    pAsym,
    pObliv,
    pExtra,
    pFm,
    activeExpert: moeOut.activeExpert,
    gateWeights: moeOut.gateWeights,
    pMeta,
  };
}

/**
 * Constructs the 14-dim Stage-2 Meta-Labeling Quality Feature Vector (López de Prado AFML Ch. 3).
 * Predicts whether a Stage-1 Directional signal will SUCCEED (1) or FAIL (0) via Linear + Meta-GBDT.
 */
export function buildMetaFeatureVector(params: {
  pLog: number;
  pGbdt: number;
  pMlp: number;
  pMoe: number;
  pTemp?: number;
  pAsym?: number;
  pObliv?: number;
  pExtra?: number;
  pFm?: number;
  pPrimary: number;
  ctx: Float32Array | number[];
  rawAlphaRow: Float32Array | number[];
}): Float32Array {
  const {
    pPrimary,
    pLog,
    pGbdt,
    pMlp,
    pMoe,
    pTemp = pPrimary,
    pAsym = pPrimary,
    pObliv = pPrimary,
    pExtra,
    pFm,
    ctx,
    rawAlphaRow,
  } = params;
  const dir = pPrimary >= 0.5 ? 1 : -1;
  const mag = Math.abs(pPrimary - 0.5) * 2; // [0, 1]

  // Continuous agreement & dispersion across all active diverse learners (7 or 9)
  const votes = [
    pLog - 0.5,
    pGbdt - 0.5,
    pMlp - 0.5,
    pMoe - 0.5,
    pTemp - 0.5,
    pAsym - 0.5,
    pObliv - 0.5,
  ];
  if (pExtra != null) votes.push(pExtra - 0.5);
  if (pFm != null) votes.push(pFm - 0.5);
  let agreeCount = 0;
  let dispersion = 0;
  for (const v of votes) {
    if (v * dir > 0) agreeCount++;
    dispersion += Math.abs(v - (pPrimary - 0.5));
  }
  const consensus = agreeCount / votes.length;

  // Sector & Macro VIX alignment
  const secAlign = Math.tanh((rawAlphaRow[5] ?? 0) * dir);
  const vixAlign = Math.tanh((rawAlphaRow[35] ?? 0) * dir);

  const out = new Float32Array(14);
  out[0] = mag;
  out[1] = consensus;
  out[2] = ctx[1] ?? 0; // Realized Vol Ratio
  out[3] = ctx[2] ?? 0.3; // VPIN Toxicity
  out[4] = ctx[0] ?? 0.4; // ADX Strength
  out[5] = ctx[3] ?? 0; // RVOL Log
  out[6] = ctx[4] ?? 0.3; // Kaufman Path Efficiency
  out[7] = ctx[5] ?? 0.5; // Session U-Clock
  out[8] = -dispersion * 2.0; // Low learner disagreement -> higher reliability
  out[9] = secAlign;
  out[10] = ctx[6] ?? 0; // Macro VIX Level Z
  out[11] = vixAlign; // Macro VIX Crush alignment with trade direction
  out[12] = ctx[7] ?? 0.5; // Structural |PDH/PDL| Distance
  out[13] = ctx[8] ?? 0.0; // Bar ATR vs 2bps Friction Room
  return out;
}
