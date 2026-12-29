import fs from 'node:fs';
import path from 'node:path';
import {
  ML_FEATURE_META,
  buildCausalFeatureMatrix,
  runPurgedWalkForwardMLTraining,
  trainDepth2GBDT,
  trainPriorShrunkLogistic,
} from '../src/lib/mlPatternEngine';
import type { OHLCVBar } from '../src/lib/types';

const UNIVERSE = [
  'NVDA',
  'AAPL',
  'MSFT',
  'TSLA',
  'AMD',
  'META',
  'AMZN',
  'GOOGL',
  'SPY',
  'QQQ',
  'IWM',
  'JPM',
  'XOM',
  'PLTR',
  'NFLX',
  'COIN',
];

const HEADERS = {
  'User-Agent':
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
};

async function fetch5m60d(symbol: string): Promise<OHLCVBar[]> {
  const urls = [
    `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(
      symbol
    )}?interval=5m&range=60d&includePrePost=false`,
    `https://query2.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(
      symbol
    )}?interval=5m&range=60d&includePrePost=false`,
  ];
  let res: Response | null = null;
  for (const url of urls) {
    try {
      const r = await fetch(url, { headers: HEADERS, signal: AbortSignal.timeout(10000) });
      if (r.ok) {
        res = r;
        break;
      }
    } catch {
      // retry next host
    }
  }
  if (!res) throw new Error(`HTTP fetch failed for ${symbol}`);
  const json = (await res.json()) as {
    chart?: {
      result?: Array<{
        timestamp?: number[];
        indicators?: {
          quote?: Array<{
            open?: Array<number | null>;
            high?: Array<number | null>;
            low?: Array<number | null>;
            close?: Array<number | null>;
            volume?: Array<number | null>;
          }>;
        };
      }>;
    };
  };
  const r = json.chart?.result?.[0];
  const ts = r?.timestamp ?? [];
  const q = r?.indicators?.quote?.[0];
  const bars: OHLCVBar[] = [];
  for (let i = 0; i < ts.length; i++) {
    const o = q?.open?.[i];
    const h = q?.high?.[i];
    const l = q?.low?.[i];
    const c = q?.close?.[i];
    const v = q?.volume?.[i] ?? 0;
    if (o == null || h == null || l == null || c == null || o <= 0 || c <= 0) continue;
    bars.push({
      time: ts[i],
      open: o,
      high: Math.max(h, o, c),
      low: Math.min(l, o, c),
      close: c,
      volume: Number.isFinite(v) && v >= 0 ? v : 0,
    });
  }
  return bars;
}

async function main() {
  console.log('========================================================================');
  console.log('  QUANTPULSE INSTITUTIONAL MULTI-ASSET TRAINING & PURGED OOS BENCHMARK');
  console.log('========================================================================\n');

  console.log(`Downloading 60-day 5m historical datasets for ${UNIVERSE.length} institutional tickers...`);
  const spyBars = await fetch5m60d('SPY');
  console.log(`Benchmark SPY loaded: ${spyBars.length} bars\n`);

  const datasets: Array<{ symbol: string; bars: OHLCVBar[] }> = [];
  for (const sym of UNIVERSE) {
    try {
      const bars = sym === 'SPY' ? spyBars : await fetch5m60d(sym);
      if (bars.length >= 1000) {
        datasets.push({ symbol: sym, bars });
      }
    } catch (err) {
      console.warn(`Skipped ${sym}:`, err instanceof Error ? err.message : err);
    }
  }

  const totalBars = datasets.reduce((a, d) => a + d.bars.length, 0);
  console.log(
    `Loaded ${datasets.length} tickers totaling ${totalBars.toLocaleString()} historical 5-minute bars.\n`
  );

  // STAGE 1: STRICT CHRONOLOGICAL POOLED PRIOR TRAINING (FIRST 45% OF TIME ONLY — ZERO OOS LEAKAGE!)
  console.log('Stage 1: Learning cross-stock global priors strictly on earliest 45% chronological split...');
  const pooledFeatures: number[][] = [];
  const pooledLabelsArr: number[] = [];

  for (const ds of datasets) {
    const prep = buildCausalFeatureMatrix(ds.bars, spyBars);
    const cutoff = Math.floor(ds.bars.length * 0.45) - 24; // 24-bar purge before OOS region!
    for (let t = 55; t < cutoff; t++) {
      if (prep.labels[t] !== 0) {
        pooledFeatures.push(prep.features[t]);
        pooledLabelsArr.push(prep.labels[t]);
      }
    }
  }

  const pooledLabels = new Int8Array(pooledLabelsArr);
  const allTrainIdx = Array.from({ length: pooledFeatures.length }, (_, i) => i);
  const globalPriorModel = trainPriorShrunkLogistic(
    pooledFeatures,
    pooledLabels,
    allTrainIdx,
    undefined,
    40.0
  );
  const globalGbdtModel = trainDepth2GBDT(
    pooledFeatures,
    pooledLabels,
    allTrainIdx,
    24,
    0.05,
    180.0
  );

  console.log(
    `Pooled cross-stock LogReg + Depth-2 GBDT (${globalGbdtModel.trees.length} trees) trained strictly on ${pooledFeatures.length.toLocaleString()} early historical bars (earliest 45% only).\n`
  );
  console.log('Top Learned Cross-Stock Feature Weights (Early Chronological Split):');
  const rankedFeatures = ML_FEATURE_META.map((m, idx) => ({
    ...m,
    w: globalPriorModel.weights[idx],
  })).sort((a, b) => Math.abs(b.w) - Math.abs(a.w));
  for (const f of rankedFeatures.slice(0, 10)) {
    console.log(
      `  ${f.label.padEnd(22)} | weight ${f.w >= 0 ? '+' : ''}${f.w.toFixed(4)}`
    );
  }

  // STAGE 2: STRICT PURGED 4-FOLD WALK-FORWARD OUT-OF-SAMPLE EVALUATION ACROSS ALL 16 TICKERS
  console.log('\nStage 2: Running 4-Fold Purged & Embargoed Walk-Forward OOS Evaluation per Ticker...\n');
  console.log(
    'SYMBOL   |  BARS | OOS_N |  AUC  | ALL_ACC | HC_ACC | OOS_WR | OOS_PF | SHARPE | OOS_RET |  B&H_RET | HMM_STATE'
  );
  console.log(
    '---------|-------|-------|-------|---------|--------|--------|--------|--------|---------|----------|-----------------'
  );

  let sumAuc = 0;
  let sumAcc = 0;
  let sumHcAcc = 0;
  let sumPf = 0;
  let sumSharpe = 0;
  let sumOosRet = 0;
  let sumBhRet = 0;
  let totalOosSamples = 0;
  let positiveEdgeCount = 0;

  for (const ds of datasets) {
    const report = runPurgedWalkForwardMLTraining(ds.symbol, ds.bars, spyBars, {
      bypassCache: true,
      customPriorWeights: globalPriorModel.weights,
      customGlobalGBDT: globalGbdtModel,
    });
    const m = report.oosMetrics;
    sumAuc += m.rocAuc;
    sumAcc += m.directionalAccuracyPct;
    sumHcAcc += m.highConvictionAccuracyPct;
    sumPf += m.oosProfitFactor;
    sumSharpe += m.oosSharpe;
    sumOosRet += m.oosTotalReturnPct;
    sumBhRet += m.buyHoldReturnPct;
    totalOosSamples += report.oosTestSamples;
    if (m.edgeVerified) positiveEdgeCount++;

    console.log(
      `${ds.symbol.padEnd(8)} | ${String(report.trainedBars).padStart(5)} | ${String(
        report.oosTestSamples
      ).padStart(5)} | ${m.rocAuc.toFixed(3)} | ${m.directionalAccuracyPct
        .toFixed(1)
        .padStart(6)}% | ${m.highConvictionAccuracyPct
        .toFixed(1)
        .padStart(5)}% | ${m.oosWinRatePct
        .toFixed(1)
        .padStart(5)}% | ${m.oosProfitFactor
        .toFixed(2)
        .padStart(6)} | ${m.oosSharpe
        .toFixed(2)
        .padStart(6)} | ${(m.oosTotalReturnPct >= 0 ? '+' : '') + m.oosTotalReturnPct.toFixed(2) + '%'} `.padEnd(
        98
      ) +
        `| ${(m.buyHoldReturnPct >= 0 ? '+' : '') + m.buyHoldReturnPct.toFixed(2) + '%'}`.padEnd(
          11
        ) +
        `| ${report.hmm.currentState}`
    );
  }

  const n = datasets.length;
  const avgAuc = Number((sumAuc / n).toFixed(3));
  const avgAcc = Number((sumAcc / n).toFixed(2));
  const avgHcAcc = Number((sumHcAcc / n).toFixed(2));
  const avgPf = Number((sumPf / n).toFixed(2));
  const avgSharpe = Number((sumSharpe / n).toFixed(2));
  const avgOosRet = Number((sumOosRet / n).toFixed(2));
  const avgBhRet = Number((sumBhRet / n).toFixed(2));

  console.log('\n========================================================================');
  console.log(`AGGREGATE OUT-OF-SAMPLE SUMMARY (${totalOosSamples.toLocaleString()} unseen test predictions):`);
  console.log(`  Mean OOS ROC-AUC:              ${avgAuc}`);
  console.log(`  Mean OOS Directional Accuracy: ${avgAcc}%`);
  console.log(`  Mean High-Conviction Accuracy: ${avgHcAcc}%`);
  console.log(`  Mean OOS Profit Factor:        ${avgPf}`);
  console.log(`  Mean OOS Sharpe Ratio:         ${avgSharpe}`);
  console.log(`  Mean OOS Strategy Return:      ${avgOosRet >= 0 ? '+' : ''}${avgOosRet}% (vs B&H ${avgBhRet >= 0 ? '+' : ''}${avgBhRet}%)`);
  console.log(`  Tickers w/ Verified OOS Edge:  ${positiveEdgeCount}/${n}`);
  console.log('========================================================================\n');

  // Persist learned cross-stock priors to src/lib/trainedPriors.json
  const outPath = path.resolve(__dirname, '../src/lib/trainedPriors.json');
  const payload = {
    trainedAt: new Date().toISOString(),
    universe: datasets.map((d) => d.symbol),
    totalBarsTrained: totalBars,
    totalOosSamples,
    aggregateOosAuc: avgAuc,
    aggregateOosAccuracyPct: avgAcc,
    aggregateHighConvictionAccPct: avgHcAcc,
    aggregateOosProfitFactor: avgPf,
    featureNames: ML_FEATURE_META.map((m) => m.key),
    priorWeights: globalPriorModel.weights.map((w) => Number(w.toFixed(5))),
    priorBias: Number(globalPriorModel.bias.toFixed(5)),
    globalGbdt: globalGbdtModel,
  };

  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2), 'utf8');
  console.log(`Saved empirically trained global priors to ${outPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
