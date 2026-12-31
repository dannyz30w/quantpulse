import { fetchMarketBundle } from '../src/lib/marketData';
import { runQuantAnalysis, runReplayAnalysis } from '../src/lib/quantEngine';
import {
  calculateHurstExponent,
  calculateOUHalfLife,
  calculateVarianceRatio,
  studentT4CDF,
} from '../src/lib/quantMath';

function assert(cond: boolean, msg: string) {
  if (!cond) {
    throw new Error(`ASSERTION FAILED: ${msg}`);
  }
}

async function runTests() {
  console.log('=== 1. Synthetic Mathematical Primitive Verification ===');

  // Verify Student-t(4) CDF exact properties
  assert(Math.abs(studentT4CDF(0) - 0.5) < 1e-9, 'studentT4CDF(0) === 0.5');
  assert(
    Math.abs(studentT4CDF(2.0) + studentT4CDF(-2.0) - 1.0) < 1e-9,
    'studentT4CDF symmetry'
  );
  assert(studentT4CDF(3.0) > 0.97 && studentT4CDF(3.0) < 0.995, 'studentT4CDF fat tail at +3');

  // Verify Hurst & OU Half-Life on synthetic mean-reverting AR(1) series
  const mrSeries: number[] = [100];
  let seed = 42;
  const randn = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    const u1 = Math.max(1e-6, seed / 4294967296);
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    const u2 = seed / 4294967296;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  for (let i = 1; i < 160; i++) {
    const prev = mrSeries[i - 1];
    mrSeries.push(prev + 0.35 * (100 - prev) + randn() * 0.4);
  }
  const hMR = calculateHurstExponent(mrSeries);
  const ouMR = calculateOUHalfLife(mrSeries);
  console.log(`Synthetic Mean-Reverting: H=${hMR.toFixed(3)}, OU HL=${ouMR.halfLifeBars?.toFixed(2)} bars`);
  assert(hMR < 0.45, `Expected H < 0.45 for mean-reverting series, got ${hMR}`);
  assert(ouMR.halfLifeBars != null && ouMR.halfLifeBars < 10, 'Expected fast OU half-life');

  // Verify Hurst & Variance Ratio on persistent trending series
  const trendSeries: number[] = [100];
  let drift = 0.08;
  for (let i = 1; i < 160; i++) {
    drift = 0.75 * drift + 0.06 + randn() * 0.04;
    trendSeries.push(trendSeries[i - 1] * Math.exp(drift / 100));
  }
  const hTrend = calculateHurstExponent(trendSeries);
  const vrTrend = calculateVarianceRatio(trendSeries, 5);
  console.log(`Synthetic Trending: H=${hTrend.toFixed(3)}, VR(5)=${vrTrend.vr.toFixed(3)}`);
  assert(hTrend > 0.55, `Expected H > 0.55 for trending series, got ${hTrend}`);
  assert(vrTrend.vr > 1.05, `Expected VR(5) > 1.05 for trending series, got ${vrTrend.vr}`);

  console.log('\n=== 2. Live Multi-Asset End-to-End Quant Engine Verification ===');
  const symbols = ['NVDA', 'AAPL', 'SPY', 'BTC-USD'];
  for (const sym of symbols) {
    const bundle = await fetchMarketBundle(sym, '1m', false);
    const res = runQuantAnalysis(bundle);

    const weightSum = res.factors.reduce((a, f) => a + f.weight, 0);
    assert(Math.abs(weightSum - 1.0) < 1e-6, `${sym} weights must sum to 1.0 (got ${weightSum})`);
    assert(Number.isFinite(res.compositeScore), `${sym} compositeScore finite`);
    assert(
      res.compositeScore >= -100 && res.compositeScore <= 100,
      `${sym} compositeScore in [-100, 100]`
    );
    assert(res.confidence >= 0 && res.confidence <= 100, `${sym} confidence in [0, 100]`);
    assert(res.volumeProfile.vah >= res.volumeProfile.poc && res.volumeProfile.poc >= res.volumeProfile.val, `${sym} VAH >= POC >= VAL`);
    assert(res.regime.vpin >= 0 && res.regime.vpin <= 1, `${sym} VPIN in [0, 1]`);

    // Verify new Elite & ML Pattern modules
    assert(res.factors.length === 10, `${sym} should have 10 orthogonal factors`);
    assert(res.avellaneda != null, `${sym} Avellaneda-Lee metrics present`);
    assert(res.elitePatterns != null, `${sym} Elite patterns present`);
    assert(
      res.elitePatterns!.carverForecastCapped >= -20 &&
        res.elitePatterns!.carverForecastCapped <= 20,
      `${sym} Carver forecast in [-20, 20]`
    );
    if (res.mlReport) {
      const hmmProbSum = res.mlReport.hmm.states.reduce((a, s) => a + s.probability, 0);
      assert(Math.abs(hmmProbSum - 1.0) < 0.02, `${sym} HMM state probs sum to 1 (got ${hmmProbSum})`);
      assert(
        res.mlReport.oosMetrics.rocAuc >= 0.1 && res.mlReport.oosMetrics.rocAuc <= 0.99,
        `${sym} OOS AUC valid`
      );
      assert(
        res.mlReport.models.ensembleProbUp >= 5 && res.mlReport.models.ensembleProbUp <= 95,
        `${sym} ML prob valid`
      );
      if (res.mlReport.multiHorizonMoE) {
        const mh = res.mlReport.multiHorizonMoE;
        assert(mh.fusedProbUp >= 5 && mh.fusedProbUp <= 95, `${sym} 6H MoE prob valid`);
        assert(mh.metaLabelerProbPct >= 1 && mh.metaLabelerProbPct <= 99, `${sym} Meta prob valid`);
        assert(mh.convictionTier != null, `${sym} convictionTier present`);
      }
    }

    // Check Replay consistency
    const replay = runReplayAnalysis(res, Math.floor(res.bars.length * 0.6));
    assert(Number.isFinite(replay.compositeScore), `${sym} replay score finite`);
    assert(replay.bars.length === Math.floor(res.bars.length * 0.6), `${sym} replay bar slice exact`);

    const mh = res.mlReport?.multiHorizonMoE;
    const mlTag = mh
      ? `6H_9L=${mh.fusedProbUp}% (${mh.horizonAgreeCount ?? 0}/${mh.totalHorizons ?? 6}H ${mh.primary9AgreeCount ?? 0}/${mh.totalLearners ?? 9}L Tier=${mh.convictionTier ?? 'n/a'} 2m:${mh.p2mProbUp ?? 'n/a'}% 5m:${mh.p5mProbUp}% 15m:${mh.p15mProbUp ?? 'n/a'}% 30m:${mh.p30mProbUp ?? 'n/a'}% 60m:${mh.p60mProbUp}% 1d:${mh.p1dProbUp}%) Meta=${mh.metaLabelerProbPct}%`
      : 'ML=N/A';

    console.log(
      `${sym.padEnd(8)} | $${res.meta.currentPrice.toFixed(2).padStart(9)} | ${res.verdict.padEnd(11)} | Score ${String(res.compositeScore).padStart(5)} | Conf ${res.confidence}% | s=${res.avellaneda!.sScore.toFixed(2)} | ${mlTag}`
    );
  }

  console.log('\nALL QUANTITATIVE VERIFICATION TESTS PASSED!');
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
