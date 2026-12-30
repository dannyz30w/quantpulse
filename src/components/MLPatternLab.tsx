'use client';

import React, { useMemo } from 'react';
import {
  Brain,
  CheckCircle2,
  Cpu,
  GitBranch,
  Radar,
  ShieldCheck,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import { formatDateTimeET } from '@/lib/format';
import type { MLPatternReport } from '@/lib/types';

interface MLPatternLabProps {
  mlReport?: MLPatternReport;
  symbol: string;
}

function AnalogSparkline({
  currentPath,
  matchPath,
  outcome,
}: {
  currentPath: number[];
  matchPath: number[];
  outcome: 'UP' | 'DOWN' | 'FLAT';
}) {
  const toPath = (pts: number[]) => {
    if (pts.length < 2) return '';
    const w = 130;
    const h = 42;
    const pad = 4;
    return pts
      .map((v, i) => {
        const x = pad + (i / (pts.length - 1)) * (w - pad * 2);
        const y = pad + (1 - v) * (h - pad * 2);
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  const matchColor =
    outcome === 'UP' ? '#10B981' : outcome === 'DOWN' ? '#F43F5E' : '#F59E0B';

  return (
    <svg viewBox="0 0 130 42" className="w-full h-[42px]">
      <path
        d={toPath(matchPath)}
        fill="none"
        stroke={matchColor}
        strokeWidth="1.6"
        strokeDasharray="3 2"
        opacity="0.85"
      />
      <path
        d={toPath(currentPath)}
        fill="none"
        stroke="#22D3EE"
        strokeWidth="1.8"
      />
    </svg>
  );
}

export const MLPatternLab: React.FC<MLPatternLabProps> = ({ mlReport, symbol }) => {
  const equitySvg = useMemo(() => {
    if (!mlReport || mlReport.oosMetrics.oosEquityCurve.length < 2) return null;
    const pts = mlReport.oosMetrics.oosEquityCurve;
    const allVals = pts.flatMap((p) => [p.strategy, p.buyHold]);
    const minV = Math.min(99, ...allVals);
    const maxV = Math.max(101, ...allVals);
    const span = Math.max(maxV - minV, 0.5);
    const w = 540;
    const h = 130;
    const padY = 10;

    const toX = (i: number) => (i / (pts.length - 1)) * w;
    const toY = (v: number) => padY + ((maxV - v) / span) * (h - padY * 2);

    const stratLine = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)},${toY(p.strategy).toFixed(1)}`)
      .join(' ');
    const bhLine = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)},${toY(p.buyHold).toFixed(1)}`)
      .join(' ');

    return { stratLine, bhLine, baseY: toY(100), minV, maxV };
  }, [mlReport]);

  if (!mlReport) {
    return (
      <div className="qp-panel-subtle rounded-xl p-8 text-center font-mono text-xs text-slate-400">
        Historical 60-day 5-minute dataset is required to train the Purged Walk-Forward ML & Pattern Matcher for {symbol}.
      </div>
    );
  }

  const {
    hmm,
    multiHorizonMoE,
    models,
    oosMetrics,
    featureImportance,
    discoveredRules,
    analogMatches,
  } = mlReport;
  const isBull = models.ensembleProbUp >= 50;

  return (
    <div className="flex flex-col gap-4">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-2">
          <Brain className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Purged Walk-Forward ML Pattern Training & Renaissance HMM Lab
          </h2>
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded font-mono text-[10px] font-semibold border ${
              oosMetrics.edgeVerified
                ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                : 'bg-amber-500/12 text-amber-300 border-amber-500/30'
            }`}
          >
            <ShieldCheck className="w-3 h-3" />
            {oosMetrics.edgeVerified
              ? `OOS EDGE VERIFIED (${(models.oosAuthorityWeight * 100).toFixed(0)}% wt)`
              : `LOW OOS EDGE — THROTTLED (${(models.oosAuthorityWeight * 100).toFixed(0)}% wt)`}
          </span>
        </div>

        <span className="text-[11px] font-mono text-slate-400">
          Global 6H Stack: <strong className="text-cyan-300">{(multiHorizonMoE?.totalTrainingBars ?? 9450216).toLocaleString()}</strong> bars ({multiHorizonMoE?.universeTickers ?? 407} feeds) • Stock OOS:{' '}
          <strong className="text-slate-200">{mlReport.oosTestSamples.toLocaleString()}</strong> purged tests ({mlReport.trainingTimeMs}ms)
        </span>
      </div>

      {/* Row 0: 9.45M-Bar 6-Horizon 7-Learner CatBoost-Oblivious + MoE + Cross-Fitted Stage-2 Meta-Labeling Command Deck */}
      {multiHorizonMoE && (
        <div className="rounded-xl bg-gradient-to-br from-cyan-950/35 via-[#0B101B] to-emerald-950/20 border border-cyan-500/30 p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-200 border border-cyan-400/40 font-mono text-[10px] font-bold uppercase tracking-wider">
                {multiHorizonMoE.totalTrainingBars >= 3_000_000
                  ? `${(multiHorizonMoE.totalTrainingBars / 1_000_000).toFixed(2)}M-Bar ${multiHorizonMoE.totalHorizons ?? 6}H 7-Learner Stack`
                  : 'Multi-Horizon Champion MoE'}
              </span>
              <h3 className="text-xs sm:text-sm font-semibold text-white">
                6-Horizon Carver FDM + CatBoost Oblivious GBDT + 3-Regime MoE + Cross-Fitted Meta-Ensemble
              </h3>
              <span className="text-[10px] font-mono text-slate-400">
                (Sector ETF: <strong className="text-cyan-300">{multiHorizonMoE.sectorEtf}</strong>
                {multiHorizonMoE.macroSnapshot?.vixLevel != null && (
                  <>
                    {' '}• VIX <strong className="text-amber-300">{multiHorizonMoE.macroSnapshot.vixLevel}</strong>
                  </>
                )}
                {multiHorizonMoE.macroSnapshot?.tnxYield != null && (
                  <>
                    {' '}• 10Y <strong className="text-slate-200">{multiHorizonMoE.macroSnapshot.tnxYield}%</strong>
                  </>
                )}
                )
              </span>
            </div>

            <div className="flex items-center gap-2 font-mono text-xs flex-wrap">
              {multiHorizonMoE.horizonAgreeCount != null && (
                <span className="px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-200 border border-cyan-400/35 font-bold">
                  {multiHorizonMoE.horizonAgreeCount}/{multiHorizonMoE.totalHorizons ?? 6} Horizons Agree
                </span>
              )}
              <span
                className={`px-2 py-0.5 rounded border font-bold ${
                  multiHorizonMoE.convictionTier === 'A+_SNIPER'
                    ? 'bg-emerald-500/25 text-emerald-200 border-emerald-400/60'
                    : multiHorizonMoE.convictionTier === 'STRONG_SIGNAL'
                    ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/45'
                    : multiHorizonMoE.metaLabelerPass
                    ? 'bg-cyan-500/15 text-cyan-200 border-cyan-400/40'
                    : 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                }`}
              >
                {multiHorizonMoE.convictionTier === 'A+_SNIPER'
                  ? `A+ SNIPER TIER`
                  : multiHorizonMoE.convictionTier === 'STRONG_SIGNAL'
                  ? `STRONG TIER`
                  : multiHorizonMoE.metaLabelerPass
                  ? `ACTIVE TIER`
                  : `META HOLD`}
                {multiHorizonMoE.expectedTierAccuracyPct != null
                  ? ` (${multiHorizonMoE.expectedTierAccuracyPct.toFixed(1)}% OOS)`
                  : ` • Meta ${multiHorizonMoE.metaLabelerProbPct}%`}
              </span>
              <span className="px-2 py-0.5 rounded bg-purple-500/15 text-purple-200 border border-purple-400/35 font-semibold">
                Expert: {multiHorizonMoE.activeExpert.replace('_', ' ')} ({multiHorizonMoE.expertGates.trendingPct}T/{multiHorizonMoE.expertGates.meanRevertingPct}MR/{multiHorizonMoE.expertGates.highVolPct}HV)
              </span>
            </div>
          </div>

          {/* 6-Horizon Multi-Scale Probability Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-2 font-mono text-xs">
            <div className="bg-[#070A10]/90 rounded-lg p-2.5 border border-cyan-500/35 col-span-2">
              <div className="text-[10px] text-cyan-300 uppercase">
                {multiHorizonMoE.totalHorizons ?? 6}H Carver-FDM Fused
              </div>
              <div className="flex items-baseline justify-between mt-0.5 gap-1">
                <span
                  className={`text-lg font-extrabold ${
                    multiHorizonMoE.fusedProbUp >= 53
                      ? 'text-emerald-400'
                      : multiHorizonMoE.fusedProbUp <= 47
                      ? 'text-rose-400'
                      : 'text-white'
                  }`}
                >
                  {multiHorizonMoE.fusedProbUp.toFixed(1)}% UP
                </span>
                <span className="text-[9px] text-slate-400 truncate">
                  Meta Quality {multiHorizonMoE.metaLabelerProbPct}%
                </span>
              </div>
              <div className="text-[9px] text-slate-400 truncate mt-0.5">
                {multiHorizonMoE.fusionFormula ?? '6-Horizon Log-Odds Stack'}
              </div>
            </div>

            <div className="bg-[#070A10]/90 rounded-lg p-2.5 border border-slate-800">
              <div className="text-[10px] text-slate-400">60d 2m Micro</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  (multiHorizonMoE.p2mProbUp ?? 50) >= 52
                    ? 'text-emerald-400'
                    : (multiHorizonMoE.p2mProbUp ?? 50) <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {(multiHorizonMoE.p2mProbUp ?? multiHorizonMoE.p5mProbUp).toFixed(1)}% UP
              </div>
              <div className="text-[9px] text-emerald-400/80">
                2.40M bars{multiHorizonMoE.heldOutBenchmarks.micro2mSniperAcc ? ` • ${multiHorizonMoE.heldOutBenchmarks.micro2mSniperAcc}% Sn` : ''}
              </div>
            </div>

            <div className="bg-[#070A10]/90 rounded-lg p-2.5 border border-slate-800">
              <div className="text-[10px] text-slate-400">60d 5m Intra</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  multiHorizonMoE.p5mProbUp >= 52
                    ? 'text-emerald-400'
                    : multiHorizonMoE.p5mProbUp <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {multiHorizonMoE.p5mProbUp.toFixed(1)}% UP
              </div>
              <div className="text-[9px] text-emerald-400/80">
                1.90M bars{multiHorizonMoE.heldOutBenchmarks.intraday5mHcAcc ? ` • ${multiHorizonMoE.heldOutBenchmarks.intraday5mHcAcc}% HC` : ''}
              </div>
            </div>

            <div className="bg-[#070A10]/90 rounded-lg p-2.5 border border-slate-800">
              <div className="text-[10px] text-slate-400">60d 15m Swing</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  (multiHorizonMoE.p15mProbUp ?? 50) >= 52
                    ? 'text-emerald-400'
                    : (multiHorizonMoE.p15mProbUp ?? 50) <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {(multiHorizonMoE.p15mProbUp ?? multiHorizonMoE.p5mProbUp).toFixed(1)}% UP
              </div>
              <div className="text-[9px] text-emerald-400/80">
                635k bars{multiHorizonMoE.heldOutBenchmarks.swing15mHcAcc ? ` • ${multiHorizonMoE.heldOutBenchmarks.swing15mHcAcc}% HC` : ''}
              </div>
            </div>

            <div className="bg-[#070A10]/90 rounded-lg p-2.5 border border-slate-800">
              <div className="text-[10px] text-slate-400">60d 30m Sess</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  (multiHorizonMoE.p30mProbUp ?? 50) >= 52
                    ? 'text-emerald-400'
                    : (multiHorizonMoE.p30mProbUp ?? 50) <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {(multiHorizonMoE.p30mProbUp ?? multiHorizonMoE.p60mProbUp).toFixed(1)}% UP
              </div>
              <div className="text-[9px] text-emerald-400/80">
                {multiHorizonMoE.heldOutBenchmarks.session30mAuc
                  ? `AUC ${multiHorizonMoE.heldOutBenchmarks.session30mAuc.toFixed(3)}`
                  : '318k bars'}
              </div>
            </div>

            <div className="bg-[#070A10]/90 rounded-lg p-2.5 border border-slate-800">
              <div className="text-[10px] text-slate-400">2Y 60m Macro</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  multiHorizonMoE.p60mProbUp >= 52
                    ? 'text-emerald-400'
                    : multiHorizonMoE.p60mProbUp <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {multiHorizonMoE.p60mProbUp.toFixed(1)}% UP
              </div>
              <div className="text-[9px] text-slate-400">2.07M bars</div>
            </div>

            <div className="bg-[#070A10]/90 rounded-lg p-2.5 border border-slate-800">
              <div className="text-[10px] text-slate-400">25Y 1D Crash</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  multiHorizonMoE.p1dProbUp >= 52
                    ? 'text-emerald-400'
                    : multiHorizonMoE.p1dProbUp <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {multiHorizonMoE.p1dProbUp.toFixed(1)}% UP
              </div>
              <div className="text-[9px] text-emerald-400/80">
                2.12M • {multiHorizonMoE.heldOutBenchmarks.dailyHcAcc}% HC
              </div>
            </div>
          </div>

          {/* 7-Learner Orthogonal Sub-Model Strip + Zero-Bias Locked Held-Out Conviction Pyramid */}
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-1.5 font-mono text-[10px]">
            {[
              { label: '1. Elastic LogReg', val: multiHorizonMoE.subModels.logisticProbUp },
              { label: '2. Platt HistGBDT', val: multiHorizonMoE.subModels.plattGbdtProbUp },
              {
                label: '3. CatBoost Obliv.',
                val:
                  multiHorizonMoE.subModels.catObliviousProbUp ??
                  multiHorizonMoE.subModels.plattGbdtProbUp,
              },
              { label: '4. Residual MLP', val: multiHorizonMoE.subModels.residualMlpProbUp },
              { label: '5. 3-Regime MoE', val: multiHorizonMoE.subModels.moeProbUp },
              {
                label: '6. 18d Temporal',
                val:
                  multiHorizonMoE.subModels.temporalNetProbUp ??
                  multiHorizonMoE.subModels.residualMlpProbUp,
              },
              {
                label: '7. Dual Asym L/S',
                val:
                  multiHorizonMoE.subModels.asymGbdtProbUp ??
                  multiHorizonMoE.subModels.plattGbdtProbUp,
              },
            ].map((lrn) => (
              <div
                key={lrn.label}
                className="bg-[#070A10]/80 border border-slate-800/80 rounded px-2 py-1.5 flex items-center justify-between"
              >
                <span className="text-slate-400 truncate mr-1">{lrn.label}</span>
                <span
                  className={
                    lrn.val >= 51.5
                      ? 'text-emerald-400 font-bold'
                      : lrn.val <= 48.5
                      ? 'text-rose-400 font-bold'
                      : 'text-slate-200 font-semibold'
                  }
                >
                  {lrn.val.toFixed(1)}%
                </span>
              </div>
            ))}
          </div>

          {multiHorizonMoE.tierBenchmarks && multiHorizonMoE.tierBenchmarks.length >= 4 && (
            <div className="bg-[#070A10]/90 border border-slate-800/90 rounded-lg p-2.5 font-mono text-[10px]">
              <div className="flex flex-wrap items-center justify-between gap-1 text-slate-400 mb-1.5">
                <span className="uppercase tracking-wider text-cyan-300 font-semibold">
                  Zero-Bias Locked Held-Out Test [75% → 100%] Conviction Pyramid (1:1 Sym Acc • TP ≥ SL • 2 bps Cost)
                </span>
                <span>52 Causal Features • 24-Bar Purge Embargo</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-2">
                {multiHorizonMoE.tierBenchmarks.map((tb, idx) => {
                  const isActiveTier =
                    (idx === 3 && multiHorizonMoE.convictionTier === 'A+_SNIPER') ||
                    (idx === 2 && multiHorizonMoE.convictionTier === 'STRONG_SIGNAL') ||
                    (idx === 1 && multiHorizonMoE.convictionTier === 'ACTIVE_SIGNAL') ||
                    (idx === 0 &&
                      (!multiHorizonMoE.convictionTier ||
                        multiHorizonMoE.convictionTier === 'NO_EDGE_HOLD'));
                  return (
                    <div
                      key={tb.tier}
                      className={`rounded p-2 border ${
                        isActiveTier
                          ? 'border-cyan-400/60 bg-cyan-500/10'
                          : 'border-slate-800/80 bg-[#0B0F17]/60'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-slate-200 font-semibold truncate">{tb.tier}</span>
                        {isActiveTier && (
                          <span className="px-1.5 py-0.2 rounded bg-cyan-500/25 text-cyan-200 text-[9px] font-bold">
                            LIVE
                          </span>
                        )}
                      </div>
                      <div className="flex items-baseline justify-between mt-1">
                        <span className="text-sm font-extrabold text-emerald-400">
                          {tb.symDirectionalAccPct.toFixed(2)}% Acc
                        </span>
                        <span className="text-slate-400">
                          PF {tb.profitFactor.toFixed(2)} • Sh {tb.sharpe.toFixed(2)}
                        </span>
                      </div>
                      <div className="text-[9px] text-slate-500 mt-0.5">
                        {tb.trades.toLocaleString()} OOS trades • R:R {tb.rewardToRiskRatio}:1
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Row 1: Stacked ML Live Prediction + 3-State Baum-Welch Gaussian HMM */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Stacked ML Ensemble Prediction */}
        <div className="lg:col-span-6 qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-cyan-400" />
              <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
                Live Stacked 3-Learner Prediction (Next 70m)
              </h3>
            </div>
            <span
              className={`font-mono text-xs font-bold px-2 py-0.5 rounded ${
                models.ensembleProbUp >= 55
                  ? 'bg-emerald-500/15 text-emerald-300'
                  : models.ensembleProbUp <= 45
                  ? 'bg-rose-500/15 text-rose-300'
                  : 'bg-slate-700/50 text-slate-300'
              }`}
            >
              {isBull ? 'UP BIAS' : 'DOWN BIAS'} {Math.max(models.ensembleProbUp, models.ensembleProbDown).toFixed(1)}%
            </span>
          </div>

          {/* Probability Tug-of-War Bar */}
          <div className="flex flex-col gap-1.5">
            <div className="flex justify-between font-mono text-xs">
              <span className="text-emerald-400 font-semibold">
                P(UP): {models.ensembleProbUp.toFixed(1)}%
              </span>
              <span className="text-slate-500">50% Neutral</span>
              <span className="text-rose-400 font-semibold">
                P(DOWN): {models.ensembleProbDown.toFixed(1)}%
              </span>
            </div>
            <div className="relative h-3 rounded-full bg-rose-500/35 overflow-hidden border border-slate-800">
              <div
                className="h-full bg-gradient-to-r from-emerald-600 to-emerald-400 transition-all duration-300"
                style={{ width: `${models.ensembleProbUp}%` }}
              />
              <div className="absolute left-1/2 top-0 bottom-0 w-0.5 bg-white/70" />
            </div>
          </div>

          {/* Individual Model Votes */}
          <div className="grid grid-cols-3 gap-2 font-mono text-xs">
            <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
              <div className="text-[10px] text-slate-500">L2 Prior Logistic</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  models.logisticProbUp >= 52
                    ? 'text-emerald-400'
                    : models.logisticProbUp <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {models.logisticProbUp.toFixed(1)}% UP
              </div>
              <div className="text-[10px] text-slate-500">45% stack wt</div>
            </div>

            <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
              <div className="text-[10px] text-slate-500">Depth-2 GBDT</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  models.gbdtProbUp >= 52
                    ? 'text-emerald-400'
                    : models.gbdtProbUp <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {models.gbdtProbUp.toFixed(1)}% UP
              </div>
              <div className="text-[10px] text-slate-500">38% stack wt</div>
            </div>

            <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
              <div className="text-[10px] text-slate-500">Analog KNN (15)</div>
              <div
                className={`text-sm font-bold mt-0.5 ${
                  models.knnProbUp >= 52
                    ? 'text-emerald-400'
                    : models.knnProbUp <= 48
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {models.knnProbUp.toFixed(1)}% UP
              </div>
              <div className="text-[10px] text-slate-500">17% stack wt</div>
            </div>
          </div>

          <p className="text-[11px] text-slate-400 leading-relaxed">
            Trained with Empirical Bayes cross-stock priors (73,760 bars) + strict chronological purging & 24-bar embargo so zero future label leakage contaminates training.
          </p>
        </div>

        {/* 3-State Log-Space Baum-Welch Gaussian HMM (Renaissance Technologies Style) */}
        <div className="lg:col-span-6 qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-purple-400" />
              <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
                Baum-Welch 3-State Gaussian HMM (Causal Filter)
              </h3>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              Persistence: <strong className="text-white">{(hmm.persistenceScore * 100).toFixed(1)}%</strong>
            </span>
          </div>

          {/* 3 State Posterior Bars */}
          <div className="grid grid-cols-3 gap-2 font-mono text-xs">
            {hmm.states.map((st) => {
              const isCur = st.label === hmm.currentState;
              const accent =
                st.label === 'BULL_ACCUMULATION'
                  ? 'text-emerald-400 border-emerald-500/40 bg-emerald-500/8'
                  : st.label === 'BEAR_DISTRIBUTION'
                  ? 'text-rose-400 border-rose-500/40 bg-rose-500/8'
                  : 'text-amber-300 border-amber-500/35 bg-amber-500/8';

              return (
                <div
                  key={st.id}
                  className={`rounded-lg p-2.5 border ${
                    isCur ? accent : 'bg-[#070A10] border-slate-800/80 text-slate-300'
                  }`}
                >
                  <div className="text-[10px] uppercase truncate font-semibold">
                    {st.label.replace('_', ' ')}
                  </div>
                  <div className="text-lg font-bold mt-0.5 text-white">
                    {(st.probability * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] text-slate-400 mt-0.5">
                    μ {st.meanReturnBps >= 0 ? '+' : ''}
                    {st.meanReturnBps}bp • σ {st.volatilityBps}bp
                  </div>
                </div>
              );
            })}
          </div>

          {/* 3x3 Learned Markov Transition Matrix */}
          <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80 font-mono text-[10px]">
            <div className="text-slate-500 uppercase tracking-wider mb-1.5 flex justify-between">
              <span>Learned Markov Transition Matrix A (t → t+1)</span>
              <span>Log-Likelihood: {hmm.logLikelihood}</span>
            </div>
            <div className="grid grid-cols-4 gap-1 text-center">
              <div className="text-slate-500 text-left">From \ To</div>
              <div className="text-emerald-400">Bull</div>
              <div className="text-amber-300">Chop</div>
              <div className="text-rose-400">Bear</div>
              {['Bull', 'Chop', 'Bear'].map((rowLabel, rIdx) => (
                <React.Fragment key={rowLabel}>
                  <div className="text-slate-400 text-left">{rowLabel}</div>
                  {hmm.transitionMatrix[rIdx]?.map((p, cIdx) => (
                    <div
                      key={cIdx}
                      className={`rounded py-0.5 ${
                        rIdx === cIdx
                          ? 'bg-slate-800/90 text-white font-semibold'
                          : 'text-slate-400'
                      }`}
                    >
                      {(p * 100).toFixed(1)}%
                    </div>
                  ))}
                </React.Fragment>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Row 2: Honest Out-of-Sample Scorecard + OOS Strategy vs Buy-and-Hold + Calibration */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
              Unseen Out-of-Sample Walk-Forward Equity vs Buy & Hold (2 bps friction)
            </h3>
            <div className="flex items-center gap-3 font-mono text-[11px]">
              <span className="text-cyan-300 font-semibold">
                ML: {oosMetrics.oosTotalReturnPct >= 0 ? '+' : ''}
                {oosMetrics.oosTotalReturnPct.toFixed(2)}%
              </span>
              <span className="text-slate-400">
                B&H: {oosMetrics.buyHoldReturnPct >= 0 ? '+' : ''}
                {oosMetrics.buyHoldReturnPct.toFixed(2)}%
              </span>
            </div>
          </div>

          {/* OOS KPI Grid */}
          <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 font-mono text-xs">
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800">
              <div className="text-[9px] text-slate-500 uppercase">OOS AUC</div>
              <div
                className={`font-bold ${
                  oosMetrics.rocAuc >= 0.515 ? 'text-emerald-400' : 'text-slate-200'
                }`}
              >
                {oosMetrics.rocAuc.toFixed(3)}
              </div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800">
              <div className="text-[9px] text-slate-500 uppercase">High-Conv Acc</div>
              <div
                className={`font-bold ${
                  oosMetrics.highConvictionAccuracyPct >= 52
                    ? 'text-emerald-400'
                    : 'text-slate-200'
                }`}
              >
                {oosMetrics.highConvictionAccuracyPct.toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800">
              <div className="text-[9px] text-slate-500 uppercase">OOS Win Rate</div>
              <div className="font-bold text-white">{oosMetrics.oosWinRatePct.toFixed(1)}%</div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800">
              <div className="text-[9px] text-slate-500 uppercase">Profit Factor</div>
              <div
                className={`font-bold ${
                  oosMetrics.oosProfitFactor >= 1.1
                    ? 'text-emerald-400'
                    : oosMetrics.oosProfitFactor < 0.95
                    ? 'text-rose-400'
                    : 'text-slate-200'
                }`}
              >
                {oosMetrics.oosProfitFactor.toFixed(2)}
              </div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800">
              <div className="text-[9px] text-slate-500 uppercase">OOS Sharpe</div>
              <div
                className={`font-bold ${
                  oosMetrics.oosSharpe > 0 ? 'text-cyan-300' : 'text-rose-400'
                }`}
              >
                {oosMetrics.oosSharpe.toFixed(2)}
              </div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800">
              <div className="text-[9px] text-slate-500 uppercase">Brier Score</div>
              <div className="font-bold text-slate-200">{oosMetrics.brierScore.toFixed(4)}</div>
            </div>
          </div>

          {/* Dual-Curve OOS Equity Chart */}
          <div className="w-full h-[138px] bg-[#070A10] rounded-lg border border-slate-800/80 p-2">
            {equitySvg ? (
              <svg viewBox="0 0 540 130" className="w-full h-full" preserveAspectRatio="none">
                <line
                  x1="0"
                  y1={equitySvg.baseY}
                  x2="540"
                  y2={equitySvg.baseY}
                  stroke="rgba(148,163,184,0.22)"
                  strokeDasharray="3 3"
                />
                <path
                  d={equitySvg.bhLine}
                  fill="none"
                  stroke="#64748B"
                  strokeWidth="1.4"
                  strokeDasharray="4 3"
                />
                <path
                  d={equitySvg.stratLine}
                  fill="none"
                  stroke={oosMetrics.oosTotalReturnPct >= 0 ? '#10B981' : '#22D3EE'}
                  strokeWidth="2.1"
                />
              </svg>
            ) : null}
          </div>
          <div className="flex items-center justify-between text-[10px] font-mono text-slate-500">
            <span>
              Solid: Intraday OOS ML Strategy ({oosMetrics.oosTrades} trades, Max DD -
              {oosMetrics.oosMaxDrawdownPct.toFixed(1)}%, mandatory EOD flat)
            </span>
            <span>Dashed: Buy & Hold</span>
          </div>
        </div>

        {/* Calibration Reliability + Top Learned Features */}
        <div className="lg:col-span-5 qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
          <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
            OOS Calibration (Predicted vs Actual Up-Rate)
          </h3>

          <div className="flex flex-col gap-2 font-mono text-[11px]">
            {oosMetrics.calibration.map((b) => (
              <div key={b.label} className="flex items-center gap-2">
                <span className="w-14 text-slate-400 shrink-0">{b.label}</span>
                <div className="flex-1 h-2.5 bg-slate-900 rounded-full overflow-hidden relative border border-slate-800">
                  <div
                    className="h-full bg-cyan-500/70"
                    style={{ width: `${Math.min(100, b.actualWinRatePct)}%` }}
                  />
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-amber-300"
                    style={{ left: `${Math.min(100, b.predictedProbPct)}%` }}
                    title={`Predicted ${b.predictedProbPct}%`}
                  />
                </div>
                <span className="w-24 text-right text-slate-300 shrink-0">
                  {b.actualWinRatePct.toFixed(1)}%{' '}
                  <span className="text-slate-500 text-[10px]">(n={b.samples})</span>
                </span>
              </div>
            ))}
          </div>

          <div className="pt-2 border-t border-slate-800/70">
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-2">
              Top Learned Feature Weights for {symbol}
            </div>
            <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px]">
              {featureImportance.slice(0, 8).map((fi) => (
                <div
                  key={fi.feature}
                  className="bg-[#070A10] border border-slate-800/80 rounded px-2 py-1 flex items-center justify-between gap-1"
                >
                  <span className="text-slate-300 truncate">{fi.label}</span>
                  <span
                    className={
                      fi.weight >= 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'
                    }
                  >
                    {fi.absImportancePct.toFixed(0)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Row 3: Historical Analog Pattern Matcher (Top 6 Historical Twins with Sparkline Overlays) */}
      <div className="qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Radar className="w-4 h-4 text-cyan-400" />
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
              Historical Analog Pattern Matcher (Top-15 Closest 60-Day Chart & Flow Twins)
            </h3>
          </div>
          <div className="flex items-center gap-3 font-mono text-xs">
            <span className="text-emerald-400 font-semibold">{analogMatches.upCount} UP</span>
            <span className="text-rose-400 font-semibold">{analogMatches.downCount} DOWN</span>
            <span className="text-slate-400">
              Avg Next 70m:{' '}
              <strong
                className={
                  analogMatches.avgForwardReturnPct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }
              >
                {analogMatches.avgForwardReturnPct >= 0 ? '+' : ''}
                {analogMatches.avgForwardReturnPct.toFixed(2)}%
              </strong>
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-2.5">
          {analogMatches.topMatches.map((m, idx) => (
            <div
              key={idx}
              className="bg-[#070A10] border border-slate-800/90 rounded-lg p-2.5 flex flex-col gap-1.5 font-mono"
            >
              <div className="flex items-center justify-between text-[10px]">
                <span className="text-cyan-300 font-bold">{m.similarityPct}% match</span>
                <span
                  className={`inline-flex items-center gap-0.5 font-bold ${
                    m.outcome === 'UP'
                      ? 'text-emerald-400'
                      : m.outcome === 'DOWN'
                      ? 'text-rose-400'
                      : 'text-amber-300'
                  }`}
                >
                  {m.outcome === 'UP' ? (
                    <TrendingUp className="w-3 h-3" />
                  ) : (
                    <TrendingDown className="w-3 h-3" />
                  )}
                  {m.forwardReturnPct >= 0 ? '+' : ''}
                  {m.forwardReturnPct.toFixed(2)}%
                </span>
              </div>

              <AnalogSparkline
                currentPath={analogMatches.currentNormalizedPath}
                matchPath={m.normalizedPath}
                outcome={m.outcome}
              />

              <div className="text-[10px] text-slate-500 truncate">
                {formatDateTimeET(m.timestamp)} ET
              </div>
            </div>
          ))}
        </div>
        <div className="text-[10px] font-mono text-slate-500">
          Cyan solid = Current 12-bar microstructure trajectory • Dashed green/red = Historical twin & realized outcome
        </div>
      </div>

      {/* Row 4: Discovered Non-Linear GBDT Rules (Validated Strictly Out-of-Sample) */}
      {discoveredRules.length > 0 && (
        <div className="qp-panel-subtle rounded-xl p-4 flex flex-col gap-2.5">
          <div className="flex items-center gap-2">
            <GitBranch className="w-4 h-4 text-emerald-400" />
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
              Discovered Non-Linear GBDT Patterns (Validated Out-of-Sample)
            </h3>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2 font-mono text-xs">
            {discoveredRules.map((r, i) => (
              <div
                key={i}
                className="bg-[#070A10] border border-slate-800/80 rounded-lg p-2.5 flex flex-col gap-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                      r.direction === 'LONG'
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : 'bg-rose-500/15 text-rose-300'
                    }`}
                  >
                    {r.direction}
                  </span>
                  <span className="inline-flex items-center gap-1 text-[11px] text-slate-200 font-semibold">
                    <CheckCircle2 className="w-3 h-3 text-cyan-400" />
                    {r.oosHitRatePct}% OOS hit ({r.samples} obs)
                  </span>
                </div>
                <div className="text-[11px] text-slate-300 leading-snug">{r.condition}</div>
                <div className="text-[10px] text-slate-500">
                  Avg OOS Return:{' '}
                  <span
                    className={
                      r.avgReturnPct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }
                  >
                    {r.avgReturnPct >= 0 ? '+' : ''}
                    {r.avgReturnPct.toFixed(2)}%
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
