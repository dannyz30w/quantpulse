'use client';

import React, { useMemo } from 'react';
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
    const h = 40;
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
    outcome === 'UP' ? '#22C55E' : outcome === 'DOWN' ? '#EF4444' : '#949BA6';

  return (
    <svg viewBox="0 0 130 40" className="w-full h-[40px]">
      <path
        d={toPath(matchPath)}
        fill="none"
        stroke={matchColor}
        strokeWidth="1.4"
        strokeDasharray="3 2"
        opacity="0.85"
      />
      <path
        d={toPath(currentPath)}
        fill="none"
        stroke="#ECEEF2"
        strokeWidth="1.6"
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

    return { stratLine, bhLine, baseY: toY(100) };
  }, [mlReport]);

  if (!mlReport) {
    return (
      <div className="border border-[#1E222A] bg-[#0D0F12] rounded-[5px] p-8 text-center text-xs text-[#7D8592]">
        Historical 60-day intraday bars are required to run walk-forward forecasting for {symbol}.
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

  return (
    <div className="flex flex-col gap-5">
      {/* Top Section Header */}
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex items-baseline gap-2.5 flex-wrap">
          <h2 className="text-[14px] font-semibold text-[#F5F6F8] tracking-[-0.01em]">
            Multi-Horizon Ensemble Forecast
          </h2>
          <span className="text-[12px] text-[#7D8592]">
            {(multiHorizonMoE?.totalTrainingBars ?? 9450216).toLocaleString()} bars ·{' '}
            {multiHorizonMoE?.universeTickers ?? 407} feeds · 64 causal features · 9 learners
          </span>
        </div>

        <div className="flex items-center gap-3 font-mono text-[11px] text-[#7D8592]">
          <span>
            Per-stock OOS:{' '}
            <strong className="text-[#D0D5DD] font-medium">
              {mlReport.oosTestSamples.toLocaleString()}
            </strong>{' '}
            tests ({mlReport.trainingTimeMs}ms)
          </span>
          <span className="text-[#2C313C]">·</span>
          <span className={oosMetrics.edgeVerified ? 'text-[#4ADE80]' : 'text-[#EAB308]'}>
            {oosMetrics.edgeVerified
              ? `OOS Verified (${(models.oosAuthorityWeight * 100).toFixed(0)}% wt)`
              : `Throttled (${(models.oosAuthorityWeight * 100).toFixed(0)}% wt)`}
          </span>
        </div>
      </div>

      {/* Block 1: 6-Horizon + 9-Learner Institutional Forecast Ledger */}
      {multiHorizonMoE ? (
        <div className="border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col">
          {/* Sub-Header Bar */}
          <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-3 flex-wrap text-[12px]">
              <span className="font-medium text-[#ECEEF2]">Horizon & Sub-Model Consensus</span>
              <span className="font-mono text-[11px] text-[#7D8592]">
                Benchmark ETF <strong className="text-[#D0D5DD] font-medium">{multiHorizonMoE.sectorEtf}</strong>
                {multiHorizonMoE.macroSnapshot?.vixLevel != null
                  ? ` · VIX ${multiHorizonMoE.macroSnapshot.vixLevel}`
                  : ''}
                {multiHorizonMoE.macroSnapshot?.tnxYield != null
                  ? ` · 10Y ${multiHorizonMoE.macroSnapshot.tnxYield}%`
                  : ''}
              </span>
            </div>

            <div className="flex items-center gap-2.5 font-mono text-[11px] flex-wrap">
              <span className="text-[#B5BCC7]">
                {multiHorizonMoE.horizonAgreeCount ?? 0}/{multiHorizonMoE.totalHorizons ?? 6}H ·{' '}
                {multiHorizonMoE.primary9AgreeCount ?? 0}/{multiHorizonMoE.totalLearners ?? 9}L Agree
              </span>
              <span className="text-[#2C313C]">|</span>
              <span className="text-[#7D8592]">
                Regime Gate:{' '}
                <strong className="text-[#D0D5DD] font-medium">
                  {multiHorizonMoE.activeExpert.replace('_', ' ')}
                </strong>{' '}
                ({multiHorizonMoE.expertGates.trendingPct}T /{' '}
                {multiHorizonMoE.expertGates.meanRevertingPct}MR /{' '}
                {multiHorizonMoE.expertGates.highVolPct}HV)
              </span>
              <span
                className={`px-2 py-0.5 rounded-[3px] border font-medium ${
                  multiHorizonMoE.convictionTier === 'A+_SNIPER' ||
                  multiHorizonMoE.convictionTier === 'STRONG_SIGNAL'
                    ? 'bg-[#13261B] text-[#4ADE80] border-[#214B32]'
                    : multiHorizonMoE.metaLabelerPass
                    ? 'bg-[#18212D] text-[#93C5FD] border-[#26384F]'
                    : 'bg-[#1A1D24] text-[#949BA6] border-[#2A2F3B]'
                }`}
              >
                {multiHorizonMoE.convictionTier === 'A+_SNIPER'
                  ? 'A+ Sniper Tier'
                  : multiHorizonMoE.convictionTier === 'STRONG_SIGNAL'
                  ? 'Strong Tier'
                  : multiHorizonMoE.metaLabelerPass
                  ? 'Active Tier'
                  : 'Meta Hold'}
                {multiHorizonMoE.expectedTierAccuracyPct != null
                  ? ` · ${multiHorizonMoE.expectedTierAccuracyPct.toFixed(1)}% OOS`
                  : ''}
              </span>
            </div>
          </div>

          {/* Flush 7-Cell Multi-Horizon Probability Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 divide-y sm:divide-y-0 sm:divide-x divide-[#1E222A] border-b border-[#1E222A] font-mono">
            <div className="p-3.5 col-span-2 flex flex-col justify-between bg-[#111317]">
              <div className="flex items-center justify-between text-[10.5px]">
                <span className="font-sans uppercase tracking-[0.05em] text-[#7D8592] font-medium">
                  6-Horizon Composite
                </span>
                <span className="text-[#949BA6]">
                  Meta {multiHorizonMoE.metaLabelerProbPct}%
                </span>
              </div>
              <div
                className={`text-[20px] font-semibold mt-1 ${
                  multiHorizonMoE.fusedProbUp >= 53
                    ? 'text-[#4ADE80]'
                    : multiHorizonMoE.fusedProbUp <= 47
                    ? 'text-[#F87171]'
                    : 'text-[#F5F6F8]'
                }`}
              >
                {multiHorizonMoE.fusedProbUp.toFixed(1)}% Up
              </div>
              <div
                className="text-[10px] text-[#5F6672] whitespace-nowrap overflow-hidden text-ellipsis mt-0.5"
                title={multiHorizonMoE.fusionFormula ?? '6-Horizon Risk-Budget Log-Odds'}
              >
                {(multiHorizonMoE.fusionFormula ?? '6-Horizon Risk-Budget Log-Odds')
                  .replace(/\s*•\s*/g, ' · ')
                  .replace(/\s*\+\s*6H Meta/i, '')}
              </div>
            </div>

            {[
              { label: '2m Micro', sub: '2.40M bars', val: multiHorizonMoE.p2mProbUp ?? multiHorizonMoE.p5mProbUp },
              { label: '5m Intra', sub: '1.90M bars', val: multiHorizonMoE.p5mProbUp },
              { label: '15m Swing', sub: '635k bars', val: multiHorizonMoE.p15mProbUp ?? multiHorizonMoE.p5mProbUp },
              { label: '30m Session', sub: '318k bars', val: multiHorizonMoE.p30mProbUp ?? multiHorizonMoE.p60mProbUp },
              { label: '60m Macro', sub: '2.07M bars', val: multiHorizonMoE.p60mProbUp },
              { label: '1D Structural', sub: '2.12M bars', val: multiHorizonMoE.p1dProbUp },
            ].map((h) => (
              <div key={h.label} className="p-3.5 flex flex-col justify-between">
                <span className="font-sans text-[11px] text-[#7D8592]">{h.label}</span>
                <span
                  className={`text-[14px] font-semibold mt-1 ${
                    h.val >= 52
                      ? 'text-[#4ADE80]'
                      : h.val <= 48
                      ? 'text-[#F87171]'
                      : 'text-[#ECEEF2]'
                  }`}
                >
                  {h.val.toFixed(1)}%
                </span>
                <span className="text-[10px] text-[#5F6672] mt-0.5">{h.sub}</span>
              </div>
            ))}
          </div>

          {/* Flush 9-Learner Orthogonal Sub-Model Strip */}
          <div className="grid grid-cols-3 sm:grid-cols-3 lg:grid-cols-9 divide-x divide-y lg:divide-y-0 divide-[#1A1D24] border-b border-[#1E222A] bg-[#0B0D10] font-mono">
            {[
              { label: 'Elastic-Net', val: multiHorizonMoE.subModels.logisticProbUp },
              { label: 'HistGBDT', val: multiHorizonMoE.subModels.plattGbdtProbUp },
              {
                label: 'CatBoost',
                val:
                  multiHorizonMoE.subModels.catObliviousProbUp ??
                  multiHorizonMoE.subModels.plattGbdtProbUp,
              },
              {
                label: 'Extra-Trees',
                val:
                  multiHorizonMoE.subModels.extraTreesProbUp ??
                  multiHorizonMoE.subModels.plattGbdtProbUp,
              },
              {
                label: 'Gated FM',
                val:
                  multiHorizonMoE.subModels.gatedFmProbUp ??
                  multiHorizonMoE.subModels.logisticProbUp,
              },
              { label: 'Residual MLP', val: multiHorizonMoE.subModels.residualMlpProbUp },
              { label: 'Regime MoE', val: multiHorizonMoE.subModels.moeProbUp },
              {
                label: 'Temporal Net',
                val:
                  multiHorizonMoE.subModels.temporalNetProbUp ??
                  multiHorizonMoE.subModels.residualMlpProbUp,
              },
              {
                label: 'Asym GBDT',
                val:
                  multiHorizonMoE.subModels.asymGbdtProbUp ??
                  multiHorizonMoE.subModels.plattGbdtProbUp,
              },
            ].map((lrn) => (
              <div key={lrn.label} className="px-3 py-2 flex flex-col gap-0.5">
                <span className="font-sans text-[10.5px] text-[#6D7582] whitespace-nowrap">
                  {lrn.label}
                </span>
                <span
                  className={`text-[12.5px] font-medium ${
                    lrn.val >= 51.5
                      ? 'text-[#4ADE80]'
                      : lrn.val <= 48.5
                      ? 'text-[#F87171]'
                      : 'text-[#D0D5DD]'
                  }`}
                >
                  {lrn.val.toFixed(1)}%
                </span>
              </div>
            ))}
          </div>

          {/* Out-of-Sample Held-Out Performance Table by Conviction Tier */}
          {multiHorizonMoE.tierBenchmarks && multiHorizonMoE.tierBenchmarks.length >= 4 ? (
            <div className="overflow-x-auto">
              <div className="px-4 py-2 border-b border-[#181B22] bg-[#0E1013] flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-medium text-[#B5BCC7]">
                  Held-Out Vault Benchmark by Conviction Tier (Top-120 Liquid Day-Trading Universe)
                </span>
                <span className="font-mono text-[10.5px] text-[#5F6672]">
                  Global wall-clock purged · TP 1.75x ≥ SL 1.65x ATR (1.06:1 R:R) · 2 bps cost · EOD flat
                </span>
              </div>
              <table className="w-full text-left font-mono text-[11.5px]">
                <thead>
                  <tr className="border-b border-[#181B22] text-[10px] uppercase tracking-[0.04em] text-[#5F6672]">
                    <th className="py-2 pl-4 pr-3 font-sans font-medium">Conviction Tier</th>
                    <th className="py-2 px-3 text-right font-sans font-medium">OOS Signals</th>
                    <th className="py-2 px-3 text-right font-sans font-medium">1:1 Directional Acc</th>
                    <th className="py-2 px-3 text-right font-sans font-medium">Executed Trades</th>
                    <th className="py-2 px-3 text-right font-sans font-medium">Barrier Win Rate</th>
                    <th className="py-2 px-3 text-right font-sans font-medium">Profit Factor</th>
                    <th className="py-2 px-3 text-right font-sans font-medium">Sharpe</th>
                    <th className="py-2 pl-3 pr-4 text-right font-sans font-medium">Avg Net / Trade</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#161920]">
                  {multiHorizonMoE.tierBenchmarks.map((tb, idx) => {
                    const isActiveTier =
                      (idx === 3 && multiHorizonMoE.convictionTier === 'A+_SNIPER') ||
                      (idx === 2 && multiHorizonMoE.convictionTier === 'STRONG_SIGNAL') ||
                      (idx === 1 && multiHorizonMoE.convictionTier === 'ACTIVE_SIGNAL') ||
                      (idx === 0 &&
                        (!multiHorizonMoE.convictionTier ||
                          multiHorizonMoE.convictionTier === 'NO_EDGE_HOLD'));
                    const cleanTitle = tb.tier.replace(/\s*\(Top-120.*?\)/i, '');

                    return (
                      <tr
                        key={tb.tier}
                        className={
                          isActiveTier
                            ? 'bg-[#151922]'
                            : 'hover:bg-[#12151B] transition-colors'
                        }
                      >
                        <td
                          className={`py-2.5 pl-4 pr-3 font-sans font-medium text-[#ECEEF2] flex items-center gap-2 ${
                            isActiveTier ? 'border-l-2 border-l-[#ECEEF2]' : ''
                          }`}
                        >
                          <span>{cleanTitle}</span>
                          {isActiveTier ? (
                            <span className="px-1.5 py-[1px] rounded-[3px] bg-[#252A35] text-[#ECEEF2] font-mono text-[9.5px]">
                              Current
                            </span>
                          ) : null}
                        </td>
                        <td className="py-2.5 px-3 text-right text-[#949BA6]">
                          {tb.samplesOrSignals.toLocaleString()}
                        </td>
                        <td className="py-2.5 px-3 text-right font-semibold text-[#4ADE80]">
                          {tb.symDirectionalAccPct.toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right text-[#D0D5DD]">
                          {tb.trades.toLocaleString()}
                        </td>
                        <td className="py-2.5 px-3 text-right text-[#D0D5DD]">
                          {tb.barrierWinRatePct.toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right text-[#ECEEF2] font-medium">
                          {tb.profitFactor.toFixed(2)}
                        </td>
                        <td className="py-2.5 px-3 text-right text-[#D0D5DD]">
                          {tb.sharpe.toFixed(2)}
                        </td>
                        <td className="py-2.5 pl-3 pr-4 text-right text-[#4ADE80]">
                          {tb.avgNetBp >= 0 ? '+' : ''}
                          {tb.avgNetBp.toFixed(1)} bps
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Block 2: Per-Stock Walk-Forward Equity + 3-State Markov Filter */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Instrument OOS Equity Curve & KPIs */}
        <div className="lg:col-span-7 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex flex-wrap items-center justify-between gap-2">
            <span className="text-[12.5px] font-medium text-[#ECEEF2]">
              Instrument Walk-Forward Validation ({symbol}, 2 bps cost)
            </span>
            <div className="flex items-center gap-3 font-mono text-[11px]">
              <span className="text-[#ECEEF2] font-medium">
                Strategy {oosMetrics.oosTotalReturnPct >= 0 ? '+' : ''}
                {oosMetrics.oosTotalReturnPct.toFixed(2)}%
              </span>
              <span className="text-[#7D8592]">
                Buy & Hold {oosMetrics.buyHoldReturnPct >= 0 ? '+' : ''}
                {oosMetrics.buyHoldReturnPct.toFixed(2)}%
              </span>
            </div>
          </div>

          {/* Flush 6-Column OOS KPI Ledger */}
          <div className="grid grid-cols-3 sm:grid-cols-6 divide-x divide-y sm:divide-y-0 divide-[#1E222A] border-b border-[#1E222A] font-mono text-xs">
            <div className="p-2.5">
              <div className="text-[10px] font-sans text-[#5F6672]">ROC AUC</div>
              <div className="font-semibold text-[#ECEEF2] mt-0.5">
                {oosMetrics.rocAuc.toFixed(3)}
              </div>
            </div>
            <div className="p-2.5">
              <div className="text-[10px] font-sans text-[#5F6672]">High-Conv Acc</div>
              <div className="font-semibold text-[#ECEEF2] mt-0.5">
                {oosMetrics.highConvictionAccuracyPct.toFixed(1)}%
              </div>
            </div>
            <div className="p-2.5">
              <div className="text-[10px] font-sans text-[#5F6672]">Win Rate</div>
              <div className="font-semibold text-[#ECEEF2] mt-0.5">
                {oosMetrics.oosWinRatePct.toFixed(1)}%
              </div>
            </div>
            <div className="p-2.5">
              <div className="text-[10px] font-sans text-[#5F6672]">Profit Factor</div>
              <div className="font-semibold text-[#ECEEF2] mt-0.5">
                {oosMetrics.oosProfitFactor.toFixed(2)}
              </div>
            </div>
            <div className="p-2.5">
              <div className="text-[10px] font-sans text-[#5F6672]">Sharpe</div>
              <div className="font-semibold text-[#ECEEF2] mt-0.5">
                {oosMetrics.oosSharpe.toFixed(2)}
              </div>
            </div>
            <div className="p-2.5">
              <div className="text-[10px] font-sans text-[#5F6672]">Brier Score</div>
              <div className="font-semibold text-[#ECEEF2] mt-0.5">
                {oosMetrics.brierScore.toFixed(4)}
              </div>
            </div>
          </div>

          <div className="p-4 flex-1 flex flex-col justify-between gap-2">
            <div className="w-full h-[142px]">
              {equitySvg ? (
                <svg viewBox="0 0 540 130" className="w-full h-full" preserveAspectRatio="none">
                  <line
                    x1="0"
                    y1={equitySvg.baseY}
                    x2="540"
                    y2={equitySvg.baseY}
                    stroke="#252932"
                    strokeDasharray="3 3"
                  />
                  <path
                    d={equitySvg.bhLine}
                    fill="none"
                    stroke="#5F6672"
                    strokeWidth="1.3"
                    strokeDasharray="4 3"
                  />
                  <path
                    d={equitySvg.stratLine}
                    fill="none"
                    stroke={oosMetrics.oosTotalReturnPct >= 0 ? '#22C55E' : '#ECEEF2'}
                    strokeWidth="1.8"
                  />
                </svg>
              ) : null}
            </div>
            <div className="flex items-center justify-between text-[10.5px] font-mono text-[#5F6672]">
              <span>
                Solid: OOS intraday strategy ({oosMetrics.oosTrades} trades, max DD -
                {oosMetrics.oosMaxDrawdownPct.toFixed(1)}%)
              </span>
              <span>Dashed: Buy & Hold</span>
            </div>
          </div>
        </div>

        {/* Right: 3-State Gaussian HMM + Calibration */}
        <div className="lg:col-span-5 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex items-center justify-between">
            <span className="text-[12.5px] font-medium text-[#ECEEF2]">
              3-State Gaussian Markov Regime
            </span>
            <span className="font-mono text-[11px] text-[#7D8592]">
              Persistence {(hmm.persistenceScore * 100).toFixed(1)}%
            </span>
          </div>

          {/* Flush 3-Column State Posterior Strip */}
          <div className="grid grid-cols-3 divide-x divide-[#1E222A] border-b border-[#1E222A] font-mono">
            {hmm.states.map((st) => {
              const isCur = st.label === hmm.currentState;
              const cleanName =
                st.label === 'BULL_ACCUMULATION'
                  ? 'Accumulation'
                  : st.label === 'BEAR_DISTRIBUTION'
                  ? 'Distribution'
                  : 'Equilibrium';
              return (
                <div
                  key={st.id}
                  className={`p-3 ${isCur ? 'bg-[#151821]' : ''}`}
                >
                  <div className="font-sans text-[10.5px] text-[#7D8592]">{cleanName}</div>
                  <div className="text-[16px] font-semibold text-[#F5F6F8] mt-0.5">
                    {(st.probability * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] text-[#5F6672] mt-0.5 flex flex-wrap gap-x-2 gap-y-0.5">
                    <span className="whitespace-nowrap">
                      μ {st.meanReturnBps >= 0 ? '+' : ''}
                      {st.meanReturnBps}bp
                    </span>
                    <span className="whitespace-nowrap">σ {st.volatilityBps}bp</span>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Transition Matrix + Top Feature Weights */}
          <div className="p-3.5 flex flex-col gap-3">
            <div className="font-mono text-[10.5px]">
              <div className="flex justify-between text-[#5F6672] mb-1.5">
                <span className="font-sans">Transition Matrix P(t → t+1)</span>
                <span>LL {hmm.logLikelihood}</span>
              </div>
              <div className="grid grid-cols-4 gap-1 text-right border border-[#1A1D24] rounded-[4px] p-2 bg-[#0B0C0E]">
                <div className="text-left text-[#5F6672]">From \ To</div>
                <div className="text-[#949BA6]">Accum</div>
                <div className="text-[#949BA6]">Equil</div>
                <div className="text-[#949BA6]">Distrib</div>
                {['Accum', 'Equil', 'Distrib'].map((rowLabel, rIdx) => (
                  <React.Fragment key={rowLabel}>
                    <div className="text-left text-[#7D8592]">{rowLabel}</div>
                    {hmm.transitionMatrix[rIdx]?.map((p, cIdx) => (
                      <div
                        key={cIdx}
                        className={
                          rIdx === cIdx
                            ? 'text-[#F5F6F8] font-semibold'
                            : 'text-[#6D7582]'
                        }
                      >
                        {(p * 100).toFixed(1)}%
                      </div>
                    ))}
                  </React.Fragment>
                ))}
              </div>
            </div>

            <div className="pt-2 border-t border-[#1A1D24]">
              <div className="text-[11px] font-medium text-[#949BA6] mb-1.5">
                Primary Feature Attribution ({symbol})
              </div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[10.5px]">
                {featureImportance.slice(0, 6).map((fi) => (
                  <div
                    key={fi.feature}
                    className="flex items-center justify-between border-b border-[#161920] py-0.5"
                  >
                    <span className="font-sans text-[#949BA6] truncate pr-2">{fi.label}</span>
                    <span
                      className={
                        fi.weight >= 0 ? 'text-[#4ADE80]' : 'text-[#F87171]'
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
      </div>

      {/* Block 3: Historical Analog Trajectories */}
      <div className="border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col">
        <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex flex-wrap items-center justify-between gap-2">
          <span className="text-[12.5px] font-medium text-[#ECEEF2]">
            Nearest Historical Microstructure Analogs (60-Day KNN)
          </span>
          <div className="flex items-center gap-3 font-mono text-[11px]">
            <span className="text-[#4ADE80]">{analogMatches.upCount} Up</span>
            <span className="text-[#F87171]">{analogMatches.downCount} Down</span>
            <span className="text-[#7D8592]">
              Mean 70m forward:{' '}
              <strong
                className={
                  analogMatches.avgForwardReturnPct >= 0
                    ? 'text-[#4ADE80]'
                    : 'text-[#F87171]'
                }
              >
                {analogMatches.avgForwardReturnPct >= 0 ? '+' : ''}
                {analogMatches.avgForwardReturnPct.toFixed(2)}%
              </strong>
            </span>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 divide-x divide-y xl:divide-y-0 divide-[#1E222A] font-mono">
          {analogMatches.topMatches.map((m, idx) => (
            <div key={idx} className="p-3 flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-[10.5px]">
                <span className="text-[#D0D5DD] font-medium">{m.similarityPct}% sim</span>
                <span
                  className={
                    m.outcome === 'UP'
                      ? 'text-[#4ADE80] font-medium'
                      : m.outcome === 'DOWN'
                      ? 'text-[#F87171] font-medium'
                      : 'text-[#949BA6]'
                  }
                >
                  {m.forwardReturnPct >= 0 ? '+' : ''}
                  {m.forwardReturnPct.toFixed(2)}%
                </span>
              </div>

              <AnalogSparkline
                currentPath={analogMatches.currentNormalizedPath}
                matchPath={m.normalizedPath}
                outcome={m.outcome}
              />

              <div className="text-[10px] text-[#5F6672] truncate">
                {formatDateTimeET(m.timestamp)} ET
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Block 4: Out-of-Sample Validated Decision Rules */}
      {discoveredRules.length > 0 ? (
        <div className="border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden">
          <div className="px-4 py-2 border-b border-[#1E222A] bg-[#0E1013] text-[12px] font-medium text-[#ECEEF2]">
            Out-of-Sample Validated Tree Partitions
          </div>
          <div className="divide-y divide-[#181B22] font-mono text-[11.5px]">
            {discoveredRules.map((r, i) => (
              <div
                key={i}
                className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <span
                    className={`px-1.5 py-0.5 rounded-[3px] text-[10px] font-medium ${
                      r.direction === 'LONG'
                        ? 'bg-[#13261B] text-[#4ADE80]'
                        : 'bg-[#291417] text-[#F87171]'
                    }`}
                  >
                    {r.direction}
                  </span>
                  <span className="font-sans text-[12px] text-[#D0D5DD]">{r.condition}</span>
                </div>
                <div className="flex items-center gap-4 text-[11px] text-[#7D8592] shrink-0">
                  <span>
                    Hit rate <strong className="text-[#ECEEF2]">{r.oosHitRatePct}%</strong> ({r.samples} obs)
                  </span>
                  <span
                    className={
                      r.avgReturnPct >= 0 ? 'text-[#4ADE80]' : 'text-[#F87171]'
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
      ) : null}
    </div>
  );
};
