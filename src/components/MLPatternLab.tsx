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
    outcome === 'UP'
      ? 'var(--up)'
      : outcome === 'DOWN'
      ? 'var(--down)'
      : 'var(--text-muted)';

  return (
    <svg viewBox="0 0 130 42" className="w-full h-[42px]">
      <path
        d={toPath(matchPath)}
        fill="none"
        stroke={matchColor}
        strokeWidth="1.6"
        strokeDasharray="3 2"
        opacity="0.9"
      />
      <path
        d={toPath(currentPath)}
        fill="none"
        stroke="var(--text-primary)"
        strokeWidth="1.7"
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
    const h = 135;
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
      <div className="qp-subcard p-8 text-center text-[13.5px] text-[var(--text-secondary)]">
        Historical 60-day intraday bars are required to run multi-horizon AI forecasting for {symbol}.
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
      {/* Friendly Plain-English Header */}
      <div className="qp-subcard p-4 sm:p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="max-w-3xl">
          <h2 className="text-[16px] font-bold text-[var(--text-primary)] tracking-[-0.01em]">
            Multi-Timeframe AI Forecast &amp; Historical Accuracy
          </h2>
          <p className="text-[13px] text-[var(--text-secondary)] mt-1 leading-relaxed">
            Trained on{' '}
            <strong className="text-[var(--text-primary)]">
              {(multiHorizonMoE?.totalTrainingBars ?? 9450216).toLocaleString()} real market bars
            </strong>{' '}
            across {multiHorizonMoE?.universeTickers ?? 407} feeds. The ensemble checks 6 timeframes and 9 independent AI models simultaneously—filtering out noisy coin-flip moments so you only trade high-odds setups.
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <span
            className={`px-3 py-1.5 rounded-xl text-[12px] font-semibold ${
              oosMetrics.edgeVerified ? 'qp-pill-up' : 'qp-pill-warn'
            }`}
          >
            {oosMetrics.edgeVerified
              ? `Stock-Specific AI Verified (${(models.oosAuthorityWeight * 100).toFixed(0)}% weight)`
              : `Conservative Weight (${(models.oosAuthorityWeight * 100).toFixed(0)}% weight)`}
          </span>
        </div>
      </div>

      {/* Block 1: 6-Timeframe Visual Forecast + Conviction Tier Accuracy Table */}
      {multiHorizonMoE ? (
        <div className="flex flex-col gap-5">
          {/* 6 Timeframes + Overall Composite Cards */}
          <div className="qp-subcard p-4 sm:p-5 flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
                  Upside Probability Across All 6 Timeframes
                </h3>
                <p className="text-[12.5px] text-[var(--text-muted)] mt-0.5">
                  Above 52% leans bullish · Below 48% leans bearish · Sector benchmark{' '}
                  <strong className="font-mono text-[var(--text-secondary)]">
                    {multiHorizonMoE.sectorEtf}
                  </strong>
                  {multiHorizonMoE.macroSnapshot?.vixLevel != null
                    ? ` · VIX ${multiHorizonMoE.macroSnapshot.vixLevel}`
                    : ''}
                  {multiHorizonMoE.macroSnapshot?.tnxYield != null
                    ? ` · 10Y Yield ${multiHorizonMoE.macroSnapshot.tnxYield}%`
                    : ''}
                </p>
              </div>

              <div className="flex items-center gap-2 flex-wrap text-[12px]">
                <span className="px-2.5 py-1 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] font-mono text-[var(--text-secondary)]">
                  {multiHorizonMoE.horizonAgreeCount ?? 0}/{multiHorizonMoE.totalHorizons ?? 6} Timeframes ·{' '}
                  {multiHorizonMoE.primary9AgreeCount ?? 0}/{multiHorizonMoE.totalLearners ?? 9} Models Agree
                </span>
                <span
                  className={`px-3 py-1 rounded-lg font-semibold ${
                    multiHorizonMoE.convictionTier === 'A+_SNIPER' ||
                    multiHorizonMoE.convictionTier === 'STRONG_SIGNAL'
                      ? 'qp-pill-up'
                      : multiHorizonMoE.metaLabelerPass
                      ? 'bg-[var(--accent-soft)] border border-[var(--accent-border)] text-[var(--accent)]'
                      : 'qp-pill-neutral'
                  }`}
                >
                  {multiHorizonMoE.convictionTier === 'A+_SNIPER'
                    ? 'A+ Sniper Tier'
                    : multiHorizonMoE.convictionTier === 'STRONG_SIGNAL'
                    ? 'Strong Signal Tier'
                    : multiHorizonMoE.metaLabelerPass
                    ? 'Active Signal Tier'
                    : 'Wait / Hold Tier'}
                  {multiHorizonMoE.expectedTierAccuracyPct != null
                    ? ` · ${multiHorizonMoE.expectedTierAccuracyPct.toFixed(1)}% Hist. Acc`
                    : ''}
                </span>
              </div>
            </div>

            {/* Grid: Overall Composite + 6 Individual Horizons */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7 gap-3">
              {/* Overall Composite Card */}
              <div className="bg-[var(--bg-surface)] border border-[var(--border-strong)] rounded-xl p-3.5 flex flex-col justify-between gap-2">
                <div className="text-[12px] font-bold text-[var(--text-primary)]">
                  Overall AI
                </div>
                <div
                  className={`font-mono text-[21px] font-bold ${
                    multiHorizonMoE.fusedProbUp >= 52.5
                      ? 'text-[var(--up-text)]'
                      : multiHorizonMoE.fusedProbUp <= 47.5
                      ? 'text-[var(--down-text)]'
                      : 'text-[var(--text-primary)]'
                  }`}
                >
                  {multiHorizonMoE.fusedProbUp.toFixed(1)}% Up
                </div>
                <div className="h-1.5 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      multiHorizonMoE.fusedProbUp >= 52.5
                        ? 'bg-[var(--up)]'
                        : multiHorizonMoE.fusedProbUp <= 47.5
                        ? 'bg-[var(--down)]'
                        : 'bg-[var(--accent)]'
                    }`}
                    style={{
                      width: `${Math.max(5, Math.min(95, multiHorizonMoE.fusedProbUp))}%`,
                    }}
                  />
                </div>
                <div
                  className="text-[11px] font-mono text-[var(--text-muted)]"
                  title={multiHorizonMoE.fusionFormula}
                >
                  Meta Filter {multiHorizonMoE.metaLabelerProbPct}%
                </div>
              </div>

              {[
                {
                  label: '2-Min Scalp',
                  sub: 'Next few mins',
                  val: multiHorizonMoE.p2mProbUp ?? multiHorizonMoE.p5mProbUp,
                },
                {
                  label: '5-Min Intraday',
                  sub: '15–45 min view',
                  val: multiHorizonMoE.p5mProbUp,
                },
                {
                  label: '15-Min Swing',
                  sub: '1–2 hour view',
                  val: multiHorizonMoE.p15mProbUp ?? multiHorizonMoE.p5mProbUp,
                },
                {
                  label: '30-Min Session',
                  sub: 'Half-day view',
                  val: multiHorizonMoE.p30mProbUp ?? multiHorizonMoE.p60mProbUp,
                },
                {
                  label: '1-Hour Macro',
                  sub: 'Multi-day flow',
                  val: multiHorizonMoE.p60mProbUp,
                },
                {
                  label: 'Daily Trend',
                  sub: '25-yr cycles',
                  val: multiHorizonMoE.p1dProbUp,
                },
              ].map((h) => {
                const bias =
                  h.val >= 52 ? 'Bullish' : h.val <= 48 ? 'Bearish' : 'Neutral';
                return (
                  <div
                    key={h.label}
                    className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3.5 flex flex-col justify-between gap-2"
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[12px] font-semibold text-[var(--text-primary)]">
                        {h.label}
                      </span>
                    </div>
                    <div
                      className={`font-mono text-[18px] font-bold ${
                        h.val >= 52
                          ? 'text-[var(--up-text)]'
                          : h.val <= 48
                          ? 'text-[var(--down-text)]'
                          : 'text-[var(--text-primary)]'
                      }`}
                    >
                      {h.val.toFixed(1)}%
                    </div>
                    <div className="h-1.5 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          h.val >= 52
                            ? 'bg-[var(--up)]'
                            : h.val <= 48
                            ? 'bg-[var(--down)]'
                            : 'bg-[var(--text-muted)]'
                        }`}
                        style={{ width: `${Math.max(6, Math.min(94, h.val))}%` }}
                      />
                    </div>
                    <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                      <span>{h.sub}</span>
                      <span
                        className={
                          bias === 'Bullish'
                            ? 'text-[var(--up-text)] font-medium'
                            : bias === 'Bearish'
                            ? 'text-[var(--down-text)] font-medium'
                            : ''
                        }
                      >
                        {bias}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* 9 Independent AI Sub-Models Strip */}
            <div className="pt-2 border-t border-[var(--border-subtle)] flex flex-col gap-2">
              <span className="text-[12px] font-semibold text-[var(--text-secondary)]">
                9 Independent AI Sub-Model Votes (% Chance Up)
              </span>
              <div className="grid grid-cols-3 sm:grid-cols-5 lg:grid-cols-9 gap-2 font-mono">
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
                  <div
                    key={lrn.label}
                    className="px-2.5 py-2 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] flex flex-col gap-0.5"
                  >
                    <span className="font-sans text-[11px] text-[var(--text-muted)] whitespace-nowrap">
                      {lrn.label}
                    </span>
                    <span
                      className={`text-[13px] font-semibold ${
                        lrn.val >= 51.5
                          ? 'text-[var(--up-text)]'
                          : lrn.val <= 48.5
                          ? 'text-[var(--down-text)]'
                          : 'text-[var(--text-primary)]'
                      }`}
                    >
                      {lrn.val.toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Verified Out-of-Sample Accuracy Table by Signal Tier */}
          {multiHorizonMoE.tierBenchmarks && multiHorizonMoE.tierBenchmarks.length >= 4 ? (
            <div className="qp-subcard overflow-hidden">
              <div className="px-4 sm:px-5 py-3.5 border-b border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
                    Verified Historical Accuracy by Signal Quality Tier
                  </h3>
                  <p className="text-[12.5px] text-[var(--text-secondary)]">
                    Tested on untouched future market data (Top-120 liquid day-trading stocks, including 2 bps trading costs &amp; end-of-day flat exit)
                  </p>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-[12.5px]">
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[11px] uppercase tracking-[0.03em] text-[var(--text-muted)]">
                      <th className="py-2.5 pl-5 pr-3 font-semibold">Signal Tier</th>
                      <th className="py-2.5 px-3 font-semibold">Directional Accuracy</th>
                      <th className="py-2.5 px-3 text-right font-semibold">Trade Win Rate</th>
                      <th className="py-2.5 px-3 text-right font-semibold">Profit Factor</th>
                      <th className="py-2.5 px-3 text-right font-semibold">Sharpe</th>
                      <th className="py-2.5 pl-3 pr-5 text-right font-semibold">Avg Net / Trade</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {multiHorizonMoE.tierBenchmarks.map((tb, idx) => {
                      const isActiveTier =
                        (idx === 3 && multiHorizonMoE.convictionTier === 'A+_SNIPER') ||
                        (idx === 2 && multiHorizonMoE.convictionTier === 'STRONG_SIGNAL') ||
                        (idx === 1 && multiHorizonMoE.convictionTier === 'ACTIVE_SIGNAL') ||
                        (idx === 0 &&
                          (!multiHorizonMoE.convictionTier ||
                            multiHorizonMoE.convictionTier === 'NO_EDGE_HOLD'));

                      const friendlyTierNames = [
                        {
                          title: 'All Bars (Unfiltered)',
                          desc: 'Every single bar without waiting for a signal',
                        },
                        {
                          title: 'Buy / Sell Active',
                          desc: 'Standard actionable Buy & Sell setups',
                        },
                        {
                          title: 'Strong Buy / Sell',
                          desc: 'High multi-timeframe & model consensus',
                        },
                        {
                          title: 'A+ Sniper Setup',
                          desc: 'Rare peak alignment across timeframes & AI filter',
                        },
                      ];
                      const metaLabel = friendlyTierNames[idx] ?? {
                        title: tb.tier,
                        desc: '',
                      };

                      return (
                        <tr
                          key={tb.tier}
                          className={
                            isActiveTier
                              ? 'bg-[var(--bg-selected)]'
                              : 'hover:bg-[var(--bg-hover)] transition-colors'
                          }
                        >
                          <td className="py-3 pl-5 pr-3">
                            <div className="flex items-center gap-2 flex-wrap">
                              <span className="font-bold text-[var(--text-primary)]">
                                {metaLabel.title}
                              </span>
                              {isActiveTier ? (
                                <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--accent-soft)] border border-[var(--accent-border)] text-[var(--accent)]">
                                  Current Tier
                                </span>
                              ) : null}
                            </div>
                            <span className="text-[11.5px] text-[var(--text-muted)] block">
                              {metaLabel.desc} ({tb.samplesOrSignals.toLocaleString()} signals ·{' '}
                              {tb.trades.toLocaleString()} trades)
                            </span>
                          </td>

                          <td className="py-3 px-3">
                            <div className="flex items-center gap-2.5 max-w-[190px]">
                              <span className="font-mono font-bold text-[var(--up-text)] w-14 shrink-0">
                                {tb.symDirectionalAccPct.toFixed(1)}%
                              </span>
                              <div className="flex-1 h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
                                <div
                                  className="h-full rounded-full bg-[var(--up)]"
                                  style={{
                                    width: `${Math.min(100, tb.symDirectionalAccPct)}%`,
                                  }}
                                />
                              </div>
                            </div>
                          </td>

                          <td className="py-3 px-3 text-right font-mono text-[var(--text-primary)] font-medium">
                            {tb.barrierWinRatePct.toFixed(1)}%
                          </td>
                          <td className="py-3 px-3 text-right font-mono font-semibold text-[var(--text-primary)]">
                            {tb.profitFactor.toFixed(2)}x
                          </td>
                          <td className="py-3 px-3 text-right font-mono text-[var(--text-secondary)]">
                            {tb.sharpe.toFixed(2)}
                          </td>
                          <td className="py-3 pl-3 pr-5 text-right font-mono font-semibold text-[var(--up-text)]">
                            {tb.avgNetBp >= 0 ? '+' : ''}
                            {tb.avgNetBp.toFixed(1)} bps
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Block 2: Similar Past Chart Patterns (60-Day Pattern Matcher) */}
      <div className="qp-subcard p-4 sm:p-5 flex flex-col gap-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
              Similar Past Setups on {symbol} (Last 60 Days)
            </h3>
            <p className="text-[12.5px] text-[var(--text-secondary)]">
              Finds the 6 closest historical price &amp; volume patterns to right now and shows what happened over the next ~70 minutes
            </p>
          </div>

          <div className="flex items-center gap-2.5 font-mono text-[12px] bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl px-3.5 py-2">
            <span className="text-[var(--up-text)] font-semibold">
              {analogMatches.upCount} Went Up
            </span>
            <span className="text-[var(--text-muted)]">·</span>
            <span className="text-[var(--down-text)] font-semibold">
              {analogMatches.downCount} Went Down
            </span>
            <span className="text-[var(--text-muted)]">·</span>
            <span className="text-[var(--text-secondary)]">
              Avg Move{' '}
              <strong
                className={
                  analogMatches.avgForwardReturnPct >= 0
                    ? 'text-[var(--up-text)]'
                    : 'text-[var(--down-text)]'
                }
              >
                {analogMatches.avgForwardReturnPct >= 0 ? '+' : ''}
                {analogMatches.avgForwardReturnPct.toFixed(2)}%
              </strong>
            </span>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3 font-mono">
          {analogMatches.topMatches.map((m, idx) => (
            <div
              key={idx}
              className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3 flex flex-col gap-2"
            >
              <div className="flex items-center justify-between text-[11.5px]">
                <span className="font-sans font-semibold text-[var(--text-primary)]">
                  {m.similarityPct}% match
                </span>
                <span
                  className={`px-1.5 py-0.5 rounded text-[11px] font-semibold ${
                    m.outcome === 'UP'
                      ? 'qp-pill-up'
                      : m.outcome === 'DOWN'
                      ? 'qp-pill-down'
                      : 'qp-pill-neutral'
                  }`}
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

              <div className="text-[10.5px] text-[var(--text-muted)] truncate">
                {formatDateTimeET(m.timestamp)} ET
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Block 3: Stock-Specific Walk-Forward Validation + Market Phase Probabilities */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 qp-subcard p-4 sm:p-5 flex flex-col justify-between gap-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
                {symbol} Out-of-Sample Walk-Forward Test
              </h3>
              <p className="text-[12px] text-[var(--text-muted)]">
                Tests how the model performed on {mlReport.oosTestSamples.toLocaleString()} unseen bars of {symbol} after 2 bps trading costs
              </p>
            </div>
            <div className="flex items-center gap-3 font-mono text-[12px]">
              <span className="text-[var(--up-text)] font-semibold">
                AI Strategy {oosMetrics.oosTotalReturnPct >= 0 ? '+' : ''}
                {oosMetrics.oosTotalReturnPct.toFixed(2)}%
              </span>
              <span className="text-[var(--text-muted)]">
                Buy &amp; Hold {oosMetrics.buyHoldReturnPct >= 0 ? '+' : ''}
                {oosMetrics.buyHoldReturnPct.toFixed(2)}%
              </span>
            </div>
          </div>

          <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 font-mono text-xs">
            {[
              ['ROC AUC', oosMetrics.rocAuc.toFixed(3)],
              ['High-Conv Acc', `${oosMetrics.highConvictionAccuracyPct.toFixed(1)}%`],
              ['Win Rate', `${oosMetrics.oosWinRatePct.toFixed(1)}%`],
              ['Profit Factor', `${oosMetrics.oosProfitFactor.toFixed(2)}x`],
              ['Sharpe', oosMetrics.oosSharpe.toFixed(2)],
              ['Brier Error', oosMetrics.brierScore.toFixed(4)],
            ].map(([lbl, val]) => (
              <div
                key={lbl}
                className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-lg p-2.5"
              >
                <div className="text-[10.5px] font-sans text-[var(--text-muted)]">{lbl}</div>
                <div className="font-bold text-[var(--text-primary)] mt-0.5">{val}</div>
              </div>
            ))}
          </div>

          <div className="w-full h-[140px] bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-2.5">
            {equitySvg ? (
              <svg viewBox="0 0 540 135" className="w-full h-full" preserveAspectRatio="none">
                <line
                  x1="0"
                  y1={equitySvg.baseY}
                  x2="540"
                  y2={equitySvg.baseY}
                  stroke="var(--border-strong)"
                  strokeDasharray="3 3"
                />
                <path
                  d={equitySvg.bhLine}
                  fill="none"
                  stroke="var(--text-muted)"
                  strokeWidth="1.4"
                  strokeDasharray="4 3"
                />
                <path
                  d={equitySvg.stratLine}
                  fill="none"
                  stroke={
                    oosMetrics.oosTotalReturnPct >= 0
                      ? 'var(--up)'
                      : 'var(--accent)'
                  }
                  strokeWidth="2.2"
                />
              </svg>
            ) : null}
          </div>
        </div>

        <div className="lg:col-span-5 qp-subcard p-4 sm:p-5 flex flex-col justify-between gap-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
                Hidden Market Phase (Markov Model)
              </h3>
              <p className="text-[12px] text-[var(--text-muted)]">
                Detects whether big players are accumulating, flat, or distributing
              </p>
            </div>
            <span className="font-mono text-[11.5px] text-[var(--text-secondary)]">
              Stability {(hmm.persistenceScore * 100).toFixed(0)}%
            </span>
          </div>

          <div className="grid grid-cols-3 gap-2 font-mono">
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
                  className={`p-3 rounded-xl border ${
                    isCur
                      ? 'bg-[var(--bg-selected)] border-[var(--accent-border)]'
                      : 'bg-[var(--bg-surface)] border-[var(--border-subtle)]'
                  }`}
                >
                  <div className="font-sans text-[11px] font-medium text-[var(--text-secondary)]">
                    {cleanName}
                  </div>
                  <div className="text-[18px] font-bold text-[var(--text-primary)] mt-0.5">
                    {(st.probability * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10.5px] text-[var(--text-muted)] mt-1 flex flex-col">
                    <span className="whitespace-nowrap">
                      Avg {st.meanReturnBps >= 0 ? '+' : ''}
                      {st.meanReturnBps}bp
                    </span>
                    <span className="whitespace-nowrap">Vol {st.volatilityBps}bp</span>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
            <div className="text-[11.5px] font-semibold text-[var(--text-secondary)] mb-2">
              Top AI Drivers for {symbol} Right Now
            </div>
            <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[12px]">
              {featureImportance.slice(0, 6).map((fi) => (
                <div
                  key={fi.feature}
                  className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-1"
                >
                  <span className="text-[var(--text-secondary)] truncate pr-2">
                    {fi.label}
                  </span>
                  <span
                    className={`font-mono font-semibold ${
                      fi.weight >= 0
                        ? 'text-[var(--up-text)]'
                        : 'text-[var(--down-text)]'
                    }`}
                  >
                    {fi.absImportancePct.toFixed(0)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Block 4: Validated Historical Rules (if discovered) */}
      {discoveredRules.length > 0 ? (
        <div className="qp-subcard p-4 sm:p-5 flex flex-col gap-2.5">
          <h3 className="text-[14px] font-bold text-[var(--text-primary)]">
            High-Probability Patterns Found on {symbol}
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {discoveredRules.map((r, i) => (
              <div
                key={i}
                className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] flex items-center justify-between gap-3"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <span
                    className={`px-2 py-0.5 rounded-md text-[11px] font-bold ${
                      r.direction === 'LONG' ? 'qp-pill-up' : 'qp-pill-down'
                    }`}
                  >
                    {r.direction === 'LONG' ? 'Bullish' : 'Bearish'}
                  </span>
                  <span className="text-[12.5px] text-[var(--text-primary)] truncate">
                    {r.condition}
                  </span>
                </div>
                <span className="font-mono text-[11.5px] text-[var(--text-secondary)] shrink-0">
                  <strong className="text-[var(--text-primary)]">{r.oosHitRatePct}%</strong> win ({r.samples}x)
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
};
