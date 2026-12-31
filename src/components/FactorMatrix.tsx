'use client';

import React from 'react';
import type { AlphaFactorResult, RegimeType } from '@/lib/types';

interface FactorMatrixProps {
  factors: AlphaFactorResult[];
  regime: RegimeType;
  rawCompositeScore: number;
  compositeScore: number;
}

export const FactorMatrix: React.FC<FactorMatrixProps> = ({
  factors,
  regime,
  rawCompositeScore,
  compositeScore,
}) => {
  const bullCount = factors.filter((f) => f.signal === 'BULLISH').length;
  const bearCount = factors.filter((f) => f.signal === 'BEARISH').length;
  const neutCount = Math.max(0, factors.length - bullCount - bearCount);
  const total = Math.max(1, factors.length);

  const bullPct = (bullCount / total) * 100;
  const neutPct = (neutCount / total) * 100;
  const bearPct = (bearCount / total) * 100;

  const regimeExplanation =
    regime === 'TRENDING'
      ? 'Market is smoothly trending, so momentum & breakout signals receive higher weight.'
      : regime === 'MEAN_REVERTING'
      ? 'Market is choppy & range-bound, so dip-buying & overbought/oversold signals receive higher weight.'
      : 'Market has no clear trend yet, so overall signal strength is slightly dampened to avoid false alarms.';

  return (
    <div className="flex flex-col gap-5">
      {/* Top Tug-of-War Evidence Summary Card */}
      <div className="qp-subcard p-4 sm:p-5 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-bold text-[var(--text-primary)] tracking-[-0.01em]">
              Balance of Evidence ({factors.length} Independent Signals)
            </h2>
            <p className="text-[13px] text-[var(--text-secondary)] mt-0.5">
              {regimeExplanation}
            </p>
          </div>

          <div className="flex items-center gap-2 font-mono text-[12px] bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl px-3.5 py-2">
            <span className="text-[var(--text-muted)]">Raw Score</span>
            <strong className="text-[var(--text-primary)]">
              {rawCompositeScore >= 0 ? `+${rawCompositeScore}` : rawCompositeScore}
            </strong>
            <span className="text-[var(--text-muted)]">→ Final</span>
            <strong
              className={
                compositeScore >= 22
                  ? 'text-[var(--up-text)]'
                  : compositeScore <= -22
                  ? 'text-[var(--down-text)]'
                  : 'text-[var(--text-primary)]'
              }
            >
              {compositeScore >= 0 ? `+${compositeScore}` : compositeScore}
            </strong>
          </div>
        </div>

        {/* Visual Tug-of-War Bar */}
        <div className="flex flex-col gap-2">
          <div className="h-3 w-full rounded-full overflow-hidden flex bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
            {bullCount > 0 ? (
              <div
                className="h-full bg-[var(--up)] transition-all duration-300"
                style={{ width: `${bullPct}%` }}
              />
            ) : null}
            {neutCount > 0 ? (
              <div
                className="h-full bg-[var(--text-muted)]/35 transition-all duration-300"
                style={{ width: `${neutPct}%` }}
              />
            ) : null}
            {bearCount > 0 ? (
              <div
                className="h-full bg-[var(--down)] transition-all duration-300"
                style={{ width: `${bearPct}%` }}
              />
            ) : null}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[12.5px] font-medium">
            <span className="text-[var(--up-text)]">
              {bullCount} Bullish (Buying support)
            </span>
            <span className="text-[var(--text-muted)]">{neutCount} Neutral</span>
            <span className="text-[var(--down-text)]">
              {bearCount} Bearish (Selling pressure)
            </span>
          </div>
        </div>
      </div>

      {/* Spacious 2-Column Signal Breakdown Cards */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3.5">
        {factors.map((f) => {
          const pct = Math.min(100, Math.abs(f.score) * 100);
          const isPos = f.score >= 0;
          const badgeCls =
            f.signal === 'BULLISH'
              ? 'qp-pill-up'
              : f.signal === 'BEARISH'
              ? 'qp-pill-down'
              : 'qp-pill-neutral';
          const badgeText =
            f.signal === 'BULLISH'
              ? 'Bullish'
              : f.signal === 'BEARISH'
              ? 'Bearish'
              : 'Neutral';

          return (
            <div
              key={f.id}
              className="qp-subcard p-4 flex flex-col justify-between gap-3 hover:border-[var(--border-strong)] transition-colors"
            >
              <div className="flex flex-col gap-2">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
                      <h3 className="text-[14px] font-bold text-[var(--text-primary)]">
                        {f.name}
                      </h3>
                      <span
                        className={`px-2 py-0.5 rounded-md text-[11px] font-semibold ${badgeCls}`}
                      >
                        {badgeText}
                      </span>
                    </div>
                    <span className="text-[11.5px] text-[var(--text-muted)] block mt-0.5">
                      {f.citation}
                    </span>
                  </div>

                  <div className="text-right font-mono shrink-0">
                    <div
                      className={`text-[13.5px] font-bold ${
                        f.weightedContribution > 0.5
                          ? 'text-[var(--up-text)]'
                          : f.weightedContribution < -0.5
                          ? 'text-[var(--down-text)]'
                          : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      {f.weightedContribution >= 0 ? '+' : ''}
                      {f.weightedContribution.toFixed(1)} pts
                    </div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      {(f.weight * 100).toFixed(0)}% weight
                    </div>
                  </div>
                </div>

                {/* Diverging Bearish <-> Bullish Meter */}
                <div className="flex items-center gap-2.5">
                  <span className="text-[10.5px] text-[var(--text-muted)] w-9">Bear</span>
                  <div className="relative flex-1 h-2 bg-[var(--bg-elevated)] rounded-full overflow-hidden border border-[var(--border-subtle)]">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-[var(--border-strong)] z-10" />
                    {isPos ? (
                      <div
                        className="absolute top-0 bottom-0 left-1/2 bg-[var(--up)] rounded-r-full"
                        style={{ width: `${pct / 2}%` }}
                      />
                    ) : (
                      <div
                        className="absolute top-0 bottom-0 right-1/2 bg-[var(--down)] rounded-l-full"
                        style={{ width: `${pct / 2}%` }}
                      />
                    )}
                  </div>
                  <span className="text-[10.5px] text-[var(--text-muted)] w-9 text-right">
                    Bull
                  </span>
                </div>

                <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                  {f.rationale}
                </p>
              </div>

              {/* Clean Metric Chips */}
              <div className="flex flex-wrap gap-1.5 pt-2 border-t border-[var(--border-subtle)] font-mono text-[11px]">
                {Object.entries(f.metrics).map(([k, v]) => (
                  <span
                    key={k}
                    className="px-2 py-0.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[var(--text-muted)]"
                  >
                    {k}: <strong className="text-[var(--text-primary)] font-medium">{v}</strong>
                  </span>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
