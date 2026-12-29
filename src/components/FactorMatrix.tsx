'use client';

import React from 'react';
import { Layers } from 'lucide-react';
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
  const neutCount = factors.length - bullCount - bearCount;

  return (
    <div className="flex flex-col gap-3">
      {/* Header Summary Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-2">
          <Layers className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            {factors.length}-Factor Regime-Adaptive Alpha Decomposition
          </h2>
          <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800/80 text-slate-300 border border-slate-700/60">
            Active Weights: {regime.replace('_', ' ')}
          </span>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono">
          <span className="text-emerald-400">{bullCount} Bullish</span>
          <span className="text-slate-500">{neutCount} Neutral</span>
          <span className="text-rose-400">{bearCount} Bearish</span>
          <span className="text-slate-700">|</span>
          <span className="text-slate-400">
            Raw:{' '}
            <strong className="text-slate-200">
              {rawCompositeScore >= 0 ? `+${rawCompositeScore}` : rawCompositeScore}
            </strong>{' '}
            → Gated:{' '}
            <strong className="text-white">
              {compositeScore >= 0 ? `+${compositeScore}` : compositeScore}
            </strong>
          </span>
        </div>
      </div>

      {/* 2-Column Institutional Factor Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        {factors.map((f) => {
          const pct = Math.min(100, Math.abs(f.score) * 100);
          const isPos = f.score >= 0;
          const badgeCls =
            f.signal === 'BULLISH'
              ? 'bg-emerald-500/12 text-emerald-300 border-emerald-500/30'
              : f.signal === 'BEARISH'
              ? 'bg-rose-500/12 text-rose-300 border-rose-500/30'
              : 'bg-slate-700/40 text-slate-300 border-slate-600/40';

          return (
            <div
              key={f.id}
              className="qp-panel-subtle rounded-xl p-3.5 flex flex-col gap-2.5 hover:border-slate-600/50 transition-colors"
            >
              {/* Top Row */}
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <h3 className="text-[13px] font-semibold text-slate-100">{f.name}</h3>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800/80 text-slate-400">
                      {f.category}
                    </span>
                  </div>
                  <div className="text-[10px] text-slate-500 mt-0.5">{f.citation}</div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <span className="text-[11px] font-mono text-slate-400">
                    Wt {(f.weight * 100).toFixed(0)}%
                  </span>
                  <span
                    className={`text-[10px] font-mono font-semibold px-2 py-0.5 rounded border ${badgeCls}`}
                  >
                    {f.signal}
                  </span>
                </div>
              </div>

              {/* Diverging Center-Zero Alpha Bar */}
              <div className="flex items-center gap-3">
                <div className="relative flex-1 h-2.5 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                  {/* Center line */}
                  <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-600/80 z-10" />
                  {isPos ? (
                    <div
                      className="absolute top-0 bottom-0 left-1/2 bg-gradient-to-r from-emerald-600 to-emerald-400 rounded-r-full transition-all duration-300"
                      style={{ width: `${pct / 2}%` }}
                    />
                  ) : (
                    <div
                      className="absolute top-0 bottom-0 right-1/2 bg-gradient-to-l from-rose-600 to-rose-400 rounded-l-full transition-all duration-300"
                      style={{ width: `${pct / 2}%` }}
                    />
                  )}
                </div>

                <div className="w-24 text-right font-mono text-xs shrink-0">
                  <span
                    className={
                      f.score > 0.12
                        ? 'text-emerald-400 font-semibold'
                        : f.score < -0.12
                        ? 'text-rose-400 font-semibold'
                        : 'text-slate-300'
                    }
                  >
                    {f.score >= 0 ? `+${f.score.toFixed(2)}` : f.score.toFixed(2)}
                  </span>
                  <span className="text-[10px] text-slate-500 ml-1.5">
                    ({f.weightedContribution >= 0 ? '+' : ''}
                    {f.weightedContribution.toFixed(1)})
                  </span>
                </div>
              </div>

              {/* Rationale */}
              <p className="text-xs text-slate-300 leading-relaxed">{f.rationale}</p>

              {/* Metric Pills */}
              <div className="flex flex-wrap gap-1.5 pt-1 border-t border-slate-800/70">
                {Object.entries(f.metrics).map(([k, v]) => (
                  <span
                    key={k}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#070A10] border border-slate-800/90 text-[11px] font-mono"
                  >
                    <span className="text-slate-500">{k}:</span>
                    <span className="text-slate-200">{v}</span>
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
