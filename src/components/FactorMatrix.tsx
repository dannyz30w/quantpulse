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
  const neutCount = factors.length - bullCount - bearCount;

  return (
    <div className="flex flex-col gap-3.5">
      {/* Top Attribution Summary */}
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex items-baseline gap-2.5 flex-wrap">
          <h2 className="text-[14px] font-semibold text-[#F5F6F8] tracking-[-0.01em]">
            Factor Attribution
          </h2>
          <span className="text-[12px] text-[#7D8592]">
            Regime weighting:{' '}
            <strong className="text-[#D0D5DD] font-medium">
              {regime === 'TRENDING'
                ? 'Trending'
                : regime === 'MEAN_REVERTING'
                ? 'Mean-Reverting'
                : 'Random Walk'}
            </strong>
          </span>
        </div>

        <div className="flex items-center gap-3 font-mono text-[11.5px]">
          <span className="text-[#22C55E]">{bullCount} Bullish</span>
          <span className="text-[#7D8592]">{neutCount} Neutral</span>
          <span className="text-[#EF4444]">{bearCount} Bearish</span>
          <span className="text-[#2C313C]">·</span>
          <span className="text-[#7D8592]">
            Raw{' '}
            <strong className="text-[#D0D5DD] font-medium">
              {rawCompositeScore >= 0 ? `+${rawCompositeScore}` : rawCompositeScore}
            </strong>{' '}
            → Gated{' '}
            <strong className="text-[#F5F6F8] font-semibold">
              {compositeScore >= 0 ? `+${compositeScore}` : compositeScore}
            </strong>
          </span>
        </div>
      </div>

      {/* Unified Architectural Factor Table */}
      <div className="border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden">
        <div className="hidden lg:grid lg:grid-cols-12 px-4 py-2 border-b border-[#1E222A] bg-[#0E1013] text-[10px] font-mono uppercase tracking-[0.05em] text-[#5F6672]">
          <span className="col-span-3">Factor & Reference</span>
          <span className="col-span-1 text-right">Weight</span>
          <span className="col-span-3 px-4 text-center">Directional Score (-1 to +1)</span>
          <span className="col-span-1 text-right">Pts</span>
          <span className="col-span-4 pl-4">Live Readout & Rationale</span>
        </div>

        <div className="divide-y divide-[#181B22]">
          {factors.map((f) => {
            const pct = Math.min(100, Math.abs(f.score) * 100);
            const isPos = f.score >= 0;

            return (
              <div
                key={f.id}
                className="px-4 py-3 grid grid-cols-1 lg:grid-cols-12 gap-2.5 lg:gap-0 items-center hover:bg-[#12151B] transition-colors"
              >
                {/* Col 1: Factor Name & Citation */}
                <div className="lg:col-span-3 pr-3 flex flex-col gap-0.5">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-[13px] font-medium text-[#ECEEF2]">{f.name}</span>
                    <span className="font-mono text-[10px] text-[#6D7582] uppercase">
                      {f.category}
                    </span>
                  </div>
                  <span className="text-[11px] text-[#5F6672] leading-snug">{f.citation}</span>
                </div>

                {/* Col 2: Weight */}
                <div className="lg:col-span-1 lg:text-right font-mono text-[11.5px] text-[#949BA6]">
                  <span className="lg:hidden text-[#5F6672] mr-1">Weight:</span>
                  {(f.weight * 100).toFixed(0)}%
                </div>

                {/* Col 3: Diverging Score Bar + Score */}
                <div className="lg:col-span-3 lg:px-4 flex items-center gap-2.5">
                  <div className="relative flex-1 h-1.5 bg-[#191D25] rounded-[1px] overflow-hidden">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-[#383E4C] z-10" />
                    {isPos ? (
                      <div
                        className="absolute top-0 bottom-0 left-1/2 bg-[#22C55E]"
                        style={{ width: `${pct / 2}%` }}
                      />
                    ) : (
                      <div
                        className="absolute top-0 bottom-0 right-1/2 bg-[#EF4444]"
                        style={{ width: `${pct / 2}%` }}
                      />
                    )}
                  </div>
                  <span
                    className={`font-mono text-[11.5px] w-12 text-right shrink-0 ${
                      f.score > 0.12
                        ? 'text-[#22C55E] font-medium'
                        : f.score < -0.12
                        ? 'text-[#EF4444] font-medium'
                        : 'text-[#949BA6]'
                    }`}
                  >
                    {f.score >= 0 ? `+${f.score.toFixed(2)}` : f.score.toFixed(2)}
                  </span>
                </div>

                {/* Col 4: Weighted Contribution */}
                <div className="lg:col-span-1 lg:text-right font-mono text-[11.5px]">
                  <span className="lg:hidden text-[#5F6672] mr-1">Contribution:</span>
                  <span
                    className={
                      f.weightedContribution > 0.5
                        ? 'text-[#4ADE80]'
                        : f.weightedContribution < -0.5
                        ? 'text-[#F87171]'
                        : 'text-[#7D8592]'
                    }
                  >
                    {f.weightedContribution >= 0 ? '+' : ''}
                    {f.weightedContribution.toFixed(1)}
                  </span>
                </div>

                {/* Col 5: Rationale + Compact Key-Value Readouts */}
                <div className="lg:col-span-4 lg:pl-4 flex flex-col gap-1">
                  <p className="text-[12px] text-[#B5BCC7] leading-snug">{f.rationale}</p>
                  <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10.5px] text-[#6D7582]">
                    {Object.entries(f.metrics).map(([k, v]) => (
                      <span key={k}>
                        {k} <strong className="text-[#D0D5DD] font-normal">{v}</strong>
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
