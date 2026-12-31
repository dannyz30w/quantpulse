'use client';

import React from 'react';
import { formatPrice, formatVolume } from '@/lib/format';
import type { QuantAnalysisResult, SignalVerdict } from '@/lib/types';

interface SignalHeroProps {
  analysis: QuantAnalysisResult;
  accountEquity: number;
  maxRiskPct: number;
  isReplayMode: boolean;
}

function getVerdictStyle(verdict: SignalVerdict) {
  switch (verdict) {
    case 'STRONG BUY':
      return {
        accentBorder: 'border-l-[#22C55E]',
        badgeBg: 'bg-[#13261B] text-[#4ADE80] border-[#214B32]',
        cursorColor: '#22C55E',
        label: 'STRONG BUY',
        sub: 'High-conviction long',
      };
    case 'BUY':
      return {
        accentBorder: 'border-l-[#22C55E]',
        badgeBg: 'bg-[#122219] text-[#4ADE80] border-[#1F422D]',
        cursorColor: '#22C55E',
        label: 'BUY',
        sub: 'Long bias',
      };
    case 'STRONG SELL':
      return {
        accentBorder: 'border-l-[#EF4444]',
        badgeBg: 'bg-[#291417] text-[#F87171] border-[#522229]',
        cursorColor: '#EF4444',
        label: 'STRONG SELL',
        sub: 'High-conviction short / exit',
      };
    case 'SELL':
      return {
        accentBorder: 'border-l-[#EF4444]',
        badgeBg: 'bg-[#241316] text-[#F87171] border-[#472026]',
        cursorColor: '#EF4444',
        label: 'SELL',
        sub: 'Short / reduce bias',
      };
    default:
      return {
        accentBorder: 'border-l-[#5F6672]',
        badgeBg: 'bg-[#1A1D24] text-[#D0D5DD] border-[#2C313D]',
        cursorColor: '#EAB308',
        label: 'HOLD',
        sub: 'Neutral / wait for threshold',
      };
  }
}

export const SignalHero: React.FC<SignalHeroProps> = ({
  analysis,
  accountEquity,
  maxRiskPct,
  isReplayMode,
}) => {
  const { meta, verdict, compositeScore, confidence, regime, tradePlan, thesis, warnings } =
    analysis;
  const style = getVerdictStyle(verdict);

  const riskDollars = accountEquity * (maxRiskPct / 100);
  const sharesByRisk =
    tradePlan.stopDistance > 0 ? Math.floor(riskDollars / tradePlan.stopDistance) : 0;
  const maxNotional = accountEquity * (tradePlan.recommendedAllocationPct / 100);
  const sharesByCap =
    tradePlan.entryPrice > 0 ? Math.floor(maxNotional / tradePlan.entryPrice) : 0;
  const suggestedShares =
    tradePlan.direction === 'FLAT' ? 0 : Math.max(0, Math.min(sharesByRisk, sharesByCap));

  const sessionText = isReplayMode
    ? 'Historical Replay'
    : meta.sessionState === 'REGULAR'
    ? 'Regular Session'
    : meta.sessionState === 'CRYPTO_24_7'
    ? '24/7 Continuous'
    : meta.sessionState === 'AFTER_HOURS'
    ? 'After Hours'
    : meta.sessionState === 'PRE_MARKET'
    ? 'Pre-Market'
    : 'Market Closed';

  const isLiveSession =
    !isReplayMode &&
    (meta.sessionState === 'REGULAR' || meta.sessionState === 'CRYPTO_24_7');

  // Map compositeScore [-100, +100] onto [0%, 100%] linear threshold scale
  const scorePosPct = Math.max(1, Math.min(99, ((compositeScore + 100) / 200) * 100));
  const mh = analysis.mlReport?.multiHorizonMoE;

  const tierText = mh
    ? mh.convictionTier === 'A+_SNIPER'
      ? 'A+ Sniper'
      : mh.convictionTier === 'STRONG_SIGNAL'
      ? 'Strong'
      : mh.metaLabelerPass
      ? 'Active'
      : 'Filtered (Hold)'
    : '—';

  return (
    <section className="qp-surface rounded-[6px] overflow-hidden flex flex-col">
      {/* Top Row: Instrument Quote & Decision Ruler */}
      <div className="p-4 sm:p-5 grid grid-cols-1 xl:grid-cols-12 gap-5 items-center">
        {/* Left: Instrument Identity & Tabular Price */}
        <div className="xl:col-span-6 flex flex-col gap-2">
          <div className="flex items-center gap-2.5 flex-wrap">
            <h1 className="text-xl font-semibold tracking-[-0.02em] text-[#F5F6F8]">
              {meta.symbol}
            </h1>
            <span className="text-[13px] text-[#949BA6] truncate max-w-[260px]">
              {meta.name}
            </span>
            <span className="text-[#2C313C]">·</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-[#7D8592]">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  isReplayMode
                    ? 'bg-[#EAB308]'
                    : isLiveSession
                    ? 'bg-[#22C55E]'
                    : 'bg-[#5F6672]'
                }`}
              />
              {meta.exchange} · {sessionText}
            </span>
          </div>

          <div className="flex items-baseline gap-3 flex-wrap">
            <span className="font-mono text-[32px] leading-none font-semibold tracking-[-0.03em] text-[#F5F6F8]">
              {formatPrice(meta.currentPrice, meta.currency)}
            </span>
            <span
              className={`font-mono text-[14px] font-medium ${
                meta.change >= 0 ? 'text-[#22C55E]' : 'text-[#EF4444]'
              }`}
            >
              {meta.change >= 0 ? '▲ +' : '▼ '}
              {meta.change.toFixed(2)} ({meta.changePercent >= 0 ? '+' : ''}
              {meta.changePercent.toFixed(2)}%)
            </span>
          </div>

          <div className="flex items-center gap-4 flex-wrap text-[11.5px] font-mono text-[#7D8592] pt-0.5">
            <span>
              High <strong className="text-[#D0D5DD] font-medium">{formatPrice(meta.dayHigh)}</strong>
            </span>
            <span>
              Low <strong className="text-[#D0D5DD] font-medium">{formatPrice(meta.dayLow)}</strong>
            </span>
            <span>
              Volume <strong className="text-[#D0D5DD] font-medium">{formatVolume(meta.dayVolume)}</strong>
            </span>
            <span>
              RVOL{' '}
              <strong
                className={`font-medium ${
                  regime.rvol >= 1.25
                    ? 'text-[#ECEEF2]'
                    : regime.rvol < 0.75
                    ? 'text-[#EAB308]'
                    : 'text-[#D0D5DD]'
                }`}
              >
                {regime.rvol.toFixed(2)}x
              </strong>
            </span>
            <span>
              Regime{' '}
              <strong className="text-[#D0D5DD] font-medium">
                {regime.regime === 'TRENDING'
                  ? 'Trending'
                  : regime.regime === 'MEAN_REVERTING'
                  ? 'Mean-Reverting'
                  : 'Random Walk'}{' '}
                (H {regime.hurstExponent.toFixed(2)})
              </strong>
            </span>
          </div>
        </div>

        {/* Right: Structured Decision Callout & Linear Threshold Scale */}
        <div
          className={`xl:col-span-6 bg-[#0D0F12] border border-[#1E222A] border-l-[3px] ${style.accentBorder} rounded-[5px] p-3.5 sm:p-4 flex flex-col gap-3`}
        >
          <div className="flex items-start justify-between gap-3 flex-wrap">
            <div className="flex items-center gap-2.5">
              <span
                className={`px-2.5 py-1 rounded-[4px] border font-mono text-[13px] font-semibold tracking-[0.02em] ${style.badgeBg}`}
              >
                {style.label}
              </span>
              <div className="flex flex-col">
                <span className="text-[12.5px] font-medium text-[#ECEEF2]">{style.sub}</span>
                <span className="text-[11px] font-mono text-[#7D8592]">
                  Confidence {confidence}% · VPIN {(regime.vpin * 100).toFixed(0)}%
                </span>
              </div>
            </div>

            <div className="text-right font-mono">
              <div className="text-[10px] uppercase tracking-[0.06em] text-[#5F6672]">
                Composite Score
              </div>
              <div className="text-[18px] font-semibold text-[#F5F6F8]">
                {compositeScore > 0 ? `+${compositeScore.toFixed(1)}` : compositeScore.toFixed(1)}
                <span className="text-[11px] text-[#5F6672] font-normal"> / 100</span>
              </div>
            </div>
          </div>

          {/* Horizontal Linear Decision Threshold Ruler (-100 to +100) */}
          <div className="flex flex-col gap-1.5">
            <div className="relative h-2 bg-[#171A21] rounded-[2px] border border-[#232731]">
              {/* Sell / Buy active zones */}
              <div
                className="absolute inset-y-0 left-0 bg-[#EF4444]/15"
                style={{ width: '39%' }}
              />
              <div
                className="absolute inset-y-0 right-0 bg-[#22C55E]/15"
                style={{ width: '39%' }}
              />
              {/* Threshold ticks: -55 (22.5%), -22 (39%), 0 (50%), +22 (61%), +55 (77.5%) */}
              {[22.5, 39, 50, 61, 77.5].map((pos) => (
                <div
                  key={pos}
                  className="absolute top-0 bottom-0 w-px bg-[#343A47]"
                  style={{ left: `${pos}%` }}
                />
              ))}
              {/* Live Score Marker */}
              <div
                className="absolute -top-1 -bottom-1 w-[3px] rounded-[1px]"
                style={{
                  left: `calc(${scorePosPct}% - 1.5px)`,
                  backgroundColor: style.cursorColor,
                }}
              />
            </div>

            <div className="flex justify-between font-mono text-[10px] text-[#5F6672]">
              <span>-55 Str Sell</span>
              <span>-22 Sell</span>
              <span>0 Flat</span>
              <span>+22 Buy</span>
              <span>+55 Str Buy</span>
            </div>
          </div>
        </div>
      </div>

      {/* Flush 5-Cell Execution & Multi-Horizon Ledger */}
      <div className="border-t border-[#1E222A] bg-[#0E1013] grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 divide-y sm:divide-y-0 sm:divide-x divide-[#1E222A] font-mono">
        <div className="px-4 py-2.5 flex flex-col gap-0.5">
          <span className="text-[10px] uppercase tracking-[0.05em] text-[#5F6672] font-sans font-medium">
            {tradePlan.direction === 'FLAT' ? 'Reference Price' : `${tradePlan.direction} Entry`}
          </span>
          <span className="text-[13.5px] font-semibold text-[#F5F6F8]">
            {formatPrice(tradePlan.entryPrice, meta.currency)}
          </span>
          <span className="text-[11px] text-[#7D8592]">
            Limit {formatPrice(tradePlan.optimalLimitEntry, meta.currency)}
          </span>
        </div>

        <div className="px-4 py-2.5 flex flex-col gap-0.5">
          <span className="text-[10px] uppercase tracking-[0.05em] text-[#5F6672] font-sans font-medium">
            ATR Stop Loss
          </span>
          <span className="text-[13.5px] font-semibold text-[#F87171]">
            {formatPrice(tradePlan.stopLoss, meta.currency)}
          </span>
          <span className="text-[11px] text-[#7D8592]">
            -{tradePlan.stopDistancePct.toFixed(2)}% · {tradePlan.timeStopBars}b time limit
          </span>
        </div>

        <div className="px-4 py-2.5 flex flex-col gap-0.5">
          <span className="text-[10px] uppercase tracking-[0.05em] text-[#5F6672] font-sans font-medium">
            Targets (1.5R / 2.5R)
          </span>
          <span className="text-[13.5px] font-semibold text-[#4ADE80]">
            {formatPrice(tradePlan.takeProfit1, meta.currency)}
            <span className="text-[#4E5562] font-normal"> / </span>
            {formatPrice(tradePlan.takeProfit2, meta.currency)}
          </span>
          <span className="text-[11px] text-[#7D8592]">
            Runner {formatPrice(tradePlan.takeProfit3, meta.currency)}
          </span>
        </div>

        <div className="px-4 py-2.5 flex flex-col gap-0.5">
          <span className="text-[10px] uppercase tracking-[0.05em] text-[#5F6672] font-sans font-medium">
            Position Size
          </span>
          <span className="text-[13.5px] font-semibold text-[#F5F6F8]">
            {tradePlan.direction === 'FLAT'
              ? '0 sh (Flat)'
              : `${suggestedShares.toLocaleString()} sh`}
          </span>
          <span className="text-[11px] text-[#7D8592]">
            {tradePlan.recommendedAllocationPct}% cap · ½-Kelly {tradePlan.halfKellyPct}%
          </span>
        </div>

        <div className="px-4 py-2.5 flex flex-col gap-0.5 col-span-2 sm:col-span-1">
          <span className="text-[10px] uppercase tracking-[0.05em] text-[#5F6672] font-sans font-medium">
            6-Horizon Ensemble
          </span>
          <span
            className={`text-[13.5px] font-semibold ${
              (mh?.fusedProbUp ?? 50) >= 53
                ? 'text-[#4ADE80]'
                : (mh?.fusedProbUp ?? 50) <= 47
                ? 'text-[#F87171]'
                : 'text-[#F5F6F8]'
            }`}
          >
            {mh ? `${mh.fusedProbUp.toFixed(1)}% P(Up)` : '—'}
          </span>
          <span className="text-[11px] text-[#7D8592] truncate">
            {mh
              ? `${mh.horizonAgreeCount ?? 0}/${mh.totalHorizons ?? 6}H · ${tierText}${
                  mh.expectedTierAccuracyPct != null && mh.metaLabelerPass
                    ? ` (${mh.expectedTierAccuracyPct.toFixed(1)}%)`
                    : ''
                }`
              : 'Calibrating'}
          </span>
        </div>
      </div>

      {/* Desk Summary & Risk Flags */}
      <div className="px-4 sm:px-5 py-3 border-t border-[#1E222A] flex flex-col gap-2 bg-[#111317]">
        <p className="text-[12.5px] leading-relaxed text-[#C8CDD6]">
          <span className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#7D8592] mr-2 font-medium">
            Desk Note
          </span>
          {thesis}
        </p>

        {warnings.length > 0 ? (
          <div className="flex flex-wrap gap-2 pt-0.5">
            {warnings.map((warn, i) => (
              <span
                key={i}
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[4px] bg-[#1D1911] border border-[#3D3219] text-[11px] text-[#E5C07B]"
              >
                <span className="w-1 h-1 rounded-full bg-[#EAB308] shrink-0" />
                {warn}
              </span>
            ))}
          </div>
        ) : null}
      </div>
    </section>
  );
};
