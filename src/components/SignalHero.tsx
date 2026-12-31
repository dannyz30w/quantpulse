'use client';

import React, { useState } from 'react';
import { ArrowRight, ChevronDown, ChevronUp } from 'lucide-react';
import { formatPrice, formatVolume } from '@/lib/format';
import type { QuantAnalysisResult, SignalVerdict } from '@/lib/types';

interface SignalHeroProps {
  analysis: QuantAnalysisResult;
  accountEquity: number;
  maxRiskPct: number;
  isReplayMode: boolean;
  onOpenCalculator?: () => void;
  onOpenForecast?: () => void;
}

function getVerdictTheme(verdict: SignalVerdict) {
  switch (verdict) {
    case 'STRONG BUY':
      return {
        headline: 'Strong Buy',
        tagline: 'High-conviction bullish setup across price, volume & AI',
        pillCls: 'qp-pill-up',
        panelBg: 'bg-[var(--up-soft)] border-[var(--up-border)]',
        cursorColor: 'var(--up)',
        actionColor: 'text-[var(--up-text)]',
      };
    case 'BUY':
      return {
        headline: 'Buy Signal',
        tagline: 'Favorable upside edge — buyers are in control',
        pillCls: 'qp-pill-up',
        panelBg: 'bg-[var(--up-soft)] border-[var(--up-border)]',
        cursorColor: 'var(--up)',
        actionColor: 'text-[var(--up-text)]',
      };
    case 'STRONG SELL':
      return {
        headline: 'Strong Sell',
        tagline: 'High-conviction downside pressure — avoid longs or consider short',
        pillCls: 'qp-pill-down',
        panelBg: 'bg-[var(--down-soft)] border-[var(--down-border)]',
        cursorColor: 'var(--down)',
        actionColor: 'text-[var(--down-text)]',
      };
    case 'SELL':
      return {
        headline: 'Sell / Short Signal',
        tagline: 'Sellers dominate momentum — take profit or look for short entry',
        pillCls: 'qp-pill-down',
        panelBg: 'bg-[var(--down-soft)] border-[var(--down-border)]',
        cursorColor: 'var(--down)',
        actionColor: 'text-[var(--down-text)]',
      };
    default:
      return {
        headline: 'Hold / Wait',
        tagline: 'Mixed signals right now — sitting in cash protects your capital',
        pillCls: 'qp-pill-warn',
        panelBg: 'bg-[var(--bg-inset)] border-[var(--border-strong)]',
        cursorColor: 'var(--warn)',
        actionColor: 'text-[var(--warn-text)]',
      };
  }
}

export const SignalHero: React.FC<SignalHeroProps> = ({
  analysis,
  accountEquity,
  maxRiskPct,
  isReplayMode,
  onOpenCalculator,
  onOpenForecast,
}) => {
  const [showRawNote, setShowRawNote] = useState(false);

  const { meta, verdict, compositeScore, confidence, regime, tradePlan, thesis, warnings } =
    analysis;
  const theme = getVerdictTheme(verdict);

  const riskDollars = accountEquity * (maxRiskPct / 100);
  const isFractionalAsset =
    meta.symbol.includes('-') || meta.sessionState === 'CRYPTO_24_7' || tradePlan.entryPrice >= 1500;
  const rawSharesByRisk =
    tradePlan.stopDistance > 0 ? riskDollars / tradePlan.stopDistance : 0;
  const maxNotional = accountEquity * (tradePlan.recommendedAllocationPct / 100);
  const rawSharesByCap =
    tradePlan.entryPrice > 0 ? maxNotional / tradePlan.entryPrice : 0;
  const rawSuggested =
    tradePlan.direction === 'FLAT'
      ? 0
      : Math.max(0, Math.min(rawSharesByRisk, rawSharesByCap));
  const suggestedUnitsLabel =
    tradePlan.direction === 'FLAT'
      ? '0 (Wait)'
      : isFractionalAsset
      ? `${rawSuggested >= 10 ? rawSuggested.toFixed(2) : rawSuggested.toFixed(3)} units`
      : `${Math.floor(rawSuggested).toLocaleString()} sh`;

  const sessionText = isReplayMode
    ? 'Practice Replay'
    : meta.sessionState === 'REGULAR'
    ? 'Market Open'
    : meta.sessionState === 'CRYPTO_24_7'
    ? '24/7 Live Market'
    : meta.sessionState === 'AFTER_HOURS'
    ? 'After-Hours'
    : meta.sessionState === 'PRE_MARKET'
    ? 'Pre-Market'
    : 'Market Closed';

  const isLiveSession =
    !isReplayMode &&
    (meta.sessionState === 'REGULAR' || meta.sessionState === 'CRYPTO_24_7');

  // Map compositeScore [-100, +100] onto [0%, 100%] spectrum
  const scorePosPct = Math.max(2, Math.min(98, ((compositeScore + 100) / 200) * 100));

  // Today's range position [0%, 100%]
  const daySpan = Math.max(0.0001, meta.dayHigh - meta.dayLow);
  const rangePosPct = Math.max(
    0,
    Math.min(100, ((meta.currentPrice - meta.dayLow) / daySpan) * 100)
  );

  const mh = analysis.mlReport?.multiHorizonMoE;
  const lastVwap =
    analysis.overlays.vwap[analysis.overlays.vwap.length - 1]?.value ?? meta.currentPrice;
  const aboveVwap = meta.currentPrice >= lastVwap;

  // Friendly distance-to-trigger hint
  const distanceHint =
    compositeScore >= 55
      ? 'Deep inside the Strong Buy zone (+55 threshold cleared)'
      : compositeScore >= 22
      ? `Active Buy zone (+${(55 - compositeScore).toFixed(0)} pts more for Strong Buy)`
      : compositeScore <= -55
      ? 'Deep inside the Strong Sell zone (-55 threshold cleared)'
      : compositeScore <= -22
      ? `Active Sell zone (${(-55 - compositeScore).toFixed(0)} pts more for Strong Sell)`
      : compositeScore >= 0
      ? `Leaning slightly bullish — needs +${(22 - compositeScore).toFixed(1)} more pts to trigger a Buy (+22)`
      : `Leaning slightly bearish — needs ${(compositeScore + 22).toFixed(1)} more pts down to trigger a Sell (-22)`;

  // Plain-English 3-point summary for everyday users
  const friendlyMarketType =
    regime.regime === 'TRENDING'
      ? 'smoothly trending (momentum tends to follow through)'
      : regime.regime === 'MEAN_REVERTING'
      ? 'choppy & range-bound (sharp moves tend to bounce back rather than run)'
      : 'mixed without a strong trend yet';

  const friendlyVolumeText =
    regime.rvol >= 1.35
      ? `Trading volume is ${regime.rvol.toFixed(1)}x higher than usual for this time of day.`
      : regime.rvol <= 0.75
      ? `Trading volume is quieter than usual (${regime.rvol.toFixed(1)}x normal), so breakouts can fade.`
      : `Trading volume is right around normal levels (${regime.rvol.toFixed(1)}x usual).`;

  const friendlyAiBullet = mh
    ? `Our 6-timeframe AI (trained on 9.45M historical bars) estimates a ${mh.fusedProbUp.toFixed(
        1
      )}% chance of upward movement (${mh.horizonAgreeCount ?? 0} of ${
        mh.totalHorizons ?? 6
      } timeframes agree${
        mh.metaLabelerPass && mh.expectedTierAccuracyPct
          ? ` · matches our ${mh.expectedTierAccuracyPct.toFixed(1)}% historical win-rate tier`
          : ' · currently filtered as a no-trade wait zone'
      }).`
    : 'Multi-timeframe AI forecast is calibrating on live intraday bars.';

  const friendlyNextStep =
    verdict === 'HOLD'
      ? aboveVwap
        ? `Price is holding above today's average (${formatPrice(
            lastVwap,
            meta.currency
          )}), so wait for stronger buyer follow-through to push Signal Strength past +22 before entering.`
        : `Wait patiently until ${meta.symbol} either reclaims today's institutional average (${formatPrice(
            lastVwap,
            meta.currency
          )}) with strong buying or tests key support near ${formatPrice(
            analysis.volumeProfile.val,
            meta.currency
          )}.`
      : verdict.includes('BUY')
      ? `Consider entering near ${formatPrice(
          tradePlan.optimalLimitEntry,
          meta.currency
        )}, set your safety stop-loss at ${formatPrice(
          tradePlan.stopLoss,
          meta.currency
        )}, and aim to lock in gains near ${formatPrice(
          tradePlan.takeProfit1,
          meta.currency
        )}–${formatPrice(tradePlan.takeProfit2, meta.currency)}.`
      : `Avoid buying dips right now. For active short traders, watch entries near ${formatPrice(
          tradePlan.optimalLimitEntry,
          meta.currency
        )} with a strict stop above ${formatPrice(
          tradePlan.stopLoss,
          meta.currency
        )} and target ${formatPrice(tradePlan.takeProfit1, meta.currency)}.`;

  const tp1Pct =
    tradePlan.entryPrice > 0
      ? Math.abs(((tradePlan.takeProfit1 - tradePlan.entryPrice) / tradePlan.entryPrice) * 100)
      : 0;
  const tp2Pct =
    tradePlan.entryPrice > 0
      ? Math.abs(((tradePlan.takeProfit2 - tradePlan.entryPrice) / tradePlan.entryPrice) * 100)
      : 0;

  return (
    <section className="qp-card overflow-hidden flex flex-col">
      {/* Top Split: Stock Price Snapshot + Unmistakable Human Verdict Card */}
      <div className="p-5 sm:p-6 grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        {/* Left: Stock Identity, Big Readable Price & Today's Range */}
        <div className="xl:col-span-6 flex flex-col justify-between gap-4">
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between gap-3 flex-wrap">
              <div className="flex items-center gap-3">
                <div className="w-11 h-11 rounded-2xl bg-[var(--bg-elevated)] border border-[var(--border-strong)] flex items-center justify-center font-mono text-[15px] font-bold text-[var(--text-primary)] shrink-0">
                  {meta.symbol.replace('-USD', '').slice(0, 3)}
                </div>
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <h1 className="text-2xl font-extrabold tracking-[-0.02em] text-[var(--text-primary)]">
                      {meta.symbol}
                    </h1>
                    <span className="px-2.5 py-0.5 rounded-full text-[11.5px] font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--text-secondary)] inline-flex items-center gap-1.5">
                      <span
                        className={`w-1.5 h-1.5 rounded-full ${
                          isReplayMode
                            ? 'bg-[var(--warn)]'
                            : isLiveSession
                            ? 'bg-[var(--up)]'
                            : 'bg-[var(--text-muted)]'
                        }`}
                      />
                      {sessionText}
                    </span>
                  </div>
                  <p className="text-[13.5px] text-[var(--text-secondary)] truncate max-w-[320px]">
                    {meta.name} · <span className="text-[var(--text-muted)]">{meta.exchange}</span>
                  </p>
                </div>
              </div>
            </div>

            {/* Big Tabular Price + Daily Change Pill */}
            <div className="flex items-baseline gap-3.5 flex-wrap pt-1">
              <span className="font-mono text-[38px] sm:text-[42px] leading-none font-bold tracking-[-0.03em] text-[var(--text-primary)]">
                {formatPrice(meta.currentPrice, meta.currency)}
              </span>
              <span
                className={`px-3 py-1 rounded-xl font-mono text-[14px] font-semibold ${
                  meta.change >= 0 ? 'qp-pill-up' : 'qp-pill-down'
                }`}
              >
                {meta.change >= 0 ? '+' : ''}
                {meta.change.toFixed(2)} ({meta.changePercent >= 0 ? '+' : ''}
                {meta.changePercent.toFixed(2)}%) today
              </span>
            </div>
          </div>

          {/* Visual Today's Price Range + Volume Activity */}
          <div className="qp-subcard p-3.5 flex flex-col gap-2.5">
            <div className="flex items-center justify-between text-[12px] font-mono">
              <span className="text-[var(--text-muted)]">
                Day Low{' '}
                <strong className="text-[var(--text-primary)] font-semibold">
                  {formatPrice(meta.dayLow, meta.currency)}
                </strong>
              </span>
              <span className="font-sans text-[11.5px] text-[var(--text-secondary)] font-medium">
                Today&apos;s Range
              </span>
              <span className="text-[var(--text-muted)]">
                Day High{' '}
                <strong className="text-[var(--text-primary)] font-semibold">
                  {formatPrice(meta.dayHigh, meta.currency)}
                </strong>
              </span>
            </div>

            <div className="relative h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden">
              <div
                className="h-full rounded-full bg-[var(--accent)] opacity-45"
                style={{ width: `${rangePosPct}%` }}
              />
              <div
                className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full bg-[var(--text-primary)] border-2 border-[var(--accent)] shadow"
                style={{ left: `calc(${rangePosPct}% - 6px)` }}
              />
            </div>

            <div className="flex items-center justify-between flex-wrap gap-2 text-[12px] text-[var(--text-secondary)] pt-0.5">
              <span>
                Volume:{' '}
                <strong className="font-mono text-[var(--text-primary)] font-semibold">
                  {formatVolume(meta.dayVolume)}
                </strong>{' '}
                <span className="text-[var(--text-muted)]">
                  ({regime.rvol.toFixed(1)}x normal pace)
                </span>
              </span>
              <span>
                Market Mood:{' '}
                <strong className="text-[var(--text-primary)] font-semibold">
                  {regime.regime === 'TRENDING'
                    ? 'Smooth Trend'
                    : regime.regime === 'MEAN_REVERTING'
                    ? 'Choppy / Range-Bound'
                    : 'Balanced'}
                </strong>
              </span>
            </div>
          </div>
        </div>

        {/* Right: Friendly Verdict Callout & Visual Buy/Sell Meter */}
        <div
          className={`xl:col-span-6 rounded-2xl border p-5 flex flex-col justify-between gap-4 ${theme.panelBg}`}
        >
          <div className="flex items-start justify-between gap-3">
            <div className="flex flex-col gap-1.5 min-w-0">
              <div className="flex items-center gap-2.5 flex-wrap">
                <span
                  className={`px-3 py-1 rounded-lg text-[12px] font-bold uppercase tracking-[0.04em] ${theme.pillCls}`}
                >
                  {verdict}
                </span>
                <span className="text-[12.5px] font-medium text-[var(--text-secondary)]">
                  Signal Confidence: <strong className="text-[var(--text-primary)]">{confidence}%</strong>
                </span>
              </div>
              <h2 className={`text-[24px] sm:text-[26px] font-extrabold tracking-[-0.02em] ${theme.actionColor}`}>
                {theme.headline}
              </h2>
              <p className="text-[13.5px] text-[var(--text-secondary)] leading-snug">
                {theme.tagline}
              </p>
            </div>

            <div className="text-left sm:text-right bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl px-3.5 py-2 shrink-0">
              <div className="text-[11px] font-medium text-[var(--text-muted)]">
                Signal Strength
              </div>
              <div className="font-mono text-[22px] font-bold text-[var(--text-primary)]">
                {compositeScore > 0 ? `+${compositeScore.toFixed(1)}` : compositeScore.toFixed(1)}
                <span className="text-[12px] text-[var(--text-muted)] font-normal"> / 100</span>
              </div>
            </div>
          </div>

          {/* Visual Sell <-> Wait <-> Buy Spectrum Meter */}
          <div className="flex flex-col gap-2 bg-[var(--bg-surface)]/85 border border-[var(--border-subtle)] rounded-xl p-3.5">
            <div className="flex items-center justify-between text-[11.5px] font-semibold">
              <span className="text-[var(--down-text)]">Sell Zone (-22)</span>
              <span className="text-[var(--text-muted)]">Wait / Hold Zone</span>
              <span className="text-[var(--up-text)]">Buy Zone (+22)</span>
            </div>

            <div className="relative h-3 rounded-full bg-[var(--bg-elevated)] border border-[var(--border-subtle)] overflow-visible">
              {/* Bearish zone (-100 to -22 => 0% to 39%) */}
              <div
                className="absolute inset-y-0 left-0 rounded-l-full bg-[var(--down)]/25"
                style={{ width: '39%' }}
              />
              {/* Bullish zone (+22 to +100 => 61% to 100%) */}
              <div
                className="absolute inset-y-0 right-0 rounded-r-full bg-[var(--up)]/25"
                style={{ width: '39%' }}
              />
              {/* Zone divider ticks */}
              {[22.5, 39, 50, 61, 77.5].map((pos) => (
                <div
                  key={pos}
                  className="absolute top-0 bottom-0 w-px bg-[var(--border-strong)]"
                  style={{ left: `${pos}%` }}
                />
              ))}
              {/* Elevated Circular Marker Puck */}
              <div
                className="absolute top-1/2 -translate-y-1/2 w-4 h-4 rounded-full border-2 border-white shadow-md transition-all duration-300"
                style={{
                  left: `calc(${scorePosPct}% - 8px)`,
                  backgroundColor: theme.cursorColor,
                }}
              />
            </div>

            <div className="text-[12px] text-[var(--text-secondary)]">
              {distanceHint}
            </div>
          </div>
        </div>
      </div>

      {/* Middle Row: 4 Friendly, Easy-to-Read Trade Plan Cards */}
      <div className="px-5 sm:px-6 pb-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        <div className="qp-subcard p-4 flex flex-col justify-between gap-1">
          <span className="text-[12px] font-medium text-[var(--text-muted)]">
            {tradePlan.direction === 'FLAT'
              ? 'Reference Price (Waiting)'
              : `Suggested ${tradePlan.direction === 'LONG' ? 'Buy' : 'Short'} Entry`}
          </span>
          <span className="font-mono text-[20px] font-bold text-[var(--text-primary)]">
            {formatPrice(tradePlan.entryPrice, meta.currency)}
          </span>
          <span className="text-[12px] text-[var(--text-secondary)]">
            Ideal limit order near{' '}
            <strong className="font-mono font-medium text-[var(--text-primary)]">
              {formatPrice(tradePlan.optimalLimitEntry, meta.currency)}
            </strong>
          </span>
        </div>

        <div className="qp-subcard p-4 flex flex-col justify-between gap-1">
          <span className="text-[12px] font-medium text-[var(--text-muted)]">
            Profit Target Range
          </span>
          <span className="font-mono text-[20px] font-bold text-[var(--up-text)]">
            {formatPrice(tradePlan.takeProfit1, meta.currency)} –{' '}
            {formatPrice(tradePlan.takeProfit2, meta.currency)}
          </span>
          <span className="text-[12px] text-[var(--text-secondary)]">
            +{tp1Pct.toFixed(2)}% to +{tp2Pct.toFixed(2)}% goal (1.5x–2.5x reward)
          </span>
        </div>

        <div className="qp-subcard p-4 flex flex-col justify-between gap-1">
          <span className="text-[12px] font-medium text-[var(--text-muted)]">
            Stop-Loss (Safety Net)
          </span>
          <span className="font-mono text-[20px] font-bold text-[var(--down-text)]">
            {formatPrice(tradePlan.stopLoss, meta.currency)}
          </span>
          <span className="text-[12px] text-[var(--text-secondary)]">
            Exit if -{tradePlan.stopDistancePct.toFixed(2)}% against you
          </span>
        </div>

        <div className="qp-subcard p-4 flex flex-col justify-between gap-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] font-medium text-[var(--text-muted)]">
              AI Upside Odds & Size
            </span>
            {onOpenForecast ? (
              <button
                type="button"
                onClick={onOpenForecast}
                className="text-[11.5px] font-semibold text-[var(--accent)] hover:underline inline-flex items-center gap-0.5 cursor-pointer"
              >
                AI Details <ArrowRight className="w-3 h-3" />
              </button>
            ) : null}
          </div>
          <span
            className={`font-mono text-[20px] font-bold ${
              (mh?.fusedProbUp ?? 50) >= 53
                ? 'text-[var(--up-text)]'
                : (mh?.fusedProbUp ?? 50) <= 47
                ? 'text-[var(--down-text)]'
                : 'text-[var(--text-primary)]'
            }`}
          >
            {mh ? `${mh.fusedProbUp.toFixed(1)}% Up` : 'Calibrating'}
          </span>
          <div className="flex items-center justify-between gap-2 text-[12px] text-[var(--text-secondary)]">
            <span>
              Size:{' '}
              <strong className="font-mono text-[var(--text-primary)]">
                {suggestedUnitsLabel}
              </strong>
            </span>
            {onOpenCalculator ? (
              <button
                type="button"
                onClick={onOpenCalculator}
                className="text-[11.5px] font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] underline cursor-pointer"
              >
                Calculator
              </button>
            ) : null}
          </div>
        </div>
      </div>

      {/* Bottom Row: Plain-English Takeaways + Warnings */}
      <div className="px-5 sm:px-6 py-4 border-t border-[var(--border-subtle)] bg-[var(--bg-inset)] flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <span className="text-[13px] font-bold text-[var(--text-primary)]">
            What You Need to Know (Plain English)
          </span>
          <button
            type="button"
            onClick={() => setShowRawNote((v) => !v)}
            className="text-[12px] font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] inline-flex items-center gap-1 cursor-pointer"
          >
            <span>{showRawNote ? 'Hide technical desk note' : 'Show technical quant note'}</span>
            {showRawNote ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
          </button>
        </div>

        <ul className="grid grid-cols-1 md:grid-cols-3 gap-3 text-[13px] leading-relaxed text-[var(--text-secondary)]">
          <li className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
            <strong className="text-[var(--text-primary)] block text-[12.5px] mb-0.5">
              1. Price &amp; Market Behavior
            </strong>
            {meta.symbol} is trading{' '}
            <strong className="text-[var(--text-primary)]">
              {aboveVwap ? 'above' : 'below'}
            </strong>{' '}
            today&apos;s institutional average price ({formatPrice(lastVwap, meta.currency)}) in a{' '}
            {friendlyMarketType}. {friendlyVolumeText}
          </li>

          <li className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
            <strong className="text-[var(--text-primary)] block text-[12.5px] mb-0.5">
              2. Multi-Timeframe AI Check
            </strong>
            {friendlyAiBullet}
          </li>

          <li className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
            <strong className="text-[var(--text-primary)] block text-[12.5px] mb-0.5">
              3. Suggested Game Plan
            </strong>
            {friendlyNextStep}
          </li>
        </ul>

        {showRawNote ? (
          <div className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[12.5px] text-[var(--text-secondary)] font-mono leading-relaxed">
            <strong className="text-[var(--text-primary)] mr-2">QUANT DESK NOTE:</strong>
            {thesis}
          </div>
        ) : null}

        {warnings.length > 0 ? (
          <div className="flex flex-wrap gap-2">
            {warnings.map((warn, i) => (
              <span
                key={i}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg qp-pill-warn text-[12px] font-medium"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-[var(--warn)] shrink-0" />
                {warn}
              </span>
            ))}
          </div>
        ) : null}
      </div>
    </section>
  );
};
