'use client';

import React from 'react';
import { formatPrice, formatVolume } from '@/lib/format';
import type {
  AvellanedaLeeMetrics,
  ElitePatterns,
  ORBLevels,
  RegimeDiagnostics,
  VolumeProfileData,
} from '@/lib/types';

interface RegimeLabProps {
  regime: RegimeDiagnostics;
  volumeProfile: VolumeProfileData;
  orb: ORBLevels;
  currentPrice: number;
  currency: string;
  avellaneda?: AvellanedaLeeMetrics;
  elitePatterns?: ElitePatterns;
}

export const RegimeLab: React.FC<RegimeLabProps> = ({
  regime,
  volumeProfile,
  orb,
  currentPrice,
  currency,
  avellaneda,
  elitePatterns,
}) => {
  const hurstPct = Math.max(
    4,
    Math.min(96, ((regime.hurstExponent - 0.2) / 0.6) * 100)
  );
  const vpinPct = Math.max(4, Math.min(96, regime.vpin * 100));
  const maxBinVol = Math.max(1, ...volumeProfile.bins.map((b) => b.totalVolume));

  const friendlyRegimeTitle =
    regime.regime === 'TRENDING'
      ? 'Smooth Trend'
      : regime.regime === 'MEAN_REVERTING'
      ? 'Choppy / Range-Bound'
      : 'Mixed / Random Walk';

  const friendlyRegimeAdvice =
    regime.regime === 'TRENDING'
      ? 'Breakouts tend to keep running. Trade in the direction of the trend.'
      : regime.regime === 'MEAN_REVERTING'
      ? 'Sharp spikes tend to snap back. Buy dips near support instead of chasing highs.'
      : 'Price lacks follow-through. Wait for stronger volume before entering.';

  return (
    <div className="flex flex-col gap-5">
      {/* Row 1: 4 Friendly "Market Weather" Diagnostic Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3.5">
        {/* Card 1: Market Behavior (Hurst) */}
        <div className="qp-subcard p-4 flex flex-col justify-between gap-3">
          <div>
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-semibold text-[var(--text-muted)]">
                Market Behavior
              </span>
              <span className="font-mono text-[11px] text-[var(--text-muted)]">
                Hurst {regime.hurstExponent.toFixed(2)}
              </span>
            </div>
            <div className="text-[19px] font-bold text-[var(--text-primary)] mt-1">
              {friendlyRegimeTitle}
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="relative h-2 bg-[var(--bg-elevated)] rounded-full border border-[var(--border-subtle)]">
              <div className="absolute left-1/2 top-0 bottom-0 w-px bg-[var(--border-strong)]" />
              <div
                className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full bg-[var(--accent)] border-2 border-white shadow"
                style={{ left: `calc(${hurstPct}% - 6px)` }}
              />
            </div>
            <div className="flex justify-between text-[10.5px] text-[var(--text-muted)]">
              <span>Range-Bound</span>
              <span>Neutral</span>
              <span>Trending</span>
            </div>
          </div>

          <p className="text-[12.5px] text-[var(--text-secondary)] leading-snug">
            {friendlyRegimeAdvice}
          </p>
        </div>

        {/* Card 2: Pullback & Bounce Speed (OU Half-Life) */}
        <div className="qp-subcard p-4 flex flex-col justify-between gap-3">
          <div>
            <span className="text-[12px] font-semibold text-[var(--text-muted)]">
              Typical Bounce Speed
            </span>
            <div className="flex items-baseline justify-between mt-1">
              <span className="font-mono text-[22px] font-bold text-[var(--text-primary)]">
                {regime.ouHalfLifeMinutes != null
                  ? `~${regime.ouHalfLifeMinutes} min`
                  : 'Sustained Trend'}
              </span>
              <span className="font-mono text-[11.5px] text-[var(--text-muted)]">
                {regime.ouHalfLifeBars != null
                  ? `${regime.ouHalfLifeBars} bars`
                  : 'No pullback decay'}
              </span>
            </div>
          </div>

          <p className="text-[12.5px] text-[var(--text-secondary)] leading-snug">
            {regime.ouHalfLifeMinutes != null
              ? `Overextended spikes typically pull halfway back toward fair value in about ${regime.ouHalfLifeMinutes} minutes.`
              : 'Price is holding directional gains rather than snapping back to its average.'}
          </p>

          <div className="pt-2 border-t border-[var(--border-subtle)] flex justify-between text-[11px] font-mono text-[var(--text-muted)]">
            <span>Variance Ratio: {regime.varianceRatio.toFixed(2)}</span>
            <span>Z: {regime.varianceRatioZ}</span>
          </div>
        </div>

        {/* Card 3: Order Flow Health (VPIN) */}
        <div className="qp-subcard p-4 flex flex-col justify-between gap-3">
          <div>
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-semibold text-[var(--text-muted)]">
                Order Flow Balance
              </span>
              <span
                className={`px-2 py-0.5 rounded-md text-[10.5px] font-semibold ${
                  regime.vpinToxicity === 'EXTREME' || regime.vpinToxicity === 'HIGH'
                    ? 'qp-pill-down'
                    : regime.vpinToxicity === 'MODERATE'
                    ? 'qp-pill-warn'
                    : 'qp-pill-up'
                }`}
              >
                {regime.vpinToxicity === 'LOW'
                  ? 'Healthy / Calm'
                  : regime.vpinToxicity === 'MODERATE'
                  ? 'Moderate Imbalance'
                  : 'Heavy Whale Flow'}
              </span>
            </div>
            <div className="font-mono text-[22px] font-bold text-[var(--text-primary)] mt-1">
              {(regime.vpin * 100).toFixed(1)}% VPIN
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="h-2 bg-[var(--bg-elevated)] rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full ${
                  regime.vpin >= 0.55
                    ? 'bg-[var(--down)]'
                    : regime.vpin >= 0.38
                    ? 'bg-[var(--warn)]'
                    : 'bg-[var(--up)]'
                }`}
                style={{ width: `${vpinPct}%` }}
              />
            </div>
            <div className="flex justify-between text-[10.5px] text-[var(--text-muted)]">
              <span>Calm</span>
              <span>Active</span>
              <span>One-Sided</span>
            </div>
          </div>

          <p className="text-[12.5px] text-[var(--text-secondary)] leading-snug">
            Measures large one-sided institutional order imbalances that precede sudden price jumps.
          </p>
        </div>

        {/* Card 4: Daily Volatility & Expected Move */}
        <div className="qp-subcard p-4 flex flex-col justify-between gap-3">
          <div>
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-semibold text-[var(--text-muted)]">
                Expected Daily Swing
              </span>
              <span className="px-2 py-0.5 rounded-md text-[10.5px] font-semibold qp-pill-neutral">
                {regime.volatilityRegime} Vol
              </span>
            </div>
            <div className="font-mono text-[22px] font-bold text-[var(--text-primary)] mt-1">
              ±{regime.expectedDailyMovePct.toFixed(2)}% / day
            </div>
          </div>

          <p className="text-[12.5px] text-[var(--text-secondary)] leading-snug">
            Annualized volatility is <strong className="text-[var(--text-primary)]">{regime.yangZhangVolAnnual.toFixed(1)}%</strong>.{' '}
            {regime.yangZhangVolAnnual >= 45
              ? 'Swings are wide—use smaller share counts and wider stops.'
              : 'Price swings are well-behaved for standard position sizing.'}
          </p>

          <div className="pt-2 border-t border-[var(--border-subtle)] text-[11.5px] text-[var(--text-muted)] leading-snug">
            Session Window: <strong className="text-[var(--text-secondary)]">{regime.timeOfDayWindow.label}</strong>
          </div>
        </div>
      </div>

      {/* Row 2: Multi-Timeframe Trend Alignment + Support/Resistance Volume Profile */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Multi-Timeframe Trend Table + Opening Range */}
        <div className="lg:col-span-6 qp-subcard overflow-hidden flex flex-col justify-between">
          <div>
            <div className="px-4 sm:px-5 py-3.5 border-b border-[var(--border-subtle)] flex items-center justify-between flex-wrap gap-2">
              <div>
                <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
                  Trend Check Across Timeframes
                </h3>
                <p className="text-[12px] text-[var(--text-muted)]">
                  Best trades happen when short and medium timeframes point the same way
                </p>
              </div>
              <span className="text-[11.5px] font-mono text-[var(--text-secondary)]">
                Trend Strength (ADX) <strong>{regime.adx.toFixed(1)}</strong>
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-[12.5px]">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[11px] uppercase tracking-[0.03em] text-[var(--text-muted)]">
                    <th className="py-2.5 pl-5 pr-2 font-semibold">Timeframe</th>
                    <th className="py-2.5 px-2 font-semibold">Direction</th>
                    <th className="py-2.5 px-2 font-semibold">Moving Avgs</th>
                    <th className="py-2.5 px-2 font-semibold">Supertrend</th>
                    <th className="py-2.5 pl-2 pr-5 text-right font-semibold">Momentum (RSI)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] font-mono">
                  {regime.mtfConfluence.map((row) => (
                    <tr key={row.tf} className="hover:bg-[var(--bg-hover)]">
                      <td className="py-2.5 pl-5 pr-2 font-bold text-[var(--text-primary)]">
                        {row.tf}
                      </td>
                      <td className="py-2.5 px-2 font-sans">
                        <span
                          className={`px-2 py-0.5 rounded-md text-[11px] font-semibold ${
                            row.trend === 'BULL'
                              ? 'qp-pill-up'
                              : row.trend === 'BEAR'
                              ? 'qp-pill-down'
                              : 'qp-pill-neutral'
                          }`}
                        >
                          {row.trend === 'BULL'
                            ? 'Uptrend'
                            : row.trend === 'BEAR'
                            ? 'Downtrend'
                            : 'Sideways'}
                        </span>
                      </td>
                      <td className="py-2.5 px-2 text-[var(--text-secondary)] whitespace-nowrap">
                        {row.emaAlignment}
                      </td>
                      <td className="py-2.5 px-2">
                        <span
                          className={
                            row.supertrend === 'BULL'
                              ? 'text-[var(--up-text)] font-semibold'
                              : 'text-[var(--down-text)] font-semibold'
                          }
                        >
                          {row.supertrend === 'BULL' ? 'Bullish' : 'Bearish'}
                        </span>
                      </td>
                      <td className="py-2.5 pl-2 pr-5 text-right text-[var(--text-primary)]">
                        {row.rsi.toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* 4-Cell Opening Range Levels */}
          <div className="p-4 border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs">
            <div>
              <div className="font-sans text-[11px] text-[var(--text-muted)]">
                Open High (5m)
              </div>
              <div className="text-[13.5px] font-bold text-[var(--text-primary)] mt-0.5">
                {formatPrice(orb.or5High, currency)}
              </div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-[var(--text-muted)]">
                Open Low (5m)
              </div>
              <div className="text-[13.5px] font-bold text-[var(--text-primary)] mt-0.5">
                {formatPrice(orb.or5Low, currency)}
              </div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-[var(--text-muted)]">
                Open Volume Pace
              </div>
              <div className="text-[13.5px] font-bold text-[var(--text-primary)] mt-0.5">
                {regime.openingRvol.toFixed(2)}x
              </div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-[var(--text-muted)]">
                Breakout Status
              </div>
              <div
                className={`font-sans font-semibold text-[12px] mt-0.5 ${
                  orb.breakoutState === 'ABOVE_ORH'
                    ? 'text-[var(--up-text)]'
                    : orb.breakoutState === 'BELOW_ORL'
                    ? 'text-[var(--down-text)]'
                    : 'text-[var(--text-secondary)]'
                }`}
              >
                {orb.breakoutState === 'ABOVE_ORH'
                  ? 'Above Open High'
                  : orb.breakoutState === 'BELOW_ORL'
                  ? 'Below Open Low'
                  : 'Inside Open Range'}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Key Support & Resistance by Traded Volume */}
        <div className="lg:col-span-6 qp-subcard overflow-hidden flex flex-col">
          <div className="px-4 sm:px-5 py-3.5 border-b border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
                Where Volume Traded Today (Support &amp; Resistance)
              </h3>
              <p className="text-[12px] text-[var(--text-muted)]">
                Heavy volume zones act like price magnets and support/resistance floors
              </p>
            </div>
            <div className="flex items-center gap-2.5 text-[11.5px] font-mono">
              <span className="text-[var(--text-muted)]">
                Low {formatPrice(volumeProfile.val, currency)}
              </span>
              <span className="px-2 py-0.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border-strong)] text-[var(--text-primary)] font-semibold">
                Magnet {formatPrice(volumeProfile.poc, currency)}
              </span>
              <span className="text-[var(--text-muted)]">
                High {formatPrice(volumeProfile.vah, currency)}
              </span>
            </div>
          </div>

          <div className="p-4 flex flex-col-reverse gap-1 max-h-[260px] overflow-y-auto">
            {volumeProfile.bins
              .filter((_, i) => i % 2 === 0 || volumeProfile.bins[i].isPoc)
              .map((bin, idx) => {
                const widthPct = Math.max(3, (bin.totalVolume / maxBinVol) * 100);
                const buyPct =
                  bin.totalVolume > 0 ? (bin.buyVolume / bin.totalVolume) * 100 : 50;
                const isNearPrice =
                  currentPrice >= bin.priceLow && currentPrice <= bin.priceHigh;

                return (
                  <div
                    key={idx}
                    className={`flex items-center gap-2.5 text-[11px] font-mono rounded-md px-2 py-0.5 ${
                      isNearPrice
                        ? 'bg-[var(--bg-selected)]'
                        : bin.isPoc
                        ? 'bg-[var(--bg-surface)]'
                        : ''
                    }`}
                  >
                    <span
                      className={`w-16 text-right shrink-0 ${
                        isNearPrice || bin.isPoc
                          ? 'text-[var(--text-primary)] font-bold'
                          : 'text-[var(--text-muted)]'
                      }`}
                    >
                      {formatPrice(bin.price, currency)}
                    </span>
                    <div className="flex-1 h-2.5 rounded-full bg-[var(--bg-elevated)] overflow-hidden flex">
                      <div
                        className={`h-full flex rounded-full overflow-hidden ${
                          bin.isValueArea ? 'opacity-90' : 'opacity-40'
                        }`}
                        style={{ width: `${widthPct}%` }}
                      >
                        <div
                          className="h-full bg-[var(--up)]"
                          style={{ width: `${buyPct}%` }}
                        />
                        <div
                          className="h-full bg-[var(--down)]"
                          style={{ width: `${100 - buyPct}%` }}
                        />
                      </div>
                    </div>
                    <span className="w-14 text-right text-[var(--text-muted)] shrink-0">
                      {formatVolume(bin.totalVolume)}
                    </span>
                  </div>
                );
              })}
          </div>
        </div>
      </div>

      {/* Row 3: Pro Pattern & Relative Value Scanner */}
      {elitePatterns || avellaneda ? (
        <div className="qp-subcard p-4 sm:p-5 flex flex-col gap-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[14.5px] font-bold text-[var(--text-primary)]">
                Technical Pattern &amp; Relative Value Checks
              </h3>
              <p className="text-[12px] text-[var(--text-muted)]">
                Scans for coiled breakouts, overbought/oversold extremes, and performance vs. the broader S&amp;P 500
              </p>
            </div>
            {elitePatterns ? (
              <span className="px-3 py-1 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[12px] font-mono text-[var(--text-secondary)]">
                Scaled Trend Score:{' '}
                <strong
                  className={
                    elitePatterns.carverForecastCapped > 0
                      ? 'text-[var(--up-text)]'
                      : elitePatterns.carverForecastCapped < 0
                      ? 'text-[var(--down-text)]'
                      : 'text-[var(--text-primary)]'
                  }
                >
                  {elitePatterns.carverForecastCapped >= 0 ? '+' : ''}
                  {elitePatterns.carverForecastCapped} / ±20
                </strong>
              </span>
            ) : null}
          </div>

          <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3 font-mono text-xs">
            {avellaneda ? (
              <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
                <div className="font-sans text-[11px] text-[var(--text-muted)]">
                  Stretch vs. Market (SPY)
                </div>
                <div
                  className={`text-[15px] font-bold mt-1 ${
                    avellaneda.sScore <= -1.25
                      ? 'text-[var(--up-text)]'
                      : avellaneda.sScore >= 1.25
                      ? 'text-[var(--down-text)]'
                      : 'text-[var(--text-primary)]'
                  }`}
                >
                  {avellaneda.sScore >= 0 ? '+' : ''}
                  {avellaneda.sScore.toFixed(2)}σ
                </div>
                <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
                  Beta {avellaneda.beta} · {avellaneda.liquidityGrade} liq
                </div>
              </div>
            ) : null}

            {elitePatterns ? (
              <>
                <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
                  <div className="font-sans text-[11px] text-[var(--text-muted)]">
                    Range Compression
                  </div>
                  <div className="text-[15px] font-bold text-[var(--text-primary)] mt-1">
                    {elitePatterns.crabelNR7
                      ? 'Tight 7-Bar Coil'
                      : elitePatterns.crabelNR4
                      ? 'Tight 4-Bar Coil'
                      : elitePatterns.crabelState.replace('_', ' ')}
                  </div>
                  <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
                    Breakout trigger ±{formatPrice(elitePatterns.crabelStretch, currency)}
                  </div>
                </div>

                <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
                  <div className="font-sans text-[11px] text-[var(--text-muted)]">
                    Short-Term RSI (Connors)
                  </div>
                  <div
                    className={`text-[15px] font-bold mt-1 ${
                      elitePatterns.connorsRSI <= 18
                        ? 'text-[var(--up-text)]'
                        : elitePatterns.connorsRSI >= 82
                        ? 'text-[var(--down-text)]'
                        : 'text-[var(--text-primary)]'
                    }`}
                  >
                    {elitePatterns.connorsRSI.toFixed(1)} / 100
                  </div>
                  <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
                    {elitePatterns.connorsRSI <= 18
                      ? 'Deeply oversold (bounce zone)'
                      : elitePatterns.connorsRSI >= 82
                      ? 'Overbought (pullback risk)'
                      : 'Balanced range'}
                  </div>
                </div>

                <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
                  <div className="font-sans text-[11px] text-[var(--text-muted)]">
                    20-Day Avg Daily Range
                  </div>
                  <div className="text-[15px] font-bold text-[var(--text-primary)] mt-1">
                    {elitePatterns.adrPct20.toFixed(2)}%
                  </div>
                  <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
                    Base tightness {elitePatterns.vcpTightnessScore}/100
                  </div>
                </div>

                <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
                  <div className="font-sans text-[11px] text-[var(--text-muted)]">
                    Trend Pullback Setup
                  </div>
                  <div
                    className={`text-[15px] font-bold mt-1 ${
                      elitePatterns.raschkeHolyGrail === 'LONG'
                        ? 'text-[var(--up-text)]'
                        : elitePatterns.raschkeHolyGrail === 'SHORT'
                        ? 'text-[var(--down-text)]'
                        : 'text-[var(--text-secondary)]'
                    }`}
                  >
                    {elitePatterns.raschkeHolyGrail === 'NONE'
                      ? 'None Active'
                      : elitePatterns.raschkeHolyGrail}
                  </div>
                  <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
                    Trap check: {elitePatterns.liquiditySweepTrap.replace('_', ' ')}
                  </div>
                </div>

                <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
                  <div className="font-sans text-[11px] text-[var(--text-muted)]">
                    First 30-Min Move
                  </div>
                  <div
                    className={`text-[15px] font-bold mt-1 ${
                      (elitePatterns.intradayMomentumFirst30mPct ?? 0) > 0
                        ? 'text-[var(--up-text)]'
                        : (elitePatterns.intradayMomentumFirst30mPct ?? 0) < 0
                        ? 'text-[var(--down-text)]'
                        : 'text-[var(--text-secondary)]'
                    }`}
                  >
                    {elitePatterns.intradayMomentumFirst30mPct != null
                      ? `${
                          elitePatterns.intradayMomentumFirst30mPct >= 0 ? '+' : ''
                        }${elitePatterns.intradayMomentumFirst30mPct.toFixed(2)}%`
                      : 'Waiting for 10:00'}
                  </div>
                  <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
                    Morning session tone
                  </div>
                </div>
              </>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
};
