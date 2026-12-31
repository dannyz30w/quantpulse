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
    2,
    Math.min(98, ((regime.hurstExponent - 0.2) / 0.6) * 100)
  );
  const vpinPct = Math.max(2, Math.min(98, regime.vpin * 100));
  const maxBinVol = Math.max(1, ...volumeProfile.bins.map((b) => b.totalVolume));

  return (
    <div className="flex flex-col gap-4">
      {/* Row 1: Flush 4-Column Statistical Physics & Microstructure Ledger */}
      <div className="border border-[#1E222A] rounded-[5px] bg-[#0D0F12] grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-[#1E222A]">
        {/* Hurst Exponent */}
        <div className="p-4 flex flex-col justify-between gap-2">
          <div>
            <div className="text-[11px] text-[#7D8592] font-medium">Hurst Exponent (H)</div>
            <div className="flex items-baseline justify-between mt-1">
              <span className="text-[22px] font-mono font-semibold text-[#F5F6F8]">
                {regime.hurstExponent.toFixed(3)}
              </span>
              <span className="font-mono text-[11px] text-[#B5BCC7]">
                {regime.regime.replace('_', ' ')}
              </span>
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <div className="relative h-1.5 bg-[#191D25] rounded-[1px]">
              <div className="absolute left-1/2 top-0 bottom-0 w-px bg-[#383E4C]" />
              <div
                className="absolute -top-1 -bottom-1 w-[3px] bg-[#ECEEF2] rounded-[1px]"
                style={{ left: `calc(${hurstPct}% - 1.5px)` }}
              />
            </div>
            <div className="flex justify-between text-[10px] font-mono text-[#5F6672]">
              <span>0.20 Mean-Rev</span>
              <span>0.50 RW</span>
              <span>0.80 Trend</span>
            </div>
          </div>

          <p className="text-[11.5px] text-[#7D8592] leading-snug">
            {regime.hurstInterpretation}
          </p>
        </div>

        {/* Variance Ratio & OU Half-Life */}
        <div className="p-4 flex flex-col justify-between gap-2">
          <div>
            <div className="text-[11px] text-[#7D8592] font-medium">
              Ornstein-Uhlenbeck Half-Life
            </div>
            <div className="flex items-baseline justify-between mt-1">
              <span className="text-[22px] font-mono font-semibold text-[#F5F6F8]">
                {regime.ouHalfLifeMinutes != null
                  ? `${regime.ouHalfLifeMinutes}m`
                  : 'Trending'}
              </span>
              <span className="font-mono text-[11px] text-[#7D8592]">
                {regime.ouHalfLifeBars != null ? `${regime.ouHalfLifeBars} bars` : 'No mean decay'}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 pt-2 border-t border-[#181B22] text-[11px] font-mono">
            <div>
              <span className="font-sans text-[10px] text-[#5F6672] block">Lo-MacKinlay VR(5)</span>
              <span className="text-[#D0D5DD]">
                {regime.varianceRatio.toFixed(3)} (Z {regime.varianceRatioZ >= 0 ? '+' : ''}
                {regime.varianceRatioZ})
              </span>
            </div>
            <div>
              <span className="font-sans text-[10px] text-[#5F6672] block">AR(1) Lambda</span>
              <span className="text-[#D0D5DD]">{regime.ouLambda.toFixed(4)}</span>
            </div>
          </div>

          <p className="text-[11.5px] text-[#7D8592] leading-snug">
            Kalman residual reversion velocity and heteroskedasticity-robust variance ratio.
          </p>
        </div>

        {/* VPIN Order Flow Toxicity */}
        <div className="p-4 flex flex-col justify-between gap-2">
          <div>
            <div className="text-[11px] text-[#7D8592] font-medium">VPIN Flow Toxicity</div>
            <div className="flex items-baseline justify-between mt-1">
              <span className="text-[22px] font-mono font-semibold text-[#F5F6F8]">
                {(regime.vpin * 100).toFixed(1)}%
              </span>
              <span
                className={`font-mono text-[11px] font-medium ${
                  regime.vpinToxicity === 'EXTREME' || regime.vpinToxicity === 'HIGH'
                    ? 'text-[#F87171]'
                    : regime.vpinToxicity === 'MODERATE'
                    ? 'text-[#EAB308]'
                    : 'text-[#4ADE80]'
                }`}
              >
                {regime.vpinToxicity}
              </span>
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <div className="relative h-1.5 bg-[#191D25] rounded-[1px]">
              <div
                className="h-full bg-[#949BA6]"
                style={{ width: `${vpinPct}%` }}
              />
            </div>
            <div className="flex justify-between text-[10px] font-mono text-[#5F6672]">
              <span>Balanced</span>
              <span>Elevated</span>
              <span>Toxic</span>
            </div>
          </div>

          <p className="text-[11.5px] text-[#7D8592] leading-snug">
            Volume-synchronized informed trading probability via Student-t(4) BVC.
          </p>
        </div>

        {/* Yang-Zhang Volatility */}
        <div className="p-4 flex flex-col justify-between gap-2">
          <div>
            <div className="text-[11px] text-[#7D8592] font-medium">Yang-Zhang Volatility</div>
            <div className="flex items-baseline justify-between mt-1">
              <span className="text-[22px] font-mono font-semibold text-[#F5F6F8]">
                {regime.yangZhangVolAnnual.toFixed(1)}%
              </span>
              <span className="font-mono text-[11px] text-[#B5BCC7]">
                {regime.volatilityRegime}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 pt-2 border-t border-[#181B22] text-[11px] font-mono">
            <div>
              <span className="font-sans text-[10px] text-[#5F6672] block">Garman-Klass Vol</span>
              <span className="text-[#D0D5DD]">{regime.intradayVolAnnual.toFixed(1)}%</span>
            </div>
            <div>
              <span className="font-sans text-[10px] text-[#5F6672] block">1σ Daily Range</span>
              <span className="text-[#D0D5DD]">±{regime.expectedDailyMovePct.toFixed(2)}%</span>
            </div>
          </div>

          <div className="text-[11.5px] text-[#7D8592] leading-snug">
            Window: <span className="text-[#B5BCC7]">{regime.timeOfDayWindow.label}</span>
          </div>
        </div>
      </div>

      {/* Row 2: Multi-Timeframe Matrix + Auction Volume Profile */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: MTF Table + ORB */}
        <div className="lg:col-span-6 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col justify-between">
          <div>
            <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex items-center justify-between">
              <span className="text-[12.5px] font-medium text-[#ECEEF2]">
                Multi-Timeframe Trend Alignment
              </span>
              <span className="text-[11px] font-mono text-[#7D8592]">
                ADX(14) <strong className="text-[#D0D5DD] font-medium">{regime.adx.toFixed(1)}</strong>{' '}
                (+DI {regime.plusDI.toFixed(0)} / -DI {regime.minusDI.toFixed(0)})
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-[11.5px]">
                <thead>
                  <tr className="border-b border-[#181B22] text-[10px] uppercase tracking-[0.04em] text-[#5F6672]">
                    <th className="py-2 pl-4 pr-2 font-sans font-medium">Interval</th>
                    <th className="py-2 px-2 font-sans font-medium">Bias</th>
                    <th className="py-2 px-2 font-sans font-medium">EMA Stack</th>
                    <th className="py-2 px-2 font-sans font-medium">Supertrend</th>
                    <th className="py-2 pl-2 pr-4 text-right font-sans font-medium">RSI(14)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#161920]">
                  {regime.mtfConfluence.map((row) => (
                    <tr key={row.tf} className="hover:bg-[#12151B]">
                      <td className="py-2 pl-4 pr-2 font-semibold text-[#ECEEF2]">{row.tf}</td>
                      <td className="py-2 px-2">
                        <span
                          className={
                            row.trend === 'BULL'
                              ? 'text-[#4ADE80] font-medium'
                              : row.trend === 'BEAR'
                              ? 'text-[#F87171] font-medium'
                              : 'text-[#949BA6]'
                          }
                        >
                          {row.trend}
                        </span>
                      </td>
                      <td className="py-2 px-2 text-[#B5BCC7]">{row.emaAlignment}</td>
                      <td className="py-2 px-2">
                        <span
                          className={
                            row.supertrend === 'BULL' ? 'text-[#4ADE80]' : 'text-[#F87171]'
                          }
                        >
                          {row.supertrend}
                        </span>
                      </td>
                      <td className="py-2 pl-2 pr-4 text-right text-[#D0D5DD]">
                        {row.rsi.toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Flush 4-Cell ORB Summary */}
          <div className="grid grid-cols-2 sm:grid-cols-4 divide-x divide-y sm:divide-y-0 divide-[#1E222A] border-t border-[#1E222A] bg-[#0E1013] font-mono text-xs">
            <div className="p-2.5">
              <div className="font-sans text-[10px] text-[#5F6672]">5m ORH</div>
              <div className="text-[#ECEEF2] font-medium mt-0.5">
                {formatPrice(orb.or5High, currency)}
              </div>
            </div>
            <div className="p-2.5">
              <div className="font-sans text-[10px] text-[#5F6672]">5m ORL</div>
              <div className="text-[#ECEEF2] font-medium mt-0.5">
                {formatPrice(orb.or5Low, currency)}
              </div>
            </div>
            <div className="p-2.5">
              <div className="font-sans text-[10px] text-[#5F6672]">Opening RVOL</div>
              <div className="text-[#ECEEF2] font-medium mt-0.5">
                {regime.openingRvol.toFixed(2)}x
              </div>
            </div>
            <div className="p-2.5">
              <div className="font-sans text-[10px] text-[#5F6672]">ORB State</div>
              <div
                className={`font-medium text-[11px] mt-0.5 ${
                  orb.breakoutState === 'ABOVE_ORH'
                    ? 'text-[#4ADE80]'
                    : orb.breakoutState === 'BELOW_ORL'
                    ? 'text-[#F87171]'
                    : 'text-[#B5BCC7]'
                }`}
              >
                {orb.breakoutState.replace('_', ' ')}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Auction Market Volume Profile */}
        <div className="lg:col-span-6 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex flex-wrap items-center justify-between gap-2">
            <span className="text-[12.5px] font-medium text-[#ECEEF2]">
              Session Volume Profile (70% Value Area)
            </span>
            <div className="flex items-center gap-3 text-[11px] font-mono text-[#7D8592]">
              <span>VAH {formatPrice(volumeProfile.vah, currency)}</span>
              <span className="text-[#F5F6F8] font-medium">
                POC {formatPrice(volumeProfile.poc, currency)}
              </span>
              <span>VAL {formatPrice(volumeProfile.val, currency)}</span>
            </div>
          </div>

          <div className="p-3.5 flex flex-col-reverse gap-[2px] max-h-[248px] overflow-y-auto">
            {volumeProfile.bins
              .filter((_, i) => i % 2 === 0 || volumeProfile.bins[i].isPoc)
              .map((bin, idx) => {
                const widthPct = Math.max(2, (bin.totalVolume / maxBinVol) * 100);
                const buyPct =
                  bin.totalVolume > 0 ? (bin.buyVolume / bin.totalVolume) * 100 : 50;
                const isNearPrice =
                  currentPrice >= bin.priceLow && currentPrice <= bin.priceHigh;

                return (
                  <div
                    key={idx}
                    className={`flex items-center gap-2 text-[10.5px] font-mono rounded-[2px] px-1.5 py-[1px] ${
                      isNearPrice
                        ? 'bg-[#1A1E26]'
                        : bin.isPoc
                        ? 'bg-[#151820]'
                        : ''
                    }`}
                  >
                    <span
                      className={`w-16 text-right shrink-0 ${
                        isNearPrice || bin.isPoc
                          ? 'text-[#F5F6F8] font-semibold'
                          : 'text-[#7D8592]'
                      }`}
                    >
                      {formatPrice(bin.price, currency)}
                    </span>
                    <div className="flex-1 h-2 bg-[#14171D] overflow-hidden flex">
                      <div
                        className={`h-full flex ${
                          bin.isValueArea ? 'opacity-90' : 'opacity-40'
                        }`}
                        style={{ width: `${widthPct}%` }}
                      >
                        <div
                          className="h-full bg-[#22C55E]/75"
                          style={{ width: `${buyPct}%` }}
                        />
                        <div
                          className="h-full bg-[#EF4444]/75"
                          style={{ width: `${100 - buyPct}%` }}
                        />
                      </div>
                    </div>
                    <span className="w-14 text-right text-[#6D7582] shrink-0">
                      {formatVolume(bin.totalVolume)}
                    </span>
                  </div>
                );
              })}
          </div>
        </div>
      </div>

      {/* Row 3: Technical Structure & Stat-Arb Signals */}
      {elitePatterns || avellaneda ? (
        <div className="border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden">
          <div className="px-4 py-2 border-b border-[#1E222A] bg-[#0E1013] flex flex-wrap items-center justify-between gap-2">
            <span className="text-[12.5px] font-medium text-[#ECEEF2]">
              Technical Structure & Statistical Arbitrage
            </span>
            {elitePatterns ? (
              <span className="text-[11px] font-mono text-[#7D8592]">
                Carver Scaled Forecast{' '}
                <strong
                  className={
                    elitePatterns.carverForecastCapped > 0
                      ? 'text-[#4ADE80]'
                      : elitePatterns.carverForecastCapped < 0
                      ? 'text-[#F87171]'
                      : 'text-[#D0D5DD]'
                  }
                >
                  {elitePatterns.carverForecastCapped >= 0 ? '+' : ''}
                  {elitePatterns.carverForecastCapped} / ±20
                </strong>{' '}
                (FDM {elitePatterns.carverFDM}x)
              </span>
            ) : null}
          </div>

          <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 divide-x divide-y xl:divide-y-0 divide-[#1E222A] font-mono text-xs">
            {avellaneda ? (
              <div className="p-3">
                <div className="font-sans text-[10.5px] text-[#6D7582]">Residual s-Score (SPY β)</div>
                <div
                  className={`text-[14px] font-semibold mt-0.5 ${
                    avellaneda.sScore <= -1.25
                      ? 'text-[#4ADE80]'
                      : avellaneda.sScore >= 1.25
                      ? 'text-[#F87171]'
                      : 'text-[#F5F6F8]'
                  }`}
                >
                  {avellaneda.sScore >= 0 ? '+' : ''}
                  {avellaneda.sScore.toFixed(2)} (β {avellaneda.beta})
                </div>
                <div className="text-[10px] text-[#5F6672] mt-0.5">
                  Kyle λ {avellaneda.kyleLambda} · {avellaneda.liquidityGrade}
                </div>
              </div>
            ) : null}

            {elitePatterns ? (
              <>
                <div className="p-3">
                  <div className="font-sans text-[10.5px] text-[#6D7582]">Crabel Range Compression</div>
                  <div className="text-[14px] font-semibold text-[#F5F6F8] mt-0.5">
                    {elitePatterns.crabelNR7
                      ? 'NR7 Coil'
                      : elitePatterns.crabelNR4
                      ? 'NR4 Coil'
                      : elitePatterns.crabelState.replace('_', ' ')}
                  </div>
                  <div className="text-[10px] text-[#5F6672] mt-0.5">
                    Stretch ±{formatPrice(elitePatterns.crabelStretch, currency)}
                  </div>
                </div>

                <div className="p-3">
                  <div className="font-sans text-[10.5px] text-[#6D7582]">ConnorsRSI (3,2,100)</div>
                  <div
                    className={`text-[14px] font-semibold mt-0.5 ${
                      elitePatterns.connorsRSI <= 18
                        ? 'text-[#4ADE80]'
                        : elitePatterns.connorsRSI >= 82
                        ? 'text-[#F87171]'
                        : 'text-[#F5F6F8]'
                    }`}
                  >
                    {elitePatterns.connorsRSI.toFixed(1)}
                  </div>
                  <div className="text-[10px] text-[#5F6672] mt-0.5">
                    {elitePatterns.connorsRSI <= 18
                      ? 'Oversold extreme'
                      : elitePatterns.connorsRSI >= 82
                      ? 'Overbought extreme'
                      : 'Neutral band'}
                  </div>
                </div>

                <div className="p-3">
                  <div className="font-sans text-[10.5px] text-[#6D7582]">20-Day ADR% & VCP</div>
                  <div className="text-[14px] font-semibold text-[#F5F6F8] mt-0.5">
                    {elitePatterns.adrPct20.toFixed(2)}%
                    {elitePatterns.episodicPivot ? ' · EP' : ''}
                  </div>
                  <div className="text-[10px] text-[#5F6672] mt-0.5">
                    VCP tightness {elitePatterns.vcpTightnessScore}/100
                  </div>
                </div>

                <div className="p-3">
                  <div className="font-sans text-[10.5px] text-[#6D7582]">ADX Pullback & Sweep</div>
                  <div
                    className={`text-[14px] font-semibold mt-0.5 ${
                      elitePatterns.raschkeHolyGrail === 'LONG'
                        ? 'text-[#4ADE80]'
                        : elitePatterns.raschkeHolyGrail === 'SHORT'
                        ? 'text-[#F87171]'
                        : 'text-[#949BA6]'
                    }`}
                  >
                    {elitePatterns.raschkeHolyGrail}
                  </div>
                  <div className="text-[10px] text-[#5F6672] mt-0.5">
                    Sweep: {elitePatterns.liquiditySweepTrap.replace('_', ' ')}
                  </div>
                </div>

                <div className="p-3">
                  <div className="font-sans text-[10.5px] text-[#6D7582]">First-30m Momentum</div>
                  <div
                    className={`text-[14px] font-semibold mt-0.5 ${
                      (elitePatterns.intradayMomentumFirst30mPct ?? 0) > 0
                        ? 'text-[#4ADE80]'
                        : (elitePatterns.intradayMomentumFirst30mPct ?? 0) < 0
                        ? 'text-[#F87171]'
                        : 'text-[#949BA6]'
                    }`}
                  >
                    {elitePatterns.intradayMomentumFirst30mPct != null
                      ? `${elitePatterns.intradayMomentumFirst30mPct >= 0 ? '+' : ''}${elitePatterns.intradayMomentumFirst30mPct.toFixed(2)}%`
                      : 'Pending 10:00'}
                  </div>
                  <div className="text-[10px] text-[#5F6672] mt-0.5">Gao et al. (2018)</div>
                </div>
              </>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
};
