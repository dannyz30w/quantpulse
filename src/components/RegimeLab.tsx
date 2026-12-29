'use client';

import React from 'react';
import { Activity, Clock, Gauge, ShieldAlert } from 'lucide-react';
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
  // Map Hurst [0.20, 0.80] to [0%, 100%]
  const hurstPct = Math.max(
    2,
    Math.min(98, ((regime.hurstExponent - 0.2) / 0.6) * 100)
  );
  const vpinPct = Math.max(2, Math.min(98, regime.vpin * 100));

  const maxBinVol = Math.max(1, ...volumeProfile.bins.map((b) => b.totalVolume));

  return (
    <div className="flex flex-col gap-4">
      {/* Row 1: Statistical Physics Gauges (Hurst + VPIN + Volatility + OU Half-Life) */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
        {/* Hurst Exponent */}
        <div className="qp-panel-subtle rounded-xl p-3.5 flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
              Hurst Exponent (H)
            </span>
            <Activity className="w-3.5 h-3.5 text-cyan-400" />
          </div>
          <div className="flex items-baseline justify-between">
            <span className="text-2xl font-mono font-bold text-white">
              {regime.hurstExponent.toFixed(3)}
            </span>
            <span className="text-[11px] font-mono text-cyan-300">
              {regime.regime.replace('_', ' ')}
            </span>
          </div>
          <div className="relative h-2 rounded-full bg-gradient-to-r from-purple-500/60 via-slate-600/60 to-cyan-500/70 mt-1">
            <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/40" />
            <div
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full bg-white border-2 border-slate-900 shadow"
              style={{ left: `${hurstPct}%` }}
            />
          </div>
          <div className="flex justify-between text-[10px] font-mono text-slate-500">
            <span>0.20 Mean Rev</span>
            <span>0.50 RW</span>
            <span>0.80 Trend</span>
          </div>
          <p className="text-[11px] text-slate-400 leading-snug mt-0.5">
            {regime.hurstInterpretation}
          </p>
        </div>

        {/* Variance Ratio & OU Half-Life */}
        <div className="qp-panel-subtle rounded-xl p-3.5 flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
              OU Half-Life & VR(5)
            </span>
            <Gauge className="w-3.5 h-3.5 text-purple-400" />
          </div>
          <div className="flex items-baseline justify-between">
            <span className="text-2xl font-mono font-bold text-white">
              {regime.ouHalfLifeMinutes != null
                ? `${regime.ouHalfLifeMinutes}m`
                : 'Trending'}
            </span>
            <span className="text-[11px] font-mono text-slate-400">
              {regime.ouHalfLifeBars != null ? `${regime.ouHalfLifeBars} bars` : 'No decay'}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 pt-1 border-t border-slate-800/70 text-[11px] font-mono">
            <div>
              <span className="text-slate-500 block">Lo-MacKinlay VR</span>
              <span
                className={
                  regime.varianceRatio > 1.05
                    ? 'text-cyan-300 font-semibold'
                    : regime.varianceRatio < 0.95
                    ? 'text-purple-300 font-semibold'
                    : 'text-slate-200'
                }
              >
                {regime.varianceRatio.toFixed(3)} (Z={regime.varianceRatioZ >= 0 ? '+' : ''}
                {regime.varianceRatioZ})
              </span>
            </div>
            <div>
              <span className="text-slate-500 block">OU Lambda (λ)</span>
              <span className="text-slate-200">{regime.ouLambda.toFixed(4)}</span>
            </div>
          </div>
          <p className="text-[11px] text-slate-400 leading-snug">
            Ernie Chan AR(1) speed of Kalman spread reversion & heteroskedasticity-robust VR test.
          </p>
        </div>

        {/* VPIN Order Flow Toxicity */}
        <div className="qp-panel-subtle rounded-xl p-3.5 flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
              VPIN Toxicity (ELO)
            </span>
            <ShieldAlert
              className={`w-3.5 h-3.5 ${
                regime.vpin >= 0.65 ? 'text-rose-400' : 'text-emerald-400'
              }`}
            />
          </div>
          <div className="flex items-baseline justify-between">
            <span className="text-2xl font-mono font-bold text-white">
              {(regime.vpin * 100).toFixed(1)}%
            </span>
            <span
              className={`text-[11px] font-mono font-semibold ${
                regime.vpinToxicity === 'EXTREME' || regime.vpinToxicity === 'HIGH'
                  ? 'text-rose-400'
                  : regime.vpinToxicity === 'MODERATE'
                  ? 'text-amber-300'
                  : 'text-emerald-400'
              }`}
            >
              {regime.vpinToxicity}
            </span>
          </div>
          <div className="relative h-2 rounded-full bg-gradient-to-r from-emerald-500/60 via-amber-500/60 to-rose-500/80 mt-1">
            <div
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full bg-white border-2 border-slate-900 shadow"
              style={{ left: `${vpinPct}%` }}
            />
          </div>
          <div className="flex justify-between text-[10px] font-mono text-slate-500">
            <span>Balanced</span>
            <span>Elevated</span>
            <span>Toxic Flow</span>
          </div>
          <p className="text-[11px] text-slate-400 leading-snug">
            Volume-Synchronized Probability of Informed Trading via Student-t(4) Bulk Volume Classification.
          </p>
        </div>

        {/* Yang-Zhang & Garman-Klass Volatility + TOD */}
        <div className="qp-panel-subtle rounded-xl p-3.5 flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
              Yang-Zhang Volatility
            </span>
            <Clock className="w-3.5 h-3.5 text-amber-400" />
          </div>
          <div className="flex items-baseline justify-between">
            <span className="text-2xl font-mono font-bold text-white">
              {regime.yangZhangVolAnnual.toFixed(1)}%
            </span>
            <span className="text-[11px] font-mono text-amber-300">
              {regime.volatilityRegime}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 pt-1 border-t border-slate-800/70 text-[11px] font-mono">
            <div>
              <span className="text-slate-500 block">Intraday GK Vol</span>
              <span className="text-slate-200">{regime.intradayVolAnnual.toFixed(1)}%</span>
            </div>
            <div>
              <span className="text-slate-500 block">±1σ Daily Move</span>
              <span className="text-slate-200">±{regime.expectedDailyMovePct.toFixed(2)}%</span>
            </div>
          </div>
          <div className="text-[11px] text-slate-300 leading-snug">
            <span className="text-slate-500">Session: </span>
            {regime.timeOfDayWindow.label}
          </div>
        </div>
      </div>

      {/* Row 2: Multi-Timeframe Confluence Table + Auction Volume Profile Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: MTF Confluence + ORB Matrix */}
        <div className="lg:col-span-6 qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
              Multi-Timeframe Confluence Matrix
            </h3>
            <span className="text-[11px] font-mono text-slate-400">
              ADX(14): <strong className="text-white">{regime.adx.toFixed(1)}</strong>{' '}
              (+DI {regime.plusDI.toFixed(0)} / -DI {regime.minusDI.toFixed(0)})
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-500">
                  <th className="py-1.5 pr-2">Horizon</th>
                  <th className="py-1.5 px-2">Trend</th>
                  <th className="py-1.5 px-2">EMA Ribbon</th>
                  <th className="py-1.5 px-2">Supertrend</th>
                  <th className="py-1.5 pl-2 text-right">RSI(14)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {regime.mtfConfluence.map((row) => (
                  <tr key={row.tf} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-2 font-semibold text-white">{row.tf}</td>
                    <td className="py-2 px-2">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                          row.trend === 'BULL'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : row.trend === 'BEAR'
                            ? 'bg-rose-500/15 text-rose-300'
                            : 'bg-slate-700/50 text-slate-300'
                        }`}
                      >
                        {row.trend}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-slate-300">{row.emaAlignment}</td>
                    <td className="py-2 px-2">
                      <span
                        className={
                          row.supertrend === 'BULL' ? 'text-emerald-400' : 'text-rose-400'
                        }
                      >
                        {row.supertrend}
                      </span>
                    </td>
                    <td className="py-2 pl-2 text-right text-slate-200">
                      {row.rsi.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Opening Range Breakout Diagnostics */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-slate-800/70 font-mono text-xs">
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800/80">
              <div className="text-[10px] text-slate-500">5m ORH</div>
              <div className="text-sky-300 font-semibold">
                {formatPrice(orb.or5High, currency)}
              </div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800/80">
              <div className="text-[10px] text-slate-500">5m ORL</div>
              <div className="text-sky-300 font-semibold">
                {formatPrice(orb.or5Low, currency)}
              </div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800/80">
              <div className="text-[10px] text-slate-500">Open 5m RVOL</div>
              <div className="text-white font-semibold">{regime.openingRvol.toFixed(2)}x</div>
            </div>
            <div className="bg-[#070A10] rounded-lg p-2 border border-slate-800/80">
              <div className="text-[10px] text-slate-500">ORB Status</div>
              <div
                className={`font-semibold text-[11px] ${
                  orb.breakoutState === 'ABOVE_ORH'
                    ? 'text-emerald-400'
                    : orb.breakoutState === 'BELOW_ORL'
                    ? 'text-rose-400'
                    : 'text-slate-300'
                }`}
              >
                {orb.breakoutState.replace('_', ' ')}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Intraday Volume Profile Auction Chart */}
        <div className="lg:col-span-6 qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
              Session Volume Profile (BVC Buy vs Sell)
            </h3>
            <div className="flex items-center gap-3 text-[11px] font-mono">
              <span className="text-purple-300">
                VAH {formatPrice(volumeProfile.vah, currency)}
              </span>
              <span className="text-white font-semibold">
                POC {formatPrice(volumeProfile.poc, currency)}
              </span>
              <span className="text-purple-300">
                VAL {formatPrice(volumeProfile.val, currency)}
              </span>
            </div>
          </div>

          <div className="flex flex-col-reverse gap-[2px] max-h-[240px] overflow-y-auto pr-1">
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
                    className={`flex items-center gap-2 text-[10px] font-mono rounded px-1 py-[1px] ${
                      isNearPrice
                        ? 'bg-cyan-500/15 ring-1 ring-cyan-400/50'
                        : bin.isPoc
                        ? 'bg-purple-500/15'
                        : ''
                    }`}
                  >
                    <span
                      className={`w-16 text-right shrink-0 ${
                        isNearPrice
                          ? 'text-cyan-300 font-bold'
                          : bin.isPoc
                          ? 'text-purple-300 font-semibold'
                          : 'text-slate-400'
                      }`}
                    >
                      {formatPrice(bin.price, currency)}
                    </span>
                    <div className="flex-1 h-2.5 bg-slate-900/80 rounded-sm overflow-hidden flex">
                      <div
                        className={`h-full flex ${
                          bin.isValueArea ? 'opacity-95' : 'opacity-45'
                        }`}
                        style={{ width: `${widthPct}%` }}
                      >
                        <div
                          className="h-full bg-emerald-500/75"
                          style={{ width: `${buyPct}%` }}
                        />
                        <div
                          className="h-full bg-rose-500/75"
                          style={{ width: `${100 - buyPct}%` }}
                        />
                      </div>
                    </div>
                    <span className="w-14 text-right text-slate-400 shrink-0">
                      {formatVolume(bin.totalVolume)}
                    </span>
                  </div>
                );
              })}
          </div>
        </div>
      </div>
      {/* Row 3: Elite Fund & Wealthy-Trader Playbook Scanner */}
      {(elitePatterns || avellaneda) && (
        <div className="qp-panel-subtle rounded-xl p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-mono uppercase tracking-wider text-cyan-300 font-semibold">
              Elite Fund & Legendary Trader Playbook Diagnostics
            </h3>
            {elitePatterns && (
              <span className="text-[11px] font-mono text-slate-400">
                Robert Carver Forecast:{' '}
                <strong
                  className={
                    elitePatterns.carverForecastCapped > 0
                      ? 'text-emerald-400'
                      : elitePatterns.carverForecastCapped < 0
                      ? 'text-rose-400'
                      : 'text-slate-200'
                  }
                >
                  {elitePatterns.carverForecastCapped >= 0 ? '+' : ''}
                  {elitePatterns.carverForecastCapped} / ±20
                </strong>{' '}
                (FDM {elitePatterns.carverFDM}x)
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-6 gap-2.5 font-mono text-xs">
            {avellaneda && (
              <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
                <div className="text-[10px] text-slate-500">PDT s-Score (SPY β)</div>
                <div
                  className={`text-sm font-bold mt-0.5 ${
                    avellaneda.sScore <= -1.25
                      ? 'text-emerald-400'
                      : avellaneda.sScore >= 1.25
                      ? 'text-rose-400'
                      : 'text-white'
                  }`}
                >
                  {avellaneda.sScore >= 0 ? '+' : ''}
                  {avellaneda.sScore.toFixed(2)} (β={avellaneda.beta})
                </div>
                <div className="text-[10px] text-slate-400">
                  Kyle λ: {avellaneda.kyleLambda} ({avellaneda.liquidityGrade})
                </div>
              </div>
            )}

            {elitePatterns && (
              <>
                <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
                  <div className="text-[10px] text-slate-500">Toby Crabel NR7/Stretch</div>
                  <div
                    className={`text-sm font-bold mt-0.5 ${
                      elitePatterns.crabelNR7
                        ? 'text-cyan-300'
                        : elitePatterns.crabelState === 'BREAKOUT_LONG'
                        ? 'text-emerald-400'
                        : elitePatterns.crabelState === 'BREAKOUT_SHORT'
                        ? 'text-rose-400'
                        : 'text-slate-200'
                    }`}
                  >
                    {elitePatterns.crabelNR7
                      ? 'NR7 COIL'
                      : elitePatterns.crabelNR4
                      ? 'NR4 COIL'
                      : elitePatterns.crabelState.replace('_', ' ')}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    Stretch ±{formatPrice(elitePatterns.crabelStretch, currency)}
                  </div>
                </div>

                <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
                  <div className="text-[10px] text-slate-500">Larry Connors CRSI</div>
                  <div
                    className={`text-sm font-bold mt-0.5 ${
                      elitePatterns.connorsRSI <= 18
                        ? 'text-emerald-400'
                        : elitePatterns.connorsRSI >= 82
                        ? 'text-rose-400'
                        : 'text-white'
                    }`}
                  >
                    {elitePatterns.connorsRSI.toFixed(1)}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {elitePatterns.connorsRSI <= 18
                      ? 'Oversold Snapback'
                      : elitePatterns.connorsRSI >= 82
                      ? 'Overbought Fade'
                      : 'Balanced Zone'}
                  </div>
                </div>

                <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
                  <div className="text-[10px] text-slate-500">Qullamaggie ADR% / EP</div>
                  <div className="text-sm font-bold mt-0.5 text-white">
                    {elitePatterns.adrPct20.toFixed(2)}%{' '}
                    {elitePatterns.episodicPivot && (
                      <span className="text-[10px] text-cyan-300">EP!</span>
                    )}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    Minervini VCP: {elitePatterns.vcpTightnessScore}/100
                  </div>
                </div>

                <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
                  <div className="text-[10px] text-slate-500">Raschke Holy Grail</div>
                  <div
                    className={`text-sm font-bold mt-0.5 ${
                      elitePatterns.raschkeHolyGrail === 'LONG'
                        ? 'text-emerald-400'
                        : elitePatterns.raschkeHolyGrail === 'SHORT'
                        ? 'text-rose-400'
                        : 'text-slate-400'
                    }`}
                  >
                    {elitePatterns.raschkeHolyGrail}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    PTJ Sweep: {elitePatterns.liquiditySweepTrap.replace('_', ' ')}
                  </div>
                </div>

                <div className="bg-[#070A10] rounded-lg p-2.5 border border-slate-800/80">
                  <div className="text-[10px] text-slate-500">Gao First-30m IMOM</div>
                  <div
                    className={`text-sm font-bold mt-0.5 ${
                      (elitePatterns.intradayMomentumFirst30mPct ?? 0) > 0
                        ? 'text-emerald-400'
                        : (elitePatterns.intradayMomentumFirst30mPct ?? 0) < 0
                        ? 'text-rose-400'
                        : 'text-slate-300'
                    }`}
                  >
                    {elitePatterns.intradayMomentumFirst30mPct != null
                      ? `${elitePatterns.intradayMomentumFirst30mPct >= 0 ? '+' : ''}${elitePatterns.intradayMomentumFirst30mPct.toFixed(2)}%`
                      : 'Pending 10:00 ET'}
                  </div>
                  <div className="text-[10px] text-slate-400">JFE Power-Hr Predictor</div>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
