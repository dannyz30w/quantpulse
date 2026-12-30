'use client';

import React from 'react';
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Minus,
  ShieldAlert,
  TrendingDown,
  TrendingUp,
  Waves,
} from 'lucide-react';
import { formatPrice, formatVolume } from '@/lib/format';
import type { QuantAnalysisResult, SignalVerdict } from '@/lib/types';

interface SignalHeroProps {
  analysis: QuantAnalysisResult;
  accountEquity: number;
  maxRiskPct: number;
  isReplayMode: boolean;
}

function getVerdictTheme(verdict: SignalVerdict) {
  switch (verdict) {
    case 'STRONG BUY':
      return {
        bg: 'bg-emerald-500/15',
        border: 'border-emerald-400/50',
        text: 'text-emerald-300',
        glow: 'shadow-[0_0_28px_-6px_rgba(16,185,129,0.45)]',
        accent: '#10B981',
        label: 'STRONG BUY',
        action: 'HIGH-CONVICTION LONG',
      };
    case 'BUY':
      return {
        bg: 'bg-emerald-500/10',
        border: 'border-emerald-500/35',
        text: 'text-emerald-400',
        glow: 'shadow-[0_0_20px_-8px_rgba(16,185,129,0.3)]',
        accent: '#34D399',
        label: 'BUY',
        action: 'LONG BIAS',
      };
    case 'STRONG SELL':
      return {
        bg: 'bg-rose-500/15',
        border: 'border-rose-400/50',
        text: 'text-rose-300',
        glow: 'shadow-[0_0_28px_-6px_rgba(244,63,94,0.45)]',
        accent: '#F43F5E',
        label: 'STRONG SELL',
        action: 'HIGH-CONVICTION SHORT / EXIT',
      };
    case 'SELL':
      return {
        bg: 'bg-rose-500/10',
        border: 'border-rose-500/35',
        text: 'text-rose-400',
        glow: 'shadow-[0_0_20px_-8px_rgba(244,63,94,0.3)]',
        accent: '#FB7185',
        label: 'SELL',
        action: 'SHORT / SELL BIAS',
      };
    default:
      return {
        bg: 'bg-amber-500/10',
        border: 'border-amber-500/35',
        text: 'text-amber-300',
        glow: '',
        accent: '#F59E0B',
        label: 'HOLD / WAIT',
        action: 'NO EDGE — STAY FLAT',
      };
  }
}

function AlphaGauge({ score, accent }: { score: number; accent: string }) {
  // Semi-circle arc from -100 (left) to +100 (right)
  const clamped = Math.max(-100, Math.min(100, score));
  const angleDeg = -90 + (clamped / 100) * 90; // -180 to 0 mapped around top
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  const cx = 64;
  const cy = 62;
  const r = 46;
  const nx = cx + r * 0.78 * Math.cos(rad);
  const ny = cy + r * 0.78 * Math.sin(rad);

  return (
    <div className="relative flex flex-col items-center justify-center w-[128px] shrink-0">
      <svg viewBox="0 0 128 74" className="w-[128px] h-[74px] overflow-visible">
        <defs>
          <linearGradient id="alphaGaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#F43F5E" />
            <stop offset="48%" stopColor="#475569" />
            <stop offset="100%" stopColor="#10B981" />
          </linearGradient>
        </defs>
        {/* Background track */}
        <path
          d="M 18 62 A 46 46 0 0 1 110 62"
          fill="none"
          stroke="rgba(51,65,85,0.45)"
          strokeWidth="8"
          strokeLinecap="round"
        />
        {/* Color spectrum track */}
        <path
          d="M 18 62 A 46 46 0 0 1 110 62"
          fill="none"
          stroke="url(#alphaGaugeGrad)"
          strokeWidth="4"
          strokeLinecap="round"
          opacity="0.7"
        />
        {/* Center zero tick */}
        <line x1="64" y1="12" x2="64" y2="20" stroke="#64748B" strokeWidth="1.5" />
        {/* Needle */}
        <line
          x1={cx}
          y1={cy}
          x2={nx}
          y2={ny}
          stroke={accent}
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <circle cx={cx} cy={cy} r="4" fill={accent} />
      </svg>
      <div className="-mt-2 text-center">
        <div className="font-mono text-lg font-bold tracking-tight" style={{ color: accent }}>
          {score > 0 ? `+${score.toFixed(1)}` : score.toFixed(1)}
        </div>
        <div className="text-[10px] uppercase tracking-wider text-slate-400">
          Alpha Score
        </div>
      </div>
    </div>
  );
}

export const SignalHero: React.FC<SignalHeroProps> = ({
  analysis,
  accountEquity,
  maxRiskPct,
  isReplayMode,
}) => {
  const { meta, verdict, compositeScore, confidence, regime, tradePlan, thesis, warnings } =
    analysis;
  const theme = getVerdictTheme(verdict);

  // Compute recommended share count conservatively: min(risk-R shares, Half-Kelly/Vol-Target cap)
  const riskDollars = accountEquity * (maxRiskPct / 100);
  const sharesByRisk =
    tradePlan.stopDistance > 0 ? Math.floor(riskDollars / tradePlan.stopDistance) : 0;
  const maxNotional = accountEquity * (tradePlan.recommendedAllocationPct / 100);
  const sharesByCap =
    tradePlan.entryPrice > 0 ? Math.floor(maxNotional / tradePlan.entryPrice) : 0;
  const suggestedShares =
    tradePlan.direction === 'FLAT' ? 0 : Math.max(0, Math.min(sharesByRisk, sharesByCap));

  const sessionPill = isReplayMode
    ? { text: 'SESSION REPLAY', cls: 'bg-violet-500/15 text-violet-300 border-violet-500/40' }
    : meta.sessionState === 'REGULAR'
    ? { text: 'LIVE RTH', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' }
    : meta.sessionState === 'CRYPTO_24_7'
    ? { text: 'LIVE 24/7', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' }
    : meta.sessionState === 'AFTER_HOURS'
    ? { text: 'AFTER HOURS', cls: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40' }
    : meta.sessionState === 'PRE_MARKET'
    ? { text: 'PRE-MARKET', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/40' }
    : { text: 'MARKET CLOSED', cls: 'bg-slate-700/40 text-slate-300 border-slate-600/40' };

  const regimeBadge =
    regime.regime === 'TRENDING'
      ? {
          icon: TrendingUp,
          label: `TRENDING (H=${regime.hurstExponent.toFixed(2)})`,
          cls: 'bg-cyan-500/10 text-cyan-300 border-cyan-500/30',
        }
      : regime.regime === 'MEAN_REVERTING'
      ? {
          icon: Waves,
          label: `MEAN-REVERTING (H=${regime.hurstExponent.toFixed(2)})`,
          cls: 'bg-purple-500/10 text-purple-300 border-purple-500/30',
        }
      : {
          icon: Minus,
          label: `RANDOM WALK (H=${regime.hurstExponent.toFixed(2)})`,
          cls: 'bg-slate-700/40 text-slate-300 border-slate-600/40',
        };
  const RegimeIcon = regimeBadge.icon;

  return (
    <div className="qp-panel rounded-xl p-4 flex flex-col gap-3.5">
      {/* Top Row: Ticker Identity + Verdict + Alpha Gauge + Trade Action Levels */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-center">
        {/* Left: Stock Identity & Live Price */}
        <div className="xl:col-span-4 flex flex-col gap-1.5">
          <div className="flex items-center gap-2 flex-wrap">
            <h1 className="text-2xl font-bold tracking-tight text-white font-mono">
              {meta.symbol}
            </h1>
            <span
              className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold border ${sessionPill.cls}`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-current animate-live-dot" />
              {sessionPill.text}
            </span>
            <span className="text-[11px] text-slate-400 font-mono">{meta.exchange}</span>
          </div>
          <p className="text-xs text-slate-400 truncate max-w-[320px]">{meta.name}</p>

          <div className="flex items-baseline gap-2.5 mt-1">
            <span className="text-3xl font-bold font-mono tracking-tight text-white">
              {formatPrice(meta.currentPrice, meta.currency)}
            </span>
            <span
              className={`inline-flex items-center gap-0.5 font-mono text-sm font-semibold ${
                meta.change >= 0 ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {meta.change >= 0 ? (
                <ArrowUpRight className="w-4 h-4" />
              ) : (
                <ArrowDownRight className="w-4 h-4" />
              )}
              {meta.change >= 0 ? '+' : ''}
              {meta.change.toFixed(2)} ({meta.changePercent >= 0 ? '+' : ''}
              {meta.changePercent.toFixed(2)}%)
            </span>
          </div>

          <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400 mt-0.5">
            <span>
              H: <strong className="text-slate-200">{formatPrice(meta.dayHigh)}</strong>
            </span>
            <span>
              L: <strong className="text-slate-200">{formatPrice(meta.dayLow)}</strong>
            </span>
            <span>
              Vol: <strong className="text-slate-200">{formatVolume(meta.dayVolume)}</strong>
            </span>
            <span>
              RVOL:{' '}
              <strong
                className={
                  regime.rvol >= 1.2
                    ? 'text-cyan-300'
                    : regime.rvol < 0.75
                    ? 'text-amber-400'
                    : 'text-slate-200'
                }
              >
                {regime.rvol.toFixed(2)}x
              </strong>
            </span>
          </div>
        </div>

        {/* Center: Unmistakable BUY / SELL Verdict + Alpha Gauge */}
        <div className="xl:col-span-4 flex items-center justify-between sm:justify-center gap-4 px-3 py-2.5 rounded-xl bg-[#070A10]/90 border border-slate-800/80">
          <div className="flex flex-col gap-1.5">
            <span className="text-[10px] font-mono uppercase tracking-widest text-slate-400">
              Quant Verdict
            </span>
            <div
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border font-mono text-xl font-extrabold tracking-tight ${theme.bg} ${theme.border} ${theme.text} ${theme.glow}`}
            >
              {verdict.includes('BUY') ? (
                <TrendingUp className="w-5 h-5" />
              ) : verdict.includes('SELL') ? (
                <TrendingDown className="w-5 h-5" />
              ) : (
                <Minus className="w-5 h-5" />
              )}
              {theme.label}
            </div>
            <div className="flex items-center gap-2 flex-wrap mt-0.5">
              <span className="text-[11px] font-mono text-slate-300">
                Confidence:{' '}
                <strong className="text-white">{confidence}%</strong>
              </span>
              <span className="text-slate-700">•</span>
              <span
                className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono border ${regimeBadge.cls}`}
              >
                <RegimeIcon className="w-3 h-3" />
                {regimeBadge.label}
              </span>
              {analysis.mlReport?.multiHorizonMoE && (
                <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono border bg-cyan-500/10 text-cyan-200 border-cyan-500/30">
                  {analysis.mlReport.multiHorizonMoE.horizonAgreeCount ?? 0}/
                  {analysis.mlReport.multiHorizonMoE.totalHorizons ?? 6}H •{' '}
                  {analysis.mlReport.multiHorizonMoE.convictionTier === 'A+_SNIPER'
                    ? 'A+ Sniper'
                    : analysis.mlReport.multiHorizonMoE.convictionTier === 'STRONG_SIGNAL'
                    ? 'Strong Tier'
                    : analysis.mlReport.multiHorizonMoE.metaLabelerPass
                    ? 'Active Tier'
                    : 'Meta Hold'}
                  {analysis.mlReport.multiHorizonMoE.expectedTierAccuracyPct != null &&
                  analysis.mlReport.multiHorizonMoE.metaLabelerPass
                    ? ` (${analysis.mlReport.multiHorizonMoE.expectedTierAccuracyPct.toFixed(1)}% OOS)`
                    : ''}
                </span>
              )}
            </div>
          </div>

          <AlphaGauge score={compositeScore} accent={theme.accent} />
        </div>

        {/* Right: Execution Risk & Target Strip */}
        <div className="xl:col-span-4 grid grid-cols-2 gap-2">
          <div className="rounded-lg bg-[#080C14] border border-slate-800/80 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-400 font-mono">
              {tradePlan.direction === 'FLAT' ? 'Watch Entry' : `${tradePlan.direction} Entry / Limit`}
            </div>
            <div className="font-mono text-sm font-bold text-white mt-0.5">
              {formatPrice(tradePlan.entryPrice, meta.currency)}
            </div>
            <div className="text-[10px] font-mono text-cyan-400 mt-0.5">
              Opt. Limit: {formatPrice(tradePlan.optimalLimitEntry, meta.currency)}
            </div>
          </div>

          <div className="rounded-lg bg-[#080C14] border border-rose-500/20 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-rose-400/80 font-mono">
              ATR Stop-Loss
            </div>
            <div className="font-mono text-sm font-bold text-rose-400 mt-0.5">
              {formatPrice(tradePlan.stopLoss, meta.currency)}
            </div>
            <div className="text-[10px] font-mono text-slate-400 mt-0.5">
              Risk: -{tradePlan.stopDistancePct.toFixed(2)}% ({tradePlan.timeStopBars}b time stop)
            </div>
          </div>

          <div className="rounded-lg bg-[#080C14] border border-emerald-500/20 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-emerald-400/80 font-mono">
              Targets (1.5R / 2.5R)
            </div>
            <div className="font-mono text-sm font-bold text-emerald-400 mt-0.5">
              {formatPrice(tradePlan.takeProfit1, meta.currency)}{' '}
              <span className="text-slate-500 font-normal">/</span>{' '}
              <span className="text-emerald-300/90 text-xs">
                {formatPrice(tradePlan.takeProfit2, meta.currency)}
              </span>
            </div>
            <div className="text-[10px] font-mono text-slate-400 mt-0.5">
              Runner TP3: {formatPrice(tradePlan.takeProfit3, meta.currency)}
            </div>
          </div>

          <div className="rounded-lg bg-[#080C14] border border-slate-800/80 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-400 font-mono">
              Half-Kelly / Vol Size
            </div>
            <div className="font-mono text-sm font-bold text-white mt-0.5">
              {tradePlan.direction === 'FLAT'
                ? '0 sh (Flat)'
                : `${suggestedShares.toLocaleString()} sh`}
            </div>
            <div className="text-[10px] font-mono text-slate-400 mt-0.5">
              Cap: {tradePlan.recommendedAllocationPct}% eq • ½K {tradePlan.halfKellyPct}%
            </div>
          </div>
        </div>
      </div>

      {/* Executive Thesis & Active Microstructure Warnings */}
      <div className="flex flex-col gap-2 pt-2.5 border-t border-slate-800/75">
        <p className="text-xs sm:text-[13px] leading-relaxed text-slate-200">
          <span className="font-mono text-[11px] uppercase tracking-wider text-cyan-400 mr-2 font-semibold">
            Alpha Thesis:
          </span>
          {thesis}
        </p>

        {warnings.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {warnings.map((warn, i) => (
              <div
                key={i}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber-500/8 border border-amber-500/25 text-[11px] text-amber-200/90"
              >
                {warn.includes('VPIN') ? (
                  <ShieldAlert className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                )}
                <span>{warn}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
