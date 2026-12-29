'use client';

import React, { useMemo } from 'react';
import { BarChart3, CheckCircle2, Clock, XCircle } from 'lucide-react';
import { formatPrice, formatTimeET } from '@/lib/format';
import type { BacktestSummary } from '@/lib/types';

interface BacktestPanelProps {
  backtest: BacktestSummary;
  currency: string;
}

export const BacktestPanel: React.FC<BacktestPanelProps> = ({ backtest, currency }) => {
  const { pathD, areaD, baselineY, minEq, maxEq } = useMemo(() => {
    const pts = backtest.equityCurve;
    if (pts.length < 2) {
      return { pathD: '', areaD: '', baselineY: 50, minEq: 99, maxEq: 101 };
    }
    const vals = pts.map((p) => p.equity);
    const minV = Math.min(99.7, ...vals);
    const maxV = Math.max(100.3, ...vals);
    const range = Math.max(maxV - minV, 0.2);

    const w = 640;
    const h = 140;
    const padY = 12;

    const toX = (idx: number) => (idx / (pts.length - 1)) * w;
    const toY = (v: number) => padY + ((maxV - v) / range) * (h - padY * 2);

    const coords = pts.map((p, i) => `${toX(i).toFixed(1)},${toY(p.equity).toFixed(1)}`);
    const line = `M ${coords.join(' L ')}`;
    const area = `${line} L ${w},${h} L 0,${h} Z`;
    const base = toY(100);

    return { pathD: line, areaD: area, baselineY: base, minEq: minV, maxEq: maxV };
  }, [backtest.equityCurve]);

  const isPositive = backtest.totalReturnPct >= 0;

  return (
    <div className="flex flex-col gap-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Causal Walk-Forward Triple-Barrier Validation (López de Prado)
          </h2>
        </div>
        <span className="text-[11px] font-mono text-slate-400">
          Barriers: +2.0x ATR TP • -1.2x ATR SL • 24-bar Time Expiry • 2 bps Friction
        </span>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-2.5 font-mono">
        <div className="qp-panel-subtle rounded-lg p-3">
          <div className="text-[10px] uppercase text-slate-400">Session Return</div>
          <div
            className={`text-lg font-bold mt-0.5 ${
              isPositive ? 'text-emerald-400' : 'text-rose-400'
            }`}
          >
            {backtest.totalReturnPct >= 0 ? '+' : ''}
            {backtest.totalReturnPct.toFixed(2)}%
          </div>
        </div>
        <div className="qp-panel-subtle rounded-lg p-3">
          <div className="text-[10px] uppercase text-slate-400">Win Rate</div>
          <div className="text-lg font-bold text-white mt-0.5">
            {backtest.winRate.toFixed(1)}%
          </div>
          <div className="text-[10px] text-slate-500">
            {backtest.wins}W / {backtest.losses}L ({backtest.totalTrades} trades)
          </div>
        </div>
        <div className="qp-panel-subtle rounded-lg p-3">
          <div className="text-[10px] uppercase text-slate-400">Profit Factor</div>
          <div
            className={`text-lg font-bold mt-0.5 ${
              backtest.profitFactor >= 1.3
                ? 'text-emerald-400'
                : backtest.profitFactor < 1
                ? 'text-rose-400'
                : 'text-slate-200'
            }`}
          >
            {backtest.profitFactor.toFixed(2)}
          </div>
        </div>
        <div className="qp-panel-subtle rounded-lg p-3">
          <div className="text-[10px] uppercase text-slate-400">Sharpe Ratio</div>
          <div className="text-lg font-bold text-cyan-300 mt-0.5">
            {backtest.sharpeRatio.toFixed(2)}
          </div>
        </div>
        <div className="qp-panel-subtle rounded-lg p-3">
          <div className="text-[10px] uppercase text-slate-400">Expectancy (R)</div>
          <div
            className={`text-lg font-bold mt-0.5 ${
              backtest.expectancyR >= 0 ? 'text-emerald-400' : 'text-rose-400'
            }`}
          >
            {backtest.expectancyR >= 0 ? '+' : ''}
            {backtest.expectancyR.toFixed(2)}R
          </div>
        </div>
        <div className="qp-panel-subtle rounded-lg p-3">
          <div className="text-[10px] uppercase text-slate-400">Max Drawdown</div>
          <div className="text-lg font-bold text-rose-400 mt-0.5">
            -{backtest.maxDrawdownPct.toFixed(2)}%
          </div>
        </div>
      </div>

      {/* Equity Curve + Trade Ledger */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Equity Curve SVG */}
        <div className="lg:col-span-5 qp-panel-subtle rounded-xl p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="text-slate-300 font-semibold">Simulated Equity Curve (Base 100)</span>
            <span className="text-slate-400">
              Range: {minEq.toFixed(2)} – {maxEq.toFixed(2)}
            </span>
          </div>

          <div className="w-full h-[155px] bg-[#070A10] rounded-lg border border-slate-800/80 p-2 overflow-hidden">
            {pathD ? (
              <svg viewBox="0 0 640 140" className="w-full h-full" preserveAspectRatio="none">
                <defs>
                  <linearGradient id="eqFill" x1="0" y1="0" x2="0" y2="1">
                    <stop
                      offset="0%"
                      stopColor={isPositive ? '#10B981' : '#F43F5E'}
                      stopOpacity="0.32"
                    />
                    <stop
                      offset="100%"
                      stopColor={isPositive ? '#10B981' : '#F43F5E'}
                      stopOpacity="0.02"
                    />
                  </linearGradient>
                </defs>
                <line
                  x1="0"
                  y1={baselineY}
                  x2="640"
                  y2={baselineY}
                  stroke="rgba(148,163,184,0.3)"
                  strokeDasharray="4 4"
                  strokeWidth="1"
                />
                <path d={areaD} fill="url(#eqFill)" />
                <path
                  d={pathD}
                  fill="none"
                  stroke={isPositive ? '#10B981' : '#F43F5E'}
                  strokeWidth="2"
                />
              </svg>
            ) : (
              <div className="w-full h-full flex items-center justify-center text-xs text-slate-500 font-mono">
                Insufficient bars for walk-forward curve
              </div>
            )}
          </div>

          <p className="text-[11px] text-slate-400 leading-relaxed">
            Strictly causal simulation using only information available at each bar close. Evaluates whether the ensemble signal hits the Upper TP (+2.0x ATR), Lower SL (-1.2x ATR), or Vertical Time Barrier first.
          </p>
        </div>

        {/* Trade Ledger */}
        <div className="lg:col-span-7 qp-panel-subtle rounded-xl p-4 flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
              In-Session Signal Trade Ledger (Most Recent)
            </h3>
            <span className="text-[11px] font-mono text-slate-500">
              Avg W: +{backtest.avgWinPct.toFixed(2)}% / Avg L: -{backtest.avgLossPct.toFixed(2)}%
            </span>
          </div>

          {backtest.trades.length === 0 ? (
            <div className="flex-1 flex items-center justify-center py-8 text-xs font-mono text-slate-500">
              No completed Triple-Barrier signals triggered yet in this window.
            </div>
          ) : (
            <div className="overflow-x-auto max-h-[210px] overflow-y-auto">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="sticky top-0 bg-[#0D111A]">
                  <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-500">
                    <th className="py-1.5 pr-2">Side</th>
                    <th className="py-1.5 px-2">Time (ET)</th>
                    <th className="py-1.5 px-2">Entry → Exit</th>
                    <th className="py-1.5 px-2">Barrier</th>
                    <th className="py-1.5 pl-2 text-right">Net Ret / R</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {backtest.trades.map((tr, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/30">
                      <td className="py-1.5 pr-2">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                            tr.side === 'LONG'
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          {tr.side}
                        </span>
                      </td>
                      <td className="py-1.5 px-2 text-slate-400">
                        {formatTimeET(tr.entryTime)}→{formatTimeET(tr.exitTime)}
                      </td>
                      <td className="py-1.5 px-2 text-slate-200">
                        {formatPrice(tr.entryPrice, currency)} →{' '}
                        {formatPrice(tr.exitPrice, currency)}
                      </td>
                      <td className="py-1.5 px-2">
                        <span className="inline-flex items-center gap-1 text-[10px] text-slate-300">
                          {tr.exitReason === 'TP_BARRIER' ? (
                            <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                          ) : tr.exitReason === 'SL_BARRIER' ? (
                            <XCircle className="w-3 h-3 text-rose-400" />
                          ) : (
                            <Clock className="w-3 h-3 text-amber-400" />
                          )}
                          {tr.exitReason.replace('_BARRIER', '').replace('_CLOSE', '')}
                        </span>
                      </td>
                      <td
                        className={`py-1.5 pl-2 text-right font-semibold ${
                          tr.returnPct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {tr.returnPct >= 0 ? '+' : ''}
                        {tr.returnPct.toFixed(2)}%{' '}
                        <span className="text-[10px] text-slate-400 font-normal">
                          ({tr.rMultiple >= 0 ? '+' : ''}
                          {tr.rMultiple.toFixed(1)}R)
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
