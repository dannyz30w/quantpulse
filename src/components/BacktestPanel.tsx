'use client';

import React, { useMemo } from 'react';
import { formatPrice, formatTimeET } from '@/lib/format';
import type { BacktestSummary } from '@/lib/types';

interface BacktestPanelProps {
  backtest: BacktestSummary;
  currency: string;
}

function friendlyExitReason(raw: string): string {
  if (raw.includes('PROFIT') || raw.includes('TP') || raw.includes('UPPER')) {
    return 'Profit Target';
  }
  if (raw.includes('STOP') || raw.includes('SL') || raw.includes('LOWER')) {
    return 'Stop-Loss';
  }
  if (raw.includes('EOD') || raw.includes('SESSION')) {
    return 'End of Day';
  }
  if (raw.includes('TIME') || raw.includes('VERTICAL')) {
    return 'Time Limit';
  }
  return raw.replace(/_/g, ' ');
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
    const h = 150;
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
  const sim10kPnl = (backtest.totalReturnPct / 100) * 10000;

  return (
    <div className="flex flex-col gap-5">
      {/* Friendly Header */}
      <div className="qp-subcard p-4 sm:p-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-bold text-[var(--text-primary)] tracking-[-0.01em]">
            Recent Signal Simulation (No-Lookahead Backtest)
          </h2>
          <p className="text-[13px] text-[var(--text-secondary)] mt-0.5">
            Tests every Buy and Sell trigger on this chart bar-by-bar—including trading costs—exiting automatically at the profit target (+2.0x ATR), stop-loss (-1.2x ATR), 24-bar time limit, or market close.
          </p>
        </div>

        <div className="px-3.5 py-2 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] font-mono text-[12.5px]">
          <span className="font-sans text-[var(--text-muted)] mr-2">$10k Sim Result:</span>
          <strong className={isPositive ? 'text-[var(--up-text)]' : 'text-[var(--down-text)]'}>
            {sim10kPnl >= 0 ? `+$${sim10kPnl.toFixed(0)}` : `-$${Math.abs(sim10kPnl).toFixed(0)}`}
          </strong>
        </div>
      </div>

      {/* 6 Spacious KPI Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3 font-mono">
        <div className="qp-subcard p-4">
          <div className="font-sans text-[11.5px] font-medium text-[var(--text-muted)]">
            Total Return
          </div>
          <div
            className={`text-[21px] font-bold mt-1 ${
              isPositive ? 'text-[var(--up-text)]' : 'text-[var(--down-text)]'
            }`}
          >
            {backtest.totalReturnPct >= 0 ? '+' : ''}
            {backtest.totalReturnPct.toFixed(2)}%
          </div>
        </div>

        <div className="qp-subcard p-4">
          <div className="font-sans text-[11.5px] font-medium text-[var(--text-muted)]">
            Win Rate
          </div>
          <div className="text-[21px] font-bold text-[var(--text-primary)] mt-1">
            {backtest.winRate.toFixed(1)}%
          </div>
          <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
            {backtest.wins} wins · {backtest.losses} losses
          </div>
        </div>

        <div className="qp-subcard p-4">
          <div className="font-sans text-[11.5px] font-medium text-[var(--text-muted)]">
            Profit Factor
          </div>
          <div className="text-[21px] font-bold text-[var(--text-primary)] mt-1">
            {backtest.profitFactor.toFixed(2)}x
          </div>
          <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
            Gross wins ÷ losses
          </div>
        </div>

        <div className="qp-subcard p-4">
          <div className="font-sans text-[11.5px] font-medium text-[var(--text-muted)]">
            Sharpe Ratio
          </div>
          <div className="text-[21px] font-bold text-[var(--text-primary)] mt-1">
            {backtest.sharpeRatio.toFixed(2)}
          </div>
          <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
            Smoothness of gains
          </div>
        </div>

        <div className="qp-subcard p-4">
          <div className="font-sans text-[11.5px] font-medium text-[var(--text-muted)]">
            Avg Edge / Trade
          </div>
          <div
            className={`text-[21px] font-bold mt-1 ${
              backtest.expectancyR >= 0 ? 'text-[var(--up-text)]' : 'text-[var(--down-text)]'
            }`}
          >
            {backtest.expectancyR >= 0 ? '+' : ''}
            {backtest.expectancyR.toFixed(2)}R
          </div>
          <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
            Multiple of risk
          </div>
        </div>

        <div className="qp-subcard p-4">
          <div className="font-sans text-[11.5px] font-medium text-[var(--text-muted)]">
            Worst Dip (Drawdown)
          </div>
          <div className="text-[21px] font-bold text-[var(--down-text)] mt-1">
            -{backtest.maxDrawdownPct.toFixed(2)}%
          </div>
          <div className="font-sans text-[11px] text-[var(--text-muted)] mt-0.5">
            Peak-to-valley drop
          </div>
        </div>
      </div>

      {/* Equity Curve + Trade History */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 qp-subcard p-4 sm:p-5 flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between">
            <span className="text-[14px] font-bold text-[var(--text-primary)]">
              Account Growth Curve (Start = 100)
            </span>
            <span className="font-mono text-[11.5px] text-[var(--text-muted)]">
              {minEq.toFixed(2)} – {maxEq.toFixed(2)}
            </span>
          </div>

          <div className="w-full h-[165px] bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3">
            {pathD ? (
              <svg viewBox="0 0 640 150" className="w-full h-full" preserveAspectRatio="none">
                <defs>
                  <linearGradient id="eqFillWarm" x1="0" y1="0" x2="0" y2="1">
                    <stop
                      offset="0%"
                      stopColor={isPositive ? '#10B981' : '#F43F5E'}
                      stopOpacity="0.24"
                    />
                    <stop
                      offset="100%"
                      stopColor={isPositive ? '#10B981' : '#F43F5E'}
                      stopOpacity="0.0"
                    />
                  </linearGradient>
                </defs>
                <line
                  x1="0"
                  y1={baselineY}
                  x2="640"
                  y2={baselineY}
                  stroke="var(--border-strong)"
                  strokeDasharray="4 4"
                  strokeWidth="1"
                />
                <path d={areaD} fill="url(#eqFillWarm)" />
                <path
                  d={pathD}
                  fill="none"
                  stroke={isPositive ? 'var(--up)' : 'var(--down)'}
                  strokeWidth="2.2"
                />
              </svg>
            ) : (
              <div className="w-full h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                Not enough bars in window for simulation
              </div>
            )}
          </div>

          <p className="text-[12px] text-[var(--text-muted)] leading-relaxed">
            Tip: Toggle <strong className="text-[var(--text-secondary)]">Past Signals</strong> above the price chart to see each historical entry marker directly on the chart.
          </p>
        </div>

        <div className="lg:col-span-7 qp-subcard overflow-hidden flex flex-col">
          <div className="px-4 sm:px-5 py-3.5 border-b border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2">
            <span className="text-[14px] font-bold text-[var(--text-primary)]">
              Simulated Trade Log ({backtest.totalTrades})
            </span>
            <span className="text-[12px] font-mono text-[var(--text-secondary)]">
              Avg Win <strong className="text-[var(--up-text)]">+{backtest.avgWinPct.toFixed(2)}%</strong> · Avg Loss{' '}
              <strong className="text-[var(--down-text)]">-{backtest.avgLossPct.toFixed(2)}%</strong>
            </span>
          </div>

          {backtest.trades.length === 0 ? (
            <div className="flex-1 flex items-center justify-center py-12 text-[13px] text-[var(--text-muted)]">
              No completed trades triggered in this window—the filter kept cash safe on the sidelines.
            </div>
          ) : (
            <div className="overflow-x-auto max-h-[250px] overflow-y-auto">
              <table className="w-full text-left text-[12.5px]">
                <thead className="sticky top-0 bg-[var(--bg-surface)]">
                  <tr className="border-b border-[var(--border-subtle)] text-[11px] uppercase tracking-[0.03em] text-[var(--text-muted)]">
                    <th className="py-2.5 pl-5 pr-2 font-semibold">Direction</th>
                    <th className="py-2.5 px-2 font-semibold">Time (ET)</th>
                    <th className="py-2.5 px-2 font-semibold">Entry → Exit</th>
                    <th className="py-2.5 px-2 font-semibold">How It Closed</th>
                    <th className="py-2.5 pl-2 pr-5 text-right font-semibold">Result</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] font-mono">
                  {backtest.trades.map((tr, idx) => (
                    <tr key={idx} className="hover:bg-[var(--bg-hover)]">
                      <td className="py-2.5 pl-5 pr-2 font-sans">
                        <span
                          className={`px-2 py-0.5 rounded-md text-[11px] font-bold ${
                            tr.side === 'LONG' ? 'qp-pill-up' : 'qp-pill-down'
                          }`}
                        >
                          {tr.side === 'LONG' ? 'Buy' : 'Short'}
                        </span>
                      </td>
                      <td className="py-2.5 px-2 text-[var(--text-muted)]">
                        {formatTimeET(tr.entryTime)} – {formatTimeET(tr.exitTime)}
                      </td>
                      <td className="py-2.5 px-2 text-[var(--text-primary)]">
                        {formatPrice(tr.entryPrice, currency)} → {formatPrice(tr.exitPrice, currency)}
                      </td>
                      <td className="py-2.5 px-2 font-sans text-[12px] text-[var(--text-secondary)]">
                        {friendlyExitReason(tr.exitReason)}
                      </td>
                      <td
                        className={`py-2.5 pl-2 pr-5 text-right font-semibold ${
                          tr.returnPct >= 0
                            ? 'text-[var(--up-text)]'
                            : 'text-[var(--down-text)]'
                        }`}
                      >
                        {tr.returnPct >= 0 ? '+' : ''}
                        {tr.returnPct.toFixed(2)}%{' '}
                        <span className="text-[11px] text-[var(--text-muted)] font-normal">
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
