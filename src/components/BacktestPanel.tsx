'use client';

import React, { useMemo } from 'react';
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
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-[14px] font-semibold text-[#F5F6F8] tracking-[-0.01em]">
          Causal Triple-Barrier Walk-Forward Simulation
        </h2>
        <span className="text-[11px] font-mono text-[#7D8592]">
          +2.0x ATR target · -1.2x ATR stop · 24-bar time stop · 2 bps execution cost
        </span>
      </div>

      {/* Flush 6-Cell KPI Ledger */}
      <div className="border border-[#1E222A] rounded-[5px] bg-[#0D0F12] grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 divide-x divide-y xl:divide-y-0 divide-[#1E222A] font-mono">
        <div className="p-3.5">
          <div className="font-sans text-[10.5px] text-[#6D7582]">Window Return</div>
          <div
            className={`text-[18px] font-semibold mt-0.5 ${
              isPositive ? 'text-[#4ADE80]' : 'text-[#F87171]'
            }`}
          >
            {backtest.totalReturnPct >= 0 ? '+' : ''}
            {backtest.totalReturnPct.toFixed(2)}%
          </div>
        </div>
        <div className="p-3.5">
          <div className="font-sans text-[10.5px] text-[#6D7582]">Win Rate</div>
          <div className="text-[18px] font-semibold text-[#F5F6F8] mt-0.5">
            {backtest.winRate.toFixed(1)}%
          </div>
          <div className="text-[10px] text-[#5F6672]">
            {backtest.wins}W / {backtest.losses}L ({backtest.totalTrades} trades)
          </div>
        </div>
        <div className="p-3.5">
          <div className="font-sans text-[10.5px] text-[#6D7582]">Profit Factor</div>
          <div className="text-[18px] font-semibold text-[#F5F6F8] mt-0.5">
            {backtest.profitFactor.toFixed(2)}
          </div>
        </div>
        <div className="p-3.5">
          <div className="font-sans text-[10.5px] text-[#6D7582]">Sharpe Ratio</div>
          <div className="text-[18px] font-semibold text-[#F5F6F8] mt-0.5">
            {backtest.sharpeRatio.toFixed(2)}
          </div>
        </div>
        <div className="p-3.5">
          <div className="font-sans text-[10.5px] text-[#6D7582]">Expectancy (R)</div>
          <div
            className={`text-[18px] font-semibold mt-0.5 ${
              backtest.expectancyR >= 0 ? 'text-[#4ADE80]' : 'text-[#F87171]'
            }`}
          >
            {backtest.expectancyR >= 0 ? '+' : ''}
            {backtest.expectancyR.toFixed(2)}R
          </div>
        </div>
        <div className="p-3.5">
          <div className="font-sans text-[10.5px] text-[#6D7582]">Max Drawdown</div>
          <div className="text-[18px] font-semibold text-[#F87171] mt-0.5">
            -{backtest.maxDrawdownPct.toFixed(2)}%
          </div>
        </div>
      </div>

      {/* Equity Curve + Trade Ledger */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col justify-between">
          <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex items-center justify-between text-xs">
            <span className="font-medium text-[#ECEEF2]">Equity Curve (Indexed 100)</span>
            <span className="font-mono text-[11px] text-[#7D8592]">
              {minEq.toFixed(2)} – {maxEq.toFixed(2)}
            </span>
          </div>

          <div className="p-4 flex flex-col gap-2">
            <div className="w-full h-[155px]">
              {pathD ? (
                <svg viewBox="0 0 640 140" className="w-full h-full" preserveAspectRatio="none">
                  <defs>
                    <linearGradient id="eqFillClean" x1="0" y1="0" x2="0" y2="1">
                      <stop
                        offset="0%"
                        stopColor={isPositive ? '#22C55E' : '#EF4444'}
                        stopOpacity="0.18"
                      />
                      <stop
                        offset="100%"
                        stopColor={isPositive ? '#22C55E' : '#EF4444'}
                        stopOpacity="0.0"
                      />
                    </linearGradient>
                  </defs>
                  <line
                    x1="0"
                    y1={baselineY}
                    x2="640"
                    y2={baselineY}
                    stroke="#262A34"
                    strokeDasharray="4 4"
                    strokeWidth="1"
                  />
                  <path d={areaD} fill="url(#eqFillClean)" />
                  <path
                    d={pathD}
                    fill="none"
                    stroke={isPositive ? '#22C55E' : '#EF4444'}
                    strokeWidth="1.8"
                  />
                </svg>
              ) : (
                <div className="w-full h-full flex items-center justify-center text-xs text-[#5F6672] font-mono">
                  Insufficient bars for simulation
                </div>
              )}
            </div>

            <p className="text-[11.5px] text-[#7D8592] leading-relaxed">
              Evaluates historical signals strictly bar-by-bar with zero lookahead, exiting on the first touch of take-profit, stop-loss, time limit, or session close.
            </p>
          </div>
        </div>

        <div className="lg:col-span-7 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex items-center justify-between">
            <span className="text-[12.5px] font-medium text-[#ECEEF2]">
              Simulated Trade Ledger
            </span>
            <span className="text-[11px] font-mono text-[#7D8592]">
              Avg Win +{backtest.avgWinPct.toFixed(2)}% · Avg Loss -{backtest.avgLossPct.toFixed(2)}%
            </span>
          </div>

          {backtest.trades.length === 0 ? (
            <div className="flex-1 flex items-center justify-center py-10 text-xs text-[#5F6672]">
              No completed signals triggered in the active window.
            </div>
          ) : (
            <div className="overflow-x-auto max-h-[225px] overflow-y-auto">
              <table className="w-full text-left font-mono text-[11.5px]">
                <thead className="sticky top-0 bg-[#0E1013]">
                  <tr className="border-b border-[#181B22] text-[10px] uppercase tracking-[0.04em] text-[#5F6672]">
                    <th className="py-2 pl-4 pr-2 font-sans font-medium">Side</th>
                    <th className="py-2 px-2 font-sans font-medium">Window (ET)</th>
                    <th className="py-2 px-2 font-sans font-medium">Entry → Exit</th>
                    <th className="py-2 px-2 font-sans font-medium">Trigger</th>
                    <th className="py-2 pl-2 pr-4 text-right font-sans font-medium">Net Return</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#161920]">
                  {backtest.trades.map((tr, idx) => (
                    <tr key={idx} className="hover:bg-[#12151B]">
                      <td className="py-2 pl-4 pr-2">
                        <span
                          className={
                            tr.side === 'LONG'
                              ? 'text-[#4ADE80] font-medium'
                              : 'text-[#F87171] font-medium'
                          }
                        >
                          {tr.side}
                        </span>
                      </td>
                      <td className="py-2 px-2 text-[#7D8592]">
                        {formatTimeET(tr.entryTime)} – {formatTimeET(tr.exitTime)}
                      </td>
                      <td className="py-2 px-2 text-[#D0D5DD]">
                        {formatPrice(tr.entryPrice, currency)} → {formatPrice(tr.exitPrice, currency)}
                      </td>
                      <td className="py-2 px-2 text-[#949BA6]">
                        {tr.exitReason.replace('_BARRIER', '').replace('_CLOSE', '')}
                      </td>
                      <td
                        className={`py-2 pl-2 pr-4 text-right font-medium ${
                          tr.returnPct >= 0 ? 'text-[#4ADE80]' : 'text-[#F87171]'
                        }`}
                      >
                        {tr.returnPct >= 0 ? '+' : ''}
                        {tr.returnPct.toFixed(2)}%{' '}
                        <span className="text-[10.5px] text-[#5F6672] font-normal">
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
