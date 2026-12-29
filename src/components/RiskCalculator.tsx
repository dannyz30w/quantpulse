'use client';

import React, { useState } from 'react';
import { Calculator, ShieldCheck } from 'lucide-react';
import { formatPrice } from '@/lib/format';
import type { RegimeDiagnostics, TradePlan } from '@/lib/types';

interface RiskCalculatorProps {
  symbol: string;
  currency: string;
  tradePlan: TradePlan;
  regime: RegimeDiagnostics;
  accountEquity: number;
  maxRiskPct: number;
  onChangeEquity: (val: number) => void;
  onChangeMaxRiskPct: (val: number) => void;
}

type SizingMode = 'CONSERVATIVE' | 'FIXED_RISK' | 'HALF_KELLY' | 'VOL_TARGET';

export const RiskCalculator: React.FC<RiskCalculatorProps> = ({
  symbol,
  currency,
  tradePlan,
  regime,
  accountEquity,
  maxRiskPct,
  onChangeEquity,
  onChangeMaxRiskPct,
}) => {
  const [mode, setMode] = useState<SizingMode>('CONSERVATIVE');
  const [targetVolPct, setTargetVolPct] = useState<number>(15);

  const safeEquity = Math.max(500, accountEquity);
  const safeRiskPct = Math.max(0.1, Math.min(5, maxRiskPct));

  // Method 1: Fixed-Risk ATR Sizing (risk at stop <= maxRiskPct of equity)
  const dollarRiskBudget = safeEquity * (safeRiskPct / 100);
  const sharesFixedRisk =
    tradePlan.stopDistance > 0 ? Math.floor(dollarRiskBudget / tradePlan.stopDistance) : 0;

  // Method 2: Half-Kelly Allocation Cap
  const kellyNotional = safeEquity * (Math.max(tradePlan.halfKellyPct, 2) / 100);
  const sharesHalfKelly =
    tradePlan.entryPrice > 0 ? Math.floor(kellyNotional / tradePlan.entryPrice) : 0;

  // Method 3: Volatility-Targeted Allocation (targetVol / Yang-Zhang vol)
  const volScale = Math.min(
    1.5,
    Math.max(0.15, targetVolPct / Math.max(regime.yangZhangVolAnnual, 8))
  );
  const volNotional = safeEquity * Math.min(0.3, volScale * 0.25);
  const sharesVolTarget =
    tradePlan.entryPrice > 0 ? Math.floor(volNotional / tradePlan.entryPrice) : 0;

  // Method 4: Institutional Conservative Intersection (min of all three)
  const sharesConservative = Math.min(sharesFixedRisk, sharesHalfKelly, sharesVolTarget);

  const activeShares =
    mode === 'FIXED_RISK'
      ? sharesFixedRisk
      : mode === 'HALF_KELLY'
      ? sharesHalfKelly
      : mode === 'VOL_TARGET'
      ? sharesVolTarget
      : sharesConservative;

  const notional = activeShares * tradePlan.entryPrice;
  const equityUsedPct = safeEquity > 0 ? (notional / safeEquity) * 100 : 0;
  const maxLossDollars = activeShares * tradePlan.stopDistance;
  const tp1Profit = activeShares * Math.abs(tradePlan.takeProfit1 - tradePlan.entryPrice);
  const tp2Profit = activeShares * Math.abs(tradePlan.takeProfit2 - tradePlan.entryPrice);
  const tp3Profit = activeShares * Math.abs(tradePlan.takeProfit3 - tradePlan.entryPrice);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      {/* Left: Interactive Parameters */}
      <div className="lg:col-span-5 qp-panel-subtle rounded-xl p-4 flex flex-col gap-4">
        <div className="flex items-center gap-2">
          <Calculator className="w-4 h-4 text-cyan-400" />
          <h3 className="text-sm font-semibold text-slate-100">
            Institutional Position Sizer & Risk Budget
          </h3>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-mono text-slate-400">Account Equity ($)</span>
            <input
              type="number"
              min={500}
              step={1000}
              value={accountEquity}
              onChange={(e) => onChangeEquity(Math.max(500, Number(e.target.value) || 0))}
              className="bg-[#070A10] border border-slate-700/80 rounded-lg px-3 py-2 font-mono text-sm text-white focus:outline-none focus:border-cyan-500"
            />
          </label>

          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-mono text-slate-400">Max Risk / Trade (%)</span>
            <input
              type="number"
              min={0.1}
              max={5}
              step={0.25}
              value={maxRiskPct}
              onChange={(e) =>
                onChangeMaxRiskPct(Math.max(0.1, Math.min(5, Number(e.target.value) || 1)))
              }
              className="bg-[#070A10] border border-slate-700/80 rounded-lg px-3 py-2 font-mono text-sm text-white focus:outline-none focus:border-cyan-500"
            />
          </label>
        </div>

        <label className="flex flex-col gap-1.5">
          <div className="flex justify-between text-[11px] font-mono">
            <span className="text-slate-400">Target Annualized Volatility</span>
            <span className="text-cyan-300 font-semibold">{targetVolPct}%</span>
          </div>
          <input
            type="range"
            min={6}
            max={30}
            step={1}
            value={targetVolPct}
            onChange={(e) => setTargetVolPct(Number(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer"
          />
          <div className="flex justify-between text-[10px] font-mono text-slate-500">
            <span>6% Conservative</span>
            <span>15% Institutional Std</span>
            <span>30% Aggressive</span>
          </div>
        </label>

        <div className="flex flex-col gap-1.5">
          <span className="text-[11px] font-mono text-slate-400">Sizing Constraint</span>
          <div className="grid grid-cols-2 gap-1.5">
            {(
              [
                ['CONSERVATIVE', 'Min Intersection (Rec.)'],
                ['FIXED_RISK', 'Fixed ATR Risk-R'],
                ['HALF_KELLY', 'Half-Kelly (0.5 f*)'],
                ['VOL_TARGET', 'Vol-Target (YZ)'],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setMode(k)}
                className={`px-2.5 py-2 rounded-lg text-[11px] font-mono text-left border transition-colors cursor-pointer ${
                  mode === k
                    ? 'bg-cyan-500/15 border-cyan-400/50 text-cyan-200 font-semibold'
                    : 'bg-[#070A10] border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Right: Computed Execution Ticket & Kelly Breakdown */}
      <div className="lg:col-span-7 qp-panel-subtle rounded-xl p-4 flex flex-col justify-between gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              Computed Execution Ticket — {symbol}
            </h3>
          </div>
          <span
            className={`px-2.5 py-0.5 rounded font-mono text-xs font-bold ${
              tradePlan.direction === 'LONG'
                ? 'bg-emerald-500/15 text-emerald-300'
                : tradePlan.direction === 'SHORT'
                ? 'bg-rose-500/15 text-rose-300'
                : 'bg-amber-500/15 text-amber-300'
            }`}
          >
            {tradePlan.direction === 'FLAT'
              ? 'FLAT (HYPOTHETICAL TICKET)'
              : `${tradePlan.direction} SETUP`}
          </span>
        </div>

        {/* Big Numbers Row */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 font-mono">
          <div className="bg-[#070A10] rounded-lg p-3 border border-slate-800">
            <div className="text-[10px] uppercase text-slate-500">Order Qty</div>
            <div className="text-xl font-bold text-white mt-0.5">
              {activeShares.toLocaleString()}
            </div>
            <div className="text-[10px] text-slate-400">shares/units</div>
          </div>

          <div className="bg-[#070A10] rounded-lg p-3 border border-slate-800">
            <div className="text-[10px] uppercase text-slate-500">Notional Value</div>
            <div className="text-xl font-bold text-cyan-300 mt-0.5">
              ${Math.round(notional).toLocaleString()}
            </div>
            <div className="text-[10px] text-slate-400">{equityUsedPct.toFixed(1)}% equity</div>
          </div>

          <div className="bg-[#070A10] rounded-lg p-3 border border-rose-500/20">
            <div className="text-[10px] uppercase text-rose-400/80">Max Risk @ Stop</div>
            <div className="text-xl font-bold text-rose-400 mt-0.5">
              -${Math.round(maxLossDollars).toLocaleString()}
            </div>
            <div className="text-[10px] text-slate-400">
              {((maxLossDollars / safeEquity) * 100).toFixed(2)}% acct
            </div>
          </div>

          <div className="bg-[#070A10] rounded-lg p-3 border border-emerald-500/20">
            <div className="text-[10px] uppercase text-emerald-400/80">Est. Profit @ TP2</div>
            <div className="text-xl font-bold text-emerald-400 mt-0.5">
              +${Math.round(tp2Profit).toLocaleString()}
            </div>
            <div className="text-[10px] text-slate-400">
              TP1 +${Math.round(tp1Profit)} / TP3 +${Math.round(tp3Profit)}
            </div>
          </div>
        </div>

        {/* Comparison Table: Fixed Risk vs Half-Kelly vs Vol Target */}
        <div className="grid grid-cols-3 gap-2 font-mono text-xs bg-[#070A10] p-3 rounded-lg border border-slate-800/80">
          <div>
            <div className="text-[10px] text-slate-500">Kelly Fractions (Shrunk)</div>
            <div className="text-slate-200 mt-0.5">
              Full <strong className="text-white">{tradePlan.fullKellyPct}%</strong> • ½K{' '}
              <strong className="text-cyan-300">{tradePlan.halfKellyPct}%</strong> • ¼K{' '}
              {tradePlan.quarterKellyPct}%
            </div>
            <div className="text-[10px] text-slate-500 mt-0.5">
              ½-Kelly Shares: {sharesHalfKelly.toLocaleString()}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">Vol-Target Scale</div>
            <div className="text-slate-200 mt-0.5">
              <strong className="text-white">{volScale.toFixed(2)}x</strong> (YZ Vol{' '}
              {regime.yangZhangVolAnnual.toFixed(1)}%)
            </div>
            <div className="text-[10px] text-slate-500 mt-0.5">
              Vol-Target Shares: {sharesVolTarget.toLocaleString()}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">ATR Risk-R Shares</div>
            <div className="text-slate-200 mt-0.5">
              <strong className="text-white">{sharesFixedRisk.toLocaleString()} sh</strong>
            </div>
            <div className="text-[10px] text-slate-500 mt-0.5">
              Stop dist: {formatPrice(tradePlan.stopDistance, currency)}
            </div>
          </div>
        </div>

        {/* Invalidation Rule */}
        <div className="text-xs text-slate-300 bg-rose-500/5 border border-rose-500/20 rounded-lg px-3 py-2">
          <span className="font-mono text-[10px] uppercase tracking-wider text-rose-400 font-semibold mr-2">
            Invalidation Protocol:
          </span>
          {tradePlan.invalidationReason}
        </div>
      </div>
    </div>
  );
};
