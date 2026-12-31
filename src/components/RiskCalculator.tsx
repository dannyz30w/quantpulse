'use client';

import React, { useState } from 'react';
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

  const dollarRiskBudget = safeEquity * (safeRiskPct / 100);
  const sharesFixedRisk =
    tradePlan.stopDistance > 0 ? Math.floor(dollarRiskBudget / tradePlan.stopDistance) : 0;

  const kellyNotional = safeEquity * (Math.max(tradePlan.halfKellyPct, 2) / 100);
  const sharesHalfKelly =
    tradePlan.entryPrice > 0 ? Math.floor(kellyNotional / tradePlan.entryPrice) : 0;

  const volScale = Math.min(
    1.5,
    Math.max(0.15, targetVolPct / Math.max(regime.yangZhangVolAnnual, 8))
  );
  const volNotional = safeEquity * Math.min(0.3, volScale * 0.25);
  const sharesVolTarget =
    tradePlan.entryPrice > 0 ? Math.floor(volNotional / tradePlan.entryPrice) : 0;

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
      {/* Left: Risk Budget Inputs */}
      <div className="lg:col-span-5 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col">
        <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013]">
          <h3 className="text-[12.5px] font-medium text-[#ECEEF2]">
            Portfolio Parameters & Sizing Rule
          </h3>
        </div>

        <div className="p-4 flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-3">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#7D8592]">Account Equity (USD)</span>
              <input
                type="number"
                min={500}
                step={1000}
                value={accountEquity}
                onChange={(e) => onChangeEquity(Math.max(500, Number(e.target.value) || 0))}
                className="bg-[#13161C] border border-[#242934] rounded-[4px] px-3 py-1.5 font-mono text-sm text-[#F5F6F8] focus:outline-none focus:border-[#4A5162]"
              />
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#7D8592]">Max Risk per Trade (%)</span>
              <input
                type="number"
                min={0.1}
                max={5}
                step={0.25}
                value={maxRiskPct}
                onChange={(e) =>
                  onChangeMaxRiskPct(Math.max(0.1, Math.min(5, Number(e.target.value) || 1)))
                }
                className="bg-[#13161C] border border-[#242934] rounded-[4px] px-3 py-1.5 font-mono text-sm text-[#F5F6F8] focus:outline-none focus:border-[#4A5162]"
              />
            </label>
          </div>

          <label className="flex flex-col gap-1.5">
            <div className="flex justify-between text-[11.5px]">
              <span className="text-[#7D8592]">Target Annualized Volatility</span>
              <span className="font-mono text-[#ECEEF2] font-medium">{targetVolPct}%</span>
            </div>
            <input
              type="range"
              min={6}
              max={30}
              step={1}
              value={targetVolPct}
              onChange={(e) => setTargetVolPct(Number(e.target.value))}
              className="w-full accent-[#ECEEF2] cursor-pointer"
            />
            <div className="flex justify-between text-[10px] font-mono text-[#5F6672]">
              <span>6% Low</span>
              <span>15% Standard</span>
              <span>30% Aggressive</span>
            </div>
          </label>

          <div className="flex flex-col gap-1.5">
            <span className="text-[11px] text-[#7D8592]">Sizing Constraint</span>
            <div className="grid grid-cols-2 gap-1.5">
              {(
                [
                  ['CONSERVATIVE', 'Conservative Min (Rec.)'],
                  ['FIXED_RISK', 'Fixed ATR Risk-R'],
                  ['HALF_KELLY', 'Half-Kelly (0.5 f*)'],
                  ['VOL_TARGET', 'Yang-Zhang Vol Target'],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setMode(k)}
                  className={`px-2.5 py-2 rounded-[4px] text-[11.5px] text-left border transition-colors cursor-pointer ${
                    mode === k
                      ? 'bg-[#1D212B] border-[#383F4E] text-[#F5F6F8] font-medium'
                      : 'bg-[#12151B] border-[#1E222A] text-[#7D8592] hover:text-[#D0D5DD]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Right: Computed Execution Ticket */}
      <div className="lg:col-span-7 border border-[#1E222A] rounded-[5px] bg-[#0D0F12] overflow-hidden flex flex-col justify-between">
        <div>
          <div className="px-4 py-2.5 border-b border-[#1E222A] bg-[#0E1013] flex flex-wrap items-center justify-between gap-2">
            <span className="text-[12.5px] font-medium text-[#ECEEF2]">
              Position Sizing Schedule — {symbol}
            </span>
            <span
              className={`px-2 py-0.5 rounded-[3px] font-mono text-[11px] font-medium ${
                tradePlan.direction === 'LONG'
                  ? 'bg-[#13261B] text-[#4ADE80]'
                  : tradePlan.direction === 'SHORT'
                  ? 'bg-[#291417] text-[#F87171]'
                  : 'bg-[#1A1D24] text-[#B5BCC7]'
              }`}
            >
              {tradePlan.direction === 'FLAT'
                ? 'Flat (Reference Sizing)'
                : `${tradePlan.direction} Setup`}
            </span>
          </div>

          {/* Flush 4-Cell Ticket Summary */}
          <div className="grid grid-cols-2 sm:grid-cols-4 divide-x divide-y sm:divide-y-0 divide-[#1E222A] border-b border-[#1E222A] font-mono">
            <div className="p-3.5">
              <div className="font-sans text-[10.5px] text-[#6D7582]">Quantity</div>
              <div className="text-[20px] font-semibold text-[#F5F6F8] mt-0.5">
                {activeShares.toLocaleString()}
              </div>
              <div className="text-[10px] text-[#5F6672]">shares / units</div>
            </div>

            <div className="p-3.5">
              <div className="font-sans text-[10.5px] text-[#6D7582]">Notional Exposure</div>
              <div className="text-[20px] font-semibold text-[#F5F6F8] mt-0.5">
                ${Math.round(notional).toLocaleString()}
              </div>
              <div className="text-[10px] text-[#5F6672]">{equityUsedPct.toFixed(1)}% of equity</div>
            </div>

            <div className="p-3.5">
              <div className="font-sans text-[10.5px] text-[#6D7582]">Risk at Stop</div>
              <div className="text-[20px] font-semibold text-[#F87171] mt-0.5">
                -${Math.round(maxLossDollars).toLocaleString()}
              </div>
              <div className="text-[10px] text-[#5F6672]">
                {((maxLossDollars / safeEquity) * 100).toFixed(2)}% of account
              </div>
            </div>

            <div className="p-3.5">
              <div className="font-sans text-[10.5px] text-[#6D7582]">Target @ 2.5R</div>
              <div className="text-[20px] font-semibold text-[#4ADE80] mt-0.5">
                +${Math.round(tp2Profit).toLocaleString()}
              </div>
              <div className="text-[10px] text-[#5F6672]">
                1.5R +${Math.round(tp1Profit)} · 3.5R +${Math.round(tp3Profit)}
              </div>
            </div>
          </div>

          {/* 3-Column Constraint Breakdown */}
          <div className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-[#1E222A] font-mono text-xs">
            <div className="p-3.5">
              <div className="font-sans text-[10.5px] text-[#6D7582]">Shrunk Kelly Fractions</div>
              <div className="text-[#D0D5DD] mt-1 flex flex-wrap gap-x-2 gap-y-0.5 text-[11.5px]">
                <span className="whitespace-nowrap">
                  1K <strong className="text-[#F5F6F8]">{tradePlan.fullKellyPct}%</strong>
                </span>
                <span className="whitespace-nowrap">
                  ½K <strong className="text-[#F5F6F8]">{tradePlan.halfKellyPct}%</strong>
                </span>
                <span className="whitespace-nowrap">¼K {tradePlan.quarterKellyPct}%</span>
              </div>
              <div className="text-[10.5px] text-[#5F6672] mt-0.5">
                Cap: {sharesHalfKelly.toLocaleString()} sh
              </div>
            </div>
            <div className="p-3.5">
              <div className="font-sans text-[10.5px] text-[#6D7582]">Volatility Scale</div>
              <div className="text-[#D0D5DD] mt-1">
                <strong className="text-[#F5F6F8]">{volScale.toFixed(2)}x</strong> (YZ{' '}
                {regime.yangZhangVolAnnual.toFixed(1)}%)
              </div>
              <div className="text-[10.5px] text-[#5F6672] mt-0.5">
                Cap: {sharesVolTarget.toLocaleString()} sh
              </div>
            </div>
            <div className="p-3.5">
              <div className="font-sans text-[10.5px] text-[#6D7582]">Fixed-R Stop Budget</div>
              <div className="text-[#D0D5DD] mt-1">
                <strong className="text-[#F5F6F8]">{sharesFixedRisk.toLocaleString()} sh</strong>
              </div>
              <div className="text-[10.5px] text-[#5F6672] mt-0.5">
                Stop distance {formatPrice(tradePlan.stopDistance, currency)}
              </div>
            </div>
          </div>
        </div>

        <div className="px-4 py-2.5 border-t border-[#1E222A] bg-[#0E1013] text-[12px] text-[#B5BCC7]">
          <span className="font-mono text-[10.5px] uppercase tracking-[0.05em] text-[#F87171] mr-2 font-medium">
            Invalidation
          </span>
          {tradePlan.invalidationReason}
        </div>
      </div>
    </div>
  );
};
