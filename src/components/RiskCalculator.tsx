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

const EQUITY_PRESETS = [2500, 10000, 25000, 50000, 100000];
const RISK_PRESETS = [
  { val: 0.5, label: '0.5% Careful' },
  { val: 1.0, label: '1.0% Balanced' },
  { val: 2.0, label: '2.0% Active' },
];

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

  const isFractionalAsset =
    symbol.includes('-') || tradePlan.entryPrice >= 1500;
  const roundUnits = (v: number) =>
    isFractionalAsset ? Math.floor(v * 1000) / 1000 : Math.floor(v);
  const formatUnits = (v: number) =>
    isFractionalAsset
      ? v >= 10
        ? v.toFixed(2)
        : v.toFixed(3)
      : Math.floor(v).toLocaleString();

  const dollarRiskBudget = safeEquity * (safeRiskPct / 100);
  const sharesFixedRisk =
    tradePlan.stopDistance > 0
      ? roundUnits(dollarRiskBudget / tradePlan.stopDistance)
      : 0;

  const kellyNotional = safeEquity * (Math.max(tradePlan.halfKellyPct, 2) / 100);
  const sharesHalfKelly =
    tradePlan.entryPrice > 0 ? roundUnits(kellyNotional / tradePlan.entryPrice) : 0;

  const volScale = Math.min(
    1.5,
    Math.max(0.15, targetVolPct / Math.max(regime.yangZhangVolAnnual, 8))
  );
  const volNotional = safeEquity * Math.min(0.3, volScale * 0.25);
  const sharesVolTarget =
    tradePlan.entryPrice > 0 ? roundUnits(volNotional / tradePlan.entryPrice) : 0;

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
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      {/* Left: Friendly Interactive Account & Risk Inputs */}
      <div className="lg:col-span-5 qp-subcard p-5 flex flex-col gap-5">
        <div>
          <h3 className="text-[15.5px] font-bold text-[var(--text-primary)]">
            Your Account &amp; Risk Comfort
          </h3>
          <p className="text-[12.5px] text-[var(--text-secondary)] mt-0.5">
            Automatically calculates how many shares you can buy without risking too much on a single trade.
          </p>
        </div>

        {/* Account Balance + Quick Pills */}
        <div className="flex flex-col gap-2">
          <label className="flex flex-col gap-1.5">
            <span className="text-[12px] font-semibold text-[var(--text-secondary)]">
              Account Equity (USD)
            </span>
            <input
              type="number"
              min={500}
              step={1000}
              value={accountEquity}
              onChange={(e) => onChangeEquity(Math.max(500, Number(e.target.value) || 0))}
              className="h-10 bg-[var(--bg-surface)] border border-[var(--border-strong)] focus:border-[var(--accent)] rounded-xl px-3.5 font-mono text-[14.5px] font-semibold text-[var(--text-primary)] focus:outline-none"
            />
          </label>
          <div className="flex flex-wrap gap-1.5">
            {EQUITY_PRESETS.map((val) => (
              <button
                key={val}
                type="button"
                onClick={() => onChangeEquity(val)}
                className={`px-2.5 py-1 rounded-lg font-mono text-[11.5px] border transition-colors cursor-pointer ${
                  accountEquity === val
                    ? 'bg-[var(--accent-soft)] border-[var(--accent-border)] text-[var(--accent)] font-semibold'
                    : 'bg-[var(--bg-surface)] border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                ${val >= 1000 ? `${val / 1000}k` : val}
              </button>
            ))}
          </div>
        </div>

        {/* Max Risk Per Trade + Presets */}
        <div className="flex flex-col gap-2">
          <label className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-[12px]">
              <span className="font-semibold text-[var(--text-secondary)]">
                Max Risk per Trade (%)
              </span>
              <span className="font-mono text-[var(--text-muted)]">
                Max ${Math.round(dollarRiskBudget).toLocaleString()} loss if stopped out
              </span>
            </div>
            <input
              type="number"
              min={0.1}
              max={5}
              step={0.25}
              value={maxRiskPct}
              onChange={(e) =>
                onChangeMaxRiskPct(Math.max(0.1, Math.min(5, Number(e.target.value) || 1)))
              }
              className="h-10 bg-[var(--bg-surface)] border border-[var(--border-strong)] focus:border-[var(--accent)] rounded-xl px-3.5 font-mono text-[14.5px] font-semibold text-[var(--text-primary)] focus:outline-none"
            />
          </label>
          <div className="grid grid-cols-3 gap-1.5">
            {RISK_PRESETS.map((p) => (
              <button
                key={p.val}
                type="button"
                onClick={() => onChangeMaxRiskPct(p.val)}
                className={`py-1.5 rounded-lg text-[11.5px] border transition-colors cursor-pointer ${
                  Math.abs(maxRiskPct - p.val) < 0.01
                    ? 'bg-[var(--accent-soft)] border-[var(--accent-border)] text-[var(--accent)] font-semibold'
                    : 'bg-[var(--bg-surface)] border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        {/* Volatility Slider */}
        <label className="flex flex-col gap-1.5">
          <div className="flex justify-between text-[12px]">
            <span className="font-semibold text-[var(--text-secondary)]">
              Target Annual Volatility
            </span>
            <span className="font-mono font-bold text-[var(--text-primary)]">
              {targetVolPct}%
            </span>
          </div>
          <input
            type="range"
            min={6}
            max={30}
            step={1}
            value={targetVolPct}
            onChange={(e) => setTargetVolPct(Number(e.target.value))}
            className="w-full accent-[var(--accent)] cursor-pointer"
          />
          <div className="flex justify-between text-[11px] text-[var(--text-muted)]">
            <span>6% Gentle</span>
            <span>15% Standard</span>
            <span>30% Aggressive</span>
          </div>
        </label>

        {/* Sizing Method Selector */}
        <div className="flex flex-col gap-1.5">
          <span className="text-[12px] font-semibold text-[var(--text-secondary)]">
            Position Sizing Formula
          </span>
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                ['CONSERVATIVE', 'Safest Min (Recommended)'],
                ['FIXED_RISK', 'Fixed Stop-Loss Budget'],
                ['HALF_KELLY', 'Half-Kelly (0.5 f*)'],
                ['VOL_TARGET', 'Volatility Matched'],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setMode(k)}
                className={`px-3 py-2 rounded-xl text-[12px] text-left border transition-all cursor-pointer ${
                  mode === k
                    ? 'bg-[var(--bg-selected)] border-[var(--accent-border)] text-[var(--text-primary)] font-semibold shadow-xs'
                    : 'bg-[var(--bg-surface)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Right: Clear, Friendly Order & Risk Summary Card */}
      <div className="lg:col-span-7 qp-subcard p-5 flex flex-col justify-between gap-5">
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[16px] font-bold text-[var(--text-primary)]">
                Suggested Trade Size — {symbol}
              </h3>
              <p className="text-[12.5px] text-[var(--text-secondary)]">
                {tradePlan.direction === 'FLAT'
                  ? 'Currently in Hold / Wait mode — numbers below show reference sizing if a signal triggers.'
                  : `Calculated for a ${tradePlan.direction === 'LONG' ? 'Buy' : 'Short'} entry at ${formatPrice(tradePlan.entryPrice, currency)}.`}
              </p>
            </div>
            <span
              className={`px-3 py-1 rounded-xl text-[12px] font-bold ${
                tradePlan.direction === 'LONG'
                  ? 'qp-pill-up'
                  : tradePlan.direction === 'SHORT'
                  ? 'qp-pill-down'
                  : 'qp-pill-neutral'
              }`}
            >
              {tradePlan.direction === 'FLAT'
                ? 'Reference Plan (Hold)'
                : `${tradePlan.direction === 'LONG' ? 'Buy' : 'Short'} Setup`}
            </span>
          </div>

          {/* 4 Big Clear Outcome Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 font-mono">
            <div className="bg-[var(--bg-surface)] border border-[var(--border-strong)] rounded-2xl p-4">
              <div className="font-sans text-[12px] font-medium text-[var(--text-muted)]">
                Shares / Units to Trade
              </div>
              <div className="text-[28px] font-extrabold text-[var(--text-primary)] mt-0.5">
                {formatUnits(activeShares)}
              </div>
              <div className="font-sans text-[12px] text-[var(--text-secondary)] mt-0.5">
                Entry around {formatPrice(tradePlan.entryPrice, currency)} / share
              </div>
            </div>

            <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-2xl p-4">
              <div className="font-sans text-[12px] font-medium text-[var(--text-muted)]">
                Total Position Cost
              </div>
              <div className="text-[28px] font-extrabold text-[var(--text-primary)] mt-0.5">
                ${Math.round(notional).toLocaleString()}
              </div>
              <div className="font-sans text-[12px] text-[var(--text-secondary)] mt-0.5">
                Uses {equityUsedPct.toFixed(1)}% of your ${safeEquity.toLocaleString()} account
              </div>
            </div>

            <div className="bg-[var(--bg-surface)] border border-[var(--down-border)] rounded-2xl p-4">
              <div className="font-sans text-[12px] font-medium text-[var(--text-muted)]">
                Max Loss if Stop-Loss Hits
              </div>
              <div className="text-[26px] font-extrabold text-[var(--down-text)] mt-0.5">
                -${Math.round(maxLossDollars).toLocaleString()}
              </div>
              <div className="font-sans text-[12px] text-[var(--text-secondary)] mt-0.5">
                {((maxLossDollars / safeEquity) * 100).toFixed(2)}% of account · Stop at{' '}
                <strong className="font-mono text-[var(--text-primary)]">
                  {formatPrice(tradePlan.stopLoss, currency)}
                </strong>
              </div>
            </div>

            <div className="bg-[var(--bg-surface)] border border-[var(--up-border)] rounded-2xl p-4">
              <div className="font-sans text-[12px] font-medium text-[var(--text-muted)]">
                Estimated Profit at Target (2.5R)
              </div>
              <div className="text-[26px] font-extrabold text-[var(--up-text)] mt-0.5">
                +${Math.round(tp2Profit).toLocaleString()}
              </div>
              <div className="font-sans text-[12px] text-[var(--text-secondary)] mt-0.5">
                1st Goal +${Math.round(tp1Profit)} · Runner +${Math.round(tp3Profit)}
              </div>
            </div>
          </div>

          {/* 3-Column Math Guardrails Breakdown */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 font-mono text-xs">
            <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3.5">
              <div className="font-sans text-[11px] font-medium text-[var(--text-muted)]">
                Kelly Formula Cap
              </div>
              <div className="text-[var(--text-secondary)] mt-1 flex flex-wrap gap-x-2 gap-y-0.5 text-[11.5px]">
                <span className="whitespace-nowrap">
                  1K <strong className="text-[var(--text-primary)]">{tradePlan.fullKellyPct}%</strong>
                </span>
                <span className="whitespace-nowrap">
                  ½K <strong className="text-[var(--text-primary)]">{tradePlan.halfKellyPct}%</strong>
                </span>
                <span className="whitespace-nowrap">¼K {tradePlan.quarterKellyPct}%</span>
              </div>
              <div className="text-[11px] text-[var(--text-muted)] mt-1">
                Limit: {formatUnits(sharesHalfKelly)} {isFractionalAsset ? 'units' : 'sh'}
              </div>
            </div>

            <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3.5">
              <div className="font-sans text-[11px] font-medium text-[var(--text-muted)]">
                Volatility Cap
              </div>
              <div className="text-[var(--text-secondary)] mt-1 text-[12px]">
                <strong className="text-[var(--text-primary)]">{volScale.toFixed(2)}x</strong>{' '}
                (Vol {regime.yangZhangVolAnnual.toFixed(1)}%)
              </div>
              <div className="text-[11px] text-[var(--text-muted)] mt-1">
                Limit: {formatUnits(sharesVolTarget)} {isFractionalAsset ? 'units' : 'sh'}
              </div>
            </div>

            <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-3.5">
              <div className="font-sans text-[11px] font-medium text-[var(--text-muted)]">
                Stop-Loss Risk Cap
              </div>
              <div className="text-[var(--text-primary)] font-bold mt-1 text-[12px]">
                {formatUnits(sharesFixedRisk)} {isFractionalAsset ? 'units' : 'sh'}
              </div>
              <div className="text-[11px] text-[var(--text-muted)] mt-1">
                Stop width {formatPrice(tradePlan.stopDistance, currency)}
              </div>
            </div>
          </div>
        </div>

        {/* Exit / Invalidation Rule */}
        <div className="px-4 py-3 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[13px] text-[var(--text-secondary)]">
          <strong className="text-[var(--down-text)] mr-2">When to Exit Immediately:</strong>
          {tradePlan.invalidationReason}
        </div>
      </div>
    </div>
  );
};
