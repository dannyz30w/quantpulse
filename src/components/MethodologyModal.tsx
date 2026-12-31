'use client';

import React from 'react';
import { X } from 'lucide-react';

interface MethodologyModalProps {
  open: boolean;
  onClose: () => void;
}

const QUICK_STEPS = [
  {
    step: 'Step 1',
    title: 'Check the Verdict & Signal Meter',
    desc: 'Every stock gets a real-time score from -100 to +100. Scores between -22 and +22 mean "Hold / Wait"—protecting you from choppy coin-flip trades.',
  },
  {
    step: 'Step 2',
    title: 'Verify Multi-Timeframe AI Odds',
    desc: 'Open "AI Forecast & Accuracy" to see if 2-minute through Daily trends agree. Waiting for Strong (67.5%) or A+ Sniper (73.1%) setups dramatically improves historical win rates.',
  },
  {
    step: 'Step 3',
    title: 'Size Safely Before You Trade',
    desc: 'Use the suggested Stop-Loss and the Position Calculator tab so a single losing trade never costs more than 0.5%–1.0% of your account.',
  },
];

const SECTIONS = [
  {
    title: '01 · Market Behavior Detection (Hurst Exponent & OU Half-Life)',
    citation: 'Chan (2013) · Lo & MacKinlay (1988)',
    body: 'Chasing breakouts in a choppy market—or fading dips in a runaway trend—is the #1 mistake retail day traders make. QuantPulse measures the rolling Hurst Exponent (H) and Ornstein-Uhlenbeck bounce speed to automatically shift weight toward trend-following when H > 0.54 and toward dip-buying / mean-reversion when H < 0.46.',
  },
  {
    title: '02 · Institutional Average Price (VWAP) & Kalman Fair Value',
    citation: 'Kalman (1960) State-Space Tracking',
    body: 'Tracks today’s session Volume-Weighted Average Price (VWAP)—the benchmark institutions use to judge fair execution—alongside a 2-state recursive Kalman Filter that separates true price velocity from 1-minute market noise.',
  },
  {
    title: '03 · Opening Range Breakouts & Time-of-Day Volume Pace',
    citation: 'Zarattini, Barbon & Aziz (2024)',
    body: 'Compares live volume against the exact same minute of prior trading sessions (RVOL) while tracking 5-minute and 15-minute Opening Range highs and lows so weak, low-volume fakeouts are filtered out.',
  },
  {
    title: '04 · Smart-Money Buy/Sell Pressure (BVC & VPIN)',
    citation: 'Easley, López de Prado & O’Hara (2012)',
    body: 'Splits every volume bar into buyer-driven vs. seller-driven activity using closed-form Student-t(4) Bulk Volume Classification, surfacing hidden accumulation, distribution, and large one-sided order imbalances (VPIN).',
  },
  {
    title: '05 · 9.45M-Bar 6-Timeframe 9-Model Walk-Forward AI Ensemble',
    citation: 'CatBoost · Extra-Trees · Gated FM · Baum-Welch HMM · AFML',
    body: 'Trained across 9,450,216 real historical OHLCV bars (407 feeds spanning stocks, all 11 sector ETFs, VIX, Treasury yields, credit spreads, USD, commodities, and crypto) across 6 timeframes (2m, 5m, 15m, 30m, 1h, and 25-year Daily). Nine distinct model families vote together and pass through a strict Stage-2 Meta-Filter tested with zero lookahead leakage.',
  },
  {
    title: '06 · Triple-Barrier Backtesting & Half-Kelly Position Sizing',
    citation: 'López de Prado (2018) · Yang & Zhang (2000)',
    body: 'Simulates trades bar-by-bar with realistic trading friction and sizes every position using the safest minimum of Half-Kelly optimal growth, Yang-Zhang daily volatility targeting, and your personal stop-loss budget.',
  },
];

export const MethodologyModal: React.FC<MethodologyModalProps> = ({ open, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-xs p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="How QuantPulse Works"
        className="qp-card max-w-3xl w-full max-h-[86vh] flex flex-col overflow-hidden shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-[var(--border-subtle)] bg-[var(--bg-inset)] flex items-center justify-between gap-4">
          <div>
            <h2 className="text-[18px] font-bold text-[var(--text-primary)] tracking-[-0.01em]">
              How QuantPulse Works
            </h2>
            <p className="text-[13px] text-[var(--text-secondary)]">
              Simple 3-step trading workflow backed by institutional quantitative research
            </p>
          </div>
          <button
            type="button"
            aria-label="Close guide"
            onClick={onClose}
            className="p-2 rounded-xl hover:bg-[var(--bg-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-6 overflow-y-auto flex flex-col gap-6">
          {/* Quick-Start 3-Step Guide for Everyday Traders */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
            {QUICK_STEPS.map((qs) => (
              <div key={qs.step} className="qp-subcard p-4 flex flex-col gap-1.5">
                <span className="text-[11px] font-mono font-bold uppercase tracking-[0.05em] text-[var(--accent)]">
                  {qs.step}
                </span>
                <h3 className="text-[14px] font-bold text-[var(--text-primary)]">
                  {qs.title}
                </h3>
                <p className="text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
                  {qs.desc}
                </p>
              </div>
            ))}
          </div>

          {/* Under the Hood Quantitative Architecture */}
          <div className="flex flex-col gap-3">
            <h3 className="text-[13px] font-bold uppercase tracking-[0.05em] text-[var(--text-muted)]">
              Under the Hood — Research Methodology
            </h3>
            <div className="divide-y divide-[var(--border-subtle)] border border-[var(--border-subtle)] rounded-2xl bg-[var(--bg-inset)] overflow-hidden">
              {SECTIONS.map((sec) => (
                <div key={sec.title} className="px-5 py-4 flex flex-col gap-1">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h4 className="text-[13.5px] font-bold text-[var(--text-primary)]">
                      {sec.title}
                    </h4>
                    <span className="text-[11px] font-mono text-[var(--text-muted)]">
                      {sec.citation}
                    </span>
                  </div>
                  <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed mt-0.5">
                    {sec.body}
                  </p>
                </div>
              ))}
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[var(--warn-soft)] border border-[var(--warn-border)] text-[12px] text-[var(--text-secondary)] leading-relaxed">
            <strong className="text-[var(--warn-text)] font-semibold">
              Important Risk Note:
            </strong>{' '}
            QuantPulse is an educational quantitative research and decision-support tool, not personalized financial advice. Day trading carries real risk of loss—always use stop-losses and never trade with money you cannot afford to lose.
          </div>
        </div>
      </div>
    </div>
  );
};
