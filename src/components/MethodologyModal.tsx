'use client';

import React from 'react';
import { X } from 'lucide-react';

interface MethodologyModalProps {
  open: boolean;
  onClose: () => void;
}

const SECTIONS = [
  {
    title: '01 · Regime Classification: Hurst Exponent, Variance Ratio & OU Half-Life',
    citation: 'Chan (2013), Lo & MacKinlay (1988)',
    body: 'Applying mean-reversion entries during directional breakouts (or momentum entries during chop) degrades intraday expectancy. QuantPulse estimates the rolling Hurst Exponent (H) via multi-lag log-variance scaling alongside the heteroskedasticity-robust Lo-MacKinlay Variance Ratio VR(5) and Ornstein-Uhlenbeck half-life (-ln 2 / λ). When H > 0.54, factor weights rotate toward breakout and trend persistence; when H < 0.46, weights shift toward mean-reversion fades; near H ≈ 0.50, composite amplitude is dampened by 22%.',
  },
  {
    title: '02 · Session VWAP Bands & 2-State Recursive Kalman Filter',
    citation: 'Kalman (1960) State-Space Fair-Value Tracking',
    body: 'Tracks session-anchored Volume-Weighted Average Price (VWAP) with volume-weighted ±1σ and ±2σ dispersion bands alongside a 2-state linear Kalman Filter estimating unobserved equilibrium price (μ_t) and instantaneous drift velocity (v_t) under adaptive measurement noise (R_t).',
  },
  {
    title: '03 · Opening Range Breakout (ORB) & Time-of-Day Relative Volume',
    citation: 'Zarattini, Barbon & Aziz (2024)',
    body: 'Measures 5-minute and 15-minute Regular Trading Hours Opening Ranges (ORH/ORL) paired with exact Time-of-Day Relative Volume (RVOL), comparing cumulative session volume against identical elapsed minutes across prior sessions so low-participation breakouts are penalized.',
  },
  {
    title: '04 · Bulk Volume Classification (BVC), Order Flow Imbalance & VPIN',
    citation: 'Easley, López de Prado & O’Hara (2012)',
    body: 'Classifies bar volume into buyer-initiated vs seller-initiated flow using the closed-form Student-t(ν=4) CDF over volatility-standardized price changes, feeding rolling Order Flow Imbalance (OFI), Cumulative Volume Delta (CVD) divergence, and equal-volume-bucketed VPIN flow toxicity.',
  },
  {
    title: '05 · Auction Volume Profile & Formulaic Microstructure Alphas',
    citation: 'Auction Market Theory · Kakushadze (2015)',
    body: 'Constructs a 34-bin Volume-at-Price profile locating Point of Control (POC) and 70% Value Area (VAH/VAL), paired with intraday adaptations of WorldQuant formulaic alphas and Bollinger-inside-Keltner volatility compression.',
  },
  {
    title: '06 · 9.45M-Bar 6-Horizon 64-Feature 9-Learner Purged Walk-Forward Ensemble',
    citation: 'Baum-Welch HMM · Prokhorenkova et al. (CatBoost) · Geurts et al. (Extra-Trees) · Rendle (FM) · López de Prado (AFML)',
    body: 'Trained across 9,450,216 historical OHLCV bars spanning 407 feeds (equities, all 11 GICS sector ETFs, VIX, 10Y Treasury yields, HYG/TLT credit spreads, USD UUP, commodities, and crypto) over 6 horizons (2m, 5m, 15m, 30m, 60m 2Y, and 1D 25Y). Combines 64 causal features across 9 orthogonal learners — Elastic-Net Logistic, Histogram GBDT, CatBoost Depth-4 Oblivious Trees, Extra-Trees, Anti-Symmetric Gated Factorization Machine, Residual Neural MLP, 3-Regime Soft-Gated MoE, 18-dim Temporal Net, and Dual Asymmetric GBDT — gated by a 2-Fold Cross-Fitted 26-Feature 4-Model Stage-2 Meta-Ensemble under global synchronized wall-clock purged cutoffs (0.000s cross-fold overlap, TP 1.75x ≥ SL 1.65x ATR, 2 bps friction).',
  },
  {
    title: '07 · Residual Statistical Arbitrage & Technical Structure',
    citation: 'Avellaneda & Lee (2010) · Crabel · Connors · Gao et al. (2018) · Carver',
    body: 'Isolates idiosyncratic SPY-beta-adjusted Ornstein-Uhlenbeck s-scores and Kyle’s λ market-impact estimates alongside NR4/NR7 range compression, ConnorsRSI, 20-day ADR% & VCP tightness, ADX pullback continuation, and first-30-minute intraday momentum.',
  },
  {
    title: '08 · Triple-Barrier Backtesting & Half-Kelly / Yang-Zhang Sizing',
    citation: 'López de Prado (2018) · Yang & Zhang (2000)',
    body: 'Evaluates signals causally bar-by-bar under Triple-Barrier exits and sizes positions via the conservative minimum of Bayesian-shrunk Half-Kelly, Yang-Zhang drift-independent volatility targeting, and Fixed-R ATR stop-loss budgeting.',
  },
];

export const MethodologyModal: React.FC<MethodologyModalProps> = ({ open, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="QuantPulse Quantitative Methodology"
        className="bg-[#111317] border border-[#262B36] rounded-[6px] max-w-3xl w-full max-h-[85vh] flex flex-col overflow-hidden shadow-[0_24px_64px_rgba(0,0,0,0.75)]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-3.5 border-b border-[#1E222A] flex items-center justify-between bg-[#0E1013]">
          <div>
            <h2 className="text-[15px] font-semibold text-[#F5F6F8] tracking-[-0.01em]">
              Quantitative Methodology & Model Architecture
            </h2>
            <p className="text-xs text-[#7D8592]">
              Deterministic, strictly causal intraday signal generation, meta-labeling & risk sizing
            </p>
          </div>
          <button
            type="button"
            aria-label="Close methodology dialog"
            onClick={onClose}
            className="p-1.5 rounded-[4px] hover:bg-[#1C2029] text-[#7D8592] hover:text-[#F5F6F8] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="divide-y divide-[#1A1D24] overflow-y-auto">
          {SECTIONS.map((sec) => (
            <div key={sec.title} className="px-5 py-4 flex flex-col gap-1">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-[13px] font-semibold text-[#ECEEF2]">{sec.title}</h3>
                <span className="text-[11px] font-mono text-[#6D7582]">{sec.citation}</span>
              </div>
              <p className="text-[12.5px] text-[#949BA6] leading-relaxed mt-1">{sec.body}</p>
            </div>
          ))}

          <div className="px-5 py-3.5 bg-[#0D0F12] text-[11.5px] text-[#7D8592] leading-relaxed">
            <strong className="text-[#B5BCC7] font-medium">Risk Disclosure:</strong> QuantPulse is a quantitative research and educational decision-support terminal. Intraday trading carries substantial risk of capital loss, spread/slippage friction, and execution latency. Out-of-sample walk-forward results do not guarantee future performance and do not constitute investment advice.
          </div>
        </div>
      </div>
    </div>
  );
};
