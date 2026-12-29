'use client';

import React from 'react';
import { BookOpen, X } from 'lucide-react';

interface MethodologyModalProps {
  open: boolean;
  onClose: () => void;
}

const SECTIONS = [
  {
    title: '1. Regime Detection: Hurst Exponent, Variance Ratio & OU Half-Life',
    citation: 'Ernie Chan ("Algorithmic Trading"), Lo & MacKinlay (1988)',
    body: 'Deploying a mean-reversion strategy during a strong breakout (or vice versa) destroys intraday P&L. QuantPulse first estimates the rolling Hurst Exponent (H) via multi-lag log-variance scaling & rescaled range (R/S) alongside the heteroskedasticity-robust Lo-MacKinlay Variance Ratio VR(5) and Ornstein-Uhlenbeck half-life (-ln(2)/λ). When H > 0.54, weights shift dynamically to Trending/Breakout alphas; when H < 0.46, weights shift to Mean-Reversion fades; near H ≈ 0.50 (Random Walk), composite signal strength is dampened by 22% to stay flat in chop.',
  },
  {
    title: '2. Session VWAP Z-Score & 2-State Recursive Kalman Filter',
    citation: 'Institutional Execution Benchmark + Kalman (1960) State-Space Tracking',
    body: 'Computes session-anchored Volume-Weighted Average Price (VWAP) with volume-weighted ±1σ and ±2σ standard deviation bands, paired with a 2-state linear Kalman Filter tracking both unobserved fair-value level (μ_t) and instantaneous drift velocity (v_t) with adaptive rolling measurement variance (R_t). Unlike lagging moving averages, the Kalman innovation Z-score tracks drifting intraday equilibria in real time.',
  },
  {
    title: '3. Opening Range Breakout (ORB) + Time-of-Day Relative Volume (RVOL)',
    citation: 'Zarattini, Barbon & Aziz (2024 SSRN) — "A Profitable Day Trading Strategy For The U.S. Equity Market"',
    body: 'Extracts the exact 5-minute and 15-minute Regular Trading Hours Opening Range (ORH/ORL) and computes true Time-of-Day RVOL by comparing today’s elapsed cumulative volume (and opening 5-minute volume) against the exact same elapsed minutes across prior trading sessions. Breakouts with RVOL < 1.0 are systematically down-weighted to avoid retail head-fakes.',
  },
  {
    title: '4. Bulk Volume Classification (BVC), Order Flow Imbalance (OFI) & VPIN',
    citation: 'Easley, López de Prado & O’Hara (2012) — "Flow Toxicity and Liquidity in a High-Frequency World"',
    body: 'Probabilistically classifies bar volume into buyer-initiated (V_b) vs seller-initiated (V_s) flow using the exact closed-form fat-tailed Student-t(df=4) CDF applied to volatility-standardized price changes. Aggregates signed delta into rolling OFI (10b & 30b), Cumulative Volume Delta (CVD) divergence detection, and equal-volume-bucketed VPIN [0,1] to warn of toxic informed flow.',
  },
  {
    title: '5. Auction Market Volume Profile & Kakushadze Formulaic Alphas',
    citation: 'Auction Market Theory (70% Value Area) + Zura Kakushadze (2015) "101 Formulaic Alphas"',
    body: 'Constructs a 34-bin intraday Volume-at-Price histogram to locate the Point of Control (POC) and 70% Value Area (VAH/VAL), plus intraday adaptations of Kakushadze WorldQuant alphas (#101 candle efficiency, #2 volume-return rank correlation, #42 delay-0 VWAP compression) and TTM Volatility Squeeze detection (Bollinger Bands compressed inside Keltner Channels).',
  },
  {
    title: '6. Causal Triple-Barrier Validation, Half-Kelly & Yang-Zhang Risk Engine',
    citation: 'Marcos López de Prado ("Advances in Financial Machine Learning") + Yang & Zhang (2000)',
    body: 'Validates live signals causally bar-by-bar using Triple-Barrier exits (+2.0x ATR Take-Profit, -1.3x ATR Stop-Loss, 24-bar Vertical Time Expiry, 2 bps friction) with zero lookahead bias. Position sizing intersects three institutional constraints: Bayesian-shrunk Half-Kelly (0.5 f*), Yang-Zhang gap-aware drift-independent Volatility Targeting (σ_target / σ_YZ), and Fixed-R ATR Stop-Loss risk budgeting.',
  },
  {
    title: '7. 3.99-Million-Bar 4-Horizon 6-Learner Mixture-of-Experts, Temporal Trajectory Net & Stage-2 Meta-Labeling',
    citation: 'Jim Simons / Leonard Baum (HMM) • Marcos López de Prado (AFML Ch. 3, 4, 5 & 7) • Patton & Sheppard (2015) • Amihud (2002) • Robert Carver (Log-Odds FDM)',
    body: 'Trained across 3,989,033 real historical OHLCV bars spanning ~290 institutional feeds (liquid US equities, crypto, all 11 GICS Sector ETFs, CBOE VIX, 10Y Treasury Yield ^TNX, HYG/TLT credit spreads, and USD UUP) over four time horizons (1.35M 5m 60d bars, 452k 15m 60d swing bars, 1.49M 60m 2-year bars, and 697k 1D 10-year bars) across 40 strictly causal features including Fractional Differentiation (d=0.40), Good/Bad Realized Semivariance Asymmetry, Amihud Liquidity-Vacuum Fade, Prior-Day High/Low Liquidity Pools, HKS Same-Slot Periodicity, and Cross-Asset Macro Impulses. Combines 6 diverse learners (Sign-Symmetric Elastic-Net Logistic with Macro L2 Shrinkage, Cross-Entropy Platt-Calibrated Depth-3 Histogram GBDT, Anti-Symmetric 2-Layer Residual Neural MLP, Macro-Aware 3-Regime Soft-Gated Mixture-of-Experts, 18-dim Causal Multi-Scale Temporal Trajectory Net, and Dual Asymmetric Long/Short-Hunter GBDT with PAVA Isotonic Calibration) gated by a 12-feature Stage-2 López de Prado Meta-Labeler and fused across all 4 horizons via Robert Carver Log-Odds FDM under strict 50% Train / 25% Validation / 25% Locked Held-Out Test splits with 24-bar purge/embargo gaps.',
  },
  {
    title: '8. PDT Partners StatArb s-Score, Kyle’s λ & Legendary Trader Playbooks',
    citation: 'Avellaneda & Lee (2010 PDT) • Toby Crabel ($10B) • Larry Connors • Qullamaggie ($100M+) • Linda Raschke • Gao et al. (2018 JFE) • Robert Carver (AHL)',
    body: 'Strips out broad-market SPY beta to isolate pure idiosyncratic residual alpha (Avellaneda-Lee Ornstein-Uhlenbeck s-score) alongside Kyle’s Lambda liquidity impact, Toby Crabel NR4/NR7 volatility contraction & 10-day Stretch triggers, exact ConnorsRSI (CRSI), Qullamaggie 20-day ADR% & Episodic Pivots, Mark Minervini VCP tightness, Linda Raschke Holy Grail ADX+20EMA pullbacks, Gao-Han-Li-Zhou First-30m Intraday Momentum, Paul Tudor Jones failed-breakout liquidity traps, and Robert Carver ±20 forecast capping with Forecast Diversification Multiplier (FDM).',
  },
];

export const MethodologyModal: React.FC<MethodologyModalProps> = ({ open, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="QuantPulse Quantitative Methodology"
        className="qp-panel rounded-2xl max-w-3xl w-full max-h-[85vh] flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between bg-[#0B0F17]">
          <div className="flex items-center gap-2.5">
            <BookOpen className="w-5 h-5 text-cyan-400" />
            <div>
              <h2 className="text-base font-bold text-white">
                QuantPulse Quantitative Methodology & Academic Architecture
              </h2>
              <p className="text-xs text-slate-400">
                100% deterministic, transparent, peer-reviewed intraday alpha & risk pipeline
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close methodology modal"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex flex-col gap-4">
          {SECTIONS.map((sec) => (
            <div
              key={sec.title}
              className="rounded-xl bg-[#070A10] border border-slate-800/80 p-4 flex flex-col gap-1.5"
            >
              <h3 className="text-sm font-semibold text-cyan-300">{sec.title}</h3>
              <div className="text-[11px] font-mono text-slate-400">{sec.citation}</div>
              <p className="text-xs text-slate-300 leading-relaxed mt-1">{sec.body}</p>
            </div>
          ))}

          <div className="rounded-xl bg-amber-500/8 border border-amber-500/25 p-3.5 text-xs text-amber-200/90 leading-relaxed">
            <strong>Research & Risk Disclosure:</strong> QuantPulse is an institutional-style quantitative analytics and decision-support platform designed for research and educational use. Intraday trading involves substantial risk of capital loss, slippage, and execution latency. Past or simulated Triple-Barrier performance does not guarantee future results. This tool does not constitute personalized investment advice.
          </div>
        </div>
      </div>
    </div>
  );
};
