# QuantPulse — Institutional Quantitative Day Trading & Multi-Horizon ML Terminal

QuantPulse is a real-time quantitative equity, ETF, and crypto analysis terminal built with **Next.js 15**, **TypeScript**, **Tailwind CSS v4**, and **TradingView Lightweight Charts v5**. It synthesizes institutional microstructure, statistical arbitrage, hidden Markov regime detection, and multi-horizon purged walk-forward machine learning into real-time **STRONG BUY / BUY / HOLD / SELL / STRONG SELL** signals with Triple-Barrier backtesting and Half-Kelly / Yang-Zhang risk sizing.

## Core Quantitative Architecture

1. **10-Factor Regime-Adaptive Alpha Engine**
   - **Session VWAP Z-Score & Institutional $\pm 1\sigma / \pm 2\sigma$ Bands**
   - **2-State Recursive Linear Kalman Filter** (unobserved fair-value level & instantaneous velocity)
   - **Zarattini, Barbon & Aziz (2024) Opening Range Breakout (5m/15m ORB)** with exact Time-of-Day Relative Volume (`RVOL`)
   - **Easley, López de Prado & O'Hara (2012) Bulk Volume Classification (BVC)** using exact closed-form Student-$t(\nu=4)$ CDF, Order Flow Imbalance (`OFI`), Cumulative Volume Delta (`CVD`), and `VPIN` flow toxicity
   - **34-Bin Auction Market Volume Profile** (`POC`, `VAH`, `VAL` 70% Value Area)
   - **Avellaneda & Lee (2010 PDT Partners) Sector-ETF & SPY Statistical Arbitrage `s-Score`** & **Kyle's Lambda ($\lambda$)** liquidity impact
   - **WorldQuant / Kakushadze Formulaic Alphas** & **Carter/Raschke TTM Volatility Squeeze**
   - **Elite Quantitative Trader Playbooks**: ConnorsRSI (`CRSI`), Toby Crabel `NR4/NR7` & 10-day Stretch, Qullamaggie 20d `ADR%` & Episodic Pivots, Mark Minervini `VCP` tightness, Linda Raschke Holy Grail, Gao-Han-Li-Zhou (2018) First-30m Intraday Momentum, and Paul Tudor Jones Liquidity Sweep Traps

2. **Multi-Million-Bar Purged Walk-Forward ML & Mixture-of-Experts Stack**
   - Trained across **3.99 Million historical OHLCV bars** (~290 tickers across all 11 GICS Sector ETFs, `^VIX`, `^TNX`, `HYG`, `TLT`, `UUP`, equities, and crypto over `5m`, `15m`, `60m` 2-year, and `1D` 10-year horizons)
   - **Strict Zero-Leakage Protocol**: Chronological `50% Train / 25% Validation / 25% Locked Held-Out Test` splits with 24-bar purge/embargo gaps, AFML Ch. 4 Average Uniqueness sample weighting, and realistic `2 bps` round-trip execution friction
   - **6-Learner Ensemble**: Sign-Symmetric Elastic-Net Logistic Regression, Platt-Calibrated LightGBM-Binned Depth-3 Histogram GBDT, Anti-Symmetric 2-Layer Residual Neural MLP, Macro-Aware 3-Regime Soft-Gated Mixture-of-Experts (`TRENDING`, `MEAN_REVERTING`, `HIGH_VOL_STRESS`), 18-dim Causal Multi-Scale Temporal Trajectory Net, and Dual Asymmetric Long/Short-Hunter GBDT with PAVA Isotonic Calibration
   - **Renaissance Log-Space Baum-Welch 3-State Multivariate Gaussian HMM** + **Stage-2 López de Prado Meta-Labeling** + **Robert Carver Log-Odds Forecast Diversification Multiplier (`FDM`)**

3. **Causal Triple-Barrier Backtester & Risk Sizing**
   - Causal bar-by-bar Triple-Barrier simulation (`Take-Profit`, `Stop-Loss`, `Vertical Time Stop`, mandatory `EOD` close)
   - Intersects **Bayesian-Shrunk Half-Kelly**, **Yang-Zhang (2000) Gap-Aware Volatility Targeting**, and **Fixed-R ATR Risk Budgeting**

## Quick Start

```bash
npm install
npm run dev
```

Open `http://localhost:3000` in your browser. Zero paid API keys are required.

## Research & Verification Scripts

```bash
# TypeScript verification & end-to-end quantitative unit tests
npm run typecheck
npm run test:quant

# Download ~3.99M historical bars across 290 institutional feeds (5m, 15m, 60m, 1D)
npm run download:datasets

# Run 40-feature Information Coefficient (IC) discovery audit (strict earliest 50% train split)
npm run research:ic

# Run full 3.99M-bar 4-horizon 6-learner purged walk-forward tournament & bundle generation
npm run research:gen2
```
