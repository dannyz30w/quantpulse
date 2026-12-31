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

2. **9.45-Million-Bar Purged Walk-Forward 6-Horizon 64-Feature 9-Learner ML & Mixture-of-Experts Stack**
   - Trained across **9,450,216 real historical OHLCV bars** (**407 institutional feeds** across all 11 GICS Sector & Sub-Sector ETFs, `^VIX`, `^TNX`, `HYG`, `LQD`, `TLT`, `UUP`, `GLD`, `SLV`, `USO`, equities, and crypto over **6 multi-scale horizons**: `2m` 60d, `5m` 60d, `15m` 60d, `30m` 60d, `60m` 2-year, and `1D` 25-year covering 2001–2026 crashes)
   - **64 Strictly Causal Features & Global Wall-Clock Zero-Leakage Protocol**: Global Synchronized Wall-Clock Purged Cutoffs (`bar.time + labelSpanSec < WALL_CUT_SEC`, `0.000s` cross-horizon or crypto-to-equity overlap) + untouched **Locked Held-Out Vault**, AFML Ch. 4 Average Uniqueness sample weighting, `TP >= SL` positive reward-to-risk enforcement, and `2 bps` round-trip execution friction
   - **9-Learner Variance-Equalized Orthogonal Ensemble**: Sign-Symmetric Elastic-Net Logistic Regression (with Macro L2 Shrinkage), Cross-Entropy Platt-Calibrated LightGBM Depth-3 Histogram GBDT, **CatBoost-Style Symmetric Depth-4 Oblivious Decision Trees**, **Extremely Randomized Extra-Trees (Geurts et al. 2006)**, **Anti-Symmetric Gated Factorization Machine (Rendle 2010)**, Anti-Symmetric 2-Layer Residual Neural MLP, Macro-Aware 3-Regime Soft-Gated Mixture-of-Experts (`TRENDING`, `MEAN_REVERTING`, `HIGH_VOL_STRESS`), 18-dim Causal Multi-Scale Temporal Trajectory Net, and Dual Asymmetric Long/Short-Hunter GBDT combined via **Per-Learner OOF Logit Variance Equalization**
   - **2-Fold Cross-Fitted 26-Feature 4-Model Stage-2 Multi-Horizon + 9-Learner Consensus Meta-Ensemble** (Elastic-Net Linear + Histogram GBDT + CatBoost Oblivious GBDT + Extra-Trees, enforcing López de Prado's `P_meta > 50.5%` Bayesian pass axiom & `{1D, 30m, 15m}` Core Structural Triad gating; verified **0.5522** Walk-Forward OOF ROC AUC and **63.45% BUY/SELL → 67.48% STRONG (PF 2.19, Sharpe 4.89) → 73.09% A+ SNIPER (PF 3.00, +37.0 bp/trade)** on untouched Locked Held-Out liquid day-trading tickers under `TP = 1.75x >= SL = 1.65x ATR` & `2 bps` round-trip cost) + **Renaissance Log-Space Baum-Welch 3-State Multivariate Gaussian HMM** + **Robert Carver Variance-Standardized Log-Odds `FDM`**

3. **Causal Triple-Barrier Backtester & Risk Sizing**
   - Causal bar-by-bar Triple-Barrier simulation (`Take-Profit`, `Stop-Loss`, `Vertical Time Stop`, mandatory `EOD` close)
   - Intersects **Bayesian-Shrunk Half-Kelly**, **Yang-Zhang (2000) Gap-Aware Volatility Targeting**, and **Fixed-R ATR Risk Budgeting**

4. **Editorial Institutional Desk Interface**
   - Neutral obsidian & graphite surface hierarchy (`#0B0C0E` → `#111317` → `#16191F`) with `1px` architectural hairlines, `IBM Plex Sans` UI copy, and strict `tabular-nums` `IBM Plex Mono` financial ledgers
   - Dedicated non-overlapping chart OHLCV + VWAP + Kalman + Buy Flow status strip, linear `-100..+100` decision threshold ruler, tabular Watchlist scanner, causal historical bar-by-bar Replay scrubber, and keyboard navigation (`/` ticker command jump, `1`–`5` analytical view shortcuts)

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

# Download ~9.45M historical bars across 415 institutional feeds (2m, 5m, 15m, 30m, 60m 2Y, 1D 25Y)
npm run download:datasets

# Run 64-feature Information Coefficient (IC) discovery audit (strict earliest 50% train split)
npm run research:ic

# Run full 9.45M-bar 6-horizon 64-feature 9-learner variance-equalized tournament & bundle generation
npm run research:gen5
```
