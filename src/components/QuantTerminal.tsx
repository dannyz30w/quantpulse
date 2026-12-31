'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Bell,
  BellOff,
  BookOpen,
  History,
  Moon,
  Pause,
  Play,
  Search,
  Sun,
  X,
} from 'lucide-react';
import { BacktestPanel } from '@/components/BacktestPanel';
import { FactorMatrix } from '@/components/FactorMatrix';
import { MethodologyModal } from '@/components/MethodologyModal';
import { MLPatternLab } from '@/components/MLPatternLab';
import { QuantChart } from '@/components/QuantChart';
import { RegimeLab } from '@/components/RegimeLab';
import { RiskCalculator } from '@/components/RiskCalculator';
import { SignalHero } from '@/components/SignalHero';
import { WatchlistScanner } from '@/components/WatchlistScanner';
import { formatDateTimeET, formatPrice } from '@/lib/format';
import { runReplayAnalysis } from '@/lib/quantEngine';
import type {
  QuantAnalysisResult,
  ScannerQuoteItem,
  SignalVerdict,
  TickerSearchResult,
  Timeframe,
} from '@/lib/types';

const DEFAULT_WATCHLIST = [
  'NVDA',
  'TSLA',
  'AAPL',
  'AMD',
  'SPY',
  'QQQ',
  'META',
  'MSFT',
  'PLTR',
  'BTC-USD',
];

const QUICK_TICKERS = ['NVDA', 'AAPL', 'TSLA', 'SPY', 'PLTR', 'AMD', 'META', 'BTC-USD'];

export type ThemeMode = 'dark' | 'light';
type AnalyticsTab = 'factors' | 'ml' | 'regime' | 'backtest' | 'risk';

interface SignalToast {
  id: number;
  symbol: string;
  from: SignalVerdict;
  to: SignalVerdict;
  score: number;
  price: number;
  time: string;
}

function playSubtleChime(isBullish: boolean) {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(isBullish ? 640 : 410, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(
      isBullish ? 840 : 300,
      ctx.currentTime + 0.14
    );
    gain.gain.setValueAtTime(0.05, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.22);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.24);
  } catch {
    // Audio unavailable or blocked
  }
}

export const QuantTerminal: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>('dark');
  const [symbol, setSymbol] = useState<string>('NVDA');
  const [timeframe, setTimeframe] = useState<Timeframe>('1m');
  const [liveAnalysis, setLiveAnalysis] = useState<QuantAnalysisResult | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Stream health
  const [streamStatus, setStreamStatus] = useState<'connecting' | 'live' | 'error'>(
    'connecting'
  );
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(false);
  const [toasts, setToasts] = useState<SignalToast[]>([]);
  const prevVerdictRef = useRef<{ symbol: string; verdict: SignalVerdict } | null>(null);

  // Search autocomplete state
  const [searchInput, setSearchInput] = useState<string>('');
  const [searchResults, setSearchResults] = useState<TickerSearchResult[]>([]);
  const [searchOpen, setSearchOpen] = useState<boolean>(false);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const searchContainerRef = useRef<HTMLDivElement>(null);
  const notebookRef = useRef<HTMLElement>(null);

  // Watchlist & Scanner
  const [watchlist, setWatchlist] = useState<string[]>(DEFAULT_WATCHLIST);
  const [scannerItems, setScannerItems] = useState<ScannerQuoteItem[]>([]);
  const [scannerLoading, setScannerLoading] = useState<boolean>(true);

  // Analytics tab + Methodology modal
  const [activeTab, setActiveTab] = useState<AnalyticsTab>('factors');
  const [methodologyOpen, setMethodologyOpen] = useState<boolean>(false);

  // User Portfolio Risk Parameters (persisted)
  const [accountEquity, setAccountEquity] = useState<number>(25000);
  const [maxRiskPct, setMaxRiskPct] = useState<number>(1.0);

  // Interactive Session Replay State
  const [replayMode, setReplayMode] = useState<boolean>(false);
  const [replayPlaying, setReplayPlaying] = useState<boolean>(false);
  const [replaySpeed, setReplaySpeed] = useState<number>(2);
  const [replayCursor, setReplayCursor] = useState<number>(60);

  useEffect(() => {
    try {
      const savedTheme = localStorage.getItem('qp_theme_v1');
      if (savedTheme === 'light' || savedTheme === 'dark') {
        setTheme(savedTheme);
        document.documentElement.setAttribute('data-theme', savedTheme);
      } else {
        document.documentElement.setAttribute('data-theme', 'dark');
      }
      const savedWl = localStorage.getItem('qp_watchlist_v1');
      if (savedWl) {
        const parsed = JSON.parse(savedWl);
        if (Array.isArray(parsed) && parsed.length > 0) setWatchlist(parsed);
      }
      const savedEq = localStorage.getItem('qp_equity_v1');
      if (savedEq && Number(savedEq) >= 500) setAccountEquity(Number(savedEq));
      const savedRisk = localStorage.getItem('qp_risk_v1');
      if (savedRisk && Number(savedRisk) >= 0.1) setMaxRiskPct(Number(savedRisk));
    } catch {
      // ignore storage errors
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next: ThemeMode = prev === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try {
        localStorage.setItem('qp_theme_v1', next);
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  const persistEquity = useCallback((val: number) => {
    setAccountEquity(val);
    try {
      localStorage.setItem('qp_equity_v1', String(val));
    } catch {
      // ignore
    }
  }, []);

  const persistRiskPct = useCallback((val: number) => {
    setMaxRiskPct(val);
    try {
      localStorage.setItem('qp_risk_v1', String(val));
    } catch {
      // ignore
    }
  }, []);

  const jumpToTab = useCallback((tab: AnalyticsTab) => {
    setActiveTab(tab);
    setTimeout(() => {
      notebookRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 40);
  }, []);

  // Keyboard shortcuts: "/" focuses search, "1"-"5" switches tabs, Escape closes overlays
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = document.activeElement?.tagName;
      const inField = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
      if (e.key === '/' && !inField) {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (!inField && !e.metaKey && !e.ctrlKey && !e.altKey) {
        if (e.key === '1') setActiveTab('factors');
        else if (e.key === '2') setActiveTab('ml');
        else if (e.key === '3') setActiveTab('regime');
        else if (e.key === '4') setActiveTab('backtest');
        else if (e.key === '5') setActiveTab('risk');
      }
      if (e.key === 'Escape') {
        setSearchOpen(false);
        setMethodologyOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      if (
        searchContainerRef.current &&
        !searchContainerRef.current.contains(e.target as Node)
      ) {
        setSearchOpen(false);
      }
    };
    document.addEventListener('mousedown', onClick);
    return () => document.removeEventListener('mousedown', onClick);
  }, []);

  useEffect(() => {
    const q = searchInput.trim();
    if (!q) {
      setSearchResults([]);
      return;
    }
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
        if (!res.ok) return;
        const data = (await res.json()) as { results: TickerSearchResult[] };
        setSearchResults(data.results || []);
      } catch {
        // ignore transient search errors
      }
    }, 180);
    return () => clearTimeout(timer);
  }, [searchInput]);

  useEffect(() => {
    setLoading(true);
    setError(null);
    setStreamStatus('connecting');
    setReplayMode(false);
    setReplayPlaying(false);
    setToasts([]);

    const es = new EventSource(
      `/api/stream?symbol=${encodeURIComponent(symbol)}&interval=${timeframe}`
    );

    const onAnalysis = (evt: MessageEvent) => {
      try {
        const payload = JSON.parse(evt.data) as {
          analysis: QuantAnalysisResult;
          latencyMs: number;
        };
        const next = payload.analysis;
        setLiveAnalysis(next);
        setLatencyMs(payload.latencyMs);
        setStreamStatus('live');
        setLoading(false);
        setError(null);

        const prev = prevVerdictRef.current;
        if (prev && prev.symbol === next.symbol && prev.verdict !== next.verdict) {
          const toast: SignalToast = {
            id: Date.now(),
            symbol: next.symbol,
            from: prev.verdict,
            to: next.verdict,
            score: next.compositeScore,
            price: next.meta.currentPrice,
            time: new Date().toLocaleTimeString(),
          };
          setToasts((cur) => [toast, ...cur].slice(0, 2));
          setTimeout(() => {
            setToasts((cur) => cur.filter((item) => item.id !== toast.id));
          }, 6000);
          if (soundEnabled) {
            playSubtleChime(next.verdict.includes('BUY'));
          }
        }
        prevVerdictRef.current = { symbol: next.symbol, verdict: next.verdict };
      } catch {
        // ignore malformed packet
      }
    };

    const onStreamError = (evt: MessageEvent) => {
      try {
        const payload = JSON.parse(evt.data) as { message?: string };
        setError(payload.message || `Unable to load market feed for ${symbol}`);
        setLoading(false);
        setStreamStatus('error');
      } catch {
        setStreamStatus('error');
      }
    };

    es.addEventListener('analysis', onAnalysis);
    es.addEventListener('error', (evt) => {
      if (evt instanceof MessageEvent && evt.data) {
        onStreamError(evt);
      } else {
        setStreamStatus('connecting');
      }
    });

    return () => {
      es.close();
    };
  }, [symbol, timeframe, soundEnabled]);

  const fetchScanner = useCallback(async (symbolsToScan: string[]) => {
    if (symbolsToScan.length === 0) return;
    setScannerLoading(true);
    try {
      const res = await fetch(
        `/api/screener?symbols=${encodeURIComponent(symbolsToScan.join(','))}`
      );
      if (!res.ok) return;
      const data = (await res.json()) as { items: ScannerQuoteItem[] };
      setScannerItems(data.items || []);
    } catch {
      // ignore background scan errors
    } finally {
      setScannerLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchScanner(watchlist);
    const interval = setInterval(() => {
      void fetchScanner(watchlist);
    }, 30_000);
    return () => clearInterval(interval);
  }, [watchlist, fetchScanner]);

  useEffect(() => {
    if (!replayMode || !replayPlaying || !liveAnalysis) return;
    const maxLen = liveAnalysis.bars.length;
    const stepMs = Math.max(90, Math.round(900 / replaySpeed));

    const timer = setInterval(() => {
      setReplayCursor((prev) => {
        if (prev >= maxLen) {
          setReplayPlaying(false);
          return maxLen;
        }
        return prev + 1;
      });
    }, stepMs);

    return () => clearInterval(timer);
  }, [replayMode, replayPlaying, replaySpeed, liveAnalysis]);

  const displayedAnalysis = useMemo<QuantAnalysisResult | null>(() => {
    if (!liveAnalysis) return null;
    if (!replayMode) return liveAnalysis;
    return runReplayAnalysis(liveAnalysis, replayCursor);
  }, [liveAnalysis, replayMode, replayCursor]);

  const handleSelectSymbol = useCallback((nextSym: string) => {
    const cleaned = nextSym.trim().toUpperCase();
    if (!cleaned) return;
    setSymbol(cleaned);
    setSearchInput('');
    setSearchOpen(false);
  }, []);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = searchInput.trim().toUpperCase();
    if (!cleaned) return;
    handleSelectSymbol(cleaned);
  };

  const handleAddWatchlist = useCallback((sym: string) => {
    const cleaned = sym.trim().toUpperCase().replace(/[^A-Z0-9.\-^=]/g, '');
    if (!cleaned) return;
    setWatchlist((prev) => {
      if (prev.includes(cleaned)) return prev;
      const next = [cleaned, ...prev].slice(0, 14);
      try {
        localStorage.setItem('qp_watchlist_v1', JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  const handleRemoveWatchlist = useCallback((sym: string) => {
    setWatchlist((prev) => {
      const next = prev.filter((s) => s !== sym);
      try {
        localStorage.setItem('qp_watchlist_v1', JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  const toggleReplayMode = () => {
    if (!liveAnalysis) return;
    if (!replayMode) {
      const startCursor = Math.min(
        Math.max(40, Math.floor(liveAnalysis.bars.length * 0.28)),
        liveAnalysis.bars.length
      );
      setReplayCursor(startCursor);
      setReplayMode(true);
      setReplayPlaying(true);
    } else {
      setReplayMode(false);
      setReplayPlaying(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Inviting, Tactile Top Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-[var(--border-subtle)] bg-[var(--bg-header)] backdrop-blur-md">
        <div className="max-w-[1680px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3 sm:gap-5">
          {/* Brand Wordmark & Live Status */}
          <div className="flex items-center gap-3 shrink-0">
            <div className="w-9 h-9 rounded-xl bg-[var(--bg-elevated)] border border-[var(--border-strong)] flex items-center justify-center shadow-sm">
              <svg
                width="18"
                height="18"
                viewBox="0 0 18 18"
                fill="none"
                aria-hidden="true"
              >
                <rect
                  x="2"
                  y="9"
                  width="3.2"
                  height="7"
                  rx="1.2"
                  fill="var(--text-secondary)"
                />
                <rect
                  x="7.4"
                  y="5.2"
                  width="3.2"
                  height="10.8"
                  rx="1.2"
                  fill="var(--text-primary)"
                />
                <rect
                  x="12.8"
                  y="2"
                  width="3.2"
                  height="14"
                  rx="1.2"
                  fill="var(--up)"
                />
              </svg>
            </div>
            <div className="flex flex-col">
              <div className="flex items-center gap-2">
                <span className="text-[16px] font-bold tracking-[-0.02em] text-[var(--text-primary)]">
                  QuantPulse
                </span>
                <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--text-secondary)]">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      replayMode
                        ? 'bg-[var(--warn)]'
                        : streamStatus === 'live'
                        ? 'bg-[var(--up)] animate-live-dot'
                        : streamStatus === 'error'
                        ? 'bg-[var(--down)]'
                        : 'bg-[var(--text-muted)]'
                    }`}
                  />
                  {replayMode
                    ? 'Replay Mode'
                    : streamStatus === 'live'
                    ? `Live${latencyMs != null ? ` · ${latencyMs}ms` : ''}`
                    : streamStatus === 'error'
                    ? 'Offline'
                    : 'Syncing'}
                </span>
              </div>
              <span className="hidden md:inline text-[11.5px] text-[var(--text-muted)]">
                Real-time quantitative trading assistant
              </span>
            </div>
          </div>

          {/* Friendly Universal Stock & Crypto Search Bar */}
          <div ref={searchContainerRef} className="relative flex-1 max-w-[460px]">
            <form onSubmit={handleSearchSubmit} className="relative flex items-center">
              <Search className="w-4 h-4 text-[var(--text-muted)] absolute left-3.5 pointer-events-none" />
              <input
                ref={searchInputRef}
                type="text"
                value={searchInput}
                onFocus={() => setSearchOpen(true)}
                onChange={(e) => {
                  setSearchInput(e.target.value);
                  setSearchOpen(true);
                }}
                placeholder="Search any stock, ETF, or crypto (NVDA, AAPL, TSLA)..."
                className="w-full h-10 bg-[var(--bg-inset)] hover:bg-[var(--bg-elevated)] focus:bg-[var(--bg-surface)] border border-[var(--border-subtle)] focus:border-[var(--accent)] rounded-xl pl-10 pr-11 text-[13.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none transition-all"
              />
              <kbd className="hidden sm:inline-flex items-center justify-center min-w-[22px] h-[22px] px-1.5 text-[11px] font-mono text-[var(--text-muted)] bg-[var(--bg-elevated)] border border-[var(--border-subtle)] rounded-md absolute right-2.5 pointer-events-none">
                /
              </kbd>
            </form>

            {searchOpen ? (
              <div className="absolute left-0 right-0 mt-2 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-2xl overflow-hidden z-50">
                {searchResults.length > 0 ? (
                  <div className="divide-y divide-[var(--border-subtle)] max-h-[320px] overflow-y-auto">
                    {searchResults.map((res) => (
                      <button
                        key={res.symbol}
                        type="button"
                        onClick={() => handleSelectSymbol(res.symbol)}
                        className="w-full px-4 py-2.5 flex items-center justify-between hover:bg-[var(--bg-hover)] transition-colors text-left cursor-pointer"
                      >
                        <div className="flex items-center gap-3 min-w-0 pr-3">
                          <span className="px-2 py-1 rounded-lg bg-[var(--bg-elevated)] font-mono text-xs font-semibold text-[var(--text-primary)] shrink-0">
                            {res.symbol}
                          </span>
                          <span className="text-[13px] text-[var(--text-secondary)] truncate">
                            {res.name}
                          </span>
                        </div>
                        <span className="font-mono text-[11px] text-[var(--text-muted)] shrink-0">
                          {res.exchange}
                        </span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="p-3.5">
                    <div className="text-[11px] font-semibold text-[var(--text-muted)] px-1 mb-2">
                      Popular Stocks & Crypto
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {QUICK_TICKERS.map((tk) => (
                        <button
                          key={tk}
                          type="button"
                          onClick={() => handleSelectSymbol(tk)}
                          className={`px-3 py-1.5 rounded-lg border font-mono text-[12px] font-medium transition-colors cursor-pointer ${
                            tk === symbol
                              ? 'bg-[var(--accent-soft)] border-[var(--accent-border)] text-[var(--accent)]'
                              : 'bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border-[var(--border-subtle)] text-[var(--text-primary)]'
                          }`}
                        >
                          {tk}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : null}
          </div>

          {/* Right Workspace Controls */}
          <div className="flex items-center gap-2 shrink-0">
            {/* Friendly Timeframe Selector */}
            <div
              className="flex items-center bg-[var(--bg-inset)] border border-[var(--border-subtle)] rounded-xl p-1 text-[12px]"
              role="group"
              aria-label="Chart timeframe"
            >
              {(
                [
                  ['1m', '1m', 'Scalp'],
                  ['5m', '5m', 'Intraday'],
                  ['15m', '15m', 'Swing'],
                ] as const
              ).map(([tf, shortLabel, modeHint]) => {
                const active = timeframe === tf;
                return (
                  <button
                    key={tf}
                    type="button"
                    onClick={() => setTimeframe(tf)}
                    title={`${shortLabel} bars (${modeHint} trading)`}
                    className={`px-2.5 py-1 rounded-lg transition-all cursor-pointer flex items-center gap-1 ${
                      active
                        ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] font-semibold shadow-sm border border-[var(--border-subtle)]'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    <span className="font-mono">{shortLabel}</span>
                    <span className="hidden xl:inline text-[11px] font-normal opacity-80">
                      {modeHint}
                    </span>
                  </button>
                );
              })}
            </div>

            {/* Practice Replay Button */}
            <button
              type="button"
              onClick={toggleReplayMode}
              disabled={!liveAnalysis}
              title="Practice stepping through historical market bars one by one"
              className={`h-9 px-3 rounded-xl text-[12.5px] font-medium border transition-all cursor-pointer inline-flex items-center gap-1.5 disabled:opacity-40 ${
                replayMode
                  ? 'qp-pill-warn font-semibold'
                  : 'bg-[var(--bg-surface)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
              }`}
            >
              <History className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">
                {replayMode ? 'Exit Replay' : 'Replay'}
              </span>
            </button>

            {/* Audio Chime Alert Toggle */}
            <button
              type="button"
              onClick={() => setSoundEnabled((v) => !v)}
              title={
                soundEnabled
                  ? 'Mute signal change chime'
                  : 'Play a gentle chime when a stock flips to Buy or Sell'
              }
              aria-label="Toggle sound alerts"
              className={`h-9 w-9 inline-flex items-center justify-center rounded-xl border transition-colors cursor-pointer ${
                soundEnabled
                  ? 'qp-pill-up'
                  : 'bg-[var(--bg-surface)] border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
              }`}
            >
              {soundEnabled ? (
                <Bell className="w-4 h-4" />
              ) : (
                <BellOff className="w-4 h-4" />
              )}
            </button>

            {/* Light / Dark Theme Toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              className="h-9 w-9 inline-flex items-center justify-center rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors cursor-pointer"
            >
              {theme === 'dark' ? (
                <Sun className="w-4 h-4" />
              ) : (
                <Moon className="w-4 h-4" />
              )}
            </button>

            {/* How It Works Guide */}
            <button
              type="button"
              onClick={() => setMethodologyOpen(true)}
              className="h-9 px-3 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-[12.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer hidden md:inline-flex items-center gap-1.5"
            >
              <BookOpen className="w-3.5 h-3.5" />
              <span>How It Works</span>
            </button>
          </div>
        </div>
      </header>

      {/* Practice Replay Scrubber Bar */}
      {replayMode && liveAnalysis && displayedAnalysis ? (
        <div className="border-b border-[var(--warn-border)] bg-[var(--warn-soft)]">
          <div className="max-w-[1680px] mx-auto px-4 sm:px-6 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2.5">
              <span className="font-semibold text-[var(--warn-text)] text-[12.5px]">
                Practice Replay
              </span>
              <button
                type="button"
                onClick={() => setReplayPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-strong)] text-[var(--text-primary)] font-medium cursor-pointer shadow-sm"
              >
                {replayPlaying ? (
                  <>
                    <Pause className="w-3.5 h-3.5" /> Pause
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" /> Play
                  </>
                )}
              </button>

              <div className="flex items-center bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-lg p-0.5 font-mono">
                {[1, 2, 5, 10].map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => setReplaySpeed(spd)}
                    className={`px-2 py-1 rounded-md text-[11px] cursor-pointer ${
                      replaySpeed === spd
                        ? 'bg-[var(--bg-selected)] text-[var(--text-primary)] font-semibold'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    {spd}x
                  </button>
                ))}
              </div>
            </div>

            <div className="flex-1 min-w-[220px] flex items-center gap-3">
              <input
                type="range"
                min={35}
                max={liveAnalysis.bars.length}
                value={replayCursor}
                onChange={(e) => setReplayCursor(Number(e.target.value))}
                className="w-full accent-[var(--warn)] cursor-pointer"
              />
              <span className="font-mono text-[var(--text-primary)] whitespace-nowrap text-[11.5px] font-medium">
                Bar {replayCursor} / {liveAnalysis.bars.length} ·{' '}
                {formatDateTimeET(
                  displayedAnalysis.bars[displayedAnalysis.bars.length - 1].time
                )}{' '}
                ET
              </span>
            </div>
          </div>
        </div>
      ) : null}

      {/* Signal Change Toast Notification */}
      {toasts.length > 0 ? (
        <div className="fixed bottom-5 right-5 z-50 flex flex-col gap-2.5 max-w-sm">
          {toasts.map((t) => (
            <div
              key={t.id}
              className="qp-card px-4 py-3 flex flex-col gap-1 text-xs shadow-2xl"
            >
              <div className="flex items-center justify-between gap-3">
                <span className="font-semibold text-[13px] text-[var(--text-primary)]">
                  {t.symbol} Rating Updated
                </span>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[11px] text-[var(--text-muted)]">
                    {t.time}
                  </span>
                  <button
                    type="button"
                    aria-label="Dismiss alert"
                    onClick={() =>
                      setToasts((cur) => cur.filter((item) => item.id !== t.id))
                    }
                    className="text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
              <div className="text-[var(--text-secondary)] text-[12.5px]">
                Changed from {t.from} to{' '}
                <strong
                  className={
                    t.to.includes('BUY')
                      ? 'text-[var(--up-text)]'
                      : t.to.includes('SELL')
                      ? 'text-[var(--down-text)]'
                      : 'text-[var(--warn-text)]'
                  }
                >
                  {t.to}
                </strong>{' '}
                at <span className="font-mono">{formatPrice(t.price)}</span>
              </div>
            </div>
          ))}
        </div>
      ) : null}

      {/* Main Workspace Container */}
      <main className="flex-1 max-w-[1680px] w-full mx-auto px-4 sm:px-6 py-5 flex flex-col lg:flex-row gap-5 items-start">
        {/* Left Watchlist & Opportunity Scanner */}
        <div className="w-full lg:w-[296px] xl:w-[316px] shrink-0 lg:sticky lg:top-[84px] lg:h-[calc(100vh-104px)]">
          <WatchlistScanner
            items={scannerItems}
            activeSymbol={symbol}
            loading={scannerLoading}
            onSelectSymbol={handleSelectSymbol}
            onAddSymbol={handleAddWatchlist}
            onRemoveSymbol={handleRemoveWatchlist}
            onRefresh={() => void fetchScanner(watchlist)}
          />
        </div>

        {/* Central Decision, Chart & Guided Analysis Stage */}
        <div className="flex-1 flex flex-col gap-5 min-w-0 w-full">
          {error ? (
            <div className="qp-card p-10 flex flex-col items-center justify-center text-center gap-3">
              <div className="text-[var(--down-text)] text-base font-semibold">
                {error}
              </div>
              <p className="text-[13.5px] text-[var(--text-secondary)] max-w-md">
                Double-check the ticker symbol (for example NVDA, AAPL, TSLA, SPY, QQQ, or BTC-USD) or pick a stock below.
              </p>
              <div className="flex flex-wrap justify-center gap-2 mt-2">
                {['NVDA', 'AAPL', 'TSLA', 'SPY', 'BTC-USD'].map((tk) => (
                  <button
                    key={tk}
                    type="button"
                    onClick={() => handleSelectSymbol(tk)}
                    className="px-3.5 py-2 rounded-xl bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)] font-mono text-xs font-semibold text-[var(--text-primary)] cursor-pointer"
                  >
                    {tk}
                  </button>
                ))}
              </div>
            </div>
          ) : loading && !displayedAnalysis ? (
            <div className="flex flex-col gap-5">
              <div className="qp-card h-64 animate-pulse" />
              <div className="qp-card h-[490px] animate-pulse" />
              <div className="qp-card h-80 animate-pulse" />
            </div>
          ) : displayedAnalysis ? (
            <>
              <SignalHero
                analysis={displayedAnalysis}
                accountEquity={accountEquity}
                maxRiskPct={maxRiskPct}
                isReplayMode={replayMode}
                onOpenCalculator={() => jumpToTab('risk')}
                onOpenForecast={() => jumpToTab('ml')}
              />

              <QuantChart
                analysis={displayedAnalysis}
                isReplayMode={replayMode}
                theme={theme}
              />

              {/* Guided Analysis & Deep-Dive Section */}
              <section
                ref={notebookRef}
                className="qp-card overflow-hidden flex flex-col"
              >
                {/* Friendly Pill / Segmented Tab Navigation */}
                <div className="px-4 sm:px-6 py-3.5 border-b border-[var(--border-subtle)] bg-[var(--bg-inset)] flex items-center justify-between gap-4 overflow-x-auto">
                  <nav
                    className="flex items-center gap-1.5 shrink-0"
                    aria-label="Analysis sections"
                  >
                    {(
                      [
                        [
                          'factors',
                          `Why This Signal (${displayedAnalysis.factors.length})`,
                          '1',
                        ],
                        ['ml', 'AI Forecast & Accuracy', '2'],
                        ['regime', 'Market Conditions & Levels', '3'],
                        ['backtest', 'Strategy Backtest', '4'],
                        ['risk', 'Position Calculator', '5'],
                      ] as const
                    ).map(([id, label, shortcut]) => {
                      const active = activeTab === id;
                      return (
                        <button
                          key={id}
                          type="button"
                          onClick={() => setActiveTab(id)}
                          className={`px-3.5 py-2 rounded-xl text-[13px] font-medium whitespace-nowrap transition-all cursor-pointer flex items-center gap-2 ${
                            active
                              ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] font-semibold shadow-sm border border-[var(--border-strong)]'
                              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] border border-transparent'
                          }`}
                        >
                          <span>{label}</span>
                          <span className="hidden xl:inline-flex items-center justify-center w-4 h-4 rounded text-[10px] font-mono bg-[var(--bg-elevated)] text-[var(--text-muted)]">
                            {shortcut}
                          </span>
                        </button>
                      );
                    })}
                  </nav>

                  <div className="text-[11.5px] font-mono text-[var(--text-muted)] hidden 2xl:block shrink-0">
                    Updated {new Date(displayedAnalysis.meta.lastUpdated).toLocaleTimeString()}
                  </div>
                </div>

                <div className="p-5 sm:p-6">
                  {activeTab === 'factors' ? (
                    <FactorMatrix
                      factors={displayedAnalysis.factors}
                      regime={displayedAnalysis.regime.regime}
                      rawCompositeScore={displayedAnalysis.rawCompositeScore}
                      compositeScore={displayedAnalysis.compositeScore}
                    />
                  ) : null}
                  {activeTab === 'ml' ? (
                    <MLPatternLab
                      mlReport={displayedAnalysis.mlReport}
                      symbol={displayedAnalysis.symbol}
                    />
                  ) : null}
                  {activeTab === 'regime' ? (
                    <RegimeLab
                      regime={displayedAnalysis.regime}
                      volumeProfile={displayedAnalysis.volumeProfile}
                      orb={displayedAnalysis.orb}
                      currentPrice={displayedAnalysis.meta.currentPrice}
                      currency={displayedAnalysis.meta.currency}
                      avellaneda={displayedAnalysis.avellaneda}
                      elitePatterns={displayedAnalysis.elitePatterns}
                    />
                  ) : null}
                  {activeTab === 'backtest' ? (
                    <BacktestPanel
                      backtest={displayedAnalysis.backtest}
                      currency={displayedAnalysis.meta.currency}
                    />
                  ) : null}
                  {activeTab === 'risk' ? (
                    <RiskCalculator
                      tradePlan={displayedAnalysis.tradePlan}
                      regime={displayedAnalysis.regime}
                      currency={displayedAnalysis.meta.currency}
                      symbol={displayedAnalysis.symbol}
                      accountEquity={accountEquity}
                      maxRiskPct={maxRiskPct}
                      onChangeEquity={persistEquity}
                      onChangeMaxRiskPct={persistRiskPct}
                    />
                  ) : null}
                </div>
              </section>
            </>
          ) : null}
        </div>
      </main>

      <MethodologyModal
        open={methodologyOpen}
        onClose={() => setMethodologyOpen(false)}
      />
    </div>
  );
};
