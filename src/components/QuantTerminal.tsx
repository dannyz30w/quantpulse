'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Bell,
  BellOff,
  BookOpen,
  Brain,
  Calculator,
  FastForward,
  History,
  Layers,
  Pause,
  Play,
  Radio,
  Search,
  Sparkles,
  Wifi,
  WifiOff,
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

const QUICK_TICKERS = ['NVDA', 'TSLA', 'AAPL', 'SPY', 'AMD', 'META', 'BTC-USD'];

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
    osc.frequency.setValueAtTime(isBullish ? 660 : 420, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(
      isBullish ? 880 : 310,
      ctx.currentTime + 0.14
    );
    gain.gain.setValueAtTime(0.06, ctx.currentTime);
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

  // Hydrate persisted watchlist & risk settings once on client
  useEffect(() => {
    try {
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

  // Keyboard shortcut "/" focuses search bar, Escape closes search/modal
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.key === '/' &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'TEXTAREA'
      ) {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === 'Escape') {
        setSearchOpen(false);
        setMethodologyOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Close search dropdown on outside click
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

  // Debounced live ticker autocomplete search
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

  // Real-time SSE live stream for active symbol + timeframe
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

        // Detect live verdict transition on the same symbol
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
        setError(payload.message || `Unable to load data for ${symbol}`);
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

  // Watchlist Quant Scanner fetch + periodic 30s live refresh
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

  // Replay timer loop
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

  // Active displayed analysis (either Live SSE or Causal Replay step!)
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
    <div className="min-h-screen flex flex-col bg-[#07090E] text-slate-100">
      {/* Top Institutional Command Header */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#07090E]/92 backdrop-blur-md">
        <div className="max-w-[1680px] mx-auto px-3 sm:px-4 h-14 flex items-center justify-between gap-3">
          {/* Brand */}
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 to-emerald-500 flex items-center justify-center shadow-[0_0_20px_-4px_rgba(6,182,212,0.6)]">
              <Activity className="w-4.5 h-4.5 text-slate-950 stroke-[2.5]" />
            </div>
            <div className="leading-tight hidden sm:block">
              <div className="font-mono text-sm font-extrabold tracking-tight text-white">
                QUANT<span className="text-cyan-400">PULSE</span>
              </div>
              <div className="text-[9px] font-mono uppercase tracking-widest text-slate-500">
                Intraday Alpha Desk
              </div>
            </div>
          </div>

          {/* Instant Ticker Search Bar with Autocomplete */}
          <div ref={searchContainerRef} className="relative flex-1 max-w-md">
            <form onSubmit={handleSearchSubmit} className="relative flex items-center">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 pointer-events-none" />
              <input
                ref={searchInputRef}
                type="text"
                value={searchInput}
                onFocus={() => setSearchOpen(true)}
                onChange={(e) => {
                  setSearchInput(e.target.value);
                  setSearchOpen(true);
                }}
                placeholder="Search ticker (NVDA, AAPL, TSLA, SPY)..."
                className="w-full bg-[#0D121C] border border-slate-700/80 focus:border-cyan-400/70 rounded-lg pl-9 pr-14 py-1.5 text-xs sm:text-sm font-mono text-white placeholder:text-slate-500 focus:outline-none transition-colors"
              />
              <kbd className="hidden sm:inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono text-slate-500 bg-slate-800/80 border border-slate-700/60 rounded absolute right-2.5 pointer-events-none">
                /
              </kbd>
            </form>

            {searchOpen && (
              <div className="absolute left-0 right-0 mt-1.5 rounded-xl bg-[#0D121D] border border-slate-700/80 shadow-2xl overflow-hidden z-50">
                {searchResults.length > 0 ? (
                  <div className="divide-y divide-slate-800/70">
                    {searchResults.map((res) => (
                      <button
                        key={res.symbol}
                        type="button"
                        onClick={() => handleSelectSymbol(res.symbol)}
                        className="w-full px-3.5 py-2 flex items-center justify-between hover:bg-slate-800/70 transition-colors text-left cursor-pointer"
                      >
                        <div className="min-w-0 pr-3">
                          <div className="font-mono text-xs font-bold text-white">
                            {res.symbol}
                          </div>
                          <div className="text-[11px] text-slate-400 truncate">
                            {res.name}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0 font-mono text-[10px]">
                          <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                            {res.type}
                          </span>
                          <span className="text-slate-500">{res.exchange}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="p-3">
                    <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500 mb-2">
                      High-Liquidity Stocks in Play
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {QUICK_TICKERS.map((tk) => (
                        <button
                          key={tk}
                          type="button"
                          onClick={() => handleSelectSymbol(tk)}
                          className="px-2.5 py-1 rounded-md bg-slate-800/80 hover:bg-cyan-500/20 hover:text-cyan-200 border border-slate-700/60 font-mono text-xs text-slate-200 transition-colors cursor-pointer"
                        >
                          {tk}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right Controls: Timeframe, Replay, Sound, Stream Health, Methodology */}
          <div className="flex items-center gap-2 shrink-0">
            {/* Timeframe Switcher */}
            <div className="flex items-center bg-[#0D121C] border border-slate-800 rounded-lg p-0.5 font-mono text-xs">
              {(['1m', '5m', '15m'] as const).map((tf) => (
                <button
                  key={tf}
                  type="button"
                  onClick={() => setTimeframe(tf)}
                  className={`px-2.5 py-1 rounded-md transition-colors cursor-pointer ${
                    timeframe === tf
                      ? 'bg-cyan-500/20 text-cyan-200 font-bold'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {tf}
                </button>
              ))}
            </div>

            {/* Session Replay Toggle */}
            <button
              type="button"
              onClick={toggleReplayMode}
              disabled={!liveAnalysis}
              title="Replay the trading session bar-by-bar in accelerated real-time"
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-mono border transition-colors cursor-pointer disabled:opacity-40 ${
                replayMode
                  ? 'bg-violet-500/20 border-violet-400/60 text-violet-200 font-semibold'
                  : 'bg-[#0D121C] border-slate-800 text-slate-300 hover:border-slate-600'
              }`}
            >
              <History className="w-3.5 h-3.5" />
              <span className="hidden md:inline">
                {replayMode ? 'Exit Replay' : 'Session Replay'}
              </span>
            </button>

            {/* Signal Sound Chime */}
            <button
              type="button"
              onClick={() => setSoundEnabled((v) => !v)}
              title={soundEnabled ? 'Mute signal transition alerts' : 'Enable audio alert on signal change'}
              className={`p-1.5 rounded-lg border transition-colors cursor-pointer ${
                soundEnabled
                  ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                  : 'bg-[#0D121C] border-slate-800 text-slate-400 hover:text-slate-200'
              }`}
            >
              {soundEnabled ? <Bell className="w-4 h-4" /> : <BellOff className="w-4 h-4" />}
            </button>

            {/* Live SSE Status Pill */}
            <div
              className={`hidden xl:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border font-mono text-[11px] ${
                replayMode
                  ? 'bg-violet-500/10 border-violet-500/30 text-violet-300'
                  : streamStatus === 'live'
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                  : streamStatus === 'error'
                  ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
                  : 'bg-slate-800/60 border-slate-700 text-slate-400'
              }`}
            >
              {replayMode ? (
                <Radio className="w-3.5 h-3.5" />
              ) : streamStatus === 'live' ? (
                <Wifi className="w-3.5 h-3.5" />
              ) : (
                <WifiOff className="w-3.5 h-3.5" />
              )}
              <span>
                {replayMode
                  ? 'REPLAY'
                  : streamStatus === 'live'
                  ? `SSE LIVE${latencyMs != null ? ` ${latencyMs}ms` : ''}`
                  : streamStatus === 'error'
                  ? 'FEED ERR'
                  : 'SYNC...'}
              </span>
            </div>

            {/* Methodology Button */}
            <button
              type="button"
              onClick={() => setMethodologyOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#0D121C] border border-slate-800 hover:border-cyan-500/50 text-xs font-mono text-slate-200 transition-colors cursor-pointer"
            >
              <BookOpen className="w-3.5 h-3.5 text-cyan-400" />
              <span className="hidden lg:inline">Quant Methods</span>
            </button>
          </div>
        </div>
      </header>

      {/* Interactive Replay Transport Bar (visible when Replay Mode is active) */}
      {replayMode && liveAnalysis && displayedAnalysis && (
        <div className="border-b border-violet-500/30 bg-violet-950/30 backdrop-blur-sm">
          <div className="max-w-[1680px] mx-auto px-4 py-2 flex flex-wrap items-center justify-between gap-3 font-mono text-xs">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setReplayPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-md bg-violet-500/25 hover:bg-violet-500/35 border border-violet-400/50 text-violet-100 font-semibold cursor-pointer"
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

              <div className="flex items-center gap-1 bg-[#070A10] border border-slate-800 rounded-md p-0.5">
                {[1, 2, 5, 10].map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => setReplaySpeed(spd)}
                    className={`px-2 py-0.5 rounded text-[11px] cursor-pointer ${
                      replaySpeed === spd
                        ? 'bg-violet-500/30 text-violet-200 font-bold'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {spd}x
                  </button>
                ))}
              </div>
              <FastForward className="w-3.5 h-3.5 text-violet-400 hidden sm:block" />
            </div>

            <div className="flex-1 min-w-[200px] flex items-center gap-3">
              <input
                type="range"
                min={35}
                max={liveAnalysis.bars.length}
                value={replayCursor}
                onChange={(e) => setReplayCursor(Number(e.target.value))}
                className="w-full accent-violet-400 cursor-pointer"
              />
              <span className="text-violet-200 whitespace-nowrap">
                Bar {replayCursor}/{liveAnalysis.bars.length} (
                {formatDateTimeET(
                  displayedAnalysis.bars[displayedAnalysis.bars.length - 1].time
                )}{' '}
                ET)
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Live Signal Transition Toasts */}
      {toasts.length > 0 && (
        <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-xs">
          {toasts.map((t) => (
            <div
              key={t.id}
              className="qp-panel rounded-xl px-3.5 py-2.5 border-cyan-500/40 flex flex-col gap-0.5 font-mono text-xs shadow-2xl"
            >
              <div className="flex items-center justify-between gap-3">
                <span className="font-bold text-white">
                  {t.symbol} SIGNAL SHIFT
                </span>
                <div className="flex items-center gap-1.5">
                  <span className="text-[10px] text-slate-400">{t.time}</span>
                  <button
                    type="button"
                    aria-label="Dismiss alert"
                    onClick={() =>
                      setToasts((cur) => cur.filter((item) => item.id !== t.id))
                    }
                    className="text-slate-500 hover:text-slate-200 cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              </div>
              <div className="text-slate-300">
                {t.from} →{' '}
                <strong
                  className={
                    t.to.includes('BUY')
                      ? 'text-emerald-400'
                      : t.to.includes('SELL')
                      ? 'text-rose-400'
                      : 'text-amber-300'
                  }
                >
                  {t.to}
                </strong>{' '}
                @ {formatPrice(t.price)}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Main Workspace Grid */}
      <main className="flex-1 max-w-[1680px] w-full mx-auto px-3 sm:px-4 py-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left Sidebar: Live Multi-Ticker Quant Scanner */}
        <div className="lg:col-span-3 xl:col-span-2 lg:max-h-[calc(100vh-88px)] lg:sticky lg:top-[72px]">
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

        {/* Right Main Terminal Stage */}
        <div className="lg:col-span-9 xl:col-span-10 flex flex-col gap-4 min-w-0">
          {error ? (
            <div className="qp-panel rounded-xl p-8 flex flex-col items-center justify-center text-center gap-3">
              <div className="text-rose-400 font-mono text-sm font-semibold">
                {error}
              </div>
              <p className="text-xs text-slate-400 max-w-md">
                Verify the ticker symbol (e.g. NVDA, AAPL, TSLA, SPY, QQQ, BTC-USD) or pick an active liquid stock from the scanner.
              </p>
              <div className="flex gap-2 mt-1">
                {['NVDA', 'AAPL', 'SPY', 'BTC-USD'].map((tk) => (
                  <button
                    key={tk}
                    type="button"
                    onClick={() => handleSelectSymbol(tk)}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 font-mono text-xs text-white cursor-pointer"
                  >
                    Load {tk}
                  </button>
                ))}
              </div>
            </div>
          ) : loading && !displayedAnalysis ? (
            <div className="flex flex-col gap-4">
              <div className="qp-panel rounded-xl h-44 animate-pulse" />
              <div className="qp-panel rounded-xl h-[480px] animate-pulse" />
              <div className="qp-panel rounded-xl h-64 animate-pulse" />
            </div>
          ) : displayedAnalysis ? (
            <>
              {/* 1. BUY / SELL Decision Hero */}
              <SignalHero
                analysis={displayedAnalysis}
                accountEquity={accountEquity}
                maxRiskPct={maxRiskPct}
                isReplayMode={replayMode}
              />

              {/* 2. Interactive TradingView Lightweight Charts v5 Terminal */}
              <QuantChart
                analysis={displayedAnalysis}
                isReplayMode={replayMode}
              />

              {/* 3. Deep Institutional Quant Inspector Deck */}
              <section className="qp-panel rounded-xl overflow-hidden flex flex-col">
                {/* Tab Bar */}
                <div className="flex items-center justify-between gap-2 px-3 py-2 border-b border-slate-800/80 bg-[#0B0F17] overflow-x-auto">
                  <div className="flex items-center gap-1 shrink-0">
                    {(
                      [
                        ['factors', `Alpha Factors (${displayedAnalysis.factors.length})`, Layers],
                        ['ml', 'ML Pattern Lab', Brain],
                        ['regime', 'Regime & Elite Playbook', Sparkles],
                        ['backtest', 'Triple-Barrier Backtest', BarChart3],
                        ['risk', 'Kelly & Risk Sizer', Calculator],
                      ] as const
                    ).map(([id, label, Icon]) => {
                      const active = activeTab === id;
                      return (
                        <button
                          key={id}
                          type="button"
                          onClick={() => setActiveTab(id)}
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-mono whitespace-nowrap transition-colors cursor-pointer ${
                            active
                              ? 'bg-cyan-500/15 text-cyan-200 border border-cyan-500/40 font-semibold'
                              : 'text-slate-400 hover:text-slate-200 border border-transparent hover:bg-slate-800/50'
                          }`}
                        >
                          <Icon className="w-3.5 h-3.5" />
                          {label}
                        </button>
                      );
                    })}
                  </div>

                  <div className="text-[11px] font-mono text-slate-500 hidden sm:block">
                    Updated:{' '}
                    {new Date(displayedAnalysis.meta.lastUpdated).toLocaleTimeString()}
                  </div>
                </div>

                {/* Active Tab Content */}
                <div className="p-4">
                  {activeTab === 'factors' && (
                    <FactorMatrix
                      factors={displayedAnalysis.factors}
                      regime={displayedAnalysis.regime.regime}
                      rawCompositeScore={displayedAnalysis.rawCompositeScore}
                      compositeScore={displayedAnalysis.compositeScore}
                    />
                  )}
                  {activeTab === 'ml' && (
                    <MLPatternLab
                      mlReport={displayedAnalysis.mlReport}
                      symbol={displayedAnalysis.symbol}
                    />
                  )}
                  {activeTab === 'regime' && (
                    <RegimeLab
                      regime={displayedAnalysis.regime}
                      volumeProfile={displayedAnalysis.volumeProfile}
                      orb={displayedAnalysis.orb}
                      currentPrice={displayedAnalysis.meta.currentPrice}
                      currency={displayedAnalysis.meta.currency}
                      avellaneda={displayedAnalysis.avellaneda}
                      elitePatterns={displayedAnalysis.elitePatterns}
                    />
                  )}
                  {activeTab === 'backtest' && (
                    <BacktestPanel
                      backtest={displayedAnalysis.backtest}
                      currency={displayedAnalysis.meta.currency}
                    />
                  )}
                  {activeTab === 'risk' && (
                    <RiskCalculator
                      symbol={displayedAnalysis.symbol}
                      currency={displayedAnalysis.meta.currency}
                      tradePlan={displayedAnalysis.tradePlan}
                      regime={displayedAnalysis.regime}
                      accountEquity={accountEquity}
                      maxRiskPct={maxRiskPct}
                      onChangeEquity={persistEquity}
                      onChangeMaxRiskPct={persistRiskPct}
                    />
                  )}
                </div>
              </section>
            </>
          ) : null}
        </div>
      </main>

      {/* Footer Research Disclaimer */}
      <footer className="border-t border-slate-800/70 bg-[#06080D] px-4 py-3 mt-4">
        <div className="max-w-[1680px] mx-auto flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 font-mono">
          <span>
            QUANTPULSE • Real-Time Quantitative Intraday Alpha Engine (Hurst • Kalman • VWAP • ORB+RVOL • BVC/VPIN • Triple-Barrier • Half-Kelly)
          </span>
          <span>
            Quantitative research & educational decision-support tool — not financial advice.
          </span>
        </div>
      </footer>

      <MethodologyModal
        open={methodologyOpen}
        onClose={() => setMethodologyOpen(false)}
      />
    </div>
  );
};
