'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Bell, BellOff, Pause, Play, Search, X } from 'lucide-react';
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
    <div className="min-h-screen flex flex-col bg-[#0B0C0E] text-[#ECEEF2]">
      {/* Top Navigation & Command Bar */}
      <header className="sticky top-0 z-40 h-12 border-b border-[#1E222A] bg-[#0E1013]">
        <div className="max-w-[1760px] mx-auto px-3 sm:px-5 h-full flex items-center justify-between gap-3">
          {/* Minimalist Architectural Wordmark + Context Breadcrumb */}
          <div className="flex items-center gap-3 shrink-0">
            <div className="flex items-center gap-2">
              <svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
                className="text-[#ECEEF2]"
              >
                <rect x="1.5" y="7" width="3" height="7.5" fill="currentColor" />
                <rect x="6.5" y="3.5" width="3" height="11" fill="currentColor" />
                <rect x="11.5" y="1.5" width="3" height="13" fill="#22C55E" />
              </svg>
              <span className="text-[14px] font-semibold tracking-[-0.02em] text-[#F5F6F8]">
                QuantPulse
              </span>
            </div>

            <span className="hidden md:inline text-[#2C313C] select-none">/</span>
            <span className="hidden md:inline font-mono text-[12px] text-[#949BA6]">
              <strong className="text-[#ECEEF2] font-medium">{symbol}</strong> · {timeframe}
            </span>
          </div>

          {/* Command-Style Symbol Search */}
          <div ref={searchContainerRef} className="relative flex-1 max-w-[400px]">
            <form onSubmit={handleSearchSubmit} className="relative flex items-center">
              <Search className="w-3.5 h-3.5 text-[#5F6672] absolute left-3 pointer-events-none" />
              <input
                ref={searchInputRef}
                type="text"
                value={searchInput}
                onFocus={() => setSearchOpen(true)}
                onChange={(e) => {
                  setSearchInput(e.target.value);
                  setSearchOpen(true);
                }}
                placeholder="Jump to ticker or company..."
                className="w-full h-8 bg-[#14171D] border border-[#232731] focus:border-[#4A5162] rounded-[5px] pl-8 pr-10 text-[12.5px] text-[#ECEEF2] placeholder:text-[#5F6672] focus:outline-none transition-colors"
              />
              <kbd className="hidden sm:inline-flex items-center justify-center min-w-[18px] h-[18px] px-1 text-[10px] font-mono text-[#7D8592] bg-[#1B1F27] border border-[#2B303C] rounded-[3px] absolute right-2 pointer-events-none">
                /
              </kbd>
            </form>

            {searchOpen ? (
              <div className="absolute left-0 right-0 mt-1 rounded-[6px] bg-[#14171D] border border-[#282D38] shadow-[0_16px_36px_rgba(0,0,0,0.65)] overflow-hidden z-50">
                {searchResults.length > 0 ? (
                  <div className="divide-y divide-[#1E222A]">
                    {searchResults.map((res) => (
                      <button
                        key={res.symbol}
                        type="button"
                        onClick={() => handleSelectSymbol(res.symbol)}
                        className="w-full px-3 py-2 flex items-center justify-between hover:bg-[#1B1F27] transition-colors text-left cursor-pointer"
                      >
                        <div className="flex items-baseline gap-2.5 min-w-0 pr-3">
                          <span className="font-mono text-xs font-semibold text-[#F5F6F8] w-16 shrink-0">
                            {res.symbol}
                          </span>
                          <span className="text-xs text-[#949BA6] truncate">
                            {res.name}
                          </span>
                        </div>
                        <span className="font-mono text-[10px] text-[#5F6672] shrink-0">
                          {res.exchange}
                        </span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="p-2.5">
                    <div className="text-[10px] uppercase tracking-[0.06em] text-[#5F6672] px-1 mb-1.5 font-medium">
                      Active Instruments
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {QUICK_TICKERS.map((tk) => (
                        <button
                          key={tk}
                          type="button"
                          onClick={() => handleSelectSymbol(tk)}
                          className="px-2 py-1 rounded-[4px] bg-[#1A1E26] hover:bg-[#252A35] border border-[#262B36] font-mono text-[11px] text-[#D7DBE2] transition-colors cursor-pointer"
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
            {/* Bar Interval Segmented Control */}
            <div className="flex items-center bg-[#14171D] border border-[#222630] rounded-[5px] p-0.5 font-mono text-[11px]">
              {(['1m', '5m', '15m'] as const).map((tf) => (
                <button
                  key={tf}
                  type="button"
                  onClick={() => setTimeframe(tf)}
                  className={`px-2 py-0.5 rounded-[3px] transition-colors cursor-pointer ${
                    timeframe === tf
                      ? 'bg-[#252A35] text-[#F5F6F8] font-medium'
                      : 'text-[#7D8592] hover:text-[#D7DBE2]'
                  }`}
                >
                  {tf}
                </button>
              ))}
            </div>

            {/* Session Replay */}
            <button
              type="button"
              onClick={toggleReplayMode}
              disabled={!liveAnalysis}
              title="Step through historical intraday bars causally"
              className={`h-7 px-2.5 rounded-[5px] text-[12px] font-medium border transition-colors cursor-pointer disabled:opacity-40 ${
                replayMode
                  ? 'bg-[#262115] border-[#665222] text-[#FACC15]'
                  : 'bg-[#14171D] border-[#222630] text-[#B5BCC7] hover:text-[#F5F6F8] hover:border-[#323846]'
              }`}
            >
              {replayMode ? 'Exit Replay' : 'Replay'}
            </button>

            {/* Audio Alert Toggle */}
            <button
              type="button"
              onClick={() => setSoundEnabled((v) => !v)}
              title={soundEnabled ? 'Mute signal alerts' : 'Enable audio chime on signal flip'}
              className={`h-7 w-7 inline-flex items-center justify-center rounded-[5px] border transition-colors cursor-pointer ${
                soundEnabled
                  ? 'bg-[#17261D] border-[#264C34] text-[#4ADE80]'
                  : 'bg-[#14171D] border-[#222630] text-[#7D8592] hover:text-[#D7DBE2]'
              }`}
            >
              {soundEnabled ? <Bell className="w-3.5 h-3.5" /> : <BellOff className="w-3.5 h-3.5" />}
            </button>

            {/* Quiet Stream Telemetry */}
            <div className="hidden xl:flex items-center gap-1.5 px-2 font-mono text-[11px] text-[#7D8592]">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  replayMode
                    ? 'bg-[#EAB308]'
                    : streamStatus === 'live'
                    ? 'bg-[#22C55E] animate-live-dot'
                    : streamStatus === 'error'
                    ? 'bg-[#EF4444]'
                    : 'bg-[#5F6672]'
                }`}
              />
              <span>
                {replayMode
                  ? 'Replay'
                  : streamStatus === 'live'
                  ? `Live${latencyMs != null ? ` · ${latencyMs}ms` : ''}`
                  : streamStatus === 'error'
                  ? 'Disconnected'
                  : 'Connecting'}
              </span>
            </div>

            {/* Methodology Reference */}
            <button
              type="button"
              onClick={() => setMethodologyOpen(true)}
              className="h-7 px-2.5 rounded-[5px] bg-[#14171D] border border-[#222630] hover:border-[#343B4A] text-[12px] text-[#B5BCC7] hover:text-[#F5F6F8] transition-colors cursor-pointer hidden sm:inline-flex items-center"
            >
              Methodology
            </button>
          </div>
        </div>
      </header>

      {/* Causal Replay Scrubber Bar */}
      {replayMode && liveAnalysis && displayedAnalysis ? (
        <div className="border-b border-[#2A261B] bg-[#14130F]">
          <div className="max-w-[1760px] mx-auto px-3 sm:px-5 py-1.5 flex flex-wrap items-center justify-between gap-3 font-mono text-xs">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setReplayPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[4px] bg-[#242015] hover:bg-[#2F2A1B] border border-[#4D4122] text-[#FDE047] font-medium cursor-pointer"
              >
                {replayPlaying ? (
                  <>
                    <Pause className="w-3 h-3" /> Pause
                  </>
                ) : (
                  <>
                    <Play className="w-3 h-3" /> Play
                  </>
                )}
              </button>

              <div className="flex items-center bg-[#0E1013] border border-[#232731] rounded-[4px] p-0.5">
                {[1, 2, 5, 10].map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => setReplaySpeed(spd)}
                    className={`px-2 py-0.5 rounded-[3px] text-[11px] cursor-pointer ${
                      replaySpeed === spd
                        ? 'bg-[#262B36] text-[#F5F6F8] font-medium'
                        : 'text-[#7D8592] hover:text-[#D7DBE2]'
                    }`}
                  >
                    {spd}x
                  </button>
                ))}
              </div>
            </div>

            <div className="flex-1 min-w-[200px] flex items-center gap-3">
              <input
                type="range"
                min={35}
                max={liveAnalysis.bars.length}
                value={replayCursor}
                onChange={(e) => setReplayCursor(Number(e.target.value))}
                className="w-full accent-[#EAB308] cursor-pointer"
              />
              <span className="text-[#D7DBE2] whitespace-nowrap text-[11px]">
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

      {/* Signal Transition Notification */}
      {toasts.length > 0 ? (
        <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-xs">
          {toasts.map((t) => (
            <div
              key={t.id}
              className="bg-[#14171D] border border-[#2C313D] rounded-[6px] px-3.5 py-2.5 flex flex-col gap-1 font-mono text-xs shadow-[0_12px_28px_rgba(0,0,0,0.6)]"
            >
              <div className="flex items-center justify-between gap-3">
                <span className="font-semibold text-[#F5F6F8]">{t.symbol} Signal Change</span>
                <div className="flex items-center gap-1.5">
                  <span className="text-[10px] text-[#5F6672]">{t.time}</span>
                  <button
                    type="button"
                    aria-label="Dismiss alert"
                    onClick={() =>
                      setToasts((cur) => cur.filter((item) => item.id !== t.id))
                    }
                    className="text-[#5F6672] hover:text-[#ECEEF2] cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              </div>
              <div className="text-[#949BA6]">
                {t.from} →{' '}
                <strong
                  className={
                    t.to.includes('BUY')
                      ? 'text-[#22C55E]'
                      : t.to.includes('SELL')
                      ? 'text-[#EF4444]'
                      : 'text-[#EAB308]'
                  }
                >
                  {t.to}
                </strong>{' '}
                at {formatPrice(t.price)}
              </div>
            </div>
          ))}
        </div>
      ) : null}

      {/* Main Split Workspace */}
      <main className="flex-1 max-w-[1760px] w-full mx-auto px-3 sm:px-5 py-3.5 flex flex-col lg:flex-row gap-3.5 items-start">
        {/* Left Watchlist Rail */}
        <div className="w-full lg:w-[268px] xl:w-[284px] shrink-0 lg:sticky lg:top-[62px] lg:h-[calc(100vh-78px)]">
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

        {/* Central Research & Execution Stage */}
        <div className="flex-1 flex flex-col gap-3.5 min-w-0 w-full">
          {error ? (
            <div className="qp-surface rounded-[6px] p-8 flex flex-col items-center justify-center text-center gap-3">
              <div className="text-[#EF4444] font-mono text-sm font-medium">{error}</div>
              <p className="text-xs text-[#949BA6] max-w-md">
                Check the ticker symbol (for example NVDA, AAPL, TSLA, SPY, QQQ, or BTC-USD) or choose an instrument from the watchlist.
              </p>
              <div className="flex gap-2 mt-1">
                {['NVDA', 'AAPL', 'SPY', 'BTC-USD'].map((tk) => (
                  <button
                    key={tk}
                    type="button"
                    onClick={() => handleSelectSymbol(tk)}
                    className="px-3 py-1.5 rounded-[5px] bg-[#1A1E26] hover:bg-[#252A35] border border-[#282D38] font-mono text-xs text-[#ECEEF2] cursor-pointer"
                  >
                    {tk}
                  </button>
                ))}
              </div>
            </div>
          ) : loading && !displayedAnalysis ? (
            <div className="flex flex-col gap-3.5">
              <div className="qp-surface rounded-[6px] h-48 animate-pulse" />
              <div className="qp-surface rounded-[6px] h-[480px] animate-pulse" />
              <div className="qp-surface rounded-[6px] h-72 animate-pulse" />
            </div>
          ) : displayedAnalysis ? (
            <>
              <SignalHero
                analysis={displayedAnalysis}
                accountEquity={accountEquity}
                maxRiskPct={maxRiskPct}
                isReplayMode={replayMode}
              />

              <QuantChart
                analysis={displayedAnalysis}
                isReplayMode={replayMode}
              />

              {/* Analytical Research Notebook */}
              <section className="qp-surface rounded-[6px] overflow-hidden flex flex-col">
                {/* Editorial Underline Tab Navigation */}
                <div className="flex items-center justify-between gap-3 px-4 border-b border-[#1E222A] bg-[#0E1013] overflow-x-auto">
                  <nav className="flex items-center gap-5 shrink-0" aria-label="Research views">
                    {(
                      [
                        ['factors', `Factor Attribution (${displayedAnalysis.factors.length})`, '1'],
                        ['ml', 'Multi-Horizon Forecast', '2'],
                        ['regime', 'Regime & Microstructure', '3'],
                        ['backtest', 'Walk-Forward Backtest', '4'],
                        ['risk', 'Position Sizing', '5'],
                      ] as const
                    ).map(([id, label, shortcut]) => {
                      const active = activeTab === id;
                      return (
                        <button
                          key={id}
                          type="button"
                          onClick={() => setActiveTab(id)}
                          className={`relative py-3 text-[12.5px] font-medium whitespace-nowrap transition-colors cursor-pointer flex items-center gap-1.5 ${
                            active
                              ? 'text-[#F5F6F8]'
                              : 'text-[#7D8592] hover:text-[#C8CDD6]'
                          }`}
                        >
                          <span>{label}</span>
                          <span className="hidden xl:inline font-mono text-[10px] text-[#4E5562]">
                            {shortcut}
                          </span>
                          {active ? (
                            <span className="absolute left-0 right-0 bottom-0 h-[2px] bg-[#ECEEF2]" />
                          ) : null}
                        </button>
                      );
                    })}
                  </nav>

                  <div className="text-[11px] font-mono text-[#5F6672] hidden md:block shrink-0">
                    As of {new Date(displayedAnalysis.meta.lastUpdated).toLocaleTimeString()}
                  </div>
                </div>

                <div className="p-4 sm:p-5">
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
                      symbol={displayedAnalysis.symbol}
                      currency={displayedAnalysis.meta.currency}
                      tradePlan={displayedAnalysis.tradePlan}
                      regime={displayedAnalysis.regime}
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

      {/* Quiet Workspace Status Footer */}
      <footer className="border-t border-[#1A1D24] bg-[#0B0C0E] px-5 py-2.5 mt-2">
        <div className="max-w-[1760px] mx-auto flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#5F6672]">
          <span>
            QuantPulse Desk · Causal multi-horizon forecasting, state-space fair value, order-flow toxicity & risk sizing
          </span>
          <span>For quantitative research and educational use only — not investment advice.</span>
        </div>
      </footer>

      <MethodologyModal
        open={methodologyOpen}
        onClose={() => setMethodologyOpen(false)}
      />
    </div>
  );
};
