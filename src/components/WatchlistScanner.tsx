'use client';

import React, { useMemo, useState } from 'react';
import { Plus, RefreshCw, Sparkles, X } from 'lucide-react';
import { formatPrice } from '@/lib/format';
import type { ScannerQuoteItem } from '@/lib/types';

interface WatchlistScannerProps {
  items: ScannerQuoteItem[];
  activeSymbol: string;
  loading: boolean;
  onSelectSymbol: (symbol: string) => void;
  onAddSymbol: (symbol: string) => void;
  onRemoveSymbol: (symbol: string) => void;
  onRefresh: () => void;
}

type SortKey = 'conviction' | 'rvol' | 'change';

export const WatchlistScanner: React.FC<WatchlistScannerProps> = ({
  items,
  activeSymbol,
  loading,
  onSelectSymbol,
  onAddSymbol,
  onRemoveSymbol,
  onRefresh,
}) => {
  const [sortBy, setSortBy] = useState<SortKey>('conviction');
  const [newTicker, setNewTicker] = useState('');

  const sorted = useMemo(() => {
    const copy = [...items];
    if (sortBy === 'conviction') {
      copy.sort((a, b) => Math.abs(b.compositeScore) - Math.abs(a.compositeScore));
    } else if (sortBy === 'rvol') {
      copy.sort((a, b) => b.rvol - a.rvol);
    } else {
      copy.sort((a, b) => Math.abs(b.changePercent) - Math.abs(a.changePercent));
    }
    return copy;
  }, [items, sortBy]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = newTicker.trim().toUpperCase();
    if (!cleaned) return;
    onAddSymbol(cleaned);
    setNewTicker('');
  };

  return (
    <aside className="qp-panel rounded-xl flex flex-col overflow-hidden h-full">
      {/* Header */}
      <div className="px-3 py-2.5 border-b border-slate-800/80 flex items-center justify-between gap-2 bg-[#0B0F17]">
        <div className="flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
          <span className="text-xs font-mono uppercase tracking-wider font-semibold text-slate-200">
            Quant Scanner
          </span>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          title="Rescan all watchlist tickers"
          className="p-1 rounded hover:bg-slate-800 text-slate-400 hover:text-slate-100 transition-colors cursor-pointer disabled:opacity-40"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
        </button>
      </div>

      {/* Sort Selector */}
      <div className="px-2.5 py-2 border-b border-slate-800/70 flex items-center gap-1 bg-[#090D14]">
        {(
          [
            ['conviction', 'Alpha'],
            ['rvol', 'RVOL'],
            ['change', '% Chg'],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setSortBy(key)}
            className={`flex-1 py-1 rounded text-[10px] font-mono uppercase tracking-wider transition-colors cursor-pointer ${
              sortBy === key
                ? 'bg-slate-800 text-cyan-300 font-semibold'
                : 'text-slate-500 hover:text-slate-300'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Add Ticker Input */}
      <form
        onSubmit={handleSubmit}
        className="px-2.5 py-2 border-b border-slate-800/70 flex items-center gap-1.5"
      >
        <input
          type="text"
          value={newTicker}
          onChange={(e) => setNewTicker(e.target.value)}
          placeholder="Add ticker (e.g. COIN)"
          maxLength={12}
          className="flex-1 min-w-0 bg-[#070A10] border border-slate-800 rounded-md px-2 py-1 text-[11px] font-mono text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-cyan-500/60"
        />
        <button
          type="submit"
          aria-label="Add ticker to watchlist"
          className="p-1.5 rounded-md bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition-colors cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" />
        </button>
      </form>

      {/* Scanner List */}
      <div className="flex-1 overflow-y-auto divide-y divide-slate-800/60">
        {loading && items.length === 0 ? (
          <div className="p-4 flex flex-col gap-2.5">
            {Array.from({ length: 7 }).map((_, i) => (
              <div
                key={i}
                className="h-14 rounded-lg bg-slate-800/35 animate-pulse"
              />
            ))}
          </div>
        ) : (
          sorted.map((item) => {
            const isSelected = item.symbol === activeSymbol;
            const verdictCls = item.verdict.includes('BUY')
              ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
              : item.verdict.includes('SELL')
              ? 'bg-rose-500/15 text-rose-300 border-rose-500/35'
              : 'bg-amber-500/10 text-amber-300 border-amber-500/25';

            const regimeTag =
              item.regime === 'TRENDING'
                ? 'TRD'
                : item.regime === 'MEAN_REVERTING'
                ? 'MRV'
                : 'RND';

            return (
              <div
                key={item.symbol}
                role="button"
                tabIndex={0}
                onClick={() => onSelectSymbol(item.symbol)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectSymbol(item.symbol);
                  }
                }}
                className={`group relative px-3 py-2.5 flex flex-col gap-1.5 transition-colors cursor-pointer ${
                  isSelected
                    ? 'bg-cyan-500/10 border-l-2 border-l-cyan-400'
                    : 'hover:bg-slate-800/40 border-l-2 border-l-transparent'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="font-mono text-xs font-bold text-white">
                      {item.symbol}
                    </span>
                    <span className="text-[9px] font-mono px-1 py-[1px] rounded bg-slate-800/90 text-slate-400">
                      {regimeTag}
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-xs font-semibold text-slate-100">
                      {formatPrice(item.price)}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onRemoveSymbol(item.symbol);
                      }}
                      title={`Remove ${item.symbol}`}
                      className="opacity-0 group-hover:opacity-100 p-0.5 rounded hover:bg-slate-700 text-slate-500 hover:text-slate-200 transition-opacity cursor-pointer"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2 text-[10px] font-mono">
                  <span
                    className={`px-1.5 py-[1px] rounded border font-semibold ${verdictCls}`}
                  >
                    {item.verdict}
                  </span>

                  <div className="flex items-center gap-2">
                    <span className="text-slate-400">{item.rvol.toFixed(1)}x</span>
                    <span
                      className={
                        item.changePercent >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }
                    >
                      {item.changePercent >= 0 ? '+' : ''}
                      {item.changePercent.toFixed(2)}%
                    </span>
                  </div>
                </div>

                {/* Mini Alpha Conviction Bar */}
                <div className="flex items-center gap-2">
                  <div className="relative flex-1 h-1 rounded-full bg-slate-900 overflow-hidden">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-700" />
                    {item.compositeScore >= 0 ? (
                      <div
                        className="absolute left-1/2 top-0 bottom-0 bg-emerald-400"
                        style={{ width: `${Math.min(50, Math.abs(item.compositeScore) / 2)}%` }}
                      />
                    ) : (
                      <div
                        className="absolute right-1/2 top-0 bottom-0 bg-rose-400"
                        style={{ width: `${Math.min(50, Math.abs(item.compositeScore) / 2)}%` }}
                      />
                    )}
                  </div>
                  <span className="font-mono text-[10px] text-slate-400 w-9 text-right">
                    {item.compositeScore > 0
                      ? `+${Math.round(item.compositeScore)}`
                      : Math.round(item.compositeScore)}
                  </span>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
