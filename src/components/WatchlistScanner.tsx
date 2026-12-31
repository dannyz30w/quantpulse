'use client';

import React, { useMemo, useState } from 'react';
import { Plus, RefreshCw, X } from 'lucide-react';
import { formatPrice } from '@/lib/format';
import type { ScannerQuoteItem, SignalVerdict } from '@/lib/types';

interface WatchlistScannerProps {
  items: ScannerQuoteItem[];
  activeSymbol: string;
  loading: boolean;
  onSelectSymbol: (symbol: string) => void;
  onAddSymbol: (symbol: string) => void;
  onRemoveSymbol: (symbol: string) => void;
  onRefresh: () => void;
}

type SortKey = 'conviction' | 'change' | 'rvol';

function friendlyVerdictBadge(verdict: SignalVerdict) {
  switch (verdict) {
    case 'STRONG BUY':
      return { text: 'Strong Buy', cls: 'qp-pill-up' };
    case 'BUY':
      return { text: 'Buy', cls: 'qp-pill-up' };
    case 'STRONG SELL':
      return { text: 'Strong Sell', cls: 'qp-pill-down' };
    case 'SELL':
      return { text: 'Sell', cls: 'qp-pill-down' };
    default:
      return { text: 'Hold', cls: 'qp-pill-neutral' };
  }
}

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
      // Actionable Buy/Sell signals float directly to the top, then sorted by score strength
      copy.sort((a, b) => {
        const aActive = a.verdict !== 'HOLD' ? 1 : 0;
        const bActive = b.verdict !== 'HOLD' ? 1 : 0;
        if (aActive !== bActive) return bActive - aActive;
        return Math.abs(b.compositeScore) - Math.abs(a.compositeScore);
      });
    } else if (sortBy === 'rvol') {
      copy.sort((a, b) => b.rvol - a.rvol);
    } else {
      copy.sort((a, b) => Math.abs(b.changePercent) - Math.abs(a.changePercent));
    }
    return copy;
  }, [items, sortBy]);

  const activeBuyCount = useMemo(
    () => items.filter((i) => i.verdict.includes('BUY')).length,
    [items]
  );
  const activeSellCount = useMemo(
    () => items.filter((i) => i.verdict.includes('SELL')).length,
    [items]
  );

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = newTicker.trim().toUpperCase();
    if (!cleaned) return;
    onAddSymbol(cleaned);
    setNewTicker('');
  };

  return (
    <aside className="qp-card flex flex-col overflow-hidden h-full">
      {/* Header & Live Opportunity Summary */}
      <div className="p-4 border-b border-[var(--border-subtle)] flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <h2 className="text-[15px] font-bold text-[var(--text-primary)] tracking-[-0.01em]">
              Watchlist
            </h2>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono font-medium bg-[var(--bg-elevated)] text-[var(--text-secondary)]">
              {items.length}
            </span>
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            title="Refresh live quotes & signals"
            className="p-1.5 rounded-lg hover:bg-[var(--bg-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-40"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>

        {/* Active Signals Quick Status */}
        <div className="flex items-center gap-1.5 flex-wrap text-[11.5px]">
          {activeBuyCount > 0 ? (
            <span className="px-2 py-0.5 rounded-md qp-pill-up font-medium">
              {activeBuyCount} Buy {activeBuyCount === 1 ? 'Setup' : 'Setups'}
            </span>
          ) : null}
          {activeSellCount > 0 ? (
            <span className="px-2 py-0.5 rounded-md qp-pill-down font-medium">
              {activeSellCount} Sell {activeSellCount === 1 ? 'Setup' : 'Setups'}
            </span>
          ) : null}
          {activeBuyCount === 0 && activeSellCount === 0 && items.length > 0 ? (
            <span className="text-[var(--text-muted)] text-[12px]">
              All watched tickers currently in Hold zone
            </span>
          ) : null}
        </div>

        {/* Add Symbol Input */}
        <form onSubmit={handleSubmit} className="flex items-center gap-1.5">
          <input
            type="text"
            value={newTicker}
            onChange={(e) => setNewTicker(e.target.value)}
            placeholder="Add ticker (e.g. AMZN)..."
            maxLength={12}
            className="flex-1 min-w-0 h-8 bg-[var(--bg-inset)] border border-[var(--border-subtle)] focus:border-[var(--accent)] rounded-lg px-2.5 text-[12.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none transition-colors"
          />
          <button
            type="submit"
            aria-label="Add symbol to watchlist"
            className="h-8 px-2.5 rounded-lg bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)] text-[12px] font-medium text-[var(--text-primary)] inline-flex items-center gap-1 transition-colors cursor-pointer shrink-0"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Add</span>
          </button>
        </form>

        {/* Friendly Sort Filter */}
        <div className="grid grid-cols-3 gap-1 bg-[var(--bg-inset)] p-1 rounded-xl border border-[var(--border-subtle)] text-[11.5px]">
          {(
            [
              ['conviction', 'Best Signal'],
              ['change', 'Top Move'],
              ['rvol', 'Volume'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setSortBy(key)}
              className={`py-1 rounded-lg transition-all cursor-pointer text-center ${
                sortBy === key
                  ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] font-semibold shadow-sm'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Spacious Stock Rows */}
      <div className="flex-1 overflow-y-auto p-2 flex flex-col gap-1">
        {loading && items.length === 0 ? (
          <div className="p-2 flex flex-col gap-2">
            {Array.from({ length: 7 }).map((_, i) => (
              <div
                key={i}
                className="h-14 rounded-xl bg-[var(--bg-elevated)] animate-pulse"
              />
            ))}
          </div>
        ) : (
          sorted.map((item) => {
            const isSelected = item.symbol === activeSymbol;
            const badge = friendlyVerdictBadge(item.verdict);
            const monogram = item.symbol.replace('-USD', '').slice(0, 2);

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
                className={`group relative px-3 py-2.5 rounded-xl flex items-center justify-between gap-2 transition-all cursor-pointer border focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  isSelected
                    ? 'bg-[var(--bg-selected)] border-[var(--accent-border)] shadow-sm'
                    : 'bg-transparent border-transparent hover:bg-[var(--bg-hover)]'
                }`}
              >
                {/* Left: Monogram + Ticker + Signal Pill */}
                <div className="flex items-center gap-2.5 min-w-0">
                  <div
                    className={`w-8 h-8 rounded-lg flex items-center justify-center font-mono text-[11px] font-semibold shrink-0 border ${
                      item.verdict.includes('BUY')
                        ? 'qp-pill-up'
                        : item.verdict.includes('SELL')
                        ? 'qp-pill-down'
                        : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] text-[var(--text-secondary)]'
                    }`}
                  >
                    {monogram}
                  </div>

                  <div className="min-w-0 flex flex-col">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[13px] font-bold text-[var(--text-primary)] truncate">
                        {item.symbol}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5 mt-0.5">
                      <span
                        className={`px-1.5 py-[1px] rounded text-[10.5px] font-semibold ${badge.cls}`}
                      >
                        {badge.text}
                      </span>
                      <span className="font-mono text-[10.5px] text-[var(--text-muted)]">
                        {item.compositeScore > 0
                          ? `+${Math.round(item.compositeScore)}`
                          : Math.round(item.compositeScore)}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Right: Price + % Change + Hover Remove */}
                <div className="flex items-center gap-1.5 shrink-0">
                  <div className="text-right font-mono flex flex-col">
                    <span className="text-[13px] font-semibold text-[var(--text-primary)]">
                      {formatPrice(item.price)}
                    </span>
                    <span
                      className={`text-[11px] font-medium mt-0.5 ${
                        item.changePercent >= 0
                          ? 'text-[var(--up-text)]'
                          : 'text-[var(--down-text)]'
                      }`}
                    >
                      {item.changePercent >= 0 ? '+' : ''}
                      {item.changePercent.toFixed(2)}%
                    </span>
                  </div>

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRemoveSymbol(item.symbol);
                    }}
                    title={`Remove ${item.symbol}`}
                    aria-label={`Remove ${item.symbol} from watchlist`}
                    className="opacity-0 group-hover:opacity-100 p-1 rounded-md hover:bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-opacity cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
