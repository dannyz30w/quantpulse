'use client';

import React, { useMemo, useState } from 'react';
import { Plus, RefreshCw, X } from 'lucide-react';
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
    <aside className="qp-surface rounded-[6px] flex flex-col overflow-hidden h-full">
      {/* Header */}
      <div className="px-3 py-2.5 border-b border-[#1E222A] flex items-center justify-between gap-2 bg-[#0E1013]">
        <div className="flex items-baseline gap-2">
          <span className="text-[12.5px] font-semibold text-[#ECEEF2] tracking-[-0.01em]">
            Watchlist
          </span>
          <span className="font-mono text-[11px] text-[#5F6672]">{items.length}</span>
        </div>

        <div className="flex items-center gap-1">
          {(
            [
              ['conviction', 'Score'],
              ['rvol', 'RVOL'],
              ['change', 'Chg'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setSortBy(key)}
              className={`px-1.5 py-0.5 rounded-[3px] text-[10.5px] font-mono transition-colors cursor-pointer ${
                sortBy === key
                  ? 'bg-[#222630] text-[#ECEEF2] font-medium'
                  : 'text-[#6D7582] hover:text-[#B5BCC7]'
              }`}
            >
              {label}
            </button>
          ))}
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            title="Refresh quotes"
            className="p-1 ml-0.5 rounded-[3px] hover:bg-[#1C2028] text-[#6D7582] hover:text-[#ECEEF2] transition-colors cursor-pointer disabled:opacity-40"
          >
            <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Add Symbol Row */}
      <form
        onSubmit={handleSubmit}
        className="px-2.5 py-1.5 border-b border-[#1E222A] flex items-center gap-1.5 bg-[#0D0F12]"
      >
        <input
          type="text"
          value={newTicker}
          onChange={(e) => setNewTicker(e.target.value)}
          placeholder="Add symbol..."
          maxLength={12}
          className="flex-1 min-w-0 bg-transparent px-1 py-0.5 text-[11.5px] font-mono text-[#ECEEF2] placeholder:text-[#555C68] focus:outline-none"
        />
        <button
          type="submit"
          aria-label="Add symbol to watchlist"
          className="p-1 rounded-[3px] hover:bg-[#1F232C] text-[#7D8592] hover:text-[#ECEEF2] transition-colors cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" />
        </button>
      </form>

      {/* Column Headers */}
      <div className="px-3 py-1.5 border-b border-[#1A1D24] bg-[#0E1013] grid grid-cols-12 text-[10px] font-mono uppercase tracking-[0.04em] text-[#5F6672]">
        <span className="col-span-5">Symbol</span>
        <span className="col-span-4 text-right">Last</span>
        <span className="col-span-3 text-right">Score</span>
      </div>

      {/* Tabular Ticker Rows */}
      <div className="flex-1 overflow-y-auto divide-y divide-[#181B22]">
        {loading && items.length === 0 ? (
          <div className="p-3 flex flex-col gap-2">
            {Array.from({ length: 8 }).map((_, i) => (
              <div
                key={i}
                className="h-10 rounded-[4px] bg-[#161920] animate-pulse"
              />
            ))}
          </div>
        ) : (
          sorted.map((item) => {
            const isSelected = item.symbol === activeSymbol;
            const isBuy = item.verdict.includes('BUY');
            const isSell = item.verdict.includes('SELL');
            const shortVerdict =
              item.verdict === 'STRONG BUY'
                ? 'STR BUY'
                : item.verdict === 'STRONG SELL'
                ? 'STR SELL'
                : item.verdict;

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
                className={`group relative px-3 py-2 grid grid-cols-12 items-center gap-1 transition-colors cursor-pointer ${
                  isSelected
                    ? 'bg-[#181C24] border-l-2 border-l-[#ECEEF2]'
                    : 'hover:bg-[#15181F] border-l-2 border-l-transparent'
                }`}
              >
                {/* Col 1: Symbol + Signal/RVOL */}
                <div className="col-span-5 min-w-0 flex flex-col">
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-[12px] font-semibold text-[#F5F6F8] truncate">
                      {item.symbol}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 font-mono text-[10px] mt-0.5">
                    <span
                      className={
                        isBuy
                          ? 'text-[#22C55E] font-medium'
                          : isSell
                          ? 'text-[#EF4444] font-medium'
                          : 'text-[#6D7582]'
                      }
                    >
                      {shortVerdict}
                    </span>
                    <span className="text-[#454B56]">·</span>
                    <span className="text-[#6D7582]">{item.rvol.toFixed(1)}x</span>
                  </div>
                </div>

                {/* Col 2: Price + % Change */}
                <div className="col-span-4 text-right font-mono flex flex-col">
                  <span className="text-[12px] text-[#ECEEF2] font-medium">
                    {formatPrice(item.price)}
                  </span>
                  <span
                    className={`text-[10.5px] mt-0.5 ${
                      item.changePercent >= 0 ? 'text-[#22C55E]' : 'text-[#EF4444]'
                    }`}
                  >
                    {item.changePercent >= 0 ? '+' : ''}
                    {item.changePercent.toFixed(2)}%
                  </span>
                </div>

                {/* Col 3: Signed Composite Score + Hover Remove */}
                <div className="col-span-3 flex items-center justify-end gap-1 font-mono">
                  <span
                    className={`text-[11.5px] font-medium ${
                      item.compositeScore >= 22
                        ? 'text-[#22C55E]'
                        : item.compositeScore <= -22
                        ? 'text-[#EF4444]'
                        : 'text-[#949BA6]'
                    }`}
                  >
                    {item.compositeScore > 0
                      ? `+${Math.round(item.compositeScore)}`
                      : Math.round(item.compositeScore)}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRemoveSymbol(item.symbol);
                    }}
                    title={`Remove ${item.symbol}`}
                    className="opacity-0 group-hover:opacity-100 p-0.5 rounded-[3px] hover:bg-[#262B36] text-[#5F6672] hover:text-[#ECEEF2] transition-opacity cursor-pointer"
                  >
                    <X className="w-3 h-3" />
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
