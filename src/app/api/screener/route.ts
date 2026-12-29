import { NextRequest, NextResponse } from 'next/server';
import { fetchMarketBundle, sanitizeSymbol } from '@/lib/marketData';
import { runQuantAnalysis } from '@/lib/quantEngine';
import type { ScannerQuoteItem } from '@/lib/types';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

const DEFAULT_SYMBOLS = [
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

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const raw = searchParams.get('symbols');

  let symbols = DEFAULT_SYMBOLS;
  if (raw) {
    const parsed = raw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 14);
    const clean: string[] = [];
    for (const s of parsed) {
      try {
        clean.push(sanitizeSymbol(s));
      } catch {
        // skip invalid
      }
    }
    if (clean.length > 0) symbols = clean;
  }

  const settled = await Promise.allSettled(
    symbols.map(async (sym): Promise<ScannerQuoteItem> => {
      const bundle = await fetchMarketBundle(sym, '5m', false, false);
      const analysis = runQuantAnalysis(bundle);
      return {
        symbol: analysis.meta.symbol,
        name: analysis.meta.name,
        price: analysis.meta.currentPrice,
        changePercent: Number(analysis.meta.changePercent.toFixed(2)),
        verdict: analysis.verdict,
        compositeScore: analysis.compositeScore,
        confidence: analysis.confidence,
        regime: analysis.regime.regime,
        hurst: analysis.regime.hurstExponent,
        rvol: analysis.regime.rvol,
        vpin: analysis.regime.vpin,
        sessionState: analysis.meta.sessionState,
      };
    })
  );

  const items: ScannerQuoteItem[] = [];
  for (const res of settled) {
    if (res.status === 'fulfilled') {
      items.push(res.value);
    }
  }

  return NextResponse.json(
    { items, updatedAt: Date.now() },
    { headers: { 'Cache-Control': 'no-store, max-age=0' } }
  );
}
