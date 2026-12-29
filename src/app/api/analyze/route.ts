import { NextRequest, NextResponse } from 'next/server';
import { fetchMarketBundle, sanitizeSymbol } from '@/lib/marketData';
import { runQuantAnalysis } from '@/lib/quantEngine';
import type { Timeframe } from '@/lib/types';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

function parseTimeframe(raw: string | null): Timeframe {
  if (raw === '5m' || raw === '15m') return raw;
  return '1m';
}

export async function GET(request: NextRequest) {
  try {
    const { searchParams } = new URL(request.url);
    const rawSymbol = searchParams.get('symbol') || 'NVDA';
    const timeframe = parseTimeframe(searchParams.get('interval'));
    const symbol = sanitizeSymbol(rawSymbol);

    const bundle = await fetchMarketBundle(symbol, timeframe);
    const analysis = runQuantAnalysis(bundle);

    return NextResponse.json(analysis, {
      headers: {
        'Cache-Control': 'no-store, max-age=0',
      },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Failed to analyze ticker';
    return NextResponse.json({ error: message }, { status: 400 });
  }
}
