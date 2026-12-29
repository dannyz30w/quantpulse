import { NextRequest } from 'next/server';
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
  const { searchParams } = new URL(request.url);
  const rawSymbol = searchParams.get('symbol') || 'NVDA';
  const timeframe = parseTimeframe(searchParams.get('interval'));

  let symbol: string;
  try {
    symbol = sanitizeSymbol(rawSymbol);
  } catch (err) {
    return new Response(
      JSON.stringify({ error: err instanceof Error ? err.message : 'Invalid symbol' }),
      { status: 400, headers: { 'Content-Type': 'application/json' } }
    );
  }

  const encoder = new TextEncoder();

  const stream = new ReadableStream({
    async start(controller) {
      let closed = false;
      let timer: ReturnType<typeof setInterval> | null = null;
      let inFlight = false;

      const sendEvent = (event: string, data: unknown) => {
        if (closed) return;
        try {
          controller.enqueue(
            encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
          );
        } catch {
          closed = true;
        }
      };

      const cleanup = () => {
        closed = true;
        if (timer) {
          clearInterval(timer);
          timer = null;
        }
        try {
          controller.close();
        } catch {
          // already closed
        }
      };

      request.signal.addEventListener('abort', cleanup);

      const pushUpdate = async (bypassCache: boolean) => {
        if (closed || inFlight) return;
        inFlight = true;
        const started = Date.now();
        try {
          const bundle = await fetchMarketBundle(symbol, timeframe, bypassCache);
          const analysis = runQuantAnalysis(bundle);
          sendEvent('analysis', {
            analysis,
            latencyMs: Date.now() - started,
            serverTime: Date.now(),
          });
        } catch (err) {
          sendEvent('error', {
            message: err instanceof Error ? err.message : 'Stream fetch failed',
          });
        } finally {
          inFlight = false;
        }
      };

      // Initial immediate snapshot
      await pushUpdate(false);

      // Push live updates every 4.5 seconds
      timer = setInterval(() => {
        void pushUpdate(true);
      }, 4500);
    },
  });

  return new Response(stream, {
    headers: {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    },
  });
}
