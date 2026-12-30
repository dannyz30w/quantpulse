import fs from 'node:fs';
import path from 'node:path';
import { TRAINING_UNIVERSE, symbolToCacheFilename } from '../src/lib/sectorMap';
import type { OHLCVBar } from '../src/lib/types';

const CACHE_ROOT = path.resolve(__dirname, '../data/cache');
const HEADERS = {
  'User-Agent':
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
};

type DatasetSpec = {
  dir: string;
  interval: string;
  range: string;
};

const SPECS: DatasetSpec[] = [
  { dir: '2m_60d', interval: '2m', range: '60d' },
  { dir: '5m_60d', interval: '5m', range: '60d' },
  { dir: '15m_60d', interval: '15m', range: '60d' },
  { dir: '30m_60d', interval: '30m', range: '60d' },
  { dir: '60m_2y', interval: '60m', range: '730d' },
  { dir: '1d_25y', interval: '1d', range: '25y' },
];

async function fetchYahoo(symbol: string, interval: string, range: string): Promise<OHLCVBar[]> {
  const hosts = ['query1.finance.yahoo.com', 'query2.finance.yahoo.com'];
  let json: unknown = null;

  for (let attempt = 0; attempt < 3; attempt++) {
    const host = hosts[attempt % 2];
    const url = `https://${host}/v8/finance/chart/${encodeURIComponent(
      symbol
    )}?interval=${interval}&range=${range}&includePrePost=false`;
    try {
      const res = await fetch(url, {
        headers: HEADERS,
        signal: AbortSignal.timeout(12000),
      });
      if (res.ok) {
        json = await res.json();
        break;
      }
      if (res.status === 429) {
        await new Promise((r) => setTimeout(r, 700 * (attempt + 1)));
      }
    } catch {
      await new Promise((r) => setTimeout(r, 350 * (attempt + 1)));
    }
  }

  if (!json) return [];
  const typed = json as {
    chart?: {
      result?: Array<{
        timestamp?: number[];
        indicators?: {
          quote?: Array<{
            open?: Array<number | null>;
            high?: Array<number | null>;
            low?: Array<number | null>;
            close?: Array<number | null>;
            volume?: Array<number | null>;
          }>;
        };
      }>;
    };
  };

  const res0 = typed.chart?.result?.[0];
  const ts = res0?.timestamp ?? [];
  const q = res0?.indicators?.quote?.[0];
  const bars: OHLCVBar[] = [];
  for (let i = 0; i < ts.length; i++) {
    const o = q?.open?.[i];
    const h = q?.high?.[i];
    const l = q?.low?.[i];
    const c = q?.close?.[i];
    const v = q?.volume?.[i] ?? 0;
    if (
      o == null ||
      h == null ||
      l == null ||
      c == null ||
      !Number.isFinite(o) ||
      !Number.isFinite(c) ||
      o <= 0 ||
      c <= 0
    ) {
      continue;
    }
    bars.push({
      time: ts[i],
      open: Number(o.toFixed(4)),
      high: Number(Math.max(h, o, c).toFixed(4)),
      low: Number(Math.min(l, o, c).toFixed(4)),
      close: Number(c.toFixed(4)),
      volume: Number.isFinite(v) && v >= 0 ? Math.round(v) : 0,
    });
  }
  return bars;
}

async function runPool<T>(
  items: T[],
  concurrency: number,
  fn: (item: T) => Promise<void>
): Promise<void> {
  let idx = 0;
  const workers = Array.from({ length: concurrency }, async () => {
    while (idx < items.length) {
      const cur = items[idx++];
      await fn(cur);
    }
  });
  await Promise.all(workers);
}

async function main() {
  const uniqueSymbols = TRAINING_UNIVERSE;
  console.log(
    `Downloading ${uniqueSymbols.length} institutional tickers + macro/VIX/rates feeds across 6 horizons (2m 60d, 5m 60d, 15m 60d, 30m 60d, 60m 2y, 1d 25y)...\n`
  );

  const totals: Record<string, { files: number; bars: number }> = {};

  for (const spec of SPECS) {
    const outDir = path.join(CACHE_ROOT, spec.dir);
    fs.mkdirSync(outDir, { recursive: true });
    let files = 0;
    let totalBars = 0;

    await runPool(uniqueSymbols, 14, async (sym) => {
      // Support both legacy `${sym}.json` and safe `symbolToCacheFilename(sym)`
      const safeName = symbolToCacheFilename(sym);
      const filePath = path.join(outDir, safeName);
      const legacyPath = path.join(outDir, `${sym}.json`);
      const existingPath = fs.existsSync(filePath)
        ? filePath
        : fs.existsSync(legacyPath)
        ? legacyPath
        : null;

      if (existingPath) {
        try {
          const existing = JSON.parse(fs.readFileSync(existingPath, 'utf8')) as OHLCVBar[];
          if (existing.length >= 50) {
            if (existingPath !== filePath) {
              fs.writeFileSync(filePath, JSON.stringify(existing), 'utf8');
            }
            files++;
            totalBars += existing.length;
            return;
          }
        } catch {
          // re-fetch if corrupted
        }
      }

      const bars = await fetchYahoo(sym, spec.interval, spec.range);
      if (bars.length >= 50) {
        fs.writeFileSync(filePath, JSON.stringify(bars), 'utf8');
        files++;
        totalBars += bars.length;
      }
    });

    totals[spec.dir] = { files, bars: totalBars };
    console.log(
      `  [${spec.dir.padEnd(7)}] Cached ${files}/${uniqueSymbols.length} symbols -> ${totalBars.toLocaleString()} historical bars`
    );
  }

  const grandTotal = Object.values(totals).reduce((a, x) => a + x.bars, 0);
  console.log(
    `\nGRAND TOTAL CACHED HISTORICAL DATASET: ${grandTotal.toLocaleString()} REAL OHLCV BARS!`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
