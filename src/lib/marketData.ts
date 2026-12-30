import { getSectorETF } from './sectorMap';
import type {
  MarketBundle,
  MarketSessionState,
  OHLCVBar,
  StockMeta,
  TickerSearchResult,
  Timeframe,
} from './types';

const YAHOO_HEADERS = {
  'User-Agent':
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
  Accept: 'application/json',
};

interface CacheEntry<T> {
  data: T;
  expiresAt: number;
}

const cache = new Map<string, CacheEntry<unknown>>();

function getCached<T>(key: string): T | null {
  const entry = cache.get(key);
  if (!entry) return null;
  if (Date.now() > entry.expiresAt) {
    cache.delete(key);
    return null;
  }
  return entry.data as T;
}

function setCached<T>(key: string, data: T, ttlMs: number): void {
  if (cache.size > 400) {
    const firstKey = cache.keys().next().value;
    if (firstKey) cache.delete(firstKey);
  }
  cache.set(key, { data, expiresAt: Date.now() + ttlMs });
}

export function sanitizeSymbol(raw: string): string {
  const cleaned = raw.trim().toUpperCase().replace(/[^A-Z0-9.\-^=]/g, '');
  if (!cleaned || cleaned.length > 15) {
    throw new Error(`Invalid ticker symbol: "${raw}"`);
  }
  return cleaned;
}

interface YahooChartResponse {
  chart?: {
    result?: Array<{
      meta: {
        symbol: string;
        longName?: string;
        shortName?: string;
        exchangeName?: string;
        fullExchangeName?: string;
        currency?: string;
        instrumentType?: string;
        regularMarketPrice?: number;
        previousClose?: number;
        chartPreviousClose?: number;
        regularMarketDayHigh?: number;
        regularMarketDayLow?: number;
        regularMarketVolume?: number;
        fiftyTwoWeekHigh?: number;
        fiftyTwoWeekLow?: number;
        regularMarketTime?: number;
        gmtoffset?: number;
        currentTradingPeriod?: {
          pre?: { start: number; end: number };
          regular?: { start: number; end: number };
          post?: { start: number; end: number };
        };
        tradingPeriods?: {
          regular?: Array<Array<{ start: number; end: number }>>;
        };
      };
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
    error?: { code: string; description: string } | null;
  };
}

async function fetchYahooChart(
  symbol: string,
  interval: string,
  range: string,
  includePrePost: boolean,
  ttlMs: number
): Promise<NonNullable<NonNullable<YahooChartResponse['chart']>['result']>[0]> {
  const cacheKey = `yf:${symbol}:${interval}:${range}:${includePrePost}`;
  const cached = getCached<
    NonNullable<NonNullable<YahooChartResponse['chart']>['result']>[0]
  >(cacheKey);
  if (cached) return cached;

  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(
    symbol
  )}?interval=${interval}&range=${range}&includePrePost=${includePrePost}`;

  const response = await fetch(url, {
    headers: YAHOO_HEADERS,
    cache: 'no-store',
    signal: AbortSignal.timeout(10000),
  });

  if (!response.ok) {
    // Retry once against query2 fallback
    const fallbackUrl = url.replace('query1.finance.yahoo.com', 'query2.finance.yahoo.com');
    const retry = await fetch(fallbackUrl, {
      headers: YAHOO_HEADERS,
      cache: 'no-store',
      signal: AbortSignal.timeout(10000),
    });
    if (!retry.ok) {
      throw new Error(`Market data request failed (${retry.status}) for ${symbol}`);
    }
    const json = (await retry.json()) as YahooChartResponse;
    const res = json.chart?.result?.[0];
    if (!res) {
      throw new Error(json.chart?.error?.description ?? `No market data found for ${symbol}`);
    }
    setCached(cacheKey, res, ttlMs);
    return res;
  }

  const json = (await response.json()) as YahooChartResponse;
  if (json.chart?.error) {
    throw new Error(json.chart.error.description || `Ticker ${symbol} not found`);
  }
  const result = json.chart?.result?.[0];
  if (!result) {
    throw new Error(`No market data available for ${symbol}`);
  }

  setCached(cacheKey, result, ttlMs);
  return result;
}

function parseBars(
  timestamps: number[] | undefined,
  quote:
    | {
        open?: Array<number | null>;
        high?: Array<number | null>;
        low?: Array<number | null>;
        close?: Array<number | null>;
        volume?: Array<number | null>;
      }
    | undefined
): OHLCVBar[] {
  if (!timestamps || !quote) return [];
  const opens = quote.open ?? [];
  const highs = quote.high ?? [];
  const lows = quote.low ?? [];
  const closes = quote.close ?? [];
  const volumes = quote.volume ?? [];

  const bars: OHLCVBar[] = [];
  for (let i = 0; i < timestamps.length; i++) {
    const t = timestamps[i];
    const o = opens[i];
    const h = highs[i];
    const l = lows[i];
    const c = closes[i];
    const v = volumes[i] ?? 0;

    if (
      t == null ||
      o == null ||
      h == null ||
      l == null ||
      c == null ||
      !Number.isFinite(o) ||
      !Number.isFinite(h) ||
      !Number.isFinite(l) ||
      !Number.isFinite(c) ||
      o <= 0 ||
      c <= 0
    ) {
      continue;
    }

    const cleanHigh = Math.max(h, o, c);
    const cleanLow = Math.min(l, o, c);
    bars.push({
      time: t,
      open: o,
      high: cleanHigh,
      low: cleanLow,
      close: c,
      volume: Number.isFinite(v) && v >= 0 ? v : 0,
    });
  }

  // Ensure strictly ascending unique timestamps
  bars.sort((a, b) => a.time - b.time);
  const deduped: OHLCVBar[] = [];
  for (const bar of bars) {
    if (deduped.length > 0 && deduped[deduped.length - 1].time === bar.time) {
      deduped[deduped.length - 1] = bar;
    } else {
      deduped.push(bar);
    }
  }
  return deduped;
}

export function aggregateBars(bars: OHLCVBar[], bucketSeconds: number): OHLCVBar[] {
  if (bars.length === 0) return [];
  const aggregated: OHLCVBar[] = [];

  for (const bar of bars) {
    const bucketTime = Math.floor(bar.time / bucketSeconds) * bucketSeconds;
    const prev = aggregated[aggregated.length - 1];
    if (prev && prev.time === bucketTime) {
      prev.high = Math.max(prev.high, bar.high);
      prev.low = Math.min(prev.low, bar.low);
      prev.close = bar.close;
      prev.volume += bar.volume;
      prev.isExtended = Boolean(prev.isExtended && bar.isExtended);
    } else {
      aggregated.push({
        time: bucketTime,
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
        volume: bar.volume,
        isExtended: bar.isExtended,
      });
    }
  }

  return aggregated;
}

function detectSessionState(
  meta: NonNullable<NonNullable<YahooChartResponse['chart']>['result']>[0]['meta'],
  nowSec: number
): MarketSessionState {
  if (meta.instrumentType === 'CRYPTOCURRENCY') return 'CRYPTO_24_7';
  const tp = meta.currentTradingPeriod;
  if (!tp) return 'CLOSED';

  if (tp.regular && nowSec >= tp.regular.start && nowSec < tp.regular.end) {
    return 'REGULAR';
  }
  if (tp.pre && nowSec >= tp.pre.start && nowSec < tp.pre.end) {
    return 'PRE_MARKET';
  }
  if (tp.post && nowSec >= tp.post.start && nowSec < tp.post.end) {
    return 'AFTER_HOURS';
  }
  return 'CLOSED';
}

function splitIntoRthSessions(
  bars1m: OHLCVBar[],
  meta: NonNullable<NonNullable<YahooChartResponse['chart']>['result']>[0]['meta']
): {
  currentRth: OHLCVBar[];
  priorSessions: OHLCVBar[][];
  taggedBars: OHLCVBar[];
  activeRegularStart: number | null;
  activeRegularEnd: number | null;
} {
  if (meta.instrumentType === 'CRYPTOCURRENCY') {
    // Segment 24/7 crypto by UTC day
    const dayMap = new Map<number, OHLCVBar[]>();
    for (const b of bars1m) {
      const dayStart = Math.floor(b.time / 86400) * 86400;
      const arr = dayMap.get(dayStart) ?? [];
      arr.push({ ...b, isExtended: false });
      dayMap.set(dayStart, arr);
    }
    const days = Array.from(dayMap.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([, v]) => v)
      .filter((s) => s.length >= 20);

    const currentRth = days[days.length - 1] ?? bars1m;
    const priorSessions = days.slice(0, -1);
    const activeRegularStart = currentRth[0]
      ? Math.floor(currentRth[0].time / 86400) * 86400
      : null;
    const activeRegularEnd = activeRegularStart ? activeRegularStart + 86400 : null;
    return {
      currentRth,
      priorSessions,
      taggedBars: bars1m.map((b) => ({ ...b, isExtended: false })),
      activeRegularStart,
      activeRegularEnd,
    };
  }

  const regularPeriods: Array<{ start: number; end: number }> = [];
  const rawPeriods = meta.tradingPeriods?.regular ?? [];
  for (const group of rawPeriods) {
    for (const p of group) {
      if (p?.start && p?.end) {
        regularPeriods.push({ start: p.start, end: p.end });
      }
    }
  }

  // Fallback to currentTradingPeriod.regular if tradingPeriods wasn't populated
  if (regularPeriods.length === 0 && meta.currentTradingPeriod?.regular) {
    regularPeriods.push(meta.currentTradingPeriod.regular);
  }

  regularPeriods.sort((a, b) => a.start - b.start);

  const isInsideAnyRegular = (t: number): boolean => {
    for (const p of regularPeriods) {
      if (t >= p.start && t < p.end) return true;
    }
    return false;
  };

  const taggedBars = bars1m.map((b) => ({
    ...b,
    isExtended: regularPeriods.length > 0 ? !isInsideAnyRegular(b.time) : false,
  }));

  const sessionBuckets: Array<{
    period: { start: number; end: number };
    bars: OHLCVBar[];
  }> = [];

  for (const p of regularPeriods) {
    const sessionBars = taggedBars.filter((b) => b.time >= p.start && b.time < p.end);
    if (sessionBars.length >= 5) {
      sessionBuckets.push({ period: p, bars: sessionBars });
    }
  }

  if (sessionBuckets.length === 0) {
    // Fallback: group by UTC date
    const last400 = taggedBars.slice(-390);
    return {
      currentRth: last400,
      priorSessions: [],
      taggedBars,
      activeRegularStart: last400[0]?.time ?? null,
      activeRegularEnd: last400[last400.length - 1]?.time ?? null,
    };
  }

  const latest = sessionBuckets[sessionBuckets.length - 1];
  const priorSessions = sessionBuckets.slice(0, -1).map((s) => s.bars);

  return {
    currentRth: latest.bars,
    priorSessions,
    taggedBars,
    activeRegularStart: latest.period.start,
    activeRegularEnd: latest.period.end,
  };
}

async function fetchMacroPack(
  interval: string,
  range: string,
  ttlMs: number
): Promise<{
  vixBars?: OHLCVBar[];
  tnxBars?: OHLCVBar[];
  hygBars?: OHLCVBar[];
  tltBars?: OHLCVBar[];
  uupBars?: OHLCVBar[];
}> {
  const syms = ['^VIX', '^TNX', 'HYG', 'TLT', 'UUP'] as const;
  const settled = await Promise.allSettled(
    syms.map((s) => fetchYahooChart(s, interval, range, false, ttlMs))
  );
  const pick = (i: number): OHLCVBar[] | undefined => {
    const r = settled[i];
    if (r.status !== 'fulfilled' || !r.value) return undefined;
    return parseBars(r.value.timestamp, r.value.indicators?.quote?.[0]);
  };
  return {
    vixBars: pick(0),
    tnxBars: pick(1),
    hygBars: pick(2),
    tltBars: pick(3),
    uupBars: pick(4),
  };
}

export async function fetchMarketBundle(
  rawSymbol: string,
  timeframe: Timeframe = '1m',
  bypassLiveCache = false,
  includeMLHistory = true
): Promise<MarketBundle> {
  const symbol = sanitizeSymbol(rawSymbol);

  const liveTtl = bypassLiveCache ? 1500 : 4000;
  const fetches = [
    fetchYahooChart(symbol, '1m', '5d', true, liveTtl),
    fetchYahooChart(symbol, '15m', '1mo', false, 60_000),
    fetchYahooChart(symbol, '1d', '1y', false, 300_000),
  ];

  const [res1m, res15m, resDaily] = await Promise.all(fetches);

  // Fetch 60d 2m + 60d 5m + 60d 15m (-> 30m) + 2y 60m + 10y 1d + aligned SPY, Exact Sector ETF & Macro Feeds (cached 5m–15m TTL!)
  const sectorSymbol = getSectorETF(symbol);
  let bars2m60d: OHLCVBar[] | undefined;
  let spy2m60d: OHLCVBar[] | undefined;
  let sector2m60d: OHLCVBar[] | undefined;
  let bars5m60d: OHLCVBar[] | undefined;
  let spy5m60d: OHLCVBar[] | undefined;
  let sector5m60d: OHLCVBar[] | undefined;
  let bars15m60d: OHLCVBar[] | undefined;
  let spy15m60d: OHLCVBar[] | undefined;
  let sector15m60d: OHLCVBar[] | undefined;
  let bars30m60d: OHLCVBar[] | undefined;
  let spy30m60d: OHLCVBar[] | undefined;
  let sector30m60d: OHLCVBar[] | undefined;
  let bars60m2y: OHLCVBar[] | undefined;
  let spy60m2y: OHLCVBar[] | undefined;
  let sector60m2y: OHLCVBar[] | undefined;
  let daily10y: OHLCVBar[] | undefined;
  let spyDaily10y: OHLCVBar[] | undefined;
  let sectorDaily10y: OHLCVBar[] | undefined;
  let macro2m: MarketBundle['macro2m'];
  let macro5m: MarketBundle['macro5m'];
  let macro15m: MarketBundle['macro15m'];
  let macro30m: MarketBundle['macro30m'];
  let macro60m: MarketBundle['macro60m'];
  let macro1d: MarketBundle['macro1d'];

  if (includeMLHistory) {
    const needDistinctSector = sectorSymbol !== 'SPY' && sectorSymbol !== symbol;
    const [settledHist, m2Pack, m5Pack, m15Pack, m60Pack, d1Pack] = await Promise.all([
      Promise.allSettled([
        fetchYahooChart(symbol, '5m', '60d', false, 300_000),
        fetchYahooChart('SPY', '5m', '60d', false, 300_000),
        needDistinctSector
          ? fetchYahooChart(sectorSymbol, '5m', '60d', false, 300_000)
          : Promise.resolve(null),
        fetchYahooChart(symbol, '15m', '60d', false, 300_000),
        fetchYahooChart('SPY', '15m', '60d', false, 300_000),
        needDistinctSector
          ? fetchYahooChart(sectorSymbol, '15m', '60d', false, 300_000)
          : Promise.resolve(null),
        fetchYahooChart(symbol, '60m', '730d', false, 600_000),
        fetchYahooChart('SPY', '60m', '730d', false, 600_000),
        needDistinctSector
          ? fetchYahooChart(sectorSymbol, '60m', '730d', false, 600_000)
          : Promise.resolve(null),
        fetchYahooChart(symbol, '1d', '10y', false, 900_000),
        fetchYahooChart('SPY', '1d', '10y', false, 900_000),
        needDistinctSector
          ? fetchYahooChart(sectorSymbol, '1d', '10y', false, 900_000)
          : Promise.resolve(null),
        fetchYahooChart(symbol, '2m', '60d', false, 300_000),
        fetchYahooChart('SPY', '2m', '60d', false, 300_000),
        needDistinctSector
          ? fetchYahooChart(sectorSymbol, '2m', '60d', false, 300_000)
          : Promise.resolve(null),
      ]),
      fetchMacroPack('2m', '60d', 600_000),
      fetchMacroPack('5m', '60d', 600_000),
      fetchMacroPack('15m', '60d', 600_000),
      fetchMacroPack('60m', '730d', 900_000),
      fetchMacroPack('1d', '10y', 900_000),
    ]);

    const extract = (idx: number): OHLCVBar[] | undefined => {
      const s = settledHist[idx];
      if (s.status !== 'fulfilled' || !s.value) return undefined;
      return parseBars(s.value.timestamp, s.value.indicators?.quote?.[0]);
    };

    bars5m60d = extract(0);
    spy5m60d = extract(1);
    sector5m60d = extract(2) ?? spy5m60d;
    bars15m60d = extract(3);
    spy15m60d = extract(4);
    sector15m60d = extract(5) ?? spy15m60d;
    bars60m2y = extract(6);
    spy60m2y = extract(7);
    sector60m2y = extract(8) ?? spy60m2y;
    daily10y = extract(9);
    spyDaily10y = extract(10);
    sectorDaily10y = extract(11) ?? spyDaily10y;
    bars2m60d = extract(12);
    spy2m60d = extract(13);
    sector2m60d = extract(14) ?? spy2m60d;
    macro2m = m2Pack;
    macro5m = m5Pack;
    macro15m = m15Pack;
    macro60m = m60Pack;
    macro1d = d1Pack;
  }

  const rawBars1m = parseBars(res1m.timestamp, res1m.indicators?.quote?.[0]);
  if (rawBars1m.length < 15) {
    throw new Error(`Insufficient intraday bars available for ${symbol}`);
  }

  const {
    currentRth,
    priorSessions,
    taggedBars,
    activeRegularStart,
    activeRegularEnd,
  } = splitIntoRthSessions(rawBars1m, res1m.meta);

  const bars15mFetched = parseBars(res15m.timestamp, res15m.indicators?.quote?.[0]);
  const dailyBars = parseBars(resDaily.timestamp, resDaily.indicators?.quote?.[0]);

  const bars5mAll = aggregateBars(taggedBars, 300);
  const rth5m = aggregateBars(currentRth, 300);
  const rth15m = aggregateBars(currentRth, 900);

  // Merge latest 1m-derived 15m bars into fetched 15m so live bar is up-to-date
  const merged15m = [...bars15mFetched];
  if (rth15m.length > 0) {
    const lastFetchedTime = merged15m[merged15m.length - 1]?.time ?? 0;
    for (const b of rth15m) {
      if (b.time > lastFetchedTime) {
        merged15m.push(b);
      } else if (b.time === lastFetchedTime && merged15m.length > 0) {
        merged15m[merged15m.length - 1] = b;
      }
    }
  }

  // Pick chart display bars: show rich intraday history for selected timeframe
  let selectedBars: OHLCVBar[];
  let selectedRthBars: OHLCVBar[];

  if (timeframe === '1m') {
    // Show active RTH session (plus latest extended hours if live after/pre market)
    const sessionStart = activeRegularStart ?? currentRth[0]?.time ?? 0;
    const activeDayBars = taggedBars.filter((b) => b.time >= sessionStart - 1800);
    selectedBars = activeDayBars.length >= 60 ? activeDayBars : taggedBars.slice(-420);
    selectedRthBars = currentRth;
  } else if (timeframe === '5m') {
    selectedBars = bars5mAll.slice(-260);
    selectedRthBars = rth5m;
  } else {
    selectedBars = merged15m.slice(-220);
    selectedRthBars = rth15m.length >= 8 ? rth15m : merged15m.slice(-30);
  }

  const nowSec = Math.floor(Date.now() / 1000);
  const sessionState = detectSessionState(res1m.meta, nowSec);
  const lastBar = taggedBars[taggedBars.length - 1];
  const regularMarketPrice =
    res1m.meta.regularMarketPrice ?? currentRth[currentRth.length - 1]?.close ?? lastBar.close;

  // Use live bar close when in extended hours or crypto, else regularMarketPrice or latest 1m close
  const currentPrice =
    sessionState === 'AFTER_HOURS' || sessionState === 'PRE_MARKET'
      ? lastBar.close
      : sessionState === 'REGULAR' || sessionState === 'CRYPTO_24_7'
      ? lastBar.close || regularMarketPrice
      : regularMarketPrice;

  const previousClose =
    res1m.meta.previousClose ??
    res1m.meta.chartPreviousClose ??
    dailyBars[dailyBars.length - 2]?.close ??
    currentRth[0]?.open ??
    currentPrice;

  const change = currentPrice - previousClose;
  const changePercent = previousClose > 0 ? (change / previousClose) * 100 : 0;

  const computedDayHigh =
    res1m.meta.regularMarketDayHigh ??
    Math.max(...currentRth.map((b) => b.high));
  const computedDayLow =
    res1m.meta.regularMarketDayLow ??
    Math.min(...currentRth.map((b) => b.low));
  const computedDayVolume =
    res1m.meta.regularMarketVolume ??
    currentRth.reduce((acc, b) => acc + b.volume, 0);

  const meta: StockMeta = {
    symbol: res1m.meta.symbol || symbol,
    name: res1m.meta.longName || res1m.meta.shortName || symbol,
    exchange: res1m.meta.fullExchangeName || res1m.meta.exchangeName || 'US',
    currency: res1m.meta.currency || 'USD',
    instrumentType: res1m.meta.instrumentType || 'EQUITY',
    currentPrice,
    regularMarketPrice,
    previousClose,
    dayHigh: computedDayHigh,
    dayLow: computedDayLow,
    dayVolume: computedDayVolume,
    fiftyTwoWeekHigh: res1m.meta.fiftyTwoWeekHigh ?? null,
    fiftyTwoWeekLow: res1m.meta.fiftyTwoWeekLow ?? null,
    change,
    changePercent,
    sessionState,
    regularStart: activeRegularStart,
    regularEnd: activeRegularEnd,
    lastUpdated: Date.now(),
  };

  // Merge latest live 2m, 5m & 15m bars into 60-day histories so live inference is up-to-the-second
  const rth2m = aggregateBars(currentRth, 120);
  if (bars2m60d && bars2m60d.length > 0 && rth2m.length > 0) {
    const lastHist2T = bars2m60d[bars2m60d.length - 1].time;
    const merged2Hist = [...bars2m60d];
    for (const b of rth2m) {
      if (b.time > lastHist2T) merged2Hist.push(b);
      else if (b.time === lastHist2T) merged2Hist[merged2Hist.length - 1] = b;
    }
    bars2m60d = merged2Hist;
  }
  if (bars5m60d && bars5m60d.length > 0 && rth5m.length > 0) {
    const lastHistT = bars5m60d[bars5m60d.length - 1].time;
    const mergedHist = [...bars5m60d];
    for (const b of rth5m) {
      if (b.time > lastHistT) mergedHist.push(b);
      else if (b.time === lastHistT) mergedHist[mergedHist.length - 1] = b;
    }
    bars5m60d = mergedHist;
  }
  if (bars15m60d && bars15m60d.length > 0 && rth15m.length > 0) {
    const lastHist15T = bars15m60d[bars15m60d.length - 1].time;
    const merged15Hist = [...bars15m60d];
    for (const b of rth15m) {
      if (b.time > lastHist15T) merged15Hist.push(b);
      else if (b.time === lastHist15T) merged15Hist[merged15Hist.length - 1] = b;
    }
    bars15m60d = merged15Hist;
  }

  // Derive 30m 60-day history directly from 15m 60-day history in ~0.1ms with zero extra HTTP calls!
  if (bars15m60d && bars15m60d.length >= 40) {
    bars30m60d = aggregateBars(bars15m60d, 1800);
    spy30m60d = spy15m60d ? aggregateBars(spy15m60d, 1800) : undefined;
    sector30m60d = sector15m60d ? aggregateBars(sector15m60d, 1800) : spy30m60d;
    macro30m = macro15m
      ? {
          vixBars: macro15m.vixBars ? aggregateBars(macro15m.vixBars, 1800) : undefined,
          tnxBars: macro15m.tnxBars ? aggregateBars(macro15m.tnxBars, 1800) : undefined,
          hygBars: macro15m.hygBars ? aggregateBars(macro15m.hygBars, 1800) : undefined,
          tltBars: macro15m.tltBars ? aggregateBars(macro15m.tltBars, 1800) : undefined,
          uupBars: macro15m.uupBars ? aggregateBars(macro15m.uupBars, 1800) : undefined,
        }
      : undefined;
  }

  return {
    meta,
    timeframe,
    bars: selectedBars,
    rthBars: selectedRthBars,
    rth1mBars: currentRth,
    priorRth1mSessions: priorSessions,
    bars1m: taggedBars.slice(-500),
    bars5m: bars5mAll.slice(-260),
    bars15m: merged15m.slice(-220),
    dailyBars,
    bars2m60d,
    spy2m60d,
    sector2m60d,
    bars5m60d,
    spy5m60d,
    sectorSymbol,
    sector5m60d,
    bars15m60d,
    spy15m60d,
    sector15m60d,
    bars30m60d,
    spy30m60d,
    sector30m60d,
    bars60m2y,
    spy60m2y,
    sector60m2y,
    daily10y,
    spyDaily10y,
    sectorDaily10y,
    macro2m,
    macro5m,
    macro15m,
    macro30m,
    macro60m,
    macro1d,
  };
}

export async function searchTickers(query: string): Promise<TickerSearchResult[]> {
  const q = query.trim();
  if (!q) return [];
  const cacheKey = `search:${q.toLowerCase()}`;
  const cached = getCached<TickerSearchResult[]>(cacheKey);
  if (cached) return cached;

  const url = `https://query1.finance.yahoo.com/v1/finance/search?q=${encodeURIComponent(
    q
  )}&quotesCount=10&newsCount=0&enableFuzzyQuery=false`;

  const response = await fetch(url, {
    headers: YAHOO_HEADERS,
    signal: AbortSignal.timeout(6000),
  });
  if (!response.ok) return [];

  const json = (await response.json()) as {
    quotes?: Array<{
      symbol?: string;
      shortname?: string;
      longname?: string;
      exchDisp?: string;
      exchange?: string;
      quoteType?: string;
    }>;
  };

  const allowedTypes = new Set(['EQUITY', 'ETF', 'CRYPTOCURRENCY', 'INDEX', 'FUTURE']);
  const results: TickerSearchResult[] = (json.quotes ?? [])
    .filter((item) => item.symbol && (!item.quoteType || allowedTypes.has(item.quoteType)))
    .slice(0, 8)
    .map((item) => ({
      symbol: item.symbol!,
      name: item.shortname || item.longname || item.symbol!,
      exchange: item.exchDisp || item.exchange || 'US',
      type: item.quoteType || 'EQUITY',
    }));

  setCached(cacheKey, results, 120_000);
  return results;
}
