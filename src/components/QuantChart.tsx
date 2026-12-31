'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AreaSeries,
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  createSeriesMarkers,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import type { ThemeMode } from '@/components/QuantTerminal';
import { formatDateTimeET, formatPrice, formatVolume } from '@/lib/format';
import type { QuantAnalysisResult } from '@/lib/types';

interface QuantChartProps {
  analysis: QuantAnalysisResult;
  isReplayMode: boolean;
  theme?: ThemeMode;
}

type ChartStyle = 'area' | 'candles';

interface OverlayToggles {
  vwap: boolean;
  riskLevels: boolean;
  kalman: boolean;
  ema: boolean;
  orb: boolean;
  volumeProfile: boolean;
  signals: boolean;
}

interface CrosshairHUD {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  vwap?: number;
  kalman?: number;
  buyRatio?: number;
}

// Clean, approachable defaults: show Institutional Average (VWAP) & Trade Targets cleanly; advanced lines are 1 click away
const DEFAULT_TOGGLES: OverlayToggles = {
  vwap: true,
  riskLevels: true,
  kalman: false,
  ema: false,
  orb: false,
  volumeProfile: false,
  signals: false,
};

const TOGGLE_ITEMS: Array<{
  key: keyof OverlayToggles;
  label: string;
  hint: string;
  color: string;
}> = [
  {
    key: 'vwap',
    label: 'Avg Price (VWAP)',
    hint: "Today's volume-weighted institutional average price",
    color: '#F59E0B',
  },
  {
    key: 'riskLevels',
    label: 'Targets & Stop',
    hint: 'Show suggested profit target and stop-loss lines when a signal is active',
    color: '#10B981',
  },
  {
    key: 'kalman',
    label: 'Fair Value',
    hint: 'Kalman Filter smoothed trend fair-value estimate',
    color: '#38BDF8',
  },
  {
    key: 'ema',
    label: 'EMA 9/21',
    hint: 'Fast 9-bar and 21-bar exponential moving averages',
    color: '#94A3B8',
  },
  {
    key: 'orb',
    label: 'Opening Range',
    hint: 'First 5-minute market open high & low breakout levels',
    color: '#60A5FA',
  },
  {
    key: 'volumeProfile',
    label: 'Price Volume',
    hint: 'Horizontal volume-at-price support/resistance bars & Point of Control',
    color: '#CBD5E1',
  },
  {
    key: 'signals',
    label: 'Past Signals',
    hint: 'Historical Buy (L) and Sell (S) triggers on this chart',
    color: '#FB7185',
  },
];

function getChartThemePalette(theme: ThemeMode) {
  if (theme === 'light') {
    return {
      bg: '#FFFFFF',
      text: '#64748B',
      grid: 'rgba(15, 23, 42, 0.045)',
      border: '#E2E8F0',
      crosshairLine: 'rgba(15, 23, 42, 0.25)',
      crosshairLabel: '#0F172A',
    };
  }
  return {
    bg: '#10141D',
    text: '#7D8DA6',
    grid: 'rgba(255, 255, 255, 0.035)',
    border: 'rgba(255, 255, 255, 0.08)',
    crosshairLine: 'rgba(255, 255, 255, 0.24)',
    crosshairLabel: '#1E2738',
  };
}

export const QuantChart: React.FC<QuantChartProps> = ({
  analysis,
  isReplayMode,
  theme = 'dark',
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);

  const areaSeriesRef = useRef<ISeriesApi<'Area'> | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<'Histogram'> | null>(null);
  const vwapSeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const vwapU1Ref = useRef<ISeriesApi<'Line'> | null>(null);
  const vwapL1Ref = useRef<ISeriesApi<'Line'> | null>(null);
  const kalmanSeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const ema9SeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const ema21SeriesRef = useRef<ISeriesApi<'Line'> | null>(null);

  const areaMarkersRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const candleMarkersRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLinesRef = useRef<
    Array<{ series: ISeriesApi<'Area'> | ISeriesApi<'Candlestick'>; line: IPriceLine }>
  >([]);

  const lastSymbolTfRef = useRef<string>('');
  const prevReplayRef = useRef<boolean>(false);
  const barLookupRef = useRef<Map<number, CrosshairHUD>>(new Map());

  const [chartStyle, setChartStyle] = useState<ChartStyle>('area');
  const [toggles, setToggles] = useState<OverlayToggles>(DEFAULT_TOGGLES);
  const [hud, setHud] = useState<CrosshairHUD | null>(null);

  useEffect(() => {
    try {
      const saved = localStorage.getItem('qp_chart_style_v1');
      if (saved === 'area' || saved === 'candles') setChartStyle(saved);
    } catch {
      // ignore
    }
  }, []);

  const handleSelectStyle = (next: ChartStyle) => {
    setChartStyle(next);
    try {
      localStorage.setItem('qp_chart_style_v1', next);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    const map = new Map<number, CrosshairHUD>();
    const vwapMap = new Map(analysis.overlays.vwap.map((p) => [p.time, p.value]));
    const kfMap = new Map(analysis.overlays.kalman.map((p) => [p.time, p.value]));
    const bvcMap = new Map(analysis.overlays.bvcVolume.map((p) => [p.time, p.buyRatio]));

    for (const b of analysis.bars) {
      map.set(b.time, {
        time: b.time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
        vwap: vwapMap.get(b.time),
        kalman: kfMap.get(b.time),
        buyRatio: bvcMap.get(b.time),
      });
    }
    barLookupRef.current = map;
  }, [analysis.bars, analysis.overlays]);

  // Initialize Chart once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const pal = getChartThemePalette(theme);
    const chart = createChart(el, {
      width: el.clientWidth,
      height: el.clientHeight || 460,
      layout: {
        background: { type: ColorType.Solid, color: pal.bg },
        textColor: pal.text,
        fontFamily: 'var(--font-plex-mono), monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: pal.grid },
        horzLines: { color: pal.grid },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: pal.crosshairLine,
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: pal.crosshairLabel,
        },
        horzLine: {
          color: pal.crosshairLine,
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: pal.crosshairLabel,
        },
      },
      rightPriceScale: {
        borderColor: pal.border,
        scaleMargins: { top: 0.08, bottom: 0.22 },
      },
      timeScale: {
        borderColor: pal.border,
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 6,
        barSpacing: 7,
        fixLeftEdge: true,
      },
      localization: {
        timeFormatter: (time: Time) => {
          if (typeof time === 'number') return formatDateTimeET(time);
          return String(time);
        },
      },
    });

    chartRef.current = chart;

    const areaSeries = chart.addSeries(AreaSeries, {
      lineColor: '#10B981',
      topColor: 'rgba(16, 185, 129, 0.28)',
      bottomColor: 'rgba(16, 185, 129, 0.01)',
      lineWidth: 2,
    });
    areaSeriesRef.current = areaSeries;
    areaMarkersRef.current = createSeriesMarkers(areaSeries, []);

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#10B981',
      downColor: '#F43F5E',
      borderVisible: false,
      wickUpColor: '#10B981',
      wickDownColor: '#F43F5E',
    });
    candleSeriesRef.current = candleSeries;
    candleMarkersRef.current = createSeriesMarkers(candleSeries, []);

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' },
      priceScaleId: '',
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.83, bottom: 0 },
    });
    volumeSeriesRef.current = volumeSeries;

    vwapSeriesRef.current = chart.addSeries(LineSeries, {
      color: '#F59E0B',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapU1Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(245, 158, 11, 0.28)',
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapL1Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(245, 158, 11, 0.28)',
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    kalmanSeriesRef.current = chart.addSeries(LineSeries, {
      color: '#38BDF8',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    ema9SeriesRef.current = chart.addSeries(LineSeries, {
      color: '#94A3B8',
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    ema21SeriesRef.current = chart.addSeries(LineSeries, {
      color: '#64748B',
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || typeof param.time !== 'number') {
        setHud(null);
        return;
      }
      const item = barLookupRef.current.get(param.time);
      setHud(item ?? null);
    });

    const resizeObserver = new ResizeObserver(() => {
      if (chartRef.current && containerRef.current) {
        chartRef.current.applyOptions({
          width: containerRef.current.clientWidth,
          height: containerRef.current.clientHeight || 460,
        });
      }
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
      chart.remove();
      chartRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Sync Dark / Light theme options seamlessly
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const pal = getChartThemePalette(theme);
    chart.applyOptions({
      layout: {
        background: { type: ColorType.Solid, color: pal.bg },
        textColor: pal.text,
      },
      grid: {
        vertLines: { color: pal.grid },
        horzLines: { color: pal.grid },
      },
      crosshair: {
        vertLine: {
          color: pal.crosshairLine,
          labelBackgroundColor: pal.crosshairLabel,
        },
        horzLine: {
          color: pal.crosshairLine,
          labelBackgroundColor: pal.crosshairLabel,
        },
      },
      rightPriceScale: { borderColor: pal.border },
      timeScale: { borderColor: pal.border },
    });
  }, [theme]);

  // Populate data, active series style, markers, and price lines
  useEffect(() => {
    const areaSeries = areaSeriesRef.current;
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    const chart = chartRef.current;
    if (!areaSeries || !candleSeries || !volumeSeries || !chart) return;

    const isPositiveDay = analysis.meta.change >= 0;
    areaSeries.applyOptions({
      visible: chartStyle === 'area',
      lineColor: isPositiveDay ? '#10B981' : '#F43F5E',
      topColor: isPositiveDay
        ? 'rgba(16, 185, 129, 0.28)'
        : 'rgba(244, 63, 94, 0.26)',
      bottomColor: isPositiveDay
        ? 'rgba(16, 185, 129, 0.01)'
        : 'rgba(244, 63, 94, 0.01)',
    });
    candleSeries.applyOptions({
      visible: chartStyle === 'candles',
    });

    areaSeries.setData(
      analysis.bars.map((b) => ({
        time: b.time as UTCTimestamp,
        value: b.close,
      }))
    );

    candleSeries.setData(
      analysis.bars.map((b) => ({
        time: b.time as UTCTimestamp,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );

    const bvcMap = new Map(analysis.overlays.bvcVolume.map((v) => [v.time, v.buyRatio]));
    const volumeData = analysis.bars.map((b) => {
      const ratio = bvcMap.get(b.time) ?? (b.close >= b.open ? 0.65 : 0.35);
      const isBuyDominant = ratio >= 0.5;
      const intensity = Math.min(0.62, 0.2 + Math.abs(ratio - 0.5) * 0.9);
      return {
        time: b.time as UTCTimestamp,
        value: b.volume,
        color: isBuyDominant
          ? `rgba(16, 185, 129, ${intensity.toFixed(2)})`
          : `rgba(244, 63, 94, ${intensity.toFixed(2)})`,
      };
    });
    volumeSeries.setData(volumeData);

    const toLine = (pts: { time: number; value: number }[]) =>
      pts.map((p) => ({ time: p.time as UTCTimestamp, value: p.value }));

    vwapSeriesRef.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwap) : []);
    vwapU1Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapUpper1) : []);
    vwapL1Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapLower1) : []);

    kalmanSeriesRef.current?.setData(
      toggles.kalman ? toLine(analysis.overlays.kalman) : []
    );
    ema9SeriesRef.current?.setData(toggles.ema ? toLine(analysis.overlays.ema9) : []);
    ema21SeriesRef.current?.setData(toggles.ema ? toLine(analysis.overlays.ema21) : []);

    const markers: SeriesMarker<Time>[] =
      toggles.signals && analysis.backtest.markers.length > 0
        ? analysis.backtest.markers.map((m) => ({
            time: m.time as UTCTimestamp,
            position: m.side === 'LONG' ? 'belowBar' : 'aboveBar',
            color: m.side === 'LONG' ? '#10B981' : '#F43F5E',
            shape: m.side === 'LONG' ? 'arrowUp' : 'arrowDown',
            text: m.side === 'LONG' ? `Buy ${m.score}` : `Sell ${Math.abs(m.score)}`,
          }))
        : [];

    if (chartStyle === 'area') {
      areaMarkersRef.current?.setMarkers(markers);
      candleMarkersRef.current?.setMarkers([]);
    } else {
      candleMarkersRef.current?.setMarkers(markers);
      areaMarkersRef.current?.setMarkers([]);
    }

    // Clear previous price lines cleanly
    for (const item of priceLinesRef.current) {
      try {
        item.series.removePriceLine(item.line);
      } catch {
        // ignore removed
      }
    }
    priceLinesRef.current = [];

    const activeSeries = chartStyle === 'area' ? areaSeries : candleSeries;
    const addLine = (
      price: number,
      title: string,
      color: string,
      style: LineStyle,
      lineWidth: 1 | 2 = 1,
      axisLabelVisible = true
    ) => {
      if (!Number.isFinite(price) || price <= 0) return;
      const pl = activeSeries.createPriceLine({
        price,
        color,
        lineWidth,
        lineStyle: style,
        axisLabelVisible,
        title,
      });
      priceLinesRef.current.push({ series: activeSeries, line: pl });
    };

    if (toggles.orb) {
      if (analysis.orb.or5High) {
        addLine(
          analysis.orb.or5High,
          'Open High',
          'rgba(96, 165, 250, 0.78)',
          LineStyle.Dashed,
          1,
          true
        );
      }
      if (analysis.orb.or5Low) {
        addLine(
          analysis.orb.or5Low,
          'Open Low',
          'rgba(96, 165, 250, 0.78)',
          LineStyle.Dashed,
          1,
          false
        );
      }
    }

    if (toggles.volumeProfile && analysis.volumeProfile.poc > 0) {
      addLine(
        analysis.volumeProfile.poc,
        'Most Traded',
        'rgba(148, 163, 184, 0.75)',
        LineStyle.Solid,
        1,
        true
      );
    }

    if (toggles.riskLevels && analysis.tradePlan.direction !== 'FLAT') {
      addLine(
        analysis.tradePlan.stopLoss,
        'Stop Loss',
        '#F43F5E',
        LineStyle.Dashed,
        1,
        true
      );
      addLine(
        analysis.tradePlan.takeProfit1,
        'Target 1',
        '#10B981',
        LineStyle.Dashed,
        1,
        true
      );
      addLine(
        analysis.tradePlan.takeProfit2,
        'Target 2',
        'rgba(16, 185, 129, 0.55)',
        LineStyle.Dotted,
        1,
        false
      );
    }

    const key = `${analysis.symbol}:${analysis.timeframe}`;
    const exitedReplay = prevReplayRef.current && !isReplayMode;
    prevReplayRef.current = isReplayMode;

    if (lastSymbolTfRef.current !== key || exitedReplay) {
      lastSymbolTfRef.current = key;
      chart.timeScale().fitContent();
    } else if (isReplayMode) {
      chart.timeScale().scrollToRealTime();
    }
  }, [analysis, toggles, isReplayMode, chartStyle]);

  const activeHud = useMemo<CrosshairHUD | null>(() => {
    if (hud) return hud;
    const last = analysis.bars[analysis.bars.length - 1];
    if (!last) return null;
    const lastVwap = analysis.overlays.vwap[analysis.overlays.vwap.length - 1]?.value;
    const lastKf = analysis.overlays.kalman[analysis.overlays.kalman.length - 1]?.value;
    const lastBvc =
      analysis.overlays.bvcVolume[analysis.overlays.bvcVolume.length - 1]?.buyRatio;
    return {
      time: last.time,
      open: last.open,
      high: last.high,
      low: last.low,
      close: last.close,
      volume: last.volume,
      vwap: lastVwap,
      kalman: lastKf,
      buyRatio: lastBvc,
    };
  }, [hud, analysis]);

  const maxBinVol = useMemo(
    () => Math.max(1, ...analysis.volumeProfile.bins.map((b) => b.totalVolume)),
    [analysis.volumeProfile.bins]
  );

  const toggleItem = (key: keyof OverlayToggles) => {
    setToggles((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const canvasBg = theme === 'light' ? '#FFFFFF' : '#10141D';

  return (
    <section className="qp-card overflow-hidden flex flex-col">
      {/* Top Toolbar: Mountain vs Candles Switcher + Friendly Overlay Pills */}
      <div className="px-4 sm:px-5 py-3 border-b border-[var(--border-subtle)] bg-[var(--bg-inset)] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 flex-wrap">
          {/* Chart Style Switcher */}
          <div
            className="flex items-center bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-0.5 text-[12px]"
            role="group"
            aria-label="Chart visual style"
          >
            <button
              type="button"
              onClick={() => handleSelectStyle('area')}
              className={`px-3 py-1 rounded-lg transition-all cursor-pointer ${
                chartStyle === 'area'
                  ? 'bg-[var(--bg-selected)] text-[var(--text-primary)] font-semibold'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Mountain
            </button>
            <button
              type="button"
              onClick={() => handleSelectStyle('candles')}
              className={`px-3 py-1 rounded-lg transition-all cursor-pointer ${
                chartStyle === 'candles'
                  ? 'bg-[var(--bg-selected)] text-[var(--text-primary)] font-semibold'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Candles
            </button>
          </div>

          {/* Friendly Indicator Toggles */}
          <div className="flex items-center gap-1.5 flex-wrap">
            {TOGGLE_ITEMS.map((btn) => {
              const active = toggles[btn.key];
              return (
                <button
                  key={btn.key}
                  type="button"
                  onClick={() => toggleItem(btn.key)}
                  title={btn.hint}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11.5px] font-medium transition-all cursor-pointer border ${
                    active
                      ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] border-[var(--border-strong)] shadow-xs'
                      : 'bg-transparent text-[var(--text-muted)] border-transparent hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{
                      backgroundColor: btn.color,
                      opacity: active ? 1 : 0.35,
                    }}
                  />
                  {btn.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center gap-3 text-[11.5px] font-mono text-[var(--text-muted)]">
          <span title="Average 1-bar price swing (14-bar ATR)">
            Typical Swing{' '}
            <strong className="text-[var(--text-primary)] font-semibold">
              ±{formatPrice(analysis.tradePlan.atr, analysis.meta.currency)}
            </strong>{' '}
            ({analysis.tradePlan.atrPct.toFixed(2)}%)
          </span>
        </div>
      </div>

      {/* Live Hover / Latest Price Readout Bar */}
      {activeHud ? (
        <div className="px-4 sm:px-5 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-wrap items-center gap-x-4 gap-y-1 text-[11.5px] font-mono">
          <span className="text-[var(--text-secondary)] font-medium">
            {formatDateTimeET(activeHud.time)} ET
          </span>
          <span>
            <span className="text-[var(--text-muted)]">Open </span>
            <span className="text-[var(--text-primary)]">{formatPrice(activeHud.open)}</span>
          </span>
          <span>
            <span className="text-[var(--text-muted)]">High </span>
            <span className="text-[var(--text-primary)]">{formatPrice(activeHud.high)}</span>
          </span>
          <span>
            <span className="text-[var(--text-muted)]">Low </span>
            <span className="text-[var(--text-primary)]">{formatPrice(activeHud.low)}</span>
          </span>
          <span>
            <span className="text-[var(--text-muted)]">Close </span>
            <span
              className={
                activeHud.close >= activeHud.open
                  ? 'text-[var(--up-text)] font-semibold'
                  : 'text-[var(--down-text)] font-semibold'
              }
            >
              {formatPrice(activeHud.close)}
            </span>
          </span>
          <span>
            <span className="text-[var(--text-muted)]">Vol </span>
            <span className="text-[var(--text-primary)]">
              {formatVolume(activeHud.volume)}
            </span>
          </span>
          {activeHud.vwap != null && toggles.vwap ? (
            <span>
              <span className="text-[var(--text-muted)]">Avg Price </span>
              <span className="text-[var(--warn-text)] font-semibold">
                {formatPrice(activeHud.vwap)}
              </span>
            </span>
          ) : null}
          {activeHud.kalman != null && toggles.kalman ? (
            <span>
              <span className="text-[var(--text-muted)]">Fair Value </span>
              <span className="text-[#38BDF8] font-semibold">
                {formatPrice(activeHud.kalman)}
              </span>
            </span>
          ) : null}
          {activeHud.buyRatio != null ? (
            <span>
              <span className="text-[var(--text-muted)]">Buyers </span>
              <span
                className={
                  activeHud.buyRatio >= 0.5
                    ? 'text-[var(--up-text)] font-semibold'
                    : 'text-[var(--down-text)] font-semibold'
                }
              >
                {(activeHud.buyRatio * 100).toFixed(0)}%
              </span>
            </span>
          ) : null}
        </div>
      ) : null}

      {/* Interactive Chart Canvas */}
      <div
        className="relative w-full h-[440px] sm:h-[470px]"
        style={{ backgroundColor: canvasBg }}
      >
        {toggles.volumeProfile && analysis.volumeProfile.bins.length > 0 ? (
          <div
            className="pointer-events-none absolute top-7 bottom-[92px] right-[68px] z-10 w-24 flex flex-col-reverse justify-between opacity-75"
            aria-hidden="true"
          >
            {analysis.volumeProfile.bins.map((bin, idx) => {
              const widthPct = Math.max(2, (bin.totalVolume / maxBinVol) * 100);
              const buyShare =
                bin.totalVolume > 0 ? (bin.buyVolume / bin.totalVolume) * 100 : 50;
              return (
                <div
                  key={idx}
                  className="w-full flex justify-end items-center"
                  style={{ height: `${100 / analysis.volumeProfile.bins.length}%` }}
                >
                  <div
                    className={`h-[76%] rounded-l-xs overflow-hidden flex ${
                      bin.isPoc
                        ? 'ring-1 ring-[var(--text-primary)]'
                        : bin.isValueArea
                        ? 'opacity-90'
                        : 'opacity-35'
                    }`}
                    style={{ width: `${widthPct}%` }}
                  >
                    <div
                      className="h-full bg-[#10B981]/45"
                      style={{ width: `${buyShare}%` }}
                    />
                    <div
                      className="h-full bg-[#F43F5E]/45"
                      style={{ width: `${100 - buyShare}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        ) : null}

        <div ref={containerRef} className="w-full h-full" />
      </div>
    </section>
  );
};
