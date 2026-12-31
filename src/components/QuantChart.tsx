'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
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
import { formatDateTimeET, formatPrice, formatVolume } from '@/lib/format';
import type { QuantAnalysisResult } from '@/lib/types';

interface QuantChartProps {
  analysis: QuantAnalysisResult;
  isReplayMode: boolean;
}

interface OverlayToggles {
  vwap: boolean;
  kalman: boolean;
  ema: boolean;
  orb: boolean;
  volumeProfile: boolean;
  riskLevels: boolean;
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

const DEFAULT_TOGGLES: OverlayToggles = {
  vwap: true,
  kalman: true,
  ema: false,
  orb: true,
  volumeProfile: true,
  riskLevels: true,
  signals: true,
};

const TOGGLE_ITEMS: Array<{ key: keyof OverlayToggles; label: string; color: string }> = [
  { key: 'vwap', label: 'VWAP', color: '#EAB308' },
  { key: 'kalman', label: 'Kalman', color: '#38BDF8' },
  { key: 'ema', label: 'EMA 9/21', color: '#94A3B8' },
  { key: 'orb', label: 'ORB 5m', color: '#60A5FA' },
  { key: 'volumeProfile', label: 'Profile', color: '#CBD5E1' },
  { key: 'riskLevels', label: 'Targets', color: '#22C55E' },
  { key: 'signals', label: 'Entries', color: '#F87171' },
];

export const QuantChart: React.FC<QuantChartProps> = ({ analysis, isReplayMode }) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);

  const candleSeriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<'Histogram'> | null>(null);
  const vwapSeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const vwapU1Ref = useRef<ISeriesApi<'Line'> | null>(null);
  const vwapL1Ref = useRef<ISeriesApi<'Line'> | null>(null);
  const vwapU2Ref = useRef<ISeriesApi<'Line'> | null>(null);
  const vwapL2Ref = useRef<ISeriesApi<'Line'> | null>(null);
  const kalmanSeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const ema9SeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const ema21SeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const markersPluginRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);

  const lastSymbolTfRef = useRef<string>('');
  const prevReplayRef = useRef<boolean>(false);
  const barLookupRef = useRef<Map<number, CrosshairHUD>>(new Map());

  const [toggles, setToggles] = useState<OverlayToggles>(DEFAULT_TOGGLES);
  const [hud, setHud] = useState<CrosshairHUD | null>(null);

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

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: el.clientHeight || 460,
      layout: {
        background: { type: ColorType.Solid, color: '#0D0F12' },
        textColor: '#7D8592',
        fontFamily: 'var(--font-plex-mono), monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: 'rgba(255, 255, 255, 0.03)' },
        horzLines: { color: 'rgba(255, 255, 255, 0.03)' },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: 'rgba(255, 255, 255, 0.22)',
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: '#1E222A',
        },
        horzLine: {
          color: 'rgba(255, 255, 255, 0.22)',
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: '#1E222A',
        },
      },
      rightPriceScale: {
        borderColor: '#1E222A',
        scaleMargins: { top: 0.08, bottom: 0.22 },
      },
      timeScale: {
        borderColor: '#1E222A',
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

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#22C55E',
      downColor: '#EF4444',
      borderVisible: false,
      wickUpColor: '#22C55E',
      wickDownColor: '#EF4444',
    });
    candleSeriesRef.current = candleSeries;
    markersPluginRef.current = createSeriesMarkers(candleSeries, []);

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' },
      priceScaleId: '',
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 },
    });
    volumeSeriesRef.current = volumeSeries;

    vwapSeriesRef.current = chart.addSeries(LineSeries, {
      color: '#EAB308',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    vwapU1Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(234, 179, 8, 0.36)',
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapL1Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(234, 179, 8, 0.36)',
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapU2Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(234, 179, 8, 0.18)',
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapL2Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(234, 179, 8, 0.18)',
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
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
      title: 'EMA9',
    });
    ema21SeriesRef.current = chart.addSeries(LineSeries, {
      color: '#64748B',
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
      title: 'EMA21',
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
  }, []);

  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    const chart = chartRef.current;
    if (!candleSeries || !volumeSeries || !chart) return;

    const candleData = analysis.bars.map((b) => ({
      time: b.time as UTCTimestamp,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
    }));
    candleSeries.setData(candleData);

    const bvcMap = new Map(analysis.overlays.bvcVolume.map((v) => [v.time, v.buyRatio]));
    const volumeData = analysis.bars.map((b) => {
      const ratio = bvcMap.get(b.time) ?? (b.close >= b.open ? 0.65 : 0.35);
      const isBuyDominant = ratio >= 0.5;
      const intensity = Math.min(0.68, 0.22 + Math.abs(ratio - 0.5) * 1.0);
      return {
        time: b.time as UTCTimestamp,
        value: b.volume,
        color: isBuyDominant
          ? `rgba(34, 197, 94, ${intensity.toFixed(2)})`
          : `rgba(239, 68, 68, ${intensity.toFixed(2)})`,
      };
    });
    volumeSeries.setData(volumeData);

    const toLine = (pts: { time: number; value: number }[]) =>
      pts.map((p) => ({ time: p.time as UTCTimestamp, value: p.value }));

    vwapSeriesRef.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwap) : []);
    vwapU1Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapUpper1) : []);
    vwapL1Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapLower1) : []);
    vwapU2Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapUpper2) : []);
    vwapL2Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapLower2) : []);

    kalmanSeriesRef.current?.setData(
      toggles.kalman ? toLine(analysis.overlays.kalman) : []
    );
    ema9SeriesRef.current?.setData(toggles.ema ? toLine(analysis.overlays.ema9) : []);
    ema21SeriesRef.current?.setData(toggles.ema ? toLine(analysis.overlays.ema21) : []);

    if (markersPluginRef.current) {
      if (toggles.signals && analysis.backtest.markers.length > 0) {
        const markers: SeriesMarker<Time>[] = analysis.backtest.markers.map((m) => ({
          time: m.time as UTCTimestamp,
          position: m.side === 'LONG' ? 'belowBar' : 'aboveBar',
          color: m.side === 'LONG' ? '#22C55E' : '#EF4444',
          shape: m.side === 'LONG' ? 'arrowUp' : 'arrowDown',
          text: m.side === 'LONG' ? `L ${m.score}` : `S ${Math.abs(m.score)}`,
        }));
        markersPluginRef.current.setMarkers(markers);
      } else {
        markersPluginRef.current.setMarkers([]);
      }
    }

    for (const line of priceLinesRef.current) {
      try {
        candleSeries.removePriceLine(line);
      } catch {
        // ignore removed
      }
    }
    priceLinesRef.current = [];

    const addLine = (
      price: number,
      title: string,
      color: string,
      style: LineStyle,
      lineWidth: 1 | 2 = 1,
      axisLabelVisible = true
    ) => {
      if (!Number.isFinite(price) || price <= 0) return;
      const pl = candleSeries.createPriceLine({
        price,
        color,
        lineWidth,
        lineStyle: style,
        axisLabelVisible,
        title,
      });
      priceLinesRef.current.push(pl);
    };

    if (toggles.orb) {
      if (analysis.orb.or5High) {
        addLine(analysis.orb.or5High, 'ORH 5m', 'rgba(96, 165, 250, 0.7)', LineStyle.Dashed, 1, true);
      }
      if (analysis.orb.or5Low) {
        addLine(analysis.orb.or5Low, 'ORL 5m', 'rgba(96, 165, 250, 0.7)', LineStyle.Dashed, 1, false);
      }
    }

    if (toggles.volumeProfile && analysis.volumeProfile.poc > 0) {
      addLine(analysis.volumeProfile.poc, 'POC', 'rgba(226, 232, 240, 0.65)', LineStyle.Solid, 1, true);
      addLine(analysis.volumeProfile.vah, 'VAH', 'rgba(148, 163, 184, 0.35)', LineStyle.Dotted, 1, false);
      addLine(analysis.volumeProfile.val, 'VAL', 'rgba(148, 163, 184, 0.35)', LineStyle.Dotted, 1, false);
    }

    if (toggles.riskLevels && analysis.tradePlan.direction !== 'FLAT') {
      addLine(analysis.tradePlan.stopLoss, 'STOP', '#EF4444', LineStyle.Dashed, 1, true);
      addLine(analysis.tradePlan.takeProfit1, 'TP1', '#22C55E', LineStyle.Dashed, 1, true);
      addLine(analysis.tradePlan.takeProfit2, 'TP2', 'rgba(34, 197, 94, 0.6)', LineStyle.Dotted, 1, false);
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
  }, [analysis, toggles, isReplayMode]);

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

  return (
    <section className="qp-surface rounded-[6px] overflow-hidden flex flex-col">
      {/* Top Bar: Overlay Controls + ATR */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-[#1E222A] bg-[#0E1013]">
        <div className="flex items-center gap-1 flex-wrap">
          {TOGGLE_ITEMS.map((btn) => {
            const active = toggles[btn.key];
            return (
              <button
                key={btn.key}
                type="button"
                onClick={() => toggleItem(btn.key)}
                className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-[4px] text-[11px] font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#1C2029] text-[#ECEEF2] border border-[#2D3340]'
                    : 'bg-transparent text-[#6D7582] border border-transparent hover:text-[#B5BCC7]'
                }`}
              >
                <span
                  className="w-1.5 h-1.5 rounded-full"
                  style={{
                    backgroundColor: btn.color,
                    opacity: active ? 1 : 0.3,
                  }}
                />
                {btn.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3 text-[11px] font-mono text-[#7D8592]">
          <span>
            ATR(14){' '}
            <strong className="text-[#D0D5DD] font-medium">
              {formatPrice(analysis.tradePlan.atr, analysis.meta.currency)}
            </strong>{' '}
            ({analysis.tradePlan.atrPct.toFixed(2)}%)
          </span>
          <span className="hidden sm:inline text-[#2C313C]">·</span>
          <span className="hidden sm:inline">
            {analysis.bars.length} bars
          </span>
        </div>
      </div>

      {/* Dedicated Non-Overlapping Crosshair OHLCV Readout Strip */}
      {activeHud ? (
        <div className="px-3.5 py-1.5 border-b border-[#181B22] bg-[#0D0F12] flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] font-mono">
          <span className="text-[#7D8592]">{formatDateTimeET(activeHud.time)} ET</span>
          <span>
            <span className="text-[#5F6672]">O </span>
            <span className="text-[#D0D5DD]">{formatPrice(activeHud.open)}</span>
          </span>
          <span>
            <span className="text-[#5F6672]">H </span>
            <span className="text-[#D0D5DD]">{formatPrice(activeHud.high)}</span>
          </span>
          <span>
            <span className="text-[#5F6672]">L </span>
            <span className="text-[#D0D5DD]">{formatPrice(activeHud.low)}</span>
          </span>
          <span>
            <span className="text-[#5F6672]">C </span>
            <span
              className={
                activeHud.close >= activeHud.open
                  ? 'text-[#22C55E] font-medium'
                  : 'text-[#EF4444] font-medium'
              }
            >
              {formatPrice(activeHud.close)}
            </span>
          </span>
          <span>
            <span className="text-[#5F6672]">Vol </span>
            <span className="text-[#D0D5DD]">{formatVolume(activeHud.volume)}</span>
          </span>
          {activeHud.vwap != null && toggles.vwap ? (
            <span>
              <span className="text-[#5F6672]">VWAP </span>
              <span className="text-[#EAB308]">{formatPrice(activeHud.vwap)}</span>
            </span>
          ) : null}
          {activeHud.kalman != null && toggles.kalman ? (
            <span>
              <span className="text-[#5F6672]">Kalman </span>
              <span className="text-[#38BDF8]">{formatPrice(activeHud.kalman)}</span>
            </span>
          ) : null}
          {activeHud.buyRatio != null ? (
            <span>
              <span className="text-[#5F6672]">Buy Flow </span>
              <span
                className={
                  activeHud.buyRatio >= 0.5 ? 'text-[#22C55E]' : 'text-[#EF4444]'
                }
              >
                {(activeHud.buyRatio * 100).toFixed(0)}%
              </span>
            </span>
          ) : null}
        </div>
      ) : null}

      {/* Candlestick Canvas */}
      <div className="relative w-full h-[450px] sm:h-[470px] bg-[#0D0F12]">
        {toggles.volumeProfile && analysis.volumeProfile.bins.length > 0 ? (
          <div
            className="pointer-events-none absolute top-7 bottom-[92px] right-[68px] z-10 w-24 flex flex-col-reverse justify-between opacity-70"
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
                    className={`h-[76%] rounded-l-[1px] overflow-hidden flex ${
                      bin.isPoc
                        ? 'ring-1 ring-[#ECEEF2]/80'
                        : bin.isValueArea
                        ? 'opacity-90'
                        : 'opacity-35'
                    }`}
                    style={{ width: `${widthPct}%` }}
                  >
                    <div
                      className="h-full bg-[#22C55E]/40"
                      style={{ width: `${buyShare}%` }}
                    />
                    <div
                      className="h-full bg-[#EF4444]/40"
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
