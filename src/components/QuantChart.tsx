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

  // Build lookup map for instant crosshair HUD readout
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

  // Initialize chart once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: el.clientHeight || 460,
      layout: {
        background: { type: ColorType.Solid, color: '#0A0E16' },
        textColor: '#94A3B8',
        fontFamily: 'var(--font-jetbrains-mono), monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: 'rgba(148, 163, 184, 0.06)' },
        horzLines: { color: 'rgba(148, 163, 184, 0.06)' },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: 'rgba(148, 163, 184, 0.35)',
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: '#1E293B',
        },
        horzLine: {
          color: 'rgba(148, 163, 184, 0.35)',
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: '#1E293B',
        },
      },
      rightPriceScale: {
        borderColor: 'rgba(148, 163, 184, 0.14)',
        scaleMargins: { top: 0.08, bottom: 0.22 },
      },
      timeScale: {
        borderColor: 'rgba(148, 163, 184, 0.14)',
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
      upColor: '#10B981',
      downColor: '#F43F5E',
      borderVisible: false,
      wickUpColor: '#10B981',
      wickDownColor: '#F43F5E',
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
      color: '#F59E0B',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: true,
      title: 'VWAP',
    });

    vwapU1Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(245, 158, 11, 0.42)',
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapL1Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(245, 158, 11, 0.42)',
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapU2Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(245, 158, 11, 0.22)',
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwapL2Ref.current = chart.addSeries(LineSeries, {
      color: 'rgba(245, 158, 11, 0.22)',
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    kalmanSeriesRef.current = chart.addSeries(LineSeries, {
      color: '#06B6D4',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: true,
      title: 'Kalman',
    });

    ema9SeriesRef.current = chart.addSeries(LineSeries, {
      color: '#60A5FA',
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
      title: 'EMA9',
    });
    ema21SeriesRef.current = chart.addSeries(LineSeries, {
      color: '#A78BFA',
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

  // Push series data, markers, and structural price lines whenever analysis or toggles change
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
      const intensity = Math.min(0.75, 0.25 + Math.abs(ratio - 0.5) * 1.1);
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
    vwapU2Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapUpper2) : []);
    vwapL2Ref.current?.setData(toggles.vwap ? toLine(analysis.overlays.vwapLower2) : []);

    kalmanSeriesRef.current?.setData(
      toggles.kalman ? toLine(analysis.overlays.kalman) : []
    );
    ema9SeriesRef.current?.setData(toggles.ema ? toLine(analysis.overlays.ema9) : []);
    ema21SeriesRef.current?.setData(toggles.ema ? toLine(analysis.overlays.ema21) : []);

    // Causal Triple-Barrier Signal Markers
    if (markersPluginRef.current) {
      if (toggles.signals && analysis.backtest.markers.length > 0) {
        const markers: SeriesMarker<Time>[] = analysis.backtest.markers.map((m) => ({
          time: m.time as UTCTimestamp,
          position: m.side === 'LONG' ? 'belowBar' : 'aboveBar',
          color: m.side === 'LONG' ? '#10B981' : '#F43F5E',
          shape: m.side === 'LONG' ? 'arrowUp' : 'arrowDown',
          text: m.side === 'LONG' ? `B ${m.score}` : `S ${Math.abs(m.score)}`,
        }));
        markersPluginRef.current.setMarkers(markers);
      } else {
        markersPluginRef.current.setMarkers([]);
      }
    }

    // Clear prior price lines and rebuild cleanly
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
        addLine(analysis.orb.or5High, 'ORH 5m', 'rgba(56, 189, 248, 0.72)', LineStyle.Dashed, 1, true);
      }
      if (analysis.orb.or5Low) {
        addLine(analysis.orb.or5Low, 'ORL 5m', 'rgba(56, 189, 248, 0.72)', LineStyle.Dashed, 1, false);
      }
    }

    if (toggles.volumeProfile && analysis.volumeProfile.poc > 0) {
      addLine(analysis.volumeProfile.poc, 'POC', 'rgba(168, 85, 247, 0.85)', LineStyle.Solid, 1, true);
      addLine(analysis.volumeProfile.vah, 'VAH', 'rgba(168, 85, 247, 0.45)', LineStyle.Dotted, 1, false);
      addLine(analysis.volumeProfile.val, 'VAL', 'rgba(168, 85, 247, 0.45)', LineStyle.Dotted, 1, false);
    }

    if (toggles.riskLevels && analysis.tradePlan.direction !== 'FLAT') {
      addLine(analysis.tradePlan.stopLoss, 'ATR STOP', '#F43F5E', LineStyle.Dashed, 1, true);
      addLine(analysis.tradePlan.takeProfit1, 'TP1 1.5R', '#10B981', LineStyle.Dashed, 1, true);
      addLine(analysis.tradePlan.takeProfit2, 'TP2 2.5R', 'rgba(16, 185, 129, 0.65)', LineStyle.Dotted, 1, false);
    }

    // Fit content when switching symbol/timeframe or exiting Replay Mode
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
    () =>
      Math.max(
        1,
        ...analysis.volumeProfile.bins.map((b) => b.totalVolume)
      ),
    [analysis.volumeProfile.bins]
  );

  const toggleItem = (key: keyof OverlayToggles) => {
    setToggles((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const toggleButtons: Array<{ key: keyof OverlayToggles; label: string; dot: string }> = [
    { key: 'vwap', label: 'VWAP ±σ', dot: 'bg-amber-400' },
    { key: 'kalman', label: 'Kalman FV', dot: 'bg-cyan-400' },
    { key: 'ema', label: 'EMA 9/21', dot: 'bg-blue-400' },
    { key: 'orb', label: '5m ORB', dot: 'bg-sky-400' },
    { key: 'volumeProfile', label: 'Vol Profile', dot: 'bg-purple-400' },
    { key: 'riskLevels', label: 'ATR SL/TP', dot: 'bg-emerald-400' },
    { key: 'signals', label: 'Signals', dot: 'bg-rose-400' },
  ];

  return (
    <div className="qp-panel rounded-xl overflow-hidden flex flex-col">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-slate-800/80 bg-[#0B0F17]">
        <div className="flex items-center gap-1.5 flex-wrap">
          {toggleButtons.map((btn) => {
            const active = toggles[btn.key];
            return (
              <button
                key={btn.key}
                type="button"
                onClick={() => toggleItem(btn.key)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-slate-800/90 text-slate-100 border border-slate-600/60'
                    : 'bg-transparent text-slate-500 border border-slate-800/70 hover:text-slate-300'
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${btn.dot} ${
                    active ? 'opacity-100' : 'opacity-30'
                  }`}
                />
                {btn.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400">
          <span>
            ATR(14):{' '}
            <strong className="text-slate-200">
              {formatPrice(analysis.tradePlan.atr, analysis.meta.currency)}
            </strong>{' '}
            ({analysis.tradePlan.atrPct.toFixed(2)}%)
          </span>
          <span className="hidden sm:inline text-slate-700">|</span>
          <span className="hidden sm:inline">
            Bars: <strong className="text-slate-200">{analysis.bars.length}</strong>
          </span>
        </div>
      </div>

      {/* Main Chart Surface */}
      <div className="relative w-full h-[450px] sm:h-[480px] bg-[#0A0E16]">
        {/* Floating OHLCV + Quant Overlay HUD */}
        {activeHud && (
          <div className="pointer-events-none absolute top-2.5 left-3 z-20 flex flex-wrap items-center gap-x-3 gap-y-1 bg-[#07090E]/82 backdrop-blur-sm border border-slate-800/70 rounded-lg px-2.5 py-1.5 text-[11px] font-mono">
            <span className="text-slate-400">{formatDateTimeET(activeHud.time)} ET</span>
            <span>
              O <span className="text-slate-200">{formatPrice(activeHud.open)}</span>
            </span>
            <span>
              H <span className="text-emerald-400">{formatPrice(activeHud.high)}</span>
            </span>
            <span>
              L <span className="text-rose-400">{formatPrice(activeHud.low)}</span>
            </span>
            <span>
              C{' '}
              <span
                className={
                  activeHud.close >= activeHud.open
                    ? 'text-emerald-400 font-semibold'
                    : 'text-rose-400 font-semibold'
                }
              >
                {formatPrice(activeHud.close)}
              </span>
            </span>
            <span>
              Vol <span className="text-slate-200">{formatVolume(activeHud.volume)}</span>
            </span>
            {activeHud.vwap != null && toggles.vwap && (
              <span>
                VWAP <span className="text-amber-400">{formatPrice(activeHud.vwap)}</span>
              </span>
            )}
            {activeHud.kalman != null && toggles.kalman && (
              <span>
                KF <span className="text-cyan-400">{formatPrice(activeHud.kalman)}</span>
              </span>
            )}
            {activeHud.buyRatio != null && (
              <span>
                BVC Buy{' '}
                <span
                  className={
                    activeHud.buyRatio >= 0.5 ? 'text-emerald-400' : 'text-rose-400'
                  }
                >
                  {(activeHud.buyRatio * 100).toFixed(0)}%
                </span>
              </span>
            )}
          </div>
        )}

        {/* Embedded Right-Edge Intraday Volume Profile Overlay */}
        {toggles.volumeProfile && analysis.volumeProfile.bins.length > 0 && (
          <div
            className="pointer-events-none absolute top-9 bottom-[96px] right-[68px] z-10 w-24 flex flex-col-reverse justify-between opacity-75"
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
                    className={`h-[78%] rounded-l-[2px] overflow-hidden flex ${
                      bin.isPoc
                        ? 'ring-1 ring-purple-400/90'
                        : bin.isValueArea
                        ? 'opacity-90'
                        : 'opacity-40'
                    }`}
                    style={{ width: `${widthPct}%` }}
                  >
                    <div
                      className="h-full bg-emerald-500/45"
                      style={{ width: `${buyShare}%` }}
                    />
                    <div
                      className="h-full bg-rose-500/45"
                      style={{ width: `${100 - buyShare}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}

        <div ref={containerRef} className="w-full h-full" />
      </div>
    </div>
  );
};
