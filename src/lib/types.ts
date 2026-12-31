export type Timeframe = '1m' | '5m' | '15m';

export interface OHLCVBar {
  time: number; // Unix timestamp in seconds
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  isExtended?: boolean;
}

export type MarketSessionState =
  | 'PRE_MARKET'
  | 'REGULAR'
  | 'AFTER_HOURS'
  | 'CLOSED'
  | 'CRYPTO_24_7';

export interface StockMeta {
  symbol: string;
  name: string;
  exchange: string;
  currency: string;
  instrumentType: string;
  currentPrice: number;
  regularMarketPrice: number;
  previousClose: number;
  dayHigh: number;
  dayLow: number;
  dayVolume: number;
  fiftyTwoWeekHigh: number | null;
  fiftyTwoWeekLow: number | null;
  change: number;
  changePercent: number;
  sessionState: MarketSessionState;
  regularStart: number | null;
  regularEnd: number | null;
  lastUpdated: number;
}

export interface MarketBundle {
  meta: StockMeta;
  timeframe: Timeframe;
  bars: OHLCVBar[]; // Selected timeframe bars (active session + lookback context)
  rthBars: OHLCVBar[]; // Current/latest RTH session bars at selected timeframe
  rth1mBars: OHLCVBar[]; // Current/latest RTH 1-minute bars (for exact ORB, VWAP, VPIN, RVOL)
  priorRth1mSessions: OHLCVBar[][]; // Prior trading sessions 1m RTH bars for exact Time-of-Day RVOL
  bars1m: OHLCVBar[];
  bars5m: OHLCVBar[];
  bars15m: OHLCVBar[];
  dailyBars: OHLCVBar[];
  bars5m60d?: OHLCVBar[]; // 60-day 5m historical dataset (~4,600 bars)
  spy5m60d?: OHLCVBar[]; // Aligned 60-day 5m SPY benchmark
  sectorSymbol?: string; // Exact Sector ETF (Avellaneda-Lee 2010 PDT)
  sector5m60d?: OHLCVBar[]; // Aligned 60-day 5m Sector ETF
  bars2m60d?: OHLCVBar[]; // 60-day 2m ultra-microstructure dataset (~11,500 bars)
  spy2m60d?: OHLCVBar[];
  sector2m60d?: OHLCVBar[];
  bars15m60d?: OHLCVBar[]; // 60-day 15m swing historical dataset (~1,560 bars)
  spy15m60d?: OHLCVBar[];
  sector15m60d?: OHLCVBar[];
  bars30m60d?: OHLCVBar[]; // 60-day 30m session swing dataset (~780 bars)
  spy30m60d?: OHLCVBar[];
  sector30m60d?: OHLCVBar[];
  bars60m2y?: OHLCVBar[]; // 2-year 60m multi-regime bars (~5,000 bars)
  spy60m2y?: OHLCVBar[];
  sector60m2y?: OHLCVBar[];
  daily10y?: OHLCVBar[]; // 10-to-25-year daily structural bars
  spyDaily10y?: OHLCVBar[];
  sectorDaily10y?: OHLCVBar[];
  macro2m?: {
    vixBars?: OHLCVBar[];
    tnxBars?: OHLCVBar[];
    hygBars?: OHLCVBar[];
    tltBars?: OHLCVBar[];
    uupBars?: OHLCVBar[];
  };
  macro5m?: {
    vixBars?: OHLCVBar[];
    tnxBars?: OHLCVBar[];
    hygBars?: OHLCVBar[];
    tltBars?: OHLCVBar[];
    uupBars?: OHLCVBar[];
  };
  macro15m?: {
    vixBars?: OHLCVBar[];
    tnxBars?: OHLCVBar[];
    hygBars?: OHLCVBar[];
    tltBars?: OHLCVBar[];
    uupBars?: OHLCVBar[];
  };
  macro30m?: {
    vixBars?: OHLCVBar[];
    tnxBars?: OHLCVBar[];
    hygBars?: OHLCVBar[];
    tltBars?: OHLCVBar[];
    uupBars?: OHLCVBar[];
  };
  macro60m?: {
    vixBars?: OHLCVBar[];
    tnxBars?: OHLCVBar[];
    hygBars?: OHLCVBar[];
    tltBars?: OHLCVBar[];
    uupBars?: OHLCVBar[];
  };
  macro1d?: {
    vixBars?: OHLCVBar[];
    tnxBars?: OHLCVBar[];
    hygBars?: OHLCVBar[];
    tltBars?: OHLCVBar[];
    uupBars?: OHLCVBar[];
  };
}

export type AlphaFactorId =
  | 'vwap_zscore'
  | 'kalman_fair_value'
  | 'orb_rvol'
  | 'ofi_cvd'
  | 'volume_profile'
  | 'mtf_trend'
  | 'kakushadze_alphas'
  | 'momentum_squeeze'
  | 'avellaneda_statarb'
  | 'ml_pattern_ensemble';

export interface AlphaFactorResult {
  id: AlphaFactorId;
  name: string;
  shortName: string;
  category: 'Mean Reversion' | 'Momentum' | 'Microstructure' | 'Structure';
  rawValue: string;
  score: number; // Normalized [-1, +1]
  weight: number; // Active regime-adaptive weight (sum = 1.0)
  weightedContribution: number; // score * weight * 100
  signal: 'BULLISH' | 'BEARISH' | 'NEUTRAL';
  citation: string;
  rationale: string;
  metrics: Record<string, string | number>;
}

export type RegimeType = 'TRENDING' | 'MEAN_REVERTING' | 'RANDOM_WALK';

export interface MTFEntry {
  tf: string;
  trend: 'BULL' | 'BEAR' | 'FLAT';
  emaAlignment: string;
  rsi: number;
  supertrend: 'BULL' | 'BEAR';
}

export interface TimeOfDayWindow {
  label: string;
  quality: 'OPTIMAL' | 'CAUTIOUS' | 'LOW_LIQUIDITY' | 'EXTENDED';
  multiplier: number;
  note: string;
}

export interface RegimeDiagnostics {
  regime: RegimeType;
  hurstExponent: number;
  hurstInterpretation: string;
  varianceRatio: number;
  varianceRatioZ: number;
  ouHalfLifeBars: number | null;
  ouHalfLifeMinutes: number | null;
  ouLambda: number;
  yangZhangVolAnnual: number;
  intradayVolAnnual: number;
  expectedDailyMovePct: number;
  volatilityRegime: 'COMPRESSED' | 'NORMAL' | 'ELEVATED' | 'EXTREME';
  vpin: number;
  vpinToxicity: 'LOW' | 'MODERATE' | 'HIGH' | 'EXTREME';
  rvol: number;
  openingRvol: number;
  adx: number;
  plusDI: number;
  minusDI: number;
  ttmSqueeze: boolean;
  timeOfDayWindow: TimeOfDayWindow;
  mtfConfluence: MTFEntry[];
}

export interface VolumeProfileBin {
  price: number;
  priceLow: number;
  priceHigh: number;
  totalVolume: number;
  buyVolume: number;
  sellVolume: number;
  isValueArea: boolean;
  isPoc: boolean;
}

export interface VolumeProfileData {
  poc: number;
  vah: number;
  val: number;
  totalVolume: number;
  bins: VolumeProfileBin[];
}

export interface ORBLevels {
  or5High: number | null;
  or5Low: number | null;
  or15High: number | null;
  or15Low: number | null;
  firstCandleDir: 'BULL' | 'BEAR' | 'DOJI' | null;
  breakoutState: 'ABOVE_ORH' | 'BELOW_ORL' | 'INSIDE_RANGE' | 'UNAVAILABLE';
}

export interface TimeValuePoint {
  time: number;
  value: number;
}

export interface SupertrendPoint {
  time: number;
  value: number;
  dir: 1 | -1;
}

export interface BVCVolumePoint {
  time: number;
  volume: number;
  buyRatio: number;
}

export interface ChartOverlays {
  vwap: TimeValuePoint[];
  vwapUpper1: TimeValuePoint[];
  vwapLower1: TimeValuePoint[];
  vwapUpper2: TimeValuePoint[];
  vwapLower2: TimeValuePoint[];
  kalman: TimeValuePoint[];
  ema9: TimeValuePoint[];
  ema21: TimeValuePoint[];
  supertrend: SupertrendPoint[];
  cvd: TimeValuePoint[];
  bvcVolume: BVCVolumePoint[];
}

export type SignalVerdict =
  | 'STRONG BUY'
  | 'BUY'
  | 'HOLD'
  | 'SELL'
  | 'STRONG SELL';

export interface TradePlan {
  direction: 'LONG' | 'SHORT' | 'FLAT';
  entryPrice: number;
  optimalLimitEntry: number;
  stopLoss: number;
  takeProfit1: number;
  takeProfit2: number;
  takeProfit3: number;
  atr: number;
  atrPct: number;
  stopDistance: number;
  stopDistancePct: number;
  riskRewardTP1: number;
  riskRewardTP2: number;
  fullKellyPct: number;
  halfKellyPct: number;
  quarterKellyPct: number;
  volTargetScale: number;
  recommendedAllocationPct: number;
  timeStopBars: number;
  invalidationReason: string;
}

export interface BacktestTrade {
  entryTime: number;
  exitTime: number;
  side: 'LONG' | 'SHORT';
  entryPrice: number;
  exitPrice: number;
  returnPct: number;
  rMultiple: number;
  exitReason: 'TP_BARRIER' | 'SL_BARRIER' | 'TIME_BARRIER' | 'EOD_CLOSE';
  entryScore: number;
}

export interface SignalMarker {
  time: number;
  side: 'LONG' | 'SHORT';
  price: number;
  score: number;
}

export interface BacktestSummary {
  totalTrades: number;
  wins: number;
  losses: number;
  timeouts: number;
  winRate: number;
  profitFactor: number;
  totalReturnPct: number;
  sharpeRatio: number;
  maxDrawdownPct: number;
  avgWinPct: number;
  avgLossPct: number;
  expectancyR: number;
  equityCurve: { time: number; equity: number }[];
  trades: BacktestTrade[];
  markers: SignalMarker[];
}

export interface HMMStateStats {
  id: number;
  label: 'BULL_ACCUMULATION' | 'EQUILIBRIUM_CHOP' | 'BEAR_DISTRIBUTION';
  meanReturnBps: number;
  volatilityBps: number;
  meanFlow: number;
  probability: number; // Current causal posterior probability [0, 1]
  occupancyPct: number;
}

export interface HMMDiagnostics {
  currentState: 'BULL_ACCUMULATION' | 'EQUILIBRIUM_CHOP' | 'BEAR_DISTRIBUTION';
  states: HMMStateStats[];
  transitionMatrix: number[][]; // 3x3 learned Markov transition probabilities
  logLikelihood: number;
  persistenceScore: number; // Diagonal self-transition stability
}

export interface AvellanedaLeeMetrics {
  benchmarkSymbol: string;
  beta: number;
  sScore: number; // Standardized OU residual score (PDT Partners)
  ouKappa: number;
  residualRelativeStrengthPct: number; // Idiosyncratic alpha vs SPY over session
  kyleLambda: number; // Price impact per $1M signed flow (normalized bps)
  liquidityGrade: 'DEEP' | 'NORMAL' | 'THIN';
}

export interface ElitePatterns {
  crabelNR4: boolean;
  crabelNR7: boolean;
  crabelStretch: number;
  crabelBuyTrigger: number | null;
  crabelSellTrigger: number | null;
  crabelState: 'BREAKOUT_LONG' | 'BREAKOUT_SHORT' | 'COMPRESSED_NR7' | 'NEUTRAL';
  connorsRSI: number; // Exact CRSI [0, 100]
  adrPct20: number; // Qullamaggie 20-day Average Daily Range %
  vcpTightnessScore: number; // Minervini VCP contraction [0, 100]
  episodicPivot: boolean; // Qullamaggie EP (gap + massive RVOL)
  raschkeHolyGrail: 'LONG' | 'SHORT' | 'NONE';
  intradayMomentumFirst30mPct: number | null; // Gao-Han-Li-Zhou (2018)
  liquiditySweepTrap: 'BULL_TRAP' | 'BEAR_TRAP' | 'NONE'; // PTJ / Druckenmiller failed breakout
  carverForecastCapped: number; // Robert Carver [-20, +20] standardized forecast
  carverFDM: number; // Forecast Diversification Multiplier
}

export interface HistoricalAnalogMatch {
  timestamp: number;
  similarityPct: number;
  forwardReturnPct: number;
  outcome: 'UP' | 'DOWN' | 'FLAT';
  normalizedPath: number[]; // 12-bar normalized curve for sparkline overlay
}

export interface DiscoveredRule {
  condition: string;
  direction: 'LONG' | 'SHORT';
  oosHitRatePct: number;
  samples: number;
  avgReturnPct: number;
  weight: number;
}

export interface CalibrationBucket {
  label: string;
  predictedProbPct: number;
  actualWinRatePct: number;
  samples: number;
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  weight: number; // Signed directional importance
  absImportancePct: number;
}

export type ConvictionTier =
  | 'A+_SNIPER'
  | 'STRONG_SIGNAL'
  | 'ACTIVE_SIGNAL'
  | 'NO_EDGE_HOLD';

export interface ConvictionTierSummary {
  tier: string;
  samplesOrSignals: number;
  symDirectionalAccPct: number;
  trades: number;
  barrierWinRatePct: number;
  profitFactor: number;
  sharpe: number;
  avgNetBp: number;
  rewardToRiskRatio: number;
}

export interface MultiHorizonMoEInference {
  version: string;
  totalTrainingBars: number;
  universeTickers: number;
  sectorEtf: string;
  fusionFormula?: string;
  fusedProbUp: number; // 6-Horizon Carver Log-Odds FDM fused probability [0, 100]
  p60mProbUp: number; // 2-Year 60m MoE probability [0, 100]
  p1dProbUp: number; // 25-Year 1d MoE probability [0, 100]
  p30mProbUp?: number; // 60-Day 30m Session Swing MoE probability [0, 100]
  p15mProbUp?: number; // 60-Day 15m Swing MoE probability [0, 100]
  p5mProbUp: number; // 60-Day 5m Microstructure MoE probability [0, 100]
  p2mProbUp?: number; // 60-Day 2m Ultra-Microstructure MoE probability [0, 100]
  horizonAgreeCount?: number; // 0..6 horizons agreeing with fused direction
  totalHorizons?: number; // 6 in Gen-4/Gen-5
  primary9AgreeCount?: number; // 0..9 orthogonal learners agreeing on primary horizon
  totalLearners?: number; // 9 in Gen-5
  convictionTier?: ConvictionTier;
  expectedTierAccuracyPct?: number;
  tierBenchmarks?: ConvictionTierSummary[];
  subModels: {
    logisticProbUp: number;
    plattGbdtProbUp: number;
    catObliviousProbUp?: number;
    extraTreesProbUp?: number;
    gatedFmProbUp?: number;
    residualMlpProbUp: number;
    moeProbUp: number;
    temporalNetProbUp?: number;
    asymGbdtProbUp?: number;
  };
  macroSnapshot?: {
    vixLevel?: number;
    tnxYield?: number;
    vixCrushZ?: number;
    creditRiskOnZ?: number;
  };
  activeExpert: 'TRENDING' | 'MEAN_REVERTING' | 'HIGH_VOL_STRESS';
  expertGates: {
    trendingPct: number;
    meanRevertingPct: number;
    highVolPct: number;
  };
  metaLabelerProbPct: number; // Stage-2 López de Prado 20-feature non-linear trade quality probability
  metaLabelerPass: boolean;
  confluencePass?: boolean;
  heldOutBenchmarks: {
    hourlyPf: number;
    hourlySharpe: number;
    hourlyWinRate: number;
    dailyHcAcc: number;
    dailyPf: number;
    session30mAuc?: number;
    session30mHcAcc?: number;
    swing15mAuc?: number;
    swing15mHcAcc?: number;
    intraday5mHcAcc?: number;
    micro2mSniperAcc?: number;
    sniperAPlusAcc?: number;
    sniperAPlusPf?: number;
    buySellAcc?: number;
    fused5mPf: number;
    fused5mWinRate: number;
    fused5mSharpe: number;
    fused5mLsSharpe?: number;
  };
}

export interface MLPatternReport {
  trainedBars: number;
  trainSamples: number;
  oosTestSamples: number;
  purgeEmbargoBars: number;
  folds: number;
  trainingTimeMs: number;
  hmm: HMMDiagnostics;
  multiHorizonMoE?: MultiHorizonMoEInference;
  models: {
    logisticProbUp: number;
    gbdtProbUp: number;
    knnProbUp: number;
    ensembleProbUp: number;
    ensembleProbDown: number;
    mlAlphaScore: number; // [-1, +1]
    oosAuthorityWeight: number; // Dynamically scaled by verified OOS edge
  };
  oosMetrics: {
    directionalAccuracyPct: number;
    highConvictionAccuracyPct: number;
    highConvictionCount: number;
    rocAuc: number;
    brierScore: number;
    oosWinRatePct: number;
    oosProfitFactor: number;
    oosSharpe: number;
    oosTotalReturnPct: number;
    buyHoldReturnPct: number;
    oosMaxDrawdownPct: number;
    oosTrades: number;
    edgeVerified: boolean;
    oosEquityCurve: { time: number; strategy: number; buyHold: number }[];
    calibration: CalibrationBucket[];
  };
  featureImportance: FeatureImportanceItem[];
  discoveredRules: DiscoveredRule[];
  analogMatches: {
    currentNormalizedPath: number[];
    upCount: number;
    downCount: number;
    flatCount: number;
    weightedUpProbPct: number;
    avgForwardReturnPct: number;
    topMatches: HistoricalAnalogMatch[];
  };
}

export interface QuantAnalysisResult {
  symbol: string;
  timeframe: Timeframe;
  timestamp: number;
  meta: StockMeta;
  verdict: SignalVerdict;
  compositeScore: number; // -100 to +100
  rawCompositeScore: number;
  confidence: number; // 0 to 100
  thesis: string;
  warnings: string[];
  factors: AlphaFactorResult[];
  regime: RegimeDiagnostics;
  volumeProfile: VolumeProfileData;
  orb: ORBLevels;
  tradePlan: TradePlan;
  backtest: BacktestSummary;
  bars: OHLCVBar[];
  overlays: ChartOverlays;
  avellaneda?: AvellanedaLeeMetrics;
  elitePatterns?: ElitePatterns;
  mlReport?: MLPatternReport;
}

export interface ScannerQuoteItem {
  symbol: string;
  name: string;
  price: number;
  changePercent: number;
  verdict: SignalVerdict;
  compositeScore: number;
  confidence: number;
  regime: RegimeType;
  hurst: number;
  rvol: number;
  vpin: number;
  sessionState: MarketSessionState;
}

export interface TickerSearchResult {
  symbol: string;
  name: string;
  exchange: string;
  type: string;
}
