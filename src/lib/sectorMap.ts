/**
 * Institutional 250-Ticker Universe -> Exact Sector / Sub-Sector ETF Mapping
 * (Avellaneda & Lee 2010 PDT Partners 2-Factor Residualization + Cross-Asset Lead-Lag).
 */
export const SECTOR_ETF_MAP: Record<string, string> = {
  // Semiconductors & Hardware -> SMH
  NVDA: 'SMH', AMD: 'SMH', AVGO: 'SMH', MU: 'SMH', QCOM: 'SMH', INTC: 'SMH', TSM: 'SMH',
  ARM: 'SMH', AMAT: 'SMH', LRCX: 'SMH', KLAC: 'SMH', MRVL: 'SMH', SMCI: 'SMH', TXN: 'SMH',
  ON: 'SMH', ADI: 'SMH', NXPI: 'SMH', MCHP: 'SMH', MPWR: 'SMH', ASML: 'SMH', SNPS: 'SMH',
  CDNS: 'SMH', TER: 'SMH', ENTG: 'SMH',

  // Software, Cloud, Cyber & Enterprise Tech -> XLK
  AAPL: 'XLK', MSFT: 'XLK', ORCL: 'XLK', CRM: 'XLK', ADBE: 'XLK', NOW: 'XLK', PLTR: 'XLK',
  PANW: 'XLK', CRWD: 'XLK', SNOW: 'XLK', SHOP: 'XLK', APP: 'XLK', MSTR: 'XLK', IBM: 'XLK',
  CSCO: 'XLK', INTU: 'XLK', ACN: 'XLK', FTNT: 'XLK', ZS: 'XLK', DDOG: 'XLK', NET: 'XLK',
  MDB: 'XLK', TEAM: 'XLK', WDAY: 'XLK', ADSK: 'XLK', ANET: 'XLK', DELL: 'XLK', HPQ: 'XLK',
  HPE: 'XLK', GLW: 'XLK',

  // Communications, Social & Media -> XLC
  META: 'XLC', GOOGL: 'XLC', GOOG: 'XLC', NFLX: 'XLC', DIS: 'XLC', TMUS: 'XLC', RBLX: 'XLC',
  T: 'XLC', VZ: 'XLC', CMCSA: 'XLC', SPOT: 'XLC', TTWO: 'XLC', EA: 'XLC', SNAP: 'XLC',
  PINS: 'XLC', CHTR: 'XLC', WBD: 'XLC', LYV: 'XLC',

  // Consumer Discretionary, E-Commerce, Auto & Travel -> XLY
  AMZN: 'XLY', TSLA: 'XLY', HD: 'XLY', LOW: 'XLY', MCD: 'XLY', NKE: 'XLY', SBUX: 'XLY',
  BKNG: 'XLY', ABNB: 'XLY', CMG: 'XLY', RIVN: 'XLY', DKNG: 'XLY', F: 'XLY', GM: 'XLY',
  MAR: 'XLY', HLT: 'XLY', TJX: 'XLY', ROST: 'XLY', LULU: 'XLY', ORLY: 'XLY', AZO: 'XLY',
  LEN: 'XLY', DHI: 'XLY', PHM: 'XLY', CCL: 'XLY', RCL: 'XLY', WYNN: 'XLY', LVS: 'XLY',
  EBAY: 'XLY', ETSY: 'XLY', CVNA: 'XLY', DASH: 'XLY',

  // Financials, Money-Center Banks, Brokers & FinTech -> XLF / KRE
  JPM: 'XLF', BAC: 'XLF', WFC: 'XLF', GS: 'XLF', MS: 'XLF', C: 'XLF', BLK: 'XLF',
  SCHW: 'XLF', V: 'XLF', MA: 'XLF', AXP: 'XLF', PYPL: 'XLF', COIN: 'XLF', HOOD: 'XLF',
  SOFI: 'XLF', MARA: 'XLF', BRK_B: 'XLF', SPGI: 'XLF', MCO: 'XLF', ICE: 'XLF', CME: 'XLF',
  CB: 'XLF', PGR: 'XLF', TRV: 'XLF', ALL: 'XLF', MET: 'XLF', AON: 'XLF', MMC: 'XLF',
  COF: 'XLF', USB: 'KRE', PNC: 'KRE', TFC: 'KRE', FITB: 'KRE', KEY: 'KRE', RF: 'KRE',
  AFRM: 'XLF', SQ: 'XLF',

  // Healthcare, Pharma & Biotech -> XLV / XBI
  UNH: 'XLV', LLY: 'XLV', JNJ: 'XLV', ABBV: 'XLV', MRK: 'XLV', PFE: 'XLV', TMO: 'XLV',
  ABT: 'XLV', AMGN: 'XLV', ISRG: 'XLV', GILD: 'XLV', VRTX: 'XLV', DHR: 'XLV', SYK: 'XLV',
  BSX: 'XLV', MDT: 'XLV', BMY: 'XLV', CVS: 'XLV', CI: 'XLV', ELV: 'XLV', HUM: 'XLV',
  REGN: 'XBI', MRNA: 'XBI', BIIB: 'XBI', ILMN: 'XBI', ZTS: 'XLV', HCA: 'XLV', IDXX: 'XLV',

  // Energy & Oil Services -> XLE
  XOM: 'XLE', CVX: 'XLE', COP: 'XLE', SLB: 'XLE', EOG: 'XLE', OXY: 'XLE', MPC: 'XLE',
  PSX: 'XLE', VLO: 'XLE', HAL: 'XLE', BKR: 'XLE', DVN: 'XLE', FANG: 'XLE', HES: 'XLE',
  KMI: 'XLE', WMB: 'XLE', OKE: 'XLE',

  // Industrials, Aerospace, Defense & Transport -> XLI
  CAT: 'XLI', DE: 'XLI', BA: 'XLI', GE: 'XLI', RTX: 'XLI', LMT: 'XLI', HON: 'XLI',
  UNP: 'XLI', UPS: 'XLI', UBER: 'XLI', NOC: 'XLI', GD: 'XLI', ETN: 'XLI', ITW: 'XLI',
  EMR: 'XLI', PH: 'XLI', CMI: 'XLI', FDX: 'XLI', CSX: 'XLI', NSC: 'XLI', DAL: 'XLI',
  UAL: 'XLI', LUV: 'XLI', URI: 'XLI', WM: 'XLI', RSG: 'XLI',

  // Consumer Staples -> XLP
  WMT: 'XLP', COST: 'XLP', PG: 'XLP', KO: 'XLP', PEP: 'XLP', PM: 'XLP', MO: 'XLP',
  MDLZ: 'XLP', CL: 'XLP', KMB: 'XLP', TGT: 'XLP', KR: 'XLP', SYY: 'XLP', STZ: 'XLP',
  GIS: 'XLP', HSY: 'XLP',

  // Materials & Miners -> XLB / GDX
  FCX: 'XLB', NEM: 'GDX', LIN: 'XLB', APD: 'XLB', SHW: 'XLB', ECL: 'XLB', DD: 'XLB',
  DOW: 'XLB', NUE: 'XLB', STLD: 'XLB', ALB: 'XLB', GOLD: 'GDX',

  // Utilities -> XLU
  NEE: 'XLU', DUK: 'XLU', SO: 'XLU', D: 'XLU', AEP: 'XLU', EXC: 'XLU', SRE: 'XLU',
  CEG: 'XLU', VST: 'XLU', PCG: 'XLU',

  // Real Estate / REITs -> XLRE
  PLD: 'XLRE', AMT: 'XLRE', EQIX: 'XLRE', CCI: 'XLRE',PSA: 'XLRE', O: 'XLRE', SPG: 'XLRE',
  WELL: 'XLRE', DLR: 'XLRE',

  // Crypto -> ARKK / QQQ risk proxy
  'BTC-USD': 'QQQ', 'ETH-USD': 'QQQ', 'SOL-USD': 'QQQ',

  // ETFs -> Broad Benchmark
  QQQ: 'SPY', IWM: 'SPY', DIA: 'SPY', SMH: 'XLK', ARKK: 'QQQ', XBI: 'XLV', KRE: 'XLF',
  GDX: 'GLD',
};

export function getSectorETF(symbol: string): string {
  const upper = symbol.toUpperCase();
  return SECTOR_ETF_MAP[upper] ?? 'SPY';
}

export function symbolToCacheFilename(symbol: string): string {
  return symbol.replace(/\^/g, '_CARET_').replace(/[^A-Z0-9._-]/gi, '_') + '.json';
}

export const MACRO_REGIME_SYMBOLS = [
  '^VIX',
  '^TNX',
  'HYG',
  'LQD',
  'TLT',
  'UUP',
  'GLD',
  'SLV',
  'USO',
] as const;

export const TRAINING_UNIVERSE: string[] = Array.from(
  new Set([
    // Macro, Volatility, Credit, Rates, Commodities & Broad/Sector ETFs (28)
    'SPY', 'QQQ', 'IWM', 'DIA', 'XLK', 'SMH', 'XLF', 'KRE', 'XLE', 'XLV', 'XBI',
    'XLI', 'XLY', 'XLP', 'XLC', 'XLB', 'XLU', 'XLRE', 'ARKK', 'GDX',
    ...MACRO_REGIME_SYMBOLS,
    // All Mapped Equities & Crypto (~230+)
    ...Object.keys(SECTOR_ETF_MAP).filter((k) => k !== 'BRK_B'),
  ])
);
