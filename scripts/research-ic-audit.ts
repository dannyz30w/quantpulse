import fs from 'node:fs';
import path from 'node:path';
import {
  ALPHA_FEATURES_40,
  NUM_ALPHA_40,
  buildRich30FeatureDataset,
  type MacroMarketFeeds,
} from '../src/lib/alphaFeatures';
import { getSectorETF } from '../src/lib/sectorMap';
import type { OHLCVBar } from '../src/lib/types';

const CACHE_ROOT = path.resolve(__dirname, '../data/cache');
const NON_TRADEABLE_INDICES = new Set(['^VIX', '^TNX']);

function loadHorizon(dir: string): Map<string, OHLCVBar[]> {
  const full = path.join(CACHE_ROOT, dir);
  const files = fs.readdirSync(full).filter((f) => f.endsWith('.json')).sort();
  const map = new Map<string, OHLCVBar[]>();
  for (const f of files) {
    const sym = f.replace(/\.json$/i, '').replace(/_CARET_/g, '^');
    const bars = JSON.parse(fs.readFileSync(path.join(full, f), 'utf8')) as OHLCVBar[];
    if (bars.length >= 200) map.set(sym, bars);
  }
  return map;
}

/**
 * Computes exact Information Coefficient (Pearson IC between feature_t and future label/return)
 * STRICTLY ON THE EARLIEST 50% TRAIN SPLIT across all 40 features & 285+ tickers (3.99M bars total)
 * so Validation (25%) and Final Held-Out Test (25%) remain 100% UNTOUCHED!
 */
function auditHorizon(
  name: string,
  dir: string,
  opts: { horizon: number; barrierMult: number; intradaySessionBounded: boolean }
) {
  const data = loadHorizon(dir);
  const spyBars = data.get('SPY');
  const macro: MacroMarketFeeds = {
    vixBars: data.get('^VIX'),
    tnxBars: data.get('^TNX'),
    hygBars: data.get('HYG'),
    tltBars: data.get('TLT'),
    uupBars: data.get('UUP'),
  };

  let totalBars = 0;
  for (const bars of data.values()) totalBars += bars.length;

  console.log(`\n=====================================================================================`);
  console.log(`  40-FEATURE IC AUDIT: ${name}`);
  console.log(`  Universe: ${data.size} feeds (${totalBars.toLocaleString()} total bars) | STRICT EARLIEST 50% TRAIN SPLIT`);
  console.log(`  Macro Feeds Loaded: VIX=${Boolean(macro.vixBars)} TNX=${Boolean(macro.tnxBars)} HYG=${Boolean(macro.hygBars)} TLT=${Boolean(macro.tltBars)} UUP=${Boolean(macro.uupBars)}`);
  console.log(`=====================================================================================`);

  const stockICs: number[][] = Array.from({ length: NUM_ALPHA_40 }, () => []);
  const stockLabelICs: number[][] = Array.from({ length: NUM_ALPHA_40 }, () => []);
  let totalTrainSamples = 0;
  let auditedTickers = 0;

  for (const [sym, bars] of data.entries()) {
    if (NON_TRADEABLE_INDICES.has(sym)) continue;
    const secSym = getSectorETF(sym);
    const secBars = data.get(secSym) ?? spyBars;
    const ds = buildRich30FeatureDataset(bars, spyBars, secBars, {
      horizon: opts.horizon,
      barrierMult: opts.barrierMult,
      intradaySessionBounded: opts.intradaySessionBounded,
      computeHMM: false,
      computeSignatures: false,
      macro,
    });

    // STRICT EARLIEST 50% TRAIN CUTOFF WITH 24-BAR PURGE
    const cutoff = Math.floor(bars.length * 0.5) - 24;
    const validIdx: number[] = [];
    for (let t = 60; t < cutoff; t++) {
      if (ds.labels[t] !== 0) validIdx.push(t);
    }
    if (validIdx.length < 80) continue;
    totalTrainSamples += validIdx.length;
    auditedTickers++;

    const n = validIdx.length;
    let mRet = 0;
    let mLbl = 0;
    for (let i = 0; i < n; i++) {
      mRet += ds.forwardReturns[validIdx[i]];
      mLbl += ds.labels[validIdx[i]];
    }
    mRet /= n;
    mLbl /= n;

    let vRet = 0;
    let vLbl = 0;
    for (let i = 0; i < n; i++) {
      const dr = ds.forwardReturns[validIdx[i]] - mRet;
      const dl = ds.labels[validIdx[i]] - mLbl;
      vRet += dr * dr;
      vLbl += dl * dl;
    }
    const sdRet = Math.sqrt(vRet);
    const sdLbl = Math.sqrt(vLbl);

    for (let f = 0; f < NUM_ALPHA_40; f++) {
      let mF = 0;
      for (let i = 0; i < n; i++) mF += ds.features[validIdx[i]][f];
      mF /= n;
      let vF = 0;
      let covR = 0;
      let covL = 0;
      for (let i = 0; i < n; i++) {
        const idx = validIdx[i];
        const df = ds.features[idx][f] - mF;
        vF += df * df;
        covR += df * (ds.forwardReturns[idx] - mRet);
        covL += df * (ds.labels[idx] - mLbl);
      }
      const sdF = Math.sqrt(vF);
      if (sdF > 1e-8 && sdRet > 1e-8 && sdLbl > 1e-8) {
        stockICs[f].push(covR / (sdF * sdRet));
        stockLabelICs[f].push(covL / (sdF * sdLbl));
      }
    }
  }

  console.log(
    `Audited Tradeable Tickers: ${auditedTickers} | Train-Split Labeled Samples: ${totalTrainSamples.toLocaleString()}\n`
  );
  console.log(
    'RANK | #  | FEATURE                | FAMILY      | MEAN_IC  | LBL_IC   | t-STAT  | %SAME | SIGNAL'
  );
  console.log(
    '-----|----|------------------------|-------------|----------|----------|---------|-------|------------'
  );

  const stats = ALPHA_FEATURES_40.map((spec, f) => {
    const arr = stockICs[f];
    const lblArr = stockLabelICs[f];
    const k = arr.length;
    if (k < 5) {
      return { idx: f, spec, meanIc: 0, meanLblIc: 0, tStat: 0, pctSameSign: 50 };
    }
    const m = arr.reduce((a, v) => a + v, 0) / k;
    const mL = lblArr.reduce((a, v) => a + v, 0) / k;
    const sd = Math.sqrt(arr.reduce((a, v) => a + (v - m) ** 2, 0) / Math.max(1, k - 1));
    const tStat = sd > 1e-8 ? (m / sd) * Math.sqrt(k) : 0;
    const sign = m >= 0 ? 1 : -1;
    const pctSame = (arr.filter((v) => v * sign > 0).length / k) * 100;
    return { idx: f, spec, meanIc: m, meanLblIc: mL, tStat, pctSameSign: pctSame };
  }).sort((a, b) => Math.abs(b.tStat) - Math.abs(a.tStat));

  stats.forEach((s, i) => {
    const verdict =
      Math.abs(s.tStat) >= 4.0
        ? s.meanIc > 0
          ? 'STRONG +MOM'
          : 'STRONG -REV'
        : Math.abs(s.tStat) >= 2.2
        ? s.meanIc > 0
          ? 'VALID  +MOM'
          : 'VALID  -REV'
        : 'NOISE/FLAT';
    console.log(
      `${String(i + 1).padStart(4)} | ${String(s.idx).padStart(2)} | ${s.spec.label.padEnd(22)} | ${s.spec.family.padEnd(
        11
      )} | ${(s.meanIc >= 0 ? '+' : '') + s.meanIc.toFixed(4)}  | ${(s.meanLblIc >= 0 ? '+' : '') + s.meanLblIc.toFixed(4)}  | ${(s.tStat >= 0 ? '+' : '') + s.tStat.toFixed(2).padStart(6)} | ${s.pctSameSign
        .toFixed(0)
        .padStart(4)}% | ${verdict}`
    );
  });
}

auditHorizon('2-MINUTE MICROSTRUCTURE (60 DAYS, ~2.40M BARS)', '2m_60d', {
  horizon: 18,
  barrierMult: 1.25,
  intradaySessionBounded: true,
});

auditHorizon('5-MINUTE INTRADAY (60 DAYS, ~1.90M BARS)', '5m_60d', {
  horizon: 14,
  barrierMult: 1.25,
  intradaySessionBounded: true,
});

auditHorizon('15-MINUTE INTRADAY SWING (60 DAYS, ~635k BARS)', '15m_60d', {
  horizon: 10,
  barrierMult: 1.35,
  intradaySessionBounded: true,
});

auditHorizon('30-MINUTE SESSION SWING (60 DAYS, ~318k BARS)', '30m_60d', {
  horizon: 8,
  barrierMult: 1.4,
  intradaySessionBounded: false,
});

auditHorizon('60-MINUTE MULTI-REGIME (2 YEARS, ~2.07M BARS)', '60m_2y', {
  horizon: 10,
  barrierMult: 1.4,
  intradaySessionBounded: false,
});

auditHorizon('DAILY 25-YEAR MULTI-CRASH STRUCTURAL (25 YEARS, ~2.12M BARS)', '1d_25y', {
  horizon: 10,
  barrierMult: 1.5,
  intradaySessionBounded: false,
});
