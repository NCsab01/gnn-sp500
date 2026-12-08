"""Loads the price data into aligned [days x stocks] matrices."""
import os
import json
import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

FIELDS = ['Open', 'High', 'Low', 'Close', 'Volume', 'CloseSplitAdj']


@dataclass
class MarketData:
    """Price matrices [T days x N stocks]."""
    dates: pd.DatetimeIndex
    symbols: list
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    close_split_adj: np.ndarray
    sectors: list
    benchmarks: dict = field(default_factory=dict)
    fingerprint: str = ''
    valid: np.ndarray = None

    @property
    def num_days(self):
        return len(self.dates)

    @property
    def num_stocks(self):
        return len(self.symbols)

    def date_str(self, t):
        return self.dates[t].strftime('%Y-%m-%d')

    def perturbed_after(self, day_idx, seed=0, scale=0.05):
        """Copy with every price changed from day_idx on, for the leakage tests."""
        rng = np.random.default_rng(seed)
        kw = {}
        for name in ['open', 'high', 'low', 'close', 'volume', 'close_split_adj']:
            arr = getattr(self, name).copy()
            arr[day_idx:] *= np.exp(rng.normal(0.0, scale, size=arr[day_idx:].shape))
            kw[name] = arr
        bench = {}
        for s, b in (self.benchmarks or {}).items():
            b = b.copy()
            f = np.exp(rng.normal(0.0, scale, size=len(b) - day_idx))
            for c in ('Open', 'High', 'Low', 'Close'):
                if c in b:
                    b.iloc[day_idx:, b.columns.get_loc(c)] = b[c].to_numpy()[day_idx:] * f
            bench[s] = b
        md = MarketData(dates=self.dates, symbols=list(self.symbols), sectors=list(self.sectors),
                        benchmarks=bench, valid=self.valid, **kw)
        md.fingerprint = _fingerprint(md)
        return md


def _fingerprint(md):
    h = hashlib.sha1()
    h.update(','.join(md.symbols).encode())
    h.update(np.asarray(md.dates.asi8).tobytes())
    for arr in (md.close, md.volume, md.open, md.close_split_adj):
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    if md.valid is not None:
        h.update(np.ascontiguousarray(md.valid, dtype=np.uint8).tobytes())
    return h.hexdigest()[:16]


def _pivot(long_df, value):
    return long_df.pivot(index='Date', columns='symbol', values=value)


def load_market_data(data_dir=None, symbols=None, end=None, verbose=True):
    """Loads the collector output."""
    data_dir = data_dir or config.get_data_dir()
    long_df = pd.read_parquet(os.path.join(data_dir, config.OHLCV_FILENAME))
    missing = [f for f in FIELDS if f not in long_df.columns]
    if missing:
        raise ValueError(f"{config.OHLCV_FILENAME} has no columns {missing}: re-run datas/data_collector.py")

    if symbols is not None:
        long_df = long_df[long_df['symbol'].isin(symbols)]
    if end is not None:
        long_df = long_df[long_df['Date'] <= pd.Timestamp(end)]

    wide = {f: _pivot(long_df, f) for f in FIELDS}
    syms = sorted(wide['Close'].columns)
    dates = pd.DatetimeIndex(wide['Close'].index)
    mats = {f: wide[f].reindex(index=dates, columns=syms).to_numpy(dtype=np.float64) for f in FIELDS}
    if np.isnan(mats['Close']).any():
        raise ValueError("NaN prices in the OHLCV table: run datas/data_validator.py")

    with open(os.path.join(data_dir, config.INFO_FILENAME), 'r', encoding='utf-8') as f:
        info = json.load(f)
    sectors = [str(info.get(s, {}).get('sector', 'Unknown')) for s in syms]

    benchmarks = {}
    bench_path = os.path.join(data_dir, config.BENCHMARK_FILENAME)
    if os.path.exists(bench_path):
        b = pd.read_parquet(bench_path)
        for s, g in b.groupby('symbol'):
            benchmarks[s] = g.set_index('Date')[['Open', 'High', 'Low', 'Close', 'Volume']].reindex(dates)

    md = MarketData(dates=dates, symbols=syms, open=mats['Open'], high=mats['High'], low=mats['Low'],
                    close=mats['Close'], volume=mats['Volume'], close_split_adj=mats['CloseSplitAdj'],
                    sectors=sectors, benchmarks=benchmarks)
    md.fingerprint = _fingerprint(md)
    if verbose:
        print(f"Loaded {md.num_stocks} stocks x {md.num_days} days "
              f"({md.date_str(0)} -> {md.date_str(-1)}) | benchmarks: {sorted(benchmarks)} | fingerprint {md.fingerprint}")
    return md
