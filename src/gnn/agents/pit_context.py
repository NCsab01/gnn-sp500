"""S&P 500 history inputs of the LLM agents (agent_02, agent_03)."""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gnn_pipeline import pit, config
from gnn_pipeline.data import MarketData, _fingerprint
from gnn_pipeline.predictions import PredictionPanel
from gnn_pipeline.splits import assign_splits
from gnn_pipeline.labels import forward_returns
from gnn_pipeline.snapshots import feature_validity
from gnn_pipeline.backtest import MarketView
from .llm_tools import FeatureStore, Anonymizer

SUFFIX = '_direction_fv2_pit'
HISTORY_DAYS = 420


from gnn_pipeline.predictions import PREDICTION_DIR as PRED_DIR


def prediction_path(model):
    return os.path.join(PRED_DIR, f"{model}{SUFFIX}_predictions.parquet")


def available(models):
    """Models that have S&P 500 history predictions."""
    return [m for m in models if os.path.exists(prediction_path(m))]


def fold_label_thresholds(pool, years):
    """Median direction thresholds over the folds."""
    ths = []
    for y in years:
        md, b, _ = pit.fold_market_data(pool, int(y))
        sp = assign_splits(md.dates, b)
        f1 = forward_returns(md.close, 1)
        later = np.zeros_like(md.valid)
        later[:-1] = md.valid[1:]
        ok = feature_validity(md) & later & np.isfinite(f1)
        v = f1[(sp == 'train')[:, None] & ok]
        cut = config.DIRECTION_LABELS['quantile_cutoff']
        ths.append((np.quantile(v, cut), np.quantile(v, 1 - cut)))
    return tuple(float(x) for x in np.median(np.array(ths), axis=0))


def build_pit_context(predictor, others=(), pool=None, execution='next_open'):
    """Market data, predictions and feature store of the agent run."""
    pool = pool or pit.Pool(verbose=False)
    ref = pit.PITPredictions(prediction_path(predictor))
    syms = [s for s in ref.symbols if s in pool.wide['Close'].columns]
    dropped = sorted(set(ref.symbols) - set(syms))
    if dropped:
        print(f"   {len(dropped)} symbols without (clean) prices removed: {dropped}")
    keep = [ref.symbols.index(s) for s in syms]
    ref.symbols, ref.probs, ref.member = syms, ref.probs[:, keep], ref.member[:, keep]
    dates = ref.dates
    names, probs, calls = [], [], {}
    for m in [predictor] + [o for o in others if o != predictor]:
        p = ref if m == predictor else pit.PITPredictions(prediction_path(m))
        di = {d: i for i, d in enumerate(p.dates)}
        si = {s: i for i, s in enumerate(p.symbols)}
        r = np.array([di.get(d, -1) for d in dates])
        c = np.array([si.get(s, -1) for s in syms])
        grid = np.full((len(dates), len(syms), 3), np.nan, dtype=np.float32)
        hard = np.ones((len(dates), len(syms)), dtype=int)
        h = p.hard()
        rr, cc = np.ix_(np.where(r >= 0)[0], np.where(c >= 0)[0])
        grid[rr, cc] = p.probs[r[r >= 0]][:, c[c >= 0]]
        hard[rr, cc] = h[r[r >= 0]][:, c[c >= 0]]
        names.append(m + SUFFIX)
        probs.append(grid)
        calls[m + SUFFIX] = hard == 2
    D, N = len(dates), len(syms)
    panel = PredictionPanel(names, np.stack(probs), np.full((D, N), -1), np.full((D, N), np.nan), dates, syms,
                            np.array(['test'] * D), ref.fold)

    md = pit.market_data(pool, syms, pd.Timestamp(str(dates[0])) - pd.Timedelta(days=HISTORY_DAYS),
                         pool.dates[min(len(pool.dates) - 1, pool.t_before(pd.Timestamp(str(dates[-1])) + pd.Timedelta(days=1)) + 5)])
    nan = lambda a: np.where(md.valid, a, np.nan)
    md_f = MarketData(dates=md.dates, symbols=md.symbols, open=nan(md.open), high=nan(md.high), low=nan(md.low),
                      close=nan(md.close), volume=nan(md.volume), close_split_adj=nan(md.close_split_adj),
                      sectors=md.sectors, benchmarks=md.benchmarks, valid=md.valid)
    md_f.fingerprint = _fingerprint(md_f)
    store = FeatureStore(md_f, panel, names[0], names[1:], calls=calls, tau=dict(ref.taus))
    store.label_thresholds = fold_label_thresholds(pool, sorted(ref.taus))
    ew = pit.member_equal_weight(md, ref, execution)
    ew = np.r_[ew, np.zeros(D - len(ew))]
    return SimpleNamespace(panel=panel, md=md, mv=MarketView(md, syms), store=store, anon=Anonymizer(syms), ew=ew,
                           pred=ref, pool=pool)
