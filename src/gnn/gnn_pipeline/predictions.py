"""Loading and aligning prediction files."""
import os
import glob

import numpy as np
import pandas as pd

from . import config

PREDICTION_DIR = os.environ.get('GNN_PREDICTION_DIR', os.path.join(config.GNN_DIR, 'predictions'))
PROB_COLS = ['prob_down', 'prob_neutral', 'prob_up']


def walk_forward_kind(train_window_years=None):
    """Prediction file kind of a walk-forward run."""
    return 'walkforward' if not train_window_years else f"walkforward_sliding{train_window_years:g}y"


def available_predictions(pred_dir=None, kind='static'):
    """{name: path}."""
    pred_dir = pred_dir or PREDICTION_DIR
    suffix = '_predictions.parquet' if kind == 'static' else f'_{kind}_predictions.parquet'
    out = {}
    for f in sorted(glob.glob(os.path.join(pred_dir, f"*{suffix}"))):
        name = os.path.basename(f)[:-len(suffix)]
        if '_walkforward' in name:
            continue
        out[name] = f
    return out


def load_frame(name, pred_dir=None, kind='static'):
    files = available_predictions(pred_dir, kind)
    if name not in files:
        raise FileNotFoundError(f"No {kind} predictions for '{name}'. Available: {sorted(files)}")
    df = pd.read_parquet(files[name])
    if 'split' not in df.columns:
        raise ValueError(f"{files[name]} has no 'split' column: it is an old (pre-review) prediction file")
    return df


class PredictionPanel:
    def __init__(self, names, probs, labels, fwd, dates, symbols, split, folds=None, hard=None):
        self.names = list(names)
        self.probs = probs
        self.hard = probs.argmax(-1) if hard is None else hard
        self.labels = labels
        self.fwd = fwd
        self.dates = np.asarray(dates)
        self.symbols = list(symbols)
        self.split = np.asarray(split)
        self.folds = None if folds is None else np.asarray(folds)

    @property
    def num_days(self):
        return len(self.dates)

    def days(self, *splits, fold=None):
        mask = np.isin(self.split, splits)
        if fold is not None:
            mask &= self.folds == fold
        return np.where(mask)[0]

    def subset(self, day_positions):
        p = np.asarray(day_positions)
        return PredictionPanel(self.names, self.probs[:, p], self.labels[p], self.fwd[p], self.dates[p],
                               self.symbols, self.split[p], None if self.folds is None else self.folds[p], self.hard[:, p])

    def model(self, name):
        return self.probs[self.names.index(name)]

    def classes(self, name):
        return self.hard[self.names.index(name)]

    def scores(self, name):
        """Ranking score P(up) - P(down) [D, N]."""
        p = self.model(name)
        return p[..., 2] - p[..., 0]

    def add(self, name, probs, hard=None):
        """Adds a model on the panel days."""
        hard = probs.argmax(-1) if hard is None else hard
        if name in self.names:
            self.probs[self.names.index(name)] = probs
            self.hard[self.names.index(name)] = hard
        else:
            self.names.append(name)
            self.probs = np.concatenate([self.probs, probs[None]], axis=0)
            self.hard = np.concatenate([self.hard, hard[None]], axis=0)


def _to_arrays(df, dates, symbols):
    df = df.set_index(['date', 'symbol'])
    full = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol'])
    df = df.reindex(full)
    D, N = len(dates), len(symbols)
    probs = df[PROB_COLS].to_numpy(dtype=np.float32).reshape(D, N, 3)
    labels = df['true_class'].to_numpy().reshape(D, N)
    fwd = df['daily_ret'].to_numpy(dtype=np.float64).reshape(D, N)
    hard = df['pred_class'].to_numpy().reshape(D, N)
    return probs, labels, fwd, hard


def build_panel(names, pred_dir=None, kind='static', splits=None, frames=None):
    """Aligns the given models on their common days and stocks."""
    frames = frames or {n: load_frame(n, pred_dir, kind) for n in names}
    if splits is not None:
        frames = {n: f[f['split'].isin(splits)] for n, f in frames.items()}
    is_wf = kind.startswith('walkforward')
    key = ['fold', 'date'] if is_wf else ['date']

    common_keys = None
    common_syms = None
    for f in frames.values():
        k = set(map(tuple, f[key].drop_duplicates().to_numpy()))
        common_keys = k if common_keys is None else common_keys & k
        s = set(f['symbol'].unique())
        common_syms = s if common_syms is None else common_syms & s
    keys = sorted(common_keys)
    symbols = sorted(common_syms)
    if not keys:
        raise ValueError("The prediction files have no common days")

    probs, hards, ref_fwd, ref_labels, split, folds, dates = [], [], None, None, None, None, None
    for n, f in frames.items():
        f = f[f['symbol'].isin(symbols)]
        if is_wf:
            f = f.assign(_key=list(zip(f['fold'], f['date'])))
            f = f[f['_key'].isin(set(keys))]
            f = f.assign(date=f['_key'].astype(str))
            day_keys = [str(k) for k in keys]
        else:
            f = f[f['date'].isin([k[0] for k in keys])]
            day_keys = [k[0] for k in keys]
        p, lab, fwd, hard = _to_arrays(f, day_keys, symbols)
        if ref_fwd is None:
            ref_fwd, ref_labels = fwd, lab
            meta = f.drop_duplicates('date').set_index('date').reindex(day_keys)
            split = meta['split'].to_numpy()
            if is_wf:
                folds = np.array([k[0] for k in keys])
                dates = np.array([k[1] for k in keys])
            else:
                dates = np.array(day_keys)
        else:
            ok = np.isclose(np.nan_to_num(fwd), np.nan_to_num(ref_fwd), atol=1e-6).all()
            if not ok:
                raise ValueError(f"'{n}' has different next-day returns than '{list(frames)[0]}': "
                                 f"the files come from different datasets")
        probs.append(p)
        hards.append(hard)
    return PredictionPanel(list(frames), np.stack(probs), ref_labels, ref_fwd, dates, symbols, split, folds, np.stack(hards))
