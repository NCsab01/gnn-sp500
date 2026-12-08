"""Daily graph snapshots."""
import os
import json
import hashlib

import numpy as np
import torch
from torch_geometric.data import Data

from . import config
from .features import technical_indicators, price_window, wavelet_denoise_matrix, compute_wavelet_features, \
    sector_onehot, indicator_names
from .graphs import rolling_neighbors, build_edges, random_sources
from .labels import next_day_returns, forward_returns, make_labels, NO_LABEL
from .splits import assign_splits

SNAPSHOT_DEFAULTS = {
    'lookback_window': 20,
    'k_neighbors': 8,
    'min_corr': 0.20,
    'min_degree': 1,
    'label_strategy': 'quantile',
    'fixed_threshold': 0.015,
    'quantile_cutoff': 0.333,
    'use_wavelet_smoothing': False,
    'use_wavelet_features': False,
    'wavelet_family': 'db2',
    'label_horizon': 1,
    'feature_set': 'v1',
    'graph_mode': 'corr',
}
SNAPSHOT_KEYS = set(SNAPSHOT_DEFAULTS)


def snapshot_params(params):
    """Snapshot parameters of a params dict with defaults."""
    return {k: params.get(k, v) for k, v in SNAPSHOT_DEFAULTS.items()}


class SnapshotSet:
    """Daily snapshots and their metadata."""

    def __init__(self, data, static_dim, lookback, feature_names, symbols, dates, split, params, fingerprint):
        self.data = data
        self.static_dim = static_dim
        self.lookback = lookback
        self.feature_names = feature_names
        self.symbols = symbols
        self.dates = dates
        self.split = split
        self.params = params
        self.fingerprint = fingerprint

    @property
    def input_dim(self):
        return self.data[0].x.shape[1]

    def select(self, *names):
        """Snapshots of the given splits in date order."""
        return [d for d in self.data if d.split in names]

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return iter(self.data)

    def __getitem__(self, i):
        return self.data[i]


def feature_validity(md, lookback=config.MAX_LOOKBACK):
    """True where the stock traded on each of the last lookback days."""
    if md.valid is None:
        return np.ones((md.num_days, md.num_stocks), dtype=bool)
    v = np.asarray(md.valid, dtype=np.int32)
    c = np.cumsum(v, axis=0)
    run = c - np.vstack([np.zeros((lookback, v.shape[1]), dtype=c.dtype), c[:-lookback]])
    return run >= lookback


_SHARED = {}


def _shared_arrays(md, verbose):
    if md.fingerprint not in _SHARED:
        if verbose:
            print("Precomputing indicators and rolling correlation neighbors (once per dataset)...")
        nbr_idx, nbr_corr = rolling_neighbors(md.close)
        onehot, sector_names = sector_onehot(md.sectors)
        _SHARED.clear()
        _SHARED[md.fingerprint] = {
            'indicators': {'v1': technical_indicators(md)},
            'nbr_idx': nbr_idx,
            'nbr_corr': nbr_corr,
            'fwd': next_day_returns(md.close),
            'onehot': onehot,
            'sector_names': sector_names,
            'feat_ok': feature_validity(md) if md.valid is not None else None,
        }
    return _SHARED[md.fingerprint]


def _cache_key(md, sp, boundaries, embargo, only_splits):
    if sp.get('graph_mode', 'corr') == 'corr':
        sp = {k: v for k, v in sp.items() if k != 'graph_mode'}
    payload = json.dumps({
        'fingerprint': md.fingerprint, 'params': sp, 'boundaries': boundaries, 'embargo': embargo,
        'only_splits': sorted(only_splits) if only_splits else None,
        'version': config.FEATURE_VERSION, 'max_lookback': config.MAX_LOOKBACK, 'corr_window': config.CORR_WINDOW,
        'corr_min_periods': config.CORR_MIN_PERIODS, 'k_max': config.MAX_K_NEIGHBORS,
    }, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:20]


def build_snapshots(md, params, boundaries=None, embargo=config.EMBARGO_DAYS, use_cache=True,
                    cache_dir=config.CACHE_DIR, only_splits=None, verbose=True):
    """Builds the daily graph snapshots."""
    sp = snapshot_params(params)
    boundaries = dict(boundaries or config.SPLIT_BOUNDARIES)
    lookback = int(sp['lookback_window'])
    if not 2 <= lookback <= config.MAX_LOOKBACK:
        raise ValueError(f"lookback_window={lookback} must be in [2, MAX_LOOKBACK={config.MAX_LOOKBACK}]")
    if sp['k_neighbors'] > config.MAX_K_NEIGHBORS:
        raise ValueError(f"k_neighbors={sp['k_neighbors']} > MAX_K_NEIGHBORS={config.MAX_K_NEIGHBORS}")

    horizon = int(sp['label_horizon'])
    if sp['graph_mode'] not in ('corr', 'none', 'random'):
        raise ValueError(f"graph_mode must be 'corr', 'none' or 'random', got '{sp['graph_mode']}'")
    if horizon > embargo:
        raise ValueError(f"label_horizon={horizon} > embargo={embargo}: the last labels of a block would overlap the next "
                         "block (purging needs embargo >= horizon)")
    split = assign_splits(md.dates, boundaries, embargo)

    cache_path = None
    if use_cache:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"snapshots_{_cache_key(md, sp, boundaries, embargo, only_splits)}.pt")
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, weights_only=False)
            if verbose:
                print(f"Snapshots loaded from cache ({len(cached['data'])} days): {os.path.basename(cache_path)}")
            return SnapshotSet(split=split, dates=md.dates, symbols=md.symbols, fingerprint=md.fingerprint,
                               params=sp, **cached['meta'], data=cached['data'])

    sh = _shared_arrays(md, verbose)
    fset = sp['feature_set']
    if fset not in sh['indicators']:
        sh['indicators'][fset] = technical_indicators(md, fset)
    indicators = sh['indicators'][fset]
    if horizon == 1:
        fwd = sh['fwd']
    else:
        key = f'fwd_{horizon}'
        if key not in sh:
            sh[key] = forward_returns(md.close, horizon)
        fwd = sh[key]
    feat_ok = sh['feat_ok']
    if feat_ok is not None:
        later = np.zeros_like(md.valid)
        later[:-horizon] = md.valid[horizon:]
        fwd = np.where(feat_ok & later, fwd, np.nan)
    fit_mask = split == 'train'
    labels = make_labels(fwd, sp['label_strategy'], sp['fixed_threshold'], sp['quantile_cutoff'], fit_mask)
    static = torch.as_tensor(sh['onehot'])
    wavelet = sp['wavelet_family']

    if verbose:
        print(f"Building snapshots (lookback={lookback}, k={sp['k_neighbors']}, min_corr={sp['min_corr']}, "
              f"min_degree={sp['min_degree']}, graph={sp['graph_mode']}, labels={sp['label_strategy']} ({horizon}-day), wavelet smooth/feats="
              f"{sp['use_wavelet_smoothing']}/{sp['use_wavelet_features']})...")

    data = []
    for t in range(config.MAX_LOOKBACK, md.num_days):
        if only_splits and split[t] not in only_splits:
            continue
        edge_index, edge_attr = build_edges(sh['nbr_idx'][t], sh['nbr_corr'][t],
                                            sp['k_neighbors'], sp['min_corr'], sp['min_degree'])
        if feat_ok is not None:
            ok_t = torch.as_tensor(feat_ok[t])
            keep = ok_t[edge_index[0]] & ok_t[edge_index[1]]
            edge_index, edge_attr = edge_index[:, keep], edge_attr[keep]
        if sp['graph_mode'] == 'none':
            edge_index, edge_attr = edge_index[:, :0], edge_attr[:0]
        elif sp['graph_mode'] == 'random':
            edge_index = random_sources(edge_index, None if feat_ok is None else feat_ok[t], np.random.default_rng(config.SEED * 100_003 + t))
        window = price_window(md.close, t, lookback)
        window_feat = wavelet_denoise_matrix(window.T, wavelet=wavelet).T if sp['use_wavelet_smoothing'] else window
        parts = [static, torch.as_tensor(window_feat, dtype=torch.float), torch.as_tensor(indicators[t])]
        if sp['use_wavelet_features']:
            parts.append(torch.as_tensor(compute_wavelet_features(window.T, wavelet=wavelet), dtype=torch.float))
        fwd_t = np.nan_to_num(fwd[t], nan=0.0)
        x = torch.cat(parts, dim=1)
        if feat_ok is not None:
            x = x * torch.as_tensor(feat_ok[t], dtype=x.dtype)[:, None]
        data.append(Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.as_tensor(labels[t], dtype=torch.long),
            daily_ret=torch.as_tensor(fwd_t, dtype=torch.float),
            day_idx=t,
            date=md.date_str(t),
            split=str(split[t]),
        ))

    feature_names = ([f"sector={s}" for s in sh['sector_names']] + [f"price_t-{lookback - 1 - i}" for i in range(lookback)]
                     + indicator_names(fset))
    if sp['use_wavelet_features']:
        feature_names += [f"wavelet_{i}" for i in range(data[0].x.shape[1] - len(feature_names))]
    meta = {'static_dim': static.shape[1], 'lookback': lookback, 'feature_names': feature_names}
    if cache_path:
        torch.save({'data': data, 'meta': meta}, cache_path)
    if verbose:
        counts = {s: int((split == s).sum()) for s in boundaries}
        print(f"{len(data)} snapshots | {md.num_stocks} nodes | {data[0].x.shape[1]} features | days per split: {counts}")
    return SnapshotSet(data=data, split=split, dates=md.dates, symbols=md.symbols, fingerprint=md.fingerprint,
                       params=sp, **meta)
