"""Leakage and consistency tests."""
import os
import sys
import glob
import json
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))

from gnn_pipeline import config, load_market_data, build_snapshots, build_model_instance, build_criterion
from gnn_pipeline.factory import resolve_architecture
from gnn_pipeline.models import FastGCN
from gnn_pipeline.splits import WARMUP, EMBARGO, LIVE

_MD = None


def market_data():
    global _MD
    if _MD is None:
        full_syms = sorted(load_market_data(verbose=False).symbols)
        _MD = load_market_data(symbols=full_syms[:40], end='2018-12-31', verbose=False)
    return _MD


PARAM_VARIANTS = [
    {'lookback_window': 30, 'k_neighbors': 6, 'min_corr': 0.2, 'min_degree': 2, 'label_strategy': 'quantile',
     'quantile_cutoff': 0.333, 'use_wavelet_smoothing': True, 'use_wavelet_features': True, 'wavelet_family': 'db2'},
    {'lookback_window': 100, 'k_neighbors': 16, 'min_corr': 0.05, 'min_degree': 0, 'label_strategy': 'cs_quantile',
     'quantile_cutoff': 0.2},
    {'lookback_window': 10, 'k_neighbors': 3, 'min_corr': 0.5, 'min_degree': 1, 'label_strategy': 'fixed',
     'fixed_threshold': 0.015, 'use_wavelet_features': True, 'wavelet_family': 'haar'},
    {'lookback_window': 20, 'k_neighbors': 8, 'min_corr': 0.2, 'min_degree': 2, 'label_strategy': 'quantile',
     'quantile_cutoff': 0.333, 'feature_set': 'v2'},
    {'lookback_window': 20, 'k_neighbors': 8, 'min_corr': 0.2, 'min_degree': 2, 'label_strategy': 'quantile',
     'quantile_cutoff': 0.333, 'feature_set': 'v3'},
]


FEATURE_ATOL = 1e-6


def _close(a, b):
    return torch.allclose(a, b, rtol=0.0, atol=FEATURE_ATOL)


def _first_day(split, name):
    return int(np.where(split == name)[0][0])


def test_no_lookahead():
    """Changing prices from day T0 on does not change anything before T0."""
    md = market_data()
    for params in PARAM_VARIANTS:
        base = build_snapshots(md, params, use_cache=False, verbose=False)
        t0 = _first_day(base.split, 'test') + 60
        pert = build_snapshots(md.perturbed_after(t0), params, use_cache=False, verbose=False)
        changed_after = False
        for a, b in zip(base.data, pert.data):
            assert a.day_idx == b.day_idx
            t = a.day_idx
            if t < t0:
                assert _close(a.x, b.x), f"features of day {t} depend on prices after day {t0} ({params})"
                assert torch.equal(a.edge_index, b.edge_index), f"graph of day {t} depends on the future ({params})"
                assert _close(a.edge_attr, b.edge_attr), f"edge weights of day {t} depend on the future ({params})"
            if t < t0 - 1:
                assert torch.equal(a.y, b.y), f"label of day {t} depends on prices after day {t + 1} ({params})"
                assert torch.equal(a.daily_ret, b.daily_ret)
            if t >= t0 and not _close(a.x, b.x):
                changed_after = True
        assert changed_after, "positive control failed: the perturbation did not change any later feature"


def test_splits_disjoint_ordered_and_embargoed():
    md = market_data()
    snaps = build_snapshots(md, PARAM_VARIANTS[0], use_cache=False, verbose=False)
    split = snaps.split
    assert (split[:config.MAX_LOOKBACK] == WARMUP).all()
    assert split[-1] == LIVE
    order = sorted(config.SPLIT_BOUNDARIES, key=lambda k: config.SPLIT_BOUNDARIES[k])
    last_end = -1
    for name in order:
        idx = np.where(split == name)[0]
        assert len(idx) > 0, f"split '{name}' is empty"
        assert (np.diff(idx) == 1).all(), f"split '{name}' is not contiguous"
        if last_end >= 0:
            gap = idx[0] - last_end - 1
            assert gap >= config.EMBARGO_DAYS, f"only {gap} days between the block before '{name}' and '{name}'"
            assert (split[last_end + 1: idx[0]] == EMBARGO).all()
        last_end = idx[-1]
    for d in snaps.data:
        if d.split != LIVE:
            assert (d.y >= 0).all(), f"unlabelled snapshot on {d.date} ({d.split})"


def test_all_models_share_dates():
    """Models with different lookbacks see the same days."""
    md = market_data()
    a = build_snapshots(md, PARAM_VARIANTS[1], use_cache=False, verbose=False)
    b = build_snapshots(md, PARAM_VARIANTS[2], use_cache=False, verbose=False)
    assert [d.day_idx for d in a.data] == [d.day_idx for d in b.data]
    assert [d.split for d in a.data] == [d.split for d in b.data]


def test_factory_aliases_and_strictness():
    md = market_data()
    snaps = build_snapshots(md, PARAM_VARIANTS[2], use_cache=False, verbose=False)
    base = dict(PARAM_VARIANTS[2])

    m = build_model_instance('FastGAT', dict(base, gat_dropout=0.37, use_layer_norm=False), snaps.input_dim, snaps.static_dim)
    assert abs(m.dropout - 0.37) < 1e-12 and m.att_dropout == 0.37, "gat_dropout was not mapped to dropout"
    assert not m.use_norm, "use_layer_norm was not mapped to use_norm"

    m = build_model_instance('FastGraphSAGE', dict(base, sage_dropout=0.11), snaps.input_dim, snaps.static_dim)
    assert abs(m.dropout - 0.11) < 1e-12

    for bad in [{'heads': 4}, {'no_such_param': 1}]:
        try:
            build_model_instance('FastGCN', dict(base, **bad), snaps.input_dim, snaps.static_dim)
        except ValueError:
            pass
        else:
            raise AssertionError(f"unknown key {bad} was accepted silently")

    try:
        build_model_instance('FastGAT', dict(base, gat_dropout=0.1, dropout=0.5), snaps.input_dim, snaps.static_dim)
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting gat_dropout / dropout was accepted")

    m = build_model_instance('FinanceCost', dict(base, model_type='FastGCN', normalize=True), snaps.input_dim, snaps.static_dim)
    assert isinstance(m, FastGCN), "FinanceCost model_type=FastGCN did not build a FastGCN"


def _forward_and_loss(model_name, params, snaps):
    model = build_model_instance(model_name, params, snaps.input_dim, snaps.static_dim)
    model.eval()
    d = snaps.select('train')[0]
    with torch.no_grad():
        out = model(d.x, d.edge_index, d.edge_attr)
    assert out.shape == (d.x.shape[0], config.NUM_CLASSES), f"{model_name}: output shape {tuple(out.shape)}"
    assert torch.isfinite(out).all(), f"{model_name}: non-finite outputs"
    loss = build_criterion(model_name, params, torch.ones(config.NUM_CLASSES))(out, d.y)
    assert torch.isfinite(loss), f"{model_name}: non-finite loss"


def test_existing_best_params_build_and_run():
    """Every best-params JSON builds and runs."""
    md = market_data()
    files = glob.glob(os.path.join(ROOT, 'archive', 'old_hyperparameters', '*', 'optuna_*_1000trials_nas_best_params.json'))
    files += glob.glob(os.path.join(ROOT, 'src', 'gnn', 'Best_Hyperparameters', '*_best_params.json'))
    files = [f for f in files if 'ensemble' not in os.path.basename(f)]
    if not files:
        raise unittest.SkipTest("no best-params JSON yet (archive/ not uploaded, Best_Hyperparameters/ still empty)")
    for f in files:
        with open(f, encoding='utf-8') as fh:
            params = json.load(fh)['best_params']
        base = os.path.basename(f)
        model_name = base.split('optuna_')[1].split('_1000trials')[0] if base.startswith('optuna_') else base.split('_')[0]
        resolve_architecture(model_name, params)
        snaps = build_snapshots(md, params, use_cache=False, verbose=False)
        _forward_and_loss(model_name, params, snaps)


def test_fast_batching_matches_pyg():
    """GraphStore batches give the same outputs as PyG batches."""
    from torch_geometric.loader import DataLoader
    from gnn_pipeline.training import GraphStore
    md = market_data()
    params = PARAM_VARIANTS[0]
    snaps = build_snapshots(md, params, use_cache=False, verbose=False)
    days = snaps.select('train')[:20]
    store = GraphStore(days, 'cpu')
    arch = {
        'FastGAT': {'num_layers': 2, 'hidden_dim': 32, 'heads': 2},
        'FastGCN': {'num_layers': 2, 'hidden_dim': 32},
        'RTGCN': {'gcn_layers': 2, 'hidden_dim': 32},
        'HybridLSTMGNN': {'spatial_type': 'GCN', 'spatial_hidden': 32},
        'DiffGraphTransformer': {'num_layers': 2, 'hidden_dim': 32, 'heads': 2},
    }
    for name, a in arch.items():
        p = dict(params, **a)
        model = build_model_instance(name, p, snaps.input_dim, snaps.static_dim).eval()
        pos = torch.tensor([3, 17, 0, 9, 11])
        x, ei, ea, y, n = store.view().batch(pos)
        ref = next(iter(DataLoader([days[i] for i in pos.tolist()], batch_size=len(pos))))
        with torch.no_grad():
            out_fast = model(x, ei, ea)
            out_pyg = model(ref.x, ref.edge_index, ref.edge_attr)
        assert n == len(pos) and torch.equal(y, ref.y), f"{name}: labels/batch layout differ"
        assert torch.allclose(out_fast, out_pyg, atol=1e-5), f"{name}: fast batch output differs from PyG"


def test_snapshot_cache_tracks_data():
    """A different dataset is never served from the cache."""
    md = market_data()
    params = PARAM_VARIANTS[2]
    cache_dir = os.path.join(config.CACHE_DIR, '_test')
    a = build_snapshots(md, params, cache_dir=cache_dir, verbose=False)
    b = build_snapshots(md.perturbed_after(config.MAX_LOOKBACK + 10), params, cache_dir=cache_dir, verbose=False)
    assert not torch.equal(a.data[-1].x, b.data[-1].x), "perturbed data was served from the cache"
    for f in glob.glob(os.path.join(cache_dir, '*.pt')):
        os.remove(f)
    os.rmdir(cache_dir)


def test_walk_forward_windows():
    """Expanding and sliding folds are ordered and embargoed."""
    import pandas as pd
    from gnn_pipeline.trainer import walk_forward_boundaries
    from gnn_pipeline.predictions import walk_forward_kind
    from gnn_pipeline.splits import assign_splits
    dates = load_market_data(verbose=False).dates
    expanding = walk_forward_boundaries(dates, 2018, 2026)
    sliding = walk_forward_boundaries(dates, 2018, 2026, train_window_years=4)
    assert [y for y, _ in expanding] == [y for y, _ in sliding] == list(range(2018, 2027))
    for (y, be), (_, bs) in zip(expanding, sliding):
        assert be['train'] == config.SPLIT_BOUNDARIES['train']
        assert {k: v for k, v in be.items() if k != 'train'} == {k: v for k, v in bs.items() if k != 'train'}
        assert pd.Timestamp(bs['train']) >= pd.Timestamp(config.SPLIT_BOUNDARIES['train'])
        split = assign_splits(dates, bs)
        tr = np.where(split == 'train')[0]
        va = np.where(split == 'val')[0]
        assert tr.max() + config.EMBARGO_DAYS < va.min(), y
        years = (dates[tr.max()] - dates[tr.min()]).days / 365.25
        assert 3.8 < years < 4.05, (y, years)
        assert set(split[:tr.min()]) <= {WARMUP, EMBARGO}, y
    assert walk_forward_kind(None) == 'walkforward' and walk_forward_kind(4) == walk_forward_kind(4.0) == 'walkforward_sliding4y'


if __name__ == '__main__':
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith('test_') and callable(fn)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except unittest.SkipTest as e:
            skipped += 1
            print(f"SKIP  {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} tests passed" + (f", {skipped} skipped" if skipped else ""))
    sys.exit(1 if failed else 0)
