"""Tests of the graph modes none, random and corr."""
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from gnn_pipeline import build_snapshots, build_model_instance
from test_leakage import market_data

PARAMS = {'lookback_window': 10, 'k_neighbors': 5, 'min_corr': 0.3, 'min_degree': 2}
_S = {}


def snaps(mode):
    if mode not in _S:
        _S[mode] = build_snapshots(market_data(), {**PARAMS, 'graph_mode': mode}, use_cache=False, verbose=False)
    return _S[mode]


def test_none_has_no_edges_same_features():
    c, n = snaps('corr'), snaps('none')
    assert len(c.data) == len(n.data)
    assert sum(d.edge_index.shape[1] for d in c.data) > 0
    for a, b in zip(c.data[::50], n.data[::50]):
        assert b.edge_index.shape[1] == 0 and b.edge_attr.numel() == 0
        assert torch.equal(a.x, b.x) and torch.equal(a.y, b.y)


def test_random_keeps_in_degree_and_weights():
    c, r = snaps('corr'), snaps('random')
    changed = 0
    for a, b in zip(c.data[::25], r.data[::25]):
        N = a.x.shape[0]
        assert torch.equal(torch.bincount(a.edge_index[1], minlength=N), torch.bincount(b.edge_index[1], minlength=N))
        assert torch.equal(a.edge_attr, b.edge_attr) and torch.equal(a.x, b.x)
        assert (b.edge_index[0] != b.edge_index[1]).all()
        changed += int((a.edge_index[0] != b.edge_index[0]).sum())
    assert changed > 0


def test_random_is_reproducible():
    r1 = snaps('random')
    r2 = build_snapshots(market_data(), {**PARAMS, 'graph_mode': 'random'}, use_cache=False, verbose=False)
    for a, b in zip(r1.data[::40], r2.data[::40]):
        assert torch.equal(a.edge_index, b.edge_index)


def test_model_runs_without_edges():
    n = snaps('none')
    m = build_model_instance('FastGraphSAGE', {**PARAMS, 'graph_mode': 'none'}, n.data[0].x.shape[1], n.static_dim)
    d = n.data[0]
    out = m(d.x, d.edge_index, d.edge_attr)
    out = out[0] if isinstance(out, tuple) else out
    assert torch.isfinite(out).all()


def test_unknown_mode_rejected():
    try:
        build_snapshots(market_data(), {**PARAMS, 'graph_mode': 'full'}, use_cache=False, verbose=False)
    except ValueError:
        return
    raise AssertionError('graph_mode=full accepted')


if __name__ == '__main__':
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith('test_') and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except unittest.SkipTest as e:
            print(f"SKIP  {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
