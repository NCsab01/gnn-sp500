"""Training loop with a loss that becomes non-finite."""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from gnn_pipeline import build_snapshots, build_model_instance
from gnn_pipeline.training import GraphStore, fit
from gnn_pipeline.trainer import _fit_robust
import test_leakage

PARAMS = dict(test_leakage.PARAM_VARIANTS[2], num_layers=1, hidden_dim=16, batch_size=64)


class FlakyLoss(torch.nn.Module):
    """CrossEntropy that returns inf on the given calls."""

    def __init__(self, bad_calls):
        super().__init__()
        self.ce = torch.nn.CrossEntropyLoss()
        self.bad = set(bad_calls)
        self.calls = 0

    def forward(self, out, y):
        self.calls += 1
        loss = self.ce(out, y)
        return loss * float('inf') if self.calls in self.bad else loss


def _setup():
    md = test_leakage.market_data()
    snaps = build_snapshots(md, PARAMS, use_cache=False, verbose=False)
    train = GraphStore(snaps.select('train')[:200], 'cpu').view()
    val = GraphStore(snaps.select('val')[:60], 'cpu').view()
    make = lambda: build_model_instance('FastGCN', PARAMS, snaps.input_dim, snaps.static_dim)
    batches_per_epoch = int(np.ceil(200 / PARAMS['batch_size']))
    return make, train, val, batches_per_epoch


def test_late_divergence_keeps_best_state():
    make, train, val, bpe = _setup()
    loss = FlakyLoss(bad_calls=[2 * bpe + 1])
    res = fit(make(), train, val, loss, PARAMS, max_epochs=10, patience=10)
    assert res.diverged_epoch == 3, f"expected a stop at epoch 3, got {res.diverged_epoch}"
    assert res.best_epoch in (1, 2) and np.isfinite(res.best_score)


def test_first_epoch_divergence_raises_then_fp32_retry_recovers():
    make, train, val, bpe = _setup()
    try:
        fit(make(), train, val, FlakyLoss(bad_calls=[1]), PARAMS, max_epochs=3, patience=3)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("a non-finite loss in the first epoch must raise")
    loss = FlakyLoss(bad_calls=[1])
    model, res = _fit_robust(make, loss, train, val, PARAMS, max_epochs=3, patience=3)
    assert res.best_epoch >= 1 and res.diverged_epoch is None


def test_always_diverging_raises():
    make, train, val, bpe = _setup()
    loss = FlakyLoss(bad_calls=range(1, 10_000))
    try:
        _fit_robust(make, loss, train, val, PARAMS, max_epochs=3, patience=3)
    except FloatingPointError:
        return
    raise AssertionError("a run that diverges in fp32 as well must raise")


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {n}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
