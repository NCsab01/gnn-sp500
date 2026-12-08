"""Tests of the direction classification experiment."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))

from gnn_pipeline import config
from gnn_pipeline.metrics import up_precision_at_coverage, evaluate_daily
from gnn_pipeline import evaluation as EV
from gnn_pipeline.ensembles import Target

RNG = np.random.default_rng(0)
D, N = 200, 100


def test_up_lift_baselines():
    """Random and always-up calls have no lift."""
    y = RNG.integers(0, 3, (D, N))
    base = (y == 2).mean()
    rnd = up_precision_at_coverage(RNG.random((D, N)), y, coverage=0.02)
    assert rnd['up_calls'] == round(0.02 * D * N)
    assert abs(rnd['up_lift']) < 0.05, rnd
    const = up_precision_at_coverage(np.full((D, N), 0.4), y, coverage=0.02)
    assert abs(const['up_lift']) < 0.05, const
    perfect = up_precision_at_coverage((y == 2) + 0.01 * RNG.random((D, N)), y, coverage=0.02)
    assert perfect['up_precision'] == 1.0 and abs(perfect['up_lift'] - (1 - base)) < 1e-12
    y2 = y.copy()
    y2[:, :10] = -1
    assert up_precision_at_coverage(RNG.random((D, N)), y2, coverage=0.02)['up_calls'] == round(0.02 * D * (N - 10))
    assert 'up_lift' in evaluate_daily(RNG.random((D, N, 3)), y, RNG.normal(size=(D, N)))


def test_net_lift_ignores_volatility_picking():
    """Picking volatile stocks does not raise the net lift."""
    vol = np.exp(RNG.normal(0, 0.6, (D, N))) * 0.01
    fwd = vol * RNG.normal(size=(D, N))
    y = Target('direction', (-0.004, 0.005)).labels(fwd)
    m = up_precision_at_coverage(vol, y, coverage=0.05)
    assert m['up_lift'] > 0.05, m
    assert abs(m['up_net_lift']) < 0.05, m
    skill = up_precision_at_coverage(fwd / vol + 0.5 * RNG.normal(size=(D, N)), y, coverage=0.05)
    assert skill['up_net_lift'] > 0.3, skill


def test_cap_per_day_stops_day_concentration():
    """At most UP_MAX_PER_DAY calls per day."""
    from gnn_pipeline.metrics import capped_top_mask
    cap = config.UP_MAX_PER_DAY
    fwd = RNG.normal(0, 0.01, (D, N)) + RNG.normal(0, 0.01, (D, 1))
    y = Target('direction', (-0.004, 0.005)).labels(fwd)
    lucky_days = np.argsort(-fwd.mean(1))[:3]
    p = RNG.random((D, N)) * 0.1
    p[lucky_days] += 1.0
    free = up_precision_at_coverage(p, y, coverage=0.02)
    capped = up_precision_at_coverage(p, y, coverage=0.02, max_per_day=cap)
    assert free['up_net_lift'] > 0.4
    assert capped['up_calls'] == free['up_calls'] == round(0.02 * D * N)
    assert capped['up_call_days'] >= capped['up_calls'] / cap
    assert capped['up_net_lift'] < free['up_net_lift'] / 3, (free, capped)
    m = capped_top_mask(p, 400, cap)
    assert m.sum() == 400 and m.sum(1).max() <= cap
    assert capped_top_mask(p, D * N, cap).sum() == D * cap


def test_capped_threshold_matches_coverage():
    p = RNG.random((D, N))
    tau = EV.coverage_threshold(p, 0.02, max_per_day=config.UP_MAX_PER_DAY)
    calls = EV.up_calls(p, tau, max_per_day=config.UP_MAX_PER_DAY) == 2
    assert abs(calls.mean() - 0.02) < 0.002 and calls.sum(1).max() <= config.UP_MAX_PER_DAY
    y = RNG.integers(0, 3, (D, N))
    s = EV.call_stats(p, y, tau, n_boot=0, max_per_day=config.UP_MAX_PER_DAY)
    assert s['calls'] == calls.sum() and abs(s['net lift']) < 0.1


def test_weekly_horizon_labels():
    """Labels of the 5-day horizon."""
    from gnn_pipeline import load_market_data, build_snapshots
    from gnn_pipeline.labels import forward_returns
    close = np.array([[100.0], [101.0], [99.0], [102.0], [103.0], [105.0], [104.0]])
    f5 = forward_returns(close, 5)
    assert np.isclose(f5[0, 0], 105 / 100 - 1) and np.isclose(f5[1, 0], 104 / 101 - 1) and np.isnan(f5[2:]).all()
    assert np.allclose(forward_returns(close, 1)[:-1], close[1:] / close[:-1] - 1)
    e = config.get_experiment('direction_weekly')
    assert e.is_direction and e.horizon == 5 and e.rebalance == 'weekly' and e.tag == '_dir5d'
    assert e.fixed_params['label_horizon'] == 5 and config.EMBARGO_DAYS >= 5
    syms = sorted(load_market_data(verbose=False).symbols)[:20]
    md = load_market_data(symbols=syms, end='2017-12-31', verbose=False)
    params = {'lookback_window': 20, 'k_neighbors': 4, 'min_corr': 0.2, 'min_degree': 1, **e.fixed_params}
    snaps = build_snapshots(md, params, use_cache=False, verbose=False)
    fwd5 = forward_returns(md.close, 5)
    d = snaps.data[300]
    assert np.allclose(d.daily_ret.numpy(), np.nan_to_num(fwd5[d.day_idx]), atol=1e-6)
    train = [s for s in snaps.data if s.split == 'train']
    y = np.concatenate([s.y.numpy() for s in train])
    assert abs((y == 2).mean() - 1 / 3) < 0.02 and abs((y == 0).mean() - 1 / 3) < 0.02
    try:
        build_snapshots(md, {**params, 'label_horizon': 6}, use_cache=False, verbose=False)
        raise AssertionError("horizon > embargo accepted")
    except ValueError:
        pass


def test_capacity_variants():
    """Capacity variants only change the model size."""
    import json, torch
    from gnn_pipeline.capacity import VARIANTS, variant_params
    from gnn_pipeline.factory import build_model_instance
    best = os.path.join(ROOT, 'src', 'gnn', 'Best_Hyperparameters', 'FastGraphSAGE_direction_best_params.json')
    if not os.path.exists(best):
        raise unittest.SkipTest("FastGraphSAGE direction best params not available")
    base = json.load(open(best, encoding='utf-8'))['best_params']
    sizes = {v: variant_params(base, spec) for v, spec in VARIANTS.items()}
    assert sizes['x1'] == base
    assert sizes['x2']['hidden_dim'] == 2 * base['hidden_dim'] and sizes['x0.5']['hidden_dim'] == base['hidden_dim'] // 2
    assert sizes['x1_mlp4']['mlp_layers'] == 4
    for v in ('x1', 'x1_mlp4'):
        assert {k: x for k, x in sizes[v].items() if k not in ('hidden_dim', 'mlp_layers')} ==                {k: x for k, x in base.items() if k not in ('hidden_dim', 'mlp_layers')}
    def n_linear(p):
        m = build_model_instance('FastGraphSAGE', p, 40, 11)
        return sum(isinstance(x, torch.nn.Linear) for x in m.classifier.modules()), sum(q.numel() for q in m.parameters())
    l3, p3 = n_linear(sizes['x1'])
    l4, p4 = n_linear(sizes['x1_mlp4'])
    _, p2x = n_linear(sizes['x2'])
    assert l3 == 3 and l4 == 4 and p4 > p3 and p2x > 3 * p3


def test_fixed_params_are_not_searched():
    """Fixed parameters are not searched by the HPO."""
    import optuna
    from gnn_pipeline.hpo import FixedParamsTrial
    from gnn_pipeline.search_spaces import SEARCH_SPACES
    from gnn_pipeline.trainer import _full_params
    fixed = config.EXPERIMENTS['direction']['fixed_params']
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    for name, space in SEARCH_SPACES.items():
        study = optuna.create_study()
        t = study.ask()
        p = space(FixedParamsTrial(t, fixed))
        assert p['label_strategy'] == 'quantile' and p['quantile_cutoff'] == 0.333, name
        assert 'label_strategy' not in t.params and 'quantile_cutoff' not in t.params, name
        full = _full_params(dict(t.params), fixed)
        assert full['label_strategy'] == 'quantile' and full['quantile_cutoff'] == 0.333
        study.tell(t, 0.0)


def test_experiments():
    assert config.get_experiment('ranking').tag == '' and config.get_experiment('ranking').objective == 'rank_ic'
    e = config.get_experiment('direction')
    assert e.is_direction and e.tag == '_direction' and e.objective == 'up_net_lift_capped'
    assert e.max_calls_per_day == config.UP_MAX_PER_DAY == config.DIRECTION_TOP_K
    old = config.get_experiment('direction_uncapped')
    assert old.is_direction and old.tag == '_uplift' and old.max_calls_per_day is None
    assert sorted(config.experiment_tags()) == ['_dir5d', '_direction', '_uplift']
    try:
        config.get_experiment('nope')
        raise AssertionError('unknown experiment accepted')
    except ValueError:
        pass


def test_coverage_threshold_and_calls():
    p = RNG.random((D, N))
    tau = EV.coverage_threshold(p, 0.02)
    calls = EV.up_calls(p, tau)
    assert set(np.unique(calls)) <= {1, 2}
    assert abs((calls == 2).mean() - 0.02) < 0.002
    p[0, 0] = np.nan
    assert EV.up_calls(p, tau)[0, 0] == 1


def test_call_stats_and_direction_target():
    fwd = RNG.normal(0, 0.01, (D, N))
    target = Target('direction', (-0.004, 0.005))
    y = target.labels(fwd)
    assert ((y == 2) == (fwd >= 0.005)).all() and ((y == 0) == (fwd < -0.004)).all()
    s_rand = EV.call_stats(RNG.random((D, N)), y, 0.98, n_boot=200)
    assert abs(s_rand['lift']) < 0.05 and s_rand['P(lift <= 0)'] > 0.01
    assert abs(s_rand['net lift']) < 0.08 and s_rand['P(net lift <= 0)'] > 0.01
    s_good = EV.call_stats(fwd + 0.002 * RNG.normal(size=(D, N)), y, np.quantile(fwd, 0.98), n_boot=200)
    assert s_good['lift'] > 0.3 and s_good['P(lift <= 0)'] == 0.0
    assert s_good['net lift'] > 0.5 and s_good['P(net lift <= 0)'] == 0.0
    assert Target('direction', (-0.004, 0.005)).score(np.stack([1 - fwd, 0 * fwd, fwd], -1), fwd) > 0.3


def test_direction_strategy_weights():
    """1/K of the capital per 'up' call, the rest in cash."""
    from gnn_pipeline.backtest import target_weights
    p = EV.direction_params('moc')
    assert p.top_k == config.DIRECTION_TOP_K and p.allocation == 'per_slot' and p.require_class == 2
    score = RNG.random(N)
    hard = np.ones(N, dtype=int)
    assert target_weights(score, p, hard).sum() == 0
    hard[[3, 7]] = 2
    w = target_weights(score, p, hard)
    assert np.isclose(w.sum(), 2 / p.top_k) and set(np.where(w > 0)[0]) == {3, 7}
    hard[:] = 2
    w = target_weights(score, p, hard)
    assert (w > 0).sum() == p.top_k and np.isclose(w.sum(), 1.0)
    assert set(np.where(w > 0)[0]) == set(np.argsort(-score)[:p.top_k])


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
