"""Tests of the S&P 500 history experiment."""
import os
import sys
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))

from gnn_pipeline import config, build_snapshots, build_criterion
from gnn_pipeline import pit
from gnn_pipeline.labels import NO_LABEL
from gnn_pipeline.snapshots import feature_validity
from gnn_pipeline.metrics import evaluate_daily

PARAMS = {'lookback_window': 20, 'k_neighbors': 4, 'min_corr': 0.0, 'min_degree': 1, 'label_strategy': 'quantile',
          'quantile_cutoff': 0.333}


def synthetic_pool(T=900, N=12, seed=0):
    """Synthetic pool with a late listing, a delisting and a non-member."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2001-01-02', periods=T)
    syms = [f"S{i:02d}" for i in range(N)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (T, N)), axis=0)), index=dates, columns=syms)
    close.iloc[:400, 0] = np.nan
    close.iloc[700:, 1] = np.nan
    wide = {'Close': close, 'Open': close * (1 + rng.normal(0, 0.002, (T, N))), 'High': close * 1.01, 'Low': close * 0.99,
            'Volume': pd.DataFrame(1e6, index=dates, columns=syms).where(close.notna()), 'CloseSplitAdj': close}
    p = pit.Pool.__new__(pit.Pool)
    p.sources, p.dates, p.wide, p.symbols = ('yahoo',), pd.DatetimeIndex(dates), wide, syms
    spy = close.mean(axis=1)
    p.benchmarks = {'SPY': pd.DataFrame({'Open': spy, 'High': spy, 'Low': spy, 'Close': spy, 'Volume': 1.0})}
    members = [s for s in syms if s != 'S02']
    p.membership = pd.DataFrame({'date': [dates[0]], 'tickers': [members]})
    p.spells = pd.DataFrame({'ticker': members, 'spell_start': dates[0], 'spell_end': dates[-1], 'source': 'yahoo'})
    return p


def test_universe_uses_no_future_information():
    p = synthetic_pool()
    d = p.dates[500]
    syms, st = pit.universe(p, d, min_history=252)
    assert 'S02' not in syms, "non-members are never in the universe"
    assert 'S00' not in syms, "listed only 100 days before: too little history"
    assert 'S01' in syms, "delisted LATER: still in the universe (no look-ahead)"
    assert st['members'] == 11 and st['short_history'] == 1
    q = synthetic_pool()
    for f in q.wide:
        q.wide[f].iloc[501:] = q.wide[f].iloc[501:] * 3
    q.membership = pd.concat([q.membership, pd.DataFrame({'date': [q.dates[600]], 'tickers': [['S03']]})], ignore_index=True)
    assert pit.universe(q, d, min_history=252)[0] == syms


def test_market_data_validity_and_fill():
    p = synthetic_pool()
    md = pit.market_data(p, ['S00', 'S01', 'S03'], p.dates[0], p.dates[-1])
    assert not np.isnan(md.close).any() and not np.isnan(md.open).any()
    assert md.valid[:400, 0].sum() == 0 and md.valid[400:, 0].all()
    assert md.valid[:700, 1].all() and not md.valid[700:, 1].any()
    assert np.allclose(md.close[700:, 1], md.close[699, 1]), "delisted: last price kept (0 return afterwards)"
    ok = feature_validity(md, lookback=50)
    assert not ok[:449, 0].any() and ok[449:, 0].all(), "features need `lookback` real days"
    assert not ok[700:, 1].any()


def test_snapshots_mask_invalid_stocks():
    p = synthetic_pool()
    md = pit.market_data(p, ['S00', 'S01', 'S03', 'S04', 'S05'], p.dates[0], p.dates[-1])
    b = {'train': str(p.dates[150].date()), 'val': str(p.dates[600].date()), 'calib': str(p.dates[750].date()),
         'test': str(p.dates[820].date())}
    snaps = build_snapshots(md, PARAMS, boundaries=b, use_cache=False, verbose=False)
    ok = feature_validity(md)
    by_day = {d.day_idx: d for d in snaps}
    for t in (300, 699, 700, 800):
        d = by_day[t]
        bad = ~torch.as_tensor(ok[t])
        assert (d.x[bad] == 0).all(), "no features without valid history"
        assert not bad[d.edge_index[0]].any() and not bad[d.edge_index[1]].any(), "no edges to invalid stocks"
        assert (d.y[bad] == NO_LABEL).all(), "no labels without valid features"
    assert by_day[699].y[1] == NO_LABEL, "last trading day before delisting: no next-day price -> no label"
    assert by_day[698].y[1] != NO_LABEL
    assert (by_day[800].y[2:] != NO_LABEL).all()


def test_loss_and_metrics_ignore_missing_labels():
    logits = torch.randn(6, 3, requires_grad=True)
    y = torch.tensor([0, 1, 2, NO_LABEL, NO_LABEL, 2])
    for params in ({}, {'crash_ratio': 2.0, 'penalty_missed': 3.0}, {'crash_ratio': 2.0, 'blend_alpha': 0.5}):
        name = 'FinanceCost' if params else 'FastGraphSAGE'
        loss = build_criterion(name, params, torch.ones(3))(logits, y)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.allclose(logits.grad[3:5], torch.zeros(2, 3)), "ignored rows get no gradient"
        logits.grad = None
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(3), size=(30, 10))
    labels = rng.integers(0, 3, (30, 10))
    fwd = rng.normal(0, 0.01, (30, 10))
    base = evaluate_daily(probs, labels, fwd)
    lab2, fwd2, probs2 = labels.copy(), fwd.copy(), probs.copy()
    lab2[:, 0] = NO_LABEL
    probs2[:, 0] = [0.0, 0.0, 1.0]
    fwd2[:, 0] = 0.5
    m = evaluate_daily(probs2, lab2, fwd2)
    ref = evaluate_daily(probs[:, 1:], labels[:, 1:], fwd[:, 1:])
    assert abs(m['rank_ic'] - ref['rank_ic']) < 1e-12 and abs(m['up_net_lift_capped'] - ref['up_net_lift_capped']) < 1e-12
    assert np.isfinite(base['rank_ic'])


def test_fold_boundaries_are_causal():
    b = pit.fold_boundaries(2005, 4)
    assert b == {'train': '1999-07-01', 'val': '2003-07-01', 'calib': '2004-07-01', 'test': '2005-01-01'}
    assert pd.Timestamp(pit.PIT_HPO_END) <= pd.Timestamp(b['val']), "the HPO sees only the first fold's train block"
    years = list(range(2005, 2027))
    blocks = pit.hpo_blocks(years, 5)
    assert sorted(blocks) == [2005, 2010, 2015, 2020, 2025]
    for y in years:
        end = pd.Timestamp(blocks[pit.block_of(y, blocks)])
        assert end <= pd.Timestamp(pit.fold_boundaries(y)['val']), f"{y}: the block's HPO must end before the fold's val block"


def test_member_equal_weight_counts_members_only():
    p = synthetic_pool()
    md = pit.market_data(p, ['S01', 'S03'], p.dates[0], p.dates[-1])

    class P:
        pass
    pred = P()
    pred.dates = md.dates.strftime('%Y-%m-%d').to_numpy()[600:800]
    pred.member = np.zeros((200, 2), dtype=bool)
    pred.member[:, 1] = True
    ew = pit.member_equal_weight(md, pred, 'moc')
    t = np.arange(600, 800)
    assert np.allclose(ew, md.close[t + 1, 1] / md.close[t, 1] - 1)


def test_clean_prices_fixes_bad_ticks_but_keeps_real_moves():
    dates = pd.bdate_range('2010-01-04', periods=60)
    c = pd.DataFrame({'A': 100.0, 'B': 100.0, 'C': 100.0}, index=dates)
    c.iloc[30:, 1] = 160.0
    c.iloc[20, 0] = 300.0
    o = c.copy()
    o.iloc[40, 2] = 800.0
    wide = {'Close': c, 'Open': o, 'High': np.maximum(o, c), 'Low': np.minimum(o, c), 'Volume': c * 0 + 1, 'CloseSplitAdj': c}
    w, rep = pit.clean_prices(wide)
    assert w['Close'].iloc[20, 0] == 100.0 and w['Open'].iloc[20, 0] == 100.0
    assert (w['Close']['B'] == c['B']).all(), "real persistent moves are kept"
    assert w['Open'].iloc[40, 2] == 100.0 and w['High'].iloc[40, 2] == 100.0
    assert set(rep.index) == {'A', 'C'} and not rep['dropped'].any()
    many = dict(wide)
    many['Open'] = o.copy()
    many['Open'].iloc[::2, 2] = 800.0
    w2, rep2 = pit.clean_prices(many)
    assert 'C' not in w2['Close'].columns and rep2.loc['C', 'dropped']


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except unittest.SkipTest as e:
            print(f"SKIP  {n}: {e}")
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL  {n}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
