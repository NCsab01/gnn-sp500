"""Tests of the backtest engine on synthetic prices."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))

from gnn_pipeline.backtest import (MarketView, StrategyParams, CostModel, simulate, benchmark_returns,
                                   performance_metrics, bootstrap_ci, deflated_sharpe, probabilistic_sharpe)

FREE = CostModel(per_share=0.0, min_per_order=0.0, max_pct_of_trade=0.0, slippage_bps=0.0)


class FakeMD:
    def __init__(self, open_, high, low, close, bench_close=None):
        T, N = close.shape
        self.dates = pd.date_range('2020-01-01', periods=T, freq='B')
        self.symbols = [f"S{i}" for i in range(N)]
        self.open, self.high, self.low, self.close = open_, high, low, close
        self.close_split_adj = close
        bc = close.mean(axis=1) if bench_close is None else bench_close
        self.benchmarks = {'SPY': pd.DataFrame({'Open': bc, 'High': bc, 'Low': bc, 'Close': bc, 'Volume': 0.0}, index=self.dates)}


def flat_market(T=10, N=3, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.001, 0.01, (T, N)), axis=0)
    open_ = close * (1 + rng.normal(0, 0.002, (T, N)))
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    return FakeMD(open_, high, low, close)


def one_hot_probs(D, N, pick):
    """Probabilities that always rank stock `pick` first."""
    p = np.full((D, N, 3), 1 / 3)
    p[:, pick] = [0.0, 0.0, 1.0]
    return p


def test_moc_single_stock_equals_close_to_close():
    md = flat_market()
    mv = MarketView(md, md.symbols)
    dates = mv.dates[:8]
    res = simulate(one_hot_probs(8, 3, 1), dates, mv, StrategyParams(top_k=1), FREE)
    expected = md.close[1:9, 1] / md.close[0:8, 1] - 1
    assert np.allclose(res.daily['net_ret'].to_numpy(), expected), "MOC return must equal close(t+1)/close(t) - 1"


def test_next_open_uses_open_to_open():
    md = flat_market()
    mv = MarketView(md, md.symbols)
    dates = mv.dates[:7]
    res = simulate(one_hot_probs(7, 3, 2), dates, mv, StrategyParams(top_k=1, execution='next_open'), FREE)
    expected = md.open[2:9, 2] / md.open[1:8, 2] - 1
    assert np.allclose(res.daily['net_ret'].to_numpy(), expected), "next-open return must equal open(t+2)/open(t+1) - 1"


def test_stop_loss_fills():
    T, N = 5, 1
    close = np.full((T, N), 100.0)
    open_, high, low = close.copy(), close.copy(), close.copy()
    low[1] = 94.0
    open_[3], low[3], close[3], high[3] = 90.0, 89.0, 91.0, 91.0
    md = FakeMD(open_, high, low, close)
    mv = MarketView(md, md.symbols)
    res = simulate(one_hot_probs(4, 1, 0), mv.dates[:4], mv, StrategyParams(top_k=1, stop_loss=0.05), FREE)
    r = res.daily['net_ret'].to_numpy()
    assert np.isclose(r[0], -0.05), f"intraday stop must fill at -5%, got {r[0]}"
    assert np.isclose(r[1], 0.0)
    assert np.isclose(r[2], -0.10), f"a gap through the stop must fill at the open (-10%), got {r[2]}"
    assert res.daily['stops'].tolist() == [1, 0, 1, 0]


def test_costs_only_on_trades():
    md = flat_market(T=12)
    mv = MarketView(md, md.symbols)
    costs = CostModel(per_share=0.0, min_per_order=0.0, max_pct_of_trade=1.0, slippage_bps=10.0)
    res = simulate(one_hot_probs(10, 3, 0), mv.dates[:10], mv, StrategyParams(top_k=1), costs)
    c = res.daily['cost'].to_numpy()
    assert np.isclose(c[0], 10_000 * 10e-4), "first day buys the full capital: 10 bps of 10,000"
    assert np.allclose(c[1:], 0.0), "holding the same single stock again must cost nothing"


def test_switching_costs_a_round_trip():
    md = flat_market(T=6)
    mv = MarketView(md, md.symbols)
    probs = np.concatenate([one_hot_probs(2, 3, 0), one_hot_probs(2, 3, 1)])
    costs = CostModel(per_share=0.0, min_per_order=0.0, max_pct_of_trade=1.0, slippage_bps=10.0)
    res = simulate(probs, mv.dates[:4], mv, StrategyParams(top_k=1), costs)
    turnover = res.daily['turnover'].to_numpy()
    assert np.isclose(turnover[2], 2.0, atol=1e-6), "switching stock = sell 100% + buy 100%"


def test_no_lookahead_in_simulation():
    """Changing prices after day t+1 does not change earlier decisions."""
    md = flat_market(T=20, seed=1)
    mv = MarketView(md, md.symbols)
    rng = np.random.default_rng(5)
    probs = rng.random((15, 3, 3))
    p = StrategyParams(top_k=2, stop_loss=0.03, regime_filter=True, regime_window=5)
    a = simulate(probs, mv.dates[:15], mv, p, CostModel())
    md2 = flat_market(T=20, seed=1)
    for arr in (md2.open, md2.high, md2.low, md2.close):
        arr[11:] *= 1.3
    md2.benchmarks['SPY'].iloc[11:] *= 0.5
    b = simulate(probs, MarketView(md2, md2.symbols).dates[:15], MarketView(md2, md2.symbols), p, CostModel())
    assert np.allclose(a.daily['equity'][:10], b.daily['equity'][:10]), "results before day 10 changed"


def test_regime_filter_goes_to_cash():
    md = flat_market(T=30)
    falling = np.linspace(200, 100, 30)
    md.benchmarks['SPY'][['Open', 'High', 'Low', 'Close']] = np.repeat(falling[:, None], 4, axis=1)
    mv = MarketView(md, md.symbols)
    res = simulate(one_hot_probs(25, 3, 0), mv.dates[:25], mv, StrategyParams(top_k=1, regime_filter=True), FREE)
    assert (res.daily['invested'].iloc[20:] == 0).all(), "a falling benchmark below its SMA must mean cash"


def test_benchmarks_and_metrics():
    md = flat_market(T=50)
    mv = MarketView(md, md.symbols)
    b = benchmark_returns(mv, mv.dates[:40])
    assert np.allclose(b['Equal-weight universe'], np.mean(md.close[1:41] / md.close[:40] - 1, axis=1))
    m = performance_metrics(np.full(252, 0.001))
    assert np.isclose(m['cagr'], 1.001 ** 252 - 1) and m['max_drawdown'] == 0.0
    m = performance_metrics(np.array([0.1, -0.5, 0.2]))
    assert np.isclose(m['max_drawdown'], -0.5)


def test_statistics():
    rng = np.random.default_rng(0)
    good = rng.normal(0.002, 0.01, 1000)
    noise = rng.normal(0.0, 0.01, 1000)
    lo, hi = bootstrap_ci(good)['sharpe_ci']
    assert lo > 0 and lo < 3.2 < hi
    assert probabilistic_sharpe(good) > 0.99 and 0.05 < probabilistic_sharpe(noise) < 0.95
    assert deflated_sharpe(good, n_trials=100, sr_var=0.002) < probabilistic_sharpe(good)


def test_kelly_calibrator():
    from gnn_pipeline.backtest import KellyCalibrator
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(300, 40))
    fwd = 0.01 * scores * 0.2 + rng.normal(0, 0.01, (300, 40))
    k = KellyCalibrator().fit(scores, fwd)
    p = k.prob_at(np.array([0.02, 0.5, 0.98]))
    assert p[0] < p[1] < p[2], "calibrated P(r>0) must increase with the within-day rank"
    assert 0.2 < p[0] and p[2] < 0.8, "binned calibration must not produce extreme 0/1 probabilities"
    row = scores[0]
    assert np.allclose(k.prob_row(row), k.prob_row(row * 10 + 3))
    assert (k.fraction_row(row) >= 0).all() and 0.8 < k.b < 1.25


def test_continuous_kelly():
    """Continuous Kelly fraction f* = E[r] / E[r^2]."""
    from gnn_pipeline.backtest import ContinuousKellyCalibrator
    rng = np.random.default_rng(2)
    D, N = 400, 50
    scores = rng.normal(size=(D, N))
    rank = scores.argsort(1).argsort(1) / (N - 1)
    mu = np.where(rank > 0.9, 0.002, -0.0005)
    fwd = mu + rng.normal(0, 0.02, (D, N))
    k = ContinuousKellyCalibrator(n_bins=10).fit(scores, fwd)
    f = k.fraction_at(np.array([0.05, 0.5, 0.95]))
    assert f[0] == 0 and f[1] == 0 and f[2] > 1.5
    assert np.all(np.diff(k.bin_mean) >= -1e-12)
    assert np.allclose(k.fraction_row(scores[0]), k.fraction_row(scores[0] * 3 + 1))


def test_agent_equals_engine():
    """The LangGraph agent gives the same results as the engine."""
    from agents import AgentPolicy
    from gnn_pipeline.backtest import KellyCalibrator
    md = flat_market(T=60, N=8, seed=3)
    md.benchmarks['SPY'].iloc[25:45] *= 0.9
    mv = MarketView(md, md.symbols)
    rng = np.random.default_rng(7)
    probs = rng.dirichlet([1, 1, 1], size=(50, 8))
    kelly = KellyCalibrator().fit(probs[..., 2] - probs[..., 0], rng.normal(0.0005, 0.01, (50, 8)))
    for p in [StrategyParams(top_k=3), StrategyParams(top_k=2, regime_filter=True, regime_window=10, stop_loss=0.02),
              StrategyParams(top_k=4, allocation='per_slot', require_class=2),
              StrategyParams(top_k=5, sizing='kelly', kelly_fraction=0.5, max_weight=0.3),
              StrategyParams(top_k=4, allocation='per_slot', vol_target=0.05, vol_window=10, max_per_sector=1,
                             dd_breaker=-0.01, dd_breaker_off=-0.005)]:
        md.sectors = ['A', 'A', 'B', 'B', 'C', 'C', 'D', 'D']
        mv = MarketView(md, md.symbols)
        a = simulate(probs, mv.dates[:50], mv, p, CostModel(), kelly=kelly)
        b = simulate(probs, mv.dates[:50], mv, p, CostModel(), kelly=kelly, policy=AgentPolicy(md.symbols))
        assert np.allclose(a.daily['equity'], b.daily['equity']), f"agent differs from engine for {p}"
    agent = AgentPolicy(md.symbols)
    simulate(probs, mv.dates[:50], mv, StrategyParams(top_k=2, regime_filter=True, regime_window=10), CostModel(), policy=agent)
    assert any('100% cash' in ' '.join(v) for v in agent.logs.values()), "the regime node should log cash days"


def test_turnover_buffer():
    from gnn_pipeline.backtest import rank_candidates
    p = StrategyParams(top_k=2, hold_buffer=4)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    held = np.array([False, False, False, True, False, False])
    assert sorted(rank_candidates(scores, p, held=held).tolist()) == [0, 3], "held stock within the buffer must be kept"
    held = np.array([False, False, False, False, True, False])
    assert sorted(rank_candidates(scores, p, held=held).tolist()) == [0, 1], "held stock outside the buffer must go"
    assert sorted(rank_candidates(scores, StrategyParams(top_k=2), held=held).tolist()) == [0, 1]
    md = flat_market(T=80, N=30, seed=4)
    mv = MarketView(md, md.symbols)
    probs = np.random.default_rng(9).dirichlet([1, 1, 1], size=(70, 30))
    plain = simulate(probs, mv.dates[:70], mv, StrategyParams(top_k=5), FREE)
    buf = simulate(probs, mv.dates[:70], mv, StrategyParams(top_k=5, hold_buffer=15), FREE)
    assert buf.metrics['avg_turnover'] < 0.7 * plain.metrics['avg_turnover']


def test_weekly_rebalance():
    """Weekly rebalancing on the first trading day of each week."""
    from gnn_pipeline.backtest import rebalance_mask
    dates = ['2020-01-06', '2020-01-07', '2020-01-10', '2020-01-14', '2020-01-15', '2020-01-20']
    assert rebalance_mask(dates, 'weekly').tolist() == [True, False, False, True, False, True]
    assert rebalance_mask(dates, 'daily').all()
    md = flat_market(T=25, N=3)
    mv = MarketView(md, md.symbols)
    D = 20
    probs = np.full((D, 3, 3), 1 / 3)
    for i in range(D):
        probs[i, i % 3] = [0.0, 0.0, 1.0]
    res = simulate(probs, mv.dates[:D], mv, StrategyParams(top_k=1, rebalance='weekly'), FREE)
    d = res.daily
    mask = rebalance_mask(d['date'], 'weekly')
    assert (d['turnover'][~mask] == 0).all(), "no trades between rebalancing days"
    assert (d['turnover'][mask].iloc[1:] > 0).any()
    for k in np.where(~mask)[0]:
        last = np.where(mask[:k + 1])[0][-1]
        pick = last % 3
        t = mv.t(d['date'].iloc[k])
        assert np.isclose(d['net_ret'].iloc[k], md.close[t + 1, pick] / md.close[t, pick] - 1)


def test_monthly_rebalance():
    """Monthly rebalancing on the first Monday of each month."""
    from gnn_pipeline.backtest import rebalance_mask
    dates = pd.bdate_range('2020-08-03', '2020-11-30')
    dates = dates[dates != pd.Timestamp('2020-09-07')]
    mask = rebalance_mask(dates.strftime('%Y-%m-%d'), 'monthly')
    assert dates[mask].strftime('%Y-%m-%d').tolist() == ['2020-08-03', '2020-09-08', '2020-10-05', '2020-11-02']
    assert rebalance_mask(['2020-10-01', '2020-10-02', '2020-10-05', '2020-11-02'], 'monthly').tolist() == [True, False, False, True]


def test_risk_overlays():
    """Volatility targeting, sector cap and drawdown breaker."""
    from gnn_pipeline.backtest import vol_scale, rank_candidates
    md = flat_market(T=80, N=6, seed=5)
    md.sectors = ['X', 'X', 'X', 'Y', 'Y', 'Z']
    mv = MarketView(md, md.symbols)
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0])
    low, s_low = vol_scale(w, mv, 70, StrategyParams(vol_target=5.0, vol_window=40))
    assert s_low == 1.0 and np.allclose(low, w), "never levered up"
    high, s_high = vol_scale(w, mv, 70, StrategyParams(vol_target=0.01, vol_window=40))
    assert 0 < s_high < 1 and np.allclose(high, w * s_high)
    r = mv.close[31:71, :5] / mv.close[30:70, :5] - 1
    expect = 0.01 / (np.std(r @ w[:5], ddof=1) * np.sqrt(252))
    assert np.isclose(s_high, expect), "ex-ante vol of the chosen stocks' last vol_window days (up to t)"
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    chosen = rank_candidates(scores, StrategyParams(top_k=4, max_per_sector=2), sectors=mv.sectors)
    assert chosen.tolist() == [0, 1, 3, 4], "third 'X' stock skipped, order kept"
    close = np.concatenate([np.linspace(100, 70, 30), np.linspace(70, 110, 40)])[:, None].repeat(2, axis=1)
    md2 = FakeMD(close, close, close, close)
    mv2 = MarketView(md2, md2.symbols)
    probs = one_hot_probs(68, 2, 0)
    res = simulate(probs, mv2.dates[:68], mv2, StrategyParams(top_k=1, dd_breaker=-0.15, dd_breaker_off=-0.10), FREE)
    d = res.daily
    assert d['breaker'].any() and not d['breaker'].iloc[-1], "on in the drawdown, off after the recovery"
    assert np.allclose(d.loc[d['breaker'], 'invested'], 0.5) and np.allclose(d.loc[~d['breaker'], 'invested'], 1.0)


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
