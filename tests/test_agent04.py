"""Tests of the RL agent (agent_04)."""
import os
import sys
import unittest
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))

MODEL = 'FastGraphSAGE_direction'
_S = {}


def setup():
    if 'data' not in _S:
        from gnn_pipeline import load_market_data
        from gnn_pipeline.predictions import available_predictions, build_panel
        from gnn_pipeline.ensembles import direction_thresholds
        if MODEL not in available_predictions(kind='walkforward'):
            raise unittest.SkipTest("direction walk-forward predictions not available")
        try:
            import gymnasium
            import stable_baselines3
        except ImportError as e:
            raise unittest.SkipTest(f"gymnasium / stable-baselines3 missing: {e}")
        from agents.llm_tools import FeatureStore
        from agents import rl
        static, wf = build_panel([MODEL]), build_panel([MODEL], kind='walkforward')
        md = load_market_data(symbols=static.symbols, verbose=False)
        th = direction_thresholds(md)
        _S.update(static=static, wf=wf, md=md, th=th, data=rl.OOSData(md, wf, MODEL, FeatureStore(md, static, MODEL), th))
    return _S


def test_env_equals_engine():
    """Action 0 reproduces the backtest engine."""
    from agents import rl
    from gnn_pipeline import evaluation as EV
    from gnn_pipeline.backtest import CostModel
    S = setup()
    d = rl.run_policy(S['data'], np.arange(len(S['data'].dates)), CostModel(initial_capital=10_000), lambda o, i, y: 0)
    _, res = EV.direction_walk_forward(S['static'], S['wf'], S['md'], [MODEL], S['th'], EV.EvalSettings(executions=('next_open',)),
                                       max_per_day=5)
    ref = res[(MODEL, 'next_open', 'walk-forward')].daily
    assert len(d) == len(ref) and np.allclose(d['equity'].to_numpy(), ref['equity'].to_numpy())


def test_state_uses_no_future_data():
    """Changing later prices does not change the state."""
    from agents.llm_tools import FeatureStore
    from agents import rl
    S = setup()
    data, md = S['data'], S['md']
    i0 = int(np.searchsorted(data.dates, '2021-06-01'))
    t0 = data.t[i0]
    rng = np.random.default_rng(3)

    def perturb(a):
        a = a.copy()
        a[t0 + 1:] = a[t0 + 1:] * rng.uniform(0.6, 1.4, a[t0 + 1:].shape)
        return a
    md2 = replace(md, open=perturb(md.open), high=perturb(md.high), low=perturb(md.low), close=perturb(md.close),
                  volume=perturb(md.volume), close_split_adj=perturb(md.close_split_adj))
    data2 = rl.OOSData(md2, S['wf'], MODEL, FeatureStore(md2, S['static'], MODEL), S['th'])
    a, b = data.static[:i0 + 1], data2.static[:i0 + 1]
    assert np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9)), "state features depend on future prices"


def test_actions_are_bounded():
    from agents import rl
    data = setup()['data']
    for i in range(0, len(data.dates), 97):
        n_calls = int(data.calls[i].sum())
        for a, (exposure, k) in enumerate(rl.ACTIONS):
            w = data.target(i, a)
            assert (w >= 0).all() and w.sum() <= exposure + 1e-9
            assert (w > 0).sum() == (min(k, n_calls) if exposure > 0 else 0)
            assert data.calls[i][w > 0].all()
            if k == 3 and n_calls >= 3:
                top3 = np.argsort(-np.where(data.calls[i], data.p_up[i], -np.inf))[:3]
                assert set(np.where(w > 0)[0]) == set(top3)


def test_dqn_and_ppo_train():
    from stable_baselines3 import DQN, PPO
    from gnn_pipeline.backtest import CostModel
    from agents import rl
    data = setup()['data']
    env, norm = rl.make_env(data, np.where(data.years < 2020)[0], CostModel(initial_capital=10_000), seed=0, episode_len=50)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and np.isfinite(obs).all()
    for cls, kw in ((DQN, dict(rl.DQN_KW, learning_starts=50)), (PPO, dict(rl.PPO_KW, n_steps=128, batch_size=64))):
        m = cls('MlpPolicy', env, seed=0, verbose=0, device='cpu', policy_kwargs=dict(net_arch=[16]), **kw)
        m.learn(300)
        a, _ = m.predict(obs, deterministic=True)
        assert 0 <= int(a) < len(rl.ACTIONS)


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
