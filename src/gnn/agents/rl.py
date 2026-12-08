"""Reinforcement-learning meta-policy on top of the GNN direction signal (agent_04)."""
import numpy as np
import pandas as pd

from gnn_pipeline import config
from gnn_pipeline import evaluation as EV
from gnn_pipeline.backtest import CostModel, performance_metrics, TRADING_DAYS

ACTIONS = [(1.0, 5), (0.5, 5), (1.0, 3), (0.5, 3), (0.0, 0)]
ACTION_NAMES = ['100% top-5 (fixed rule)', '50% top-5', '100% top-3', '50% top-3', 'cash']
EPISODE_LEN = 126
FIRST_TEST_YEAR = 2020
GAMMA = 0.95
TIMESTEPS = 60_000
SEEDS = (0, 1, 2)
DQN_KW = dict(learning_rate=5e-4, buffer_size=50_000, learning_starts=1_000, batch_size=64, gamma=GAMMA, train_freq=4,
              target_update_interval=1_000, exploration_fraction=0.3, exploration_final_eps=0.05)
PPO_KW = dict(learning_rate=3e-4, n_steps=1024, batch_size=128, gamma=GAMMA, ent_coef=0.01)
NET_ARCH = [64, 64]
STATIC_FEATURES = ['mkt_ret_5d', 'mkt_ret_20d', 'mkt_ret_60d', 'mkt_vs_sma50', 'mkt_vs_sma200', 'mkt_vol_20d',
                   'mkt_vol_pct', 'mkt_drawdown', 'breadth_sma50', 'n_calls', 'p_up_gap', 'calls_net_lift_20d',
                   'calls_net_lift_60d', 'calls_excess_ret_20d']
DYNAMIC_FEATURES = ['invested', 'portfolio_drawdown', 'prev_exposure']


class OOSData:
    """Walk-forward series of one direction model aligned to the market data."""

    def __init__(self, md, wf_panel, model, store, thresholds, execution='next_open', coverage=None, max_per_day=None):
        coverage = coverage or config.UP_COVERAGE
        max_per_day = max_per_day if max_per_day is not None else config.UP_MAX_PER_DAY
        test = wf_panel.days('test')
        test = test[np.argsort(wf_panel.dates[test], kind='stable')]
        p = wf_panel.model(model)
        folds = wf_panel.folds[test]
        self.dates = wf_panel.dates[test]
        mdpos = {d: i for i, d in enumerate(md.dates.strftime('%Y-%m-%d'))}
        self.t = np.array([mdpos[d] for d in self.dates])
        self.p_up = p[test][..., 2]
        self.calls = np.zeros_like(self.p_up, dtype=bool)
        for f in np.unique(folds):
            tau = EV.coverage_threshold(p[wf_panel.days('calib', fold=f)][..., 2], coverage, max_per_day)
            sel = folds == f
            self.calls[sel] = EV.up_calls(self.p_up[sel], tau, max_per_day) == 2
        self.years = pd.DatetimeIndex(pd.to_datetime(self.dates)).year.to_numpy()
        self.md, self.execution = md, execution
        self.N = self.p_up.shape[1]
        T = md.close.shape[0]
        if execution == 'moc':
            self.valid = self.t + 1 < T
            entry, exit_ = md.close[np.minimum(self.t, T - 1)], md.close[np.minimum(self.t + 1, T - 1)]
        else:
            self.valid = self.t + 2 < T
            entry, exit_ = md.open[np.minimum(self.t + 1, T - 1)], md.open[np.minimum(self.t + 2, T - 1)]
        with np.errstate(invalid='ignore', divide='ignore'):
            self.ret = np.nan_to_num(exit_ / entry - 1)
        self.fee_px = md.close_split_adj[self.t]
        self.order = np.argsort(-np.where(self.calls, self.p_up, -np.inf), axis=1, kind='stable')
        self.static = self._static_features(store, thresholds)

    def _static_features(self, st, thresholds):
        md, t = self.md, self.t
        lo, hi = thresholds
        close = md.close
        with np.errstate(invalid='ignore', divide='ignore'):
            fwd = close[np.minimum(t + 1, close.shape[0] - 1)] / close[t] - 1
        ok = np.isfinite(fwd)
        n = len(t)
        net = np.full(n, np.nan)
        excess = np.full(n, np.nan)
        up_c = ((fwd >= hi) & self.calls & ok).sum(1)
        dn_c = ((fwd < lo) & self.calls & ok).sum(1)
        nc = (self.calls & ok).sum(1)
        up_a, dn_a, na = ((fwd >= hi) & ok).sum(1), ((fwd < lo) & ok).sum(1), ok.sum(1)
        call_ret = np.where(nc > 0, np.nansum(np.where(self.calls & ok, fwd, 0), 1) / np.maximum(nc, 1), np.nan)
        all_ret = np.nanmean(np.where(ok, fwd, np.nan), 1)

        def rolling_net(w):
            out = np.full(n, np.nan)
            for i in range(n):
                j0, j1 = max(0, i - w), i
                c = nc[j0:j1].sum()
                if c:
                    out[i] = ((up_c[j0:j1].sum() - dn_c[j0:j1].sum()) / c
                              - (up_a[j0:j1].sum() - dn_a[j0:j1].sum()) / max(na[j0:j1].sum(), 1))
            return out
        net20, net60 = rolling_net(20), rolling_net(60)
        for i in range(n):
            j0 = max(0, i - 20)
            ex = call_ret[j0:i] - all_ret[j0:i]
            excess[i] = np.nanmean(ex) * 100 if np.isfinite(ex).any() else np.nan
        top = np.where(self.calls, self.p_up, np.nan)
        import warnings
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            gap = np.nanmean(top, 1) - np.nanmedian(self.p_up, 1)
            breadth = np.nanmean(st.sma50[t] > 0, 1)
        S = np.column_stack([st.m_mom[5][t], st.m_mom[20][t], st.m_mom[60][t], st.m_sma50[t], st.m_sma200[t],
                             st.m_vol20[t], st.m_vol_pct[t], st.m_dd[t], breadth, self.calls.sum(1) / 5.0, gap,
                             net20, net60, excess])
        return S.astype(np.float64)

    def target(self, i, action):
        exposure, k = ACTIONS[action]
        w = np.zeros(self.N)
        if exposure == 0 or k == 0:
            return w
        n_calls = int(self.calls[i].sum())
        idx = self.order[i, :min(k, n_calls)]
        w[idx] = exposure / k
        return w


class Book:
    """Portfolio accounting of one day, same as simulate() without stop-losses."""

    def __init__(self, N, costs):
        self.costs = costs
        self.reset(N)

    def reset(self, N):
        self.equity = self.peak = self.costs.initial_capital
        self.w_held = np.zeros(N)

    def step(self, data, i, w_target):
        trade = (w_target - self.w_held) * self.equity
        turnover = float(np.abs(trade).sum() / self.equity)
        cost = self.costs.cost(trade, data.fee_px[i]).sum()
        r = data.ret[i]
        gross = float(np.sum(w_target * r))
        pos_value = w_target * (1 + r) * (self.equity - cost)
        new_equity = (self.equity - cost) * (1 + gross)
        net = new_equity / self.equity - 1
        self.w_held = pos_value / new_equity if new_equity > 0 else np.zeros_like(w_target)
        self.equity = new_equity
        self.peak = max(self.peak, new_equity)
        return net, cost, turnover


class Normalizer:
    def __init__(self, S):
        self.mu = np.nanmean(S, 0)
        self.sd = np.nanstd(S, 0) + 1e-8

    def __call__(self, x):
        return np.clip(np.nan_to_num((x - self.mu) / self.sd), -5, 5).astype(np.float32)


def observation(data, norm, i, book, prev_exposure):
    dyn = np.array([book.w_held.sum(), book.equity / book.peak - 1, prev_exposure], dtype=np.float32)
    return np.concatenate([norm(data.static[i]), dyn])


def make_env(data, rows, costs, seed=0, episode_len=EPISODE_LEN):
    import gymnasium as gym
    from gymnasium import spaces

    rows = np.asarray([r for r in rows if data.valid[r]])
    norm = Normalizer(data.static[rows])

    class MetaEnv(gym.Env):
        metadata = {}

        def __init__(self):
            super().__init__()
            self.action_space = spaces.Discrete(len(ACTIONS))
            self.observation_space = spaces.Box(-10, 10, shape=(len(STATIC_FEATURES) + len(DYNAMIC_FEATURES),), dtype=np.float32)
            self.book = Book(data.N, costs)
            self.rng = np.random.default_rng(seed)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self.rng = np.random.default_rng(seed)
            L = min(episode_len, len(rows) - 1)
            self.k = int(self.rng.integers(0, max(1, len(rows) - L)))
            self.end = self.k + L
            self.book.reset(data.N)
            self.prev = 1.0
            return observation(data, norm, rows[self.k], self.book, self.prev), {}

        def step(self, action):
            i = rows[self.k]
            net, _, _ = self.book.step(data, i, data.target(i, int(action)))
            self.prev = ACTIONS[int(action)][0]
            self.k += 1
            done = self.k >= self.end or self.book.equity <= 0
            obs = observation(data, norm, rows[min(self.k, len(rows) - 1)], self.book, self.prev)
            return obs, float(100 * np.log(max(1 + net, 1e-6))), bool(done), False, {}

    return MetaEnv(), norm


def run_policy(data, rows, costs, choose, norms=None):
    """Runs a policy over the rows with one continuous portfolio."""
    book, prev, out = Book(data.N, costs), 1.0, []
    for i in rows:
        if not data.valid[i]:
            continue
        y = data.years[i]
        obs = observation(data, norms[y], i, book, prev) if norms else None
        a = int(choose(obs, i, y))
        eq0 = book.equity
        net, cost, turnover = book.step(data, i, data.target(i, a))
        prev = ACTIONS[a][0]
        out.append({'date': data.dates[i], 'year': y, 'action': a, 'net_ret': net, 'equity_start': eq0, 'equity': book.equity,
                    'cost': cost, 'turnover': turnover, 'invested': ACTIONS[a][0] * min(ACTIONS[a][1], int(data.calls[i].sum())) / max(ACTIONS[a][1], 1)})
    return pd.DataFrame(out)


def summarize(daily, bench=None, name=''):
    r = daily['net_ret'].to_numpy()
    m = performance_metrics(r)
    row = {'': name, 'Total return': m['total_return'], 'CAGR': m['cagr'], 'Sharpe': m['sharpe'], 'Max drawdown': m['max_drawdown'],
           'avg exposure': daily['invested'].mean() if 'invested' in daily else np.nan,
           'turnover/day': daily['turnover'].mean() if 'turnover' in daily else np.nan}
    if bench is not None:
        u = np.asarray(bench)[:len(r)]
        a = r[:len(u)] - u
        row['IR vs equal-weight'] = a.mean() / a.std(ddof=1) * np.sqrt(TRADING_DAYS) if a.std() > 0 else np.nan
    return row


def best_constant_action(data, rows, costs):
    """The constant action with the best Sharpe on the training rows."""
    best, best_s = 0, -np.inf
    for a in range(len(ACTIONS)):
        d = run_policy(data, rows, costs, lambda o, i, y, a=a: a)
        s = performance_metrics(d['net_ret'].to_numpy())['sharpe'] if len(d) else -np.inf
        if s > best_s:
            best, best_s = a, s
    return best


def fit_bandit(data, rows, costs, norm, alpha=10.0):
    """Linear contextual bandit, one ridge regression per action."""
    from sklearn.linear_model import Ridge
    book, X, Y = Book(data.N, costs), [], []
    for i in rows:
        if not data.valid[i]:
            continue
        obs = observation(data, norm, i, book, 1.0)
        rewards = []
        for a in range(len(ACTIONS)):
            b = Book(data.N, costs)
            b.equity, b.peak, b.w_held = book.equity, book.peak, book.w_held.copy()
            net, _, _ = b.step(data, i, data.target(i, a))
            rewards.append(100 * np.log(max(1 + net, 1e-6)))
        X.append(obs)
        Y.append(rewards)
        book.step(data, i, data.target(i, 0))
    X, Y = np.array(X), np.array(Y)
    models = [Ridge(alpha=alpha).fit(X, Y[:, a]) for a in range(len(ACTIONS))]
    return lambda obs: int(np.argmax([m.predict(obs[None])[0] for m in models]))


def walk_forward_rl(data, costs, algo='DQN', seeds=SEEDS, timesteps=TIMESTEPS, first_test_year=FIRST_TEST_YEAR, verbose=True):
    """Trains one agent per test year and seed on the years before."""
    from stable_baselines3 import DQN, PPO
    years = [y for y in sorted(set(data.years.tolist())) if y >= first_test_year]
    test_rows = np.where(data.years >= first_test_year)[0]
    results, norms = {}, {}
    for seed in seeds:
        models = {}
        for y in years:
            train_rows = np.where(data.years < y)[0]
            env, norm = make_env(data, train_rows, costs, seed=seed)
            norms[y] = norm
            cls, kw = (DQN, DQN_KW) if algo == 'DQN' else (PPO, PPO_KW)
            model = cls('MlpPolicy', env, seed=seed, verbose=0, device='cpu', policy_kwargs=dict(net_arch=NET_ARCH), **kw)
            model.learn(total_timesteps=timesteps)
            models[y] = model
            if verbose:
                print(f"   {algo} seed {seed}: trained for {y} on {len(train_rows)} days")
        results[seed] = run_policy(data, test_rows, costs,
                                   lambda o, i, y, models=models: models[y].predict(o, deterministic=True)[0], norms)
    return results, norms
