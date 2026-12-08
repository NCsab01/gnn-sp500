"""Backtest engine."""
from dataclasses import dataclass, asdict, field
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

TRADING_DAYS = 252


@dataclass
class StrategyParams:
    top_k: int = 5
    score: str = 'up_minus_down'
    min_score: float = None
    require_class: int = None
    allocation: str = 'full'
    sizing: str = 'equal'
    kelly_fraction: float = 0.5
    max_weight: float = 0.25
    hold_buffer: int = None
    stop_loss: float = None
    regime_filter: bool = False
    regime_window: int = 20
    regime_symbol: str = 'SPY'
    execution: str = 'moc'
    rebalance: str = 'daily'
    max_per_sector: int = None
    vol_target: float = None
    vol_window: int = 60
    dd_breaker: float = None
    dd_breaker_off: float = -0.10
    dd_breaker_scale: float = 0.5


@dataclass
class CostModel:
    per_share: float = 0.0035
    min_per_order: float = 0.35
    max_pct_of_trade: float = 0.01
    slippage_bps: float = 5.0
    initial_capital: float = 10_000.0

    def cost(self, trade_value, price):
        """Commission and slippage of a trade."""
        tv = np.abs(trade_value)
        traded = tv > 1e-9
        shares = np.where(traded, tv / np.maximum(price, 1e-6), 0.0)
        commission = np.where(traded, np.clip(shares * self.per_share, self.min_per_order, tv * self.max_pct_of_trade), 0.0)
        return commission + tv * self.slippage_bps * 1e-4


@dataclass
class BacktestResult:
    name: str
    params: StrategyParams
    daily: pd.DataFrame
    metrics: dict = field(default_factory=dict)


class MarketView:
    """Prices of the panel's stocks on the md calendar."""

    def __init__(self, md, symbols):
        idx = [md.symbols.index(s) for s in symbols]
        self.dates = md.dates.strftime('%Y-%m-%d').to_numpy()
        self.open, self.high, self.low, self.close = (getattr(md, f)[:, idx] for f in ('open', 'high', 'low', 'close'))
        self.price_for_fees = md.close_split_adj[:, idx]
        sectors = getattr(md, 'sectors', None)
        self.sectors = [sectors[i] for i in idx] if sectors is not None else None
        self.benchmarks = md.benchmarks
        self.pos = {d: i for i, d in enumerate(self.dates)}

    def t(self, date):
        return self.pos[date]

    def benchmark_close(self, symbol):
        return self.benchmarks[symbol]['Close'].to_numpy()

    def benchmark_open(self, symbol):
        return self.benchmarks[symbol]['Open'].to_numpy()


def _scores(probs, kind):
    if kind == 'prob_up':
        return probs[..., 2]
    return probs[..., 2] - probs[..., 0]


def regime_on(mv, params, t):
    """True if the benchmark close is above its moving average on day t."""
    if not params.regime_filter:
        return True
    c = mv.benchmark_close(params.regime_symbol)
    w = params.regime_window
    if t < w:
        return True
    return c[t] >= c[t - w + 1: t + 1].mean()


def _row_percentiles(score_row):
    """Within-day percentile rank of each score."""
    s = np.asarray(score_row, dtype=float)
    out = np.full(s.shape, np.nan)
    ok = np.isfinite(s)
    n = ok.sum()
    if n:
        out[ok] = (np.argsort(np.argsort(s[ok], kind='stable'), kind='stable') + 0.5) / n
    return out


class KellyCalibrator:
    """Kelly position sizing from probabilities calibrated on the within-day rank."""

    def __init__(self, n_bins=20):
        self.n_bins = n_bins

    def fit(self, scores, fwd):
        from sklearn.isotonic import IsotonicRegression
        scores, fwd = np.asarray(scores, dtype=float), np.asarray(fwd, dtype=float)
        pct = np.stack([_row_percentiles(row) for row in scores])
        x, r = pct.ravel(), fwd.ravel()
        ok = np.isfinite(x) & np.isfinite(r) & (r != 0)
        x, r = x[ok], r[ok]
        edges = np.linspace(0, 1, self.n_bins + 1)
        b = np.clip(np.digitize(x, edges[1:-1]), 0, self.n_bins - 1)
        counts = np.bincount(b, minlength=self.n_bins)
        hits = np.bincount(b, weights=(r > 0).astype(float), minlength=self.n_bins)
        keep = counts > 0
        self.centers = ((edges[:-1] + edges[1:]) / 2)[keep]
        self.bin_p = IsotonicRegression(y_min=0.0, y_max=1.0).fit(self.centers, hits[keep] / counts[keep],
                                                                  sample_weight=counts[keep]).predict(self.centers)
        self.b = float(r[r > 0].mean() / -r[r < 0].mean())
        self.base_rate = float((r > 0).mean())
        return self

    def prob_at(self, pct):
        """P(r > 0) at the given within-day percentiles."""
        return np.interp(np.atleast_1d(pct), self.centers, self.bin_p)

    def prob_row(self, score_row):
        return self.prob_at(_row_percentiles(score_row))

    def fraction_row(self, score_row):
        p = self.prob_row(score_row)
        return np.clip(p - (1 - p) / self.b, 0.0, None)


class ContinuousKellyCalibrator(KellyCalibrator):
    """Continuous Kelly sizing, f* = E[r] / E[r^2] per rank bin."""

    def fit(self, scores, fwd):
        from sklearn.isotonic import IsotonicRegression
        scores, fwd = np.asarray(scores, dtype=float), np.asarray(fwd, dtype=float)
        pct = np.stack([_row_percentiles(row) for row in scores])
        x, r = pct.ravel(), fwd.ravel()
        ok = np.isfinite(x) & np.isfinite(r)
        x, r = x[ok], r[ok]
        edges = np.linspace(0, 1, self.n_bins + 1)
        b = np.clip(np.digitize(x, edges[1:-1]), 0, self.n_bins - 1)
        counts = np.bincount(b, minlength=self.n_bins)
        keep = counts > 0
        mean = np.bincount(b, weights=r, minlength=self.n_bins)[keep] / counts[keep]
        m2 = np.bincount(b, weights=r ** 2, minlength=self.n_bins)[keep] / counts[keep]
        self.centers = ((edges[:-1] + edges[1:]) / 2)[keep]
        self.bin_mean = IsotonicRegression().fit(self.centers, mean, sample_weight=counts[keep]).predict(self.centers)
        self.bin_f = np.clip(self.bin_mean / np.maximum(m2, 1e-12), 0.0, None)
        self.bin_p = np.bincount(b, weights=(r > 0).astype(float), minlength=self.n_bins)[keep] / counts[keep]
        self.b = float(r[r > 0].mean() / -r[r < 0].mean())
        self.base_rate = float((r > 0).mean())
        return self

    def mean_at(self, pct):
        return np.interp(np.atleast_1d(pct), self.centers, self.bin_mean)

    def fraction_at(self, pct):
        return np.interp(np.atleast_1d(pct), self.centers, self.bin_f)

    def fraction_row(self, score_row):
        return self.fraction_at(_row_percentiles(score_row))


def eligible(score_row, params, hard_row=None):
    """Mask of the stocks that may be bought."""
    ok = np.isfinite(score_row)
    if params.min_score is not None:
        ok &= score_row >= params.min_score
    if params.require_class is not None and hard_row is not None:
        ok &= hard_row == params.require_class
    return ok


def _sector_cap(ordered, sectors, cap):
    """Keeps the order, skipping stocks of full sectors."""
    out, n = [], {}
    for i in ordered:
        s = sectors[i]
        if n.get(s, 0) < cap:
            out.append(i)
            n[s] = n.get(s, 0) + 1
    return np.array(out, dtype=int)


def rank_candidates(score_row, params, hard_row=None, held=None, sectors=None):
    """Indices of the top_k eligible stocks, best score first."""
    cand = np.where(eligible(score_row, params, hard_row))[0]
    ordered = cand[np.argsort(-score_row[cand], kind='stable')]
    if params.max_per_sector and sectors is not None:
        ordered = _sector_cap(ordered, sectors, params.max_per_sector)
    if not params.hold_buffer or held is None or not np.any(held):
        return ordered[:params.top_k]
    keep = [i for i in ordered[:params.hold_buffer] if held[i]][:params.top_k]
    keep_set = set(keep)
    new = [i for i in ordered if i not in keep_set][:params.top_k - len(keep)]
    chosen = np.array(keep + new, dtype=int)
    return chosen[np.argsort(-score_row[chosen], kind='stable')]


def size_positions(chosen, score_row, params, n_stocks, kelly=None):
    """Weights [N] of the chosen stocks (the rest stays in cash)."""
    w = np.zeros(n_stocks)
    if len(chosen) == 0:
        return w
    if params.sizing == 'kelly_prop':
        if kelly is None:
            raise ValueError("sizing='kelly_prop' needs a fitted Kelly calibrator (simulate(..., kelly=...))")
        f = kelly.fraction_row(score_row)[chosen]
        if f.sum() > 0:
            w[chosen] = f / f.sum()
    elif params.sizing == 'kelly':
        if kelly is None:
            raise ValueError("sizing='kelly' needs a fitted KellyCalibrator (simulate(..., kelly=...))")
        f = np.minimum(kelly.fraction_row(score_row)[chosen] * params.kelly_fraction, params.max_weight)
        w[chosen] = f / f.sum() if f.sum() > 1 else f
    elif params.allocation == 'per_slot':
        w[chosen] = 1.0 / params.top_k
    else:
        w[chosen] = 1.0 / len(chosen)
    return w


def target_weights(score_row, params, hard_row=None, kelly=None, held=None, sectors=None):
    """Weights [N] chosen at one decision: top_k by score among the eligible stocks."""
    return size_positions(rank_candidates(score_row, params, hard_row, held, sectors), score_row, params,
                          len(score_row), kelly)


def vol_scale(w, mv, t, params):
    """Volatility targeting: (scaled weights, scale)."""
    if not params.vol_target or w.sum() <= 0:
        return w, 1.0
    start = max(1, t - params.vol_window + 1)
    idx = np.where(w > 0)[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        r = mv.close[start:t + 1, idx] / mv.close[start - 1:t, idx] - 1
    port = np.nan_to_num(r) @ w[idx]
    vol = float(np.std(port, ddof=1) * np.sqrt(TRADING_DAYS)) if len(port) > 5 else 0.0
    scale = min(1.0, params.vol_target / vol) if vol > 0 else 1.0
    return w * scale, scale


def decide(score_row, hard_row, params, mv, t, kelly=None, held=None):
    """The default (non-agent) policy: regime filter, target_weights, then volatility targeting."""
    if not regime_on(mv, params, t):
        return np.zeros(len(score_row))
    w = target_weights(score_row, params, hard_row, kelly, held, getattr(mv, 'sectors', None))
    return vol_scale(w, mv, t, params)[0]


def rebalance_mask(dates, rebalance='daily'):
    """[D] bool: the decision days."""
    if rebalance == 'daily':
        return np.ones(len(dates), dtype=bool)
    if rebalance not in ('weekly', 'monthly'):
        raise ValueError(f"Unknown rebalance '{rebalance}'")
    idx = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    iso = idx.isocalendar()
    week = iso['year'].to_numpy() * 100 + iso['week'].to_numpy()
    weekly = np.r_[True, week[1:] != week[:-1]]
    if rebalance == 'weekly':
        return weekly
    month = idx.year.to_numpy() * 100 + idx.month.to_numpy()
    out, seen = np.zeros(len(idx), dtype=bool), set()
    for i in np.where(weekly)[0]:
        if month[i] not in seen:
            seen.add(month[i])
            out[i] = True
    out[0] = True
    return out


def simulate(probs, dates, mv, params=None, costs=None, name='strategy', hard=None, kelly=None, policy=None):
    """Simulates the strategy on the decision days with costs."""
    params = params or StrategyParams()
    costs = costs or CostModel()
    scores = _scores(probs, params.score)
    hard = probs.argmax(-1) if hard is None else hard
    N = probs.shape[1]
    rebal = rebalance_mask(dates, params.rebalance)
    equity = costs.initial_capital
    peak, breaker_on = equity, False
    w_held = np.zeros(N)
    rows = []
    for i, d in enumerate(dates):
        t = mv.t(d)
        if params.execution == 'moc':
            if t + 1 >= len(mv.close):
                break
            entry = mv.close[t]
            exit_ = mv.close[t + 1]
            low, open_next = mv.low[t + 1], mv.open[t + 1]
            on = mv.open[t + 1] / mv.close[t] - 1
        else:
            if t + 2 >= len(mv.open):
                break
            entry = mv.open[t + 1]
            exit_ = mv.open[t + 2]
            low, open_next = mv.low[t + 1], None
            on = None

        if not rebal[i]:
            w_target = w_held.copy()
        elif policy is None:
            w_target = decide(scores[i], hard[i], params, mv, t, kelly, held=w_held > 1e-12)
        else:
            w_target = np.asarray(policy(date=d, t=t, scores=scores[i], hard=hard[i], probs=probs[i], mv=mv,
                                         params=params, kelly=kelly, held=w_held.copy(), equity=equity), dtype=float)
        if params.dd_breaker is not None and rebal[i]:
            dd = equity / peak - 1
            if not breaker_on and dd <= params.dd_breaker:
                breaker_on = True
            elif breaker_on and dd >= params.dd_breaker_off:
                breaker_on = False
            if breaker_on:
                w_target = w_target * params.dd_breaker_scale
        trade = (w_target - w_held) * equity
        cost = costs.cost(trade, mv.price_for_fees[t]).sum()

        r = exit_ / entry - 1
        stopped = np.zeros(N, dtype=bool)
        if params.stop_loss:
            stop_px = entry * (1 - params.stop_loss)
            stopped = (w_target > 0) & (low <= stop_px)
            if params.execution == 'moc':
                fill = np.minimum(open_next, stop_px)
            else:
                fill = stop_px
            r = np.where(stopped, fill / entry - 1, r)
        r = np.nan_to_num(r)

        gross = float(np.sum(w_target * r))
        pos_value = w_target * (1 + r) * (equity - cost)
        stop_cost = costs.cost(np.where(stopped, pos_value, 0.0), mv.price_for_fees[t]).sum() if stopped.any() else 0.0
        new_equity = (equity - cost) * (1 + gross) - stop_cost

        held_value = np.where(stopped, 0.0, pos_value)
        w_held = held_value / new_equity if new_equity > 0 else np.zeros(N)

        row = {'date': d, 'equity_start': equity, 'equity': new_equity, 'net_ret': new_equity / equity - 1,
               'gross_ret': gross, 'cost': cost + stop_cost, 'turnover': float(np.abs(trade).sum() / equity),
               'n_positions': int((w_target > 0).sum()), 'invested': float(w_target.sum()), 'stops': int(stopped.sum()),
               'breaker': bool(breaker_on)}
        if on is not None:
            on_leg = np.nan_to_num(on)
            row['overnight_ret'] = float(np.sum(w_target * on_leg))
            row['intraday_ret'] = float(np.sum(w_target * (1 + on_leg) * (np.nan_to_num(mv.close[t + 1] / mv.open[t + 1] - 1))))
        rows.append(row)
        equity = new_equity
        peak = max(peak, equity)
    daily = pd.DataFrame(rows)
    res = BacktestResult(name=name, params=params, daily=daily)
    res.metrics = performance_metrics(daily['net_ret'].to_numpy())
    res.metrics.update({'avg_turnover': daily['turnover'].mean(), 'cost_drag_per_year': daily['cost'].sum() / costs.initial_capital
                        / max(len(daily) / TRADING_DAYS, 1e-9), 'exposure': (daily['invested'] > 0).mean(),
                        'avg_positions': daily['n_positions'].mean(), 'stops_per_year': daily['stops'].sum() / max(len(daily) / TRADING_DAYS, 1e-9)})
    if 'overnight_ret' in daily:
        res.metrics['overnight_cagr'] = _cagr(daily['overnight_ret'].to_numpy())
        res.metrics['intraday_cagr'] = _cagr(daily['intraday_ret'].to_numpy())
    return res


def benchmark_returns(mv, dates, execution='moc'):
    """Daily benchmark returns on the same days."""
    out = {}
    t = np.array([mv.t(d) for d in dates])
    if execution == 'moc':
        t = t[t + 1 < len(mv.close)]
        out['Equal-weight universe'] = np.nanmean(mv.close[t + 1] / mv.close[t] - 1, axis=1)
        for s in mv.benchmarks:
            c = mv.benchmark_close(s)
            out[f"{s} buy & hold"] = c[t + 1] / c[t] - 1
    else:
        t = t[t + 2 < len(mv.open)]
        out['Equal-weight universe'] = np.nanmean(mv.open[t + 2] / mv.open[t + 1] - 1, axis=1)
        for s in mv.benchmarks:
            o = mv.benchmark_open(s)
            out[f"{s} buy & hold"] = o[t + 2] / o[t + 1] - 1
    return out


def _cagr(r):
    r = np.asarray(r)
    if len(r) == 0:
        return 0.0
    growth = np.prod(1 + r)
    return float(growth ** (TRADING_DAYS / len(r)) - 1) if growth > 0 else -1.0


def performance_metrics(r, rf=0.0):
    """Performance metrics of daily net returns."""
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return {}
    ex = r - rf / TRADING_DAYS
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(equity)
    max_dd = float((equity / peak - 1).min())
    downside = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    vol = r.std(ddof=1) if len(r) > 1 else 0.0
    cagr = _cagr(r)
    active = r[r != 0]
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {
        'total_return': float(equity[-1] - 1),
        'cagr': cagr,
        'volatility': float(vol * np.sqrt(TRADING_DAYS)),
        'sharpe': float(ex.mean() / vol * np.sqrt(TRADING_DAYS)) if vol > 0 else 0.0,
        'sortino': float(ex.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else 0.0,
        'max_drawdown': max_dd,
        'calmar': float(cagr / abs(max_dd)) if max_dd < 0 else 0.0,
        'win_rate': float((active > 0).mean()) if len(active) else 0.0,
        'profit_factor': float(gains / losses) if losses > 0 else np.inf,
        'days': len(r),
    }


def bootstrap_indices(n, n_boot=2000, block=20, seed=0):
    """Stationary block bootstrap indices (Politis & Romano 1994)."""
    rng = np.random.default_rng(seed)
    new_block = rng.random((n_boot, n)) < 1.0 / block
    new_block[:, 0] = True
    starts = rng.integers(n, size=(n_boot, n))
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(new_block, pos, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + pos - last) % n


def bootstrap_ci(r, level=0.95, n_boot=2000, block=20, seed=0):
    """95% confidence intervals of the annualized Sharpe ratio and the CAGR."""
    r = np.asarray(r, dtype=float)
    sample = r[bootstrap_indices(len(r), n_boot, block, seed)]
    sharpe = sample.mean(1) / sample.std(1, ddof=1) * np.sqrt(TRADING_DAYS)
    growth = np.prod(1 + sample, axis=1)
    cagr = np.where(growth > 0, growth ** (TRADING_DAYS / len(r)) - 1, -1.0)
    a = (1 - level) / 2
    return {'sharpe_ci': (float(np.quantile(sharpe, a)), float(np.quantile(sharpe, 1 - a))),
            'cagr_ci': (float(np.quantile(cagr, a)), float(np.quantile(cagr, 1 - a))),
            'p_sharpe_le_0': float((sharpe <= 0).mean())}


def probabilistic_sharpe(r, sr_benchmark=0.0):
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012)."""
    r = np.asarray(r)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    z = (sr - sr_benchmark) * np.sqrt(len(r) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(norm.cdf(z))


def deflated_sharpe(r, n_trials, sr_var=None):
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014)."""
    r = np.asarray(r, dtype=float)
    if n_trials <= 1:
        return probabilistic_sharpe(r, 0.0)
    if sr_var is None:
        sr = r.mean() / r.std(ddof=1)
        sr_var = (1 + 0.5 * sr ** 2) / (len(r) - 1)
    gamma = 0.5772156649
    sr0 = np.sqrt(sr_var) * ((1 - gamma) * norm.ppf(1 - 1.0 / n_trials) + gamma * norm.ppf(1 - 1.0 / (n_trials * np.e)))
    return probabilistic_sharpe(r, sr0)


DEFAULT_GRID = {
    'top_k': [3, 5, 10, 20],
    'stop_loss': [None, 0.03, 0.05, 0.08],
    'regime_filter': [False, True],
    'allocation': ['full', 'per_slot'],
    'require_class': [None, 2],
}


def grid_search(probs, dates, mv, grid=None, base=None, costs=None, objective='sharpe', hard=None, kelly=None, policy=None):
    """Simulates every combination of the grid, returns (best params, table)."""
    grid = grid or DEFAULT_GRID
    base = base or StrategyParams()
    keys = list(grid)
    rows, best, best_val = [], None, -np.inf
    for values in product(*(grid[k] for k in keys)):
        p = StrategyParams(**{**asdict(base), **dict(zip(keys, values))})
        res = simulate(probs, dates, mv, p, costs, hard=hard, kelly=kelly, policy=policy)
        val = res.metrics.get(objective, -np.inf)
        rows.append({**dict(zip(keys, values)), **{k: res.metrics.get(k) for k in dict.fromkeys(
            ('sharpe', 'cagr', 'max_drawdown', 'calmar', 'avg_turnover', objective))}})
        if val > best_val:
            best, best_val = p, val
    return best, pd.DataFrame(rows).sort_values(objective, ascending=False).reset_index(drop=True)
