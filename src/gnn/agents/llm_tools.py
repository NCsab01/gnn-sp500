"""Data layer and tools of the LLM multi-agent system (agent_02)."""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gnn_pipeline import config
from gnn_pipeline import evaluation as EV
from gnn_pipeline.backtest import CostModel

ANNUAL = np.sqrt(252.0)


def _r(x, nd=4):
    """JSON-friendly rounding (NaN -> None)."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    return None if not np.isfinite(x) else round(x, nd)


class Anonymizer:
    """Symbol <-> anonymous id ('S001', ...) with a seeded random permutation."""

    def __init__(self, symbols, seed=config.SEED):
        perm = np.random.default_rng(seed).permutation(len(symbols))
        self.symbols = list(symbols)
        self.ids = [f"S{int(k) + 1:03d}" for k in perm]
        self._index = {sid: i for i, sid in enumerate(self.ids)}

    def id(self, i):
        return self.ids[i]

    def index(self, sid):
        """Stock index of an id, None if unknown."""
        return self._index.get(str(sid).strip().upper())


class FeatureStore:
    """Causal stock and market features plus the model predictions."""

    def __init__(self, md, panel, model, other_models=(), coverage=None, max_per_day=None, calls=None, tau=None):
        """Precomputed 'up' calls and thresholds, by default one threshold per model from the calib days."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            self._build(md, panel, model, other_models, coverage, max_per_day, calls, tau)

    def _build(self, md, panel, model, other_models, coverage, max_per_day, calls=None, tau=None):
        self.md, self.panel, self.model = md, panel, model
        close = md.close
        T, N = close.shape
        self.T, self.N = T, N
        ret = np.full((T, N), np.nan)
        ret[1:] = close[1:] / close[:-1] - 1
        self.ret = ret
        df = pd.DataFrame(ret)
        px = pd.DataFrame(close)
        self.mom = {k: (px / px.shift(k) - 1).to_numpy() for k in (5, 20, 60, 120)}
        self.vol20 = (df.rolling(20, min_periods=15).std() * ANNUAL).to_numpy()
        self.vol60 = (df.rolling(60, min_periods=40).std() * ANNUAL).to_numpy()
        self.sma50 = (px / px.rolling(50, min_periods=40).mean() - 1).to_numpy()
        self.sma200 = (px / px.rolling(200, min_periods=150).mean() - 1).to_numpy()
        self.dd52 = (px / px.rolling(252, min_periods=120).max() - 1).to_numpy()
        self.hi52 = (px >= px.rolling(252, min_periods=120).max()).to_numpy()
        self.lo52 = (px <= px.rolling(252, min_periods=120).min()).to_numpy()
        gain, loss = df.clip(lower=0), (-df).clip(lower=0)
        rs = gain.ewm(alpha=1 / 14, min_periods=14).mean() / loss.ewm(alpha=1 / 14, min_periods=14).mean()
        self.rsi14 = (100 - 100 / (1 + rs)).to_numpy()
        dv = pd.DataFrame(np.log1p(md.close_split_adj * md.volume)).rolling(60, min_periods=40).mean()
        self.liq_pct = dv.rank(axis=1, pct=True).to_numpy()
        self.var95 = (-df.rolling(252, min_periods=120).quantile(0.05)).to_numpy()
        self.worst1y = (-df.rolling(252, min_periods=120).min()).to_numpy()
        mret = np.nanmean(ret, axis=1)
        mret[0] = 0.0
        self.mret = mret
        idx = pd.Series(np.cumprod(1 + np.nan_to_num(mret)))
        self.m_mom = {k: (idx / idx.shift(k) - 1).to_numpy() for k in (1, 5, 20, 60, 120)}
        self.m_sma50 = (idx / idx.rolling(50).mean() - 1).to_numpy()
        self.m_sma200 = (idx / idx.rolling(200).mean() - 1).to_numpy()
        mvol = pd.Series(mret).rolling(20).std() * ANNUAL
        self.m_vol20 = mvol.to_numpy()
        self.m_vol_pct = mvol.rolling(252, min_periods=120).rank(pct=True).to_numpy()
        self.m_dd = (idx / idx.cummax() - 1).to_numpy()
        m = pd.Series(mret)
        cov = df.rolling(60, min_periods=40).cov(m)
        self.beta60 = (cov.div(m.rolling(60, min_periods=40).var(), axis=0)).to_numpy()
        self.sectors = list(md.sectors)
        self.bench = None
        if 'SPY' in md.benchmarks:
            b = pd.Series(md.benchmarks['SPY']['Close'].to_numpy())
            self.bench = {'mom': {k: (b / b.shift(k) - 1).to_numpy() for k in (5, 20, 60)},
                          'sma200': (b / b.rolling(200).mean() - 1).to_numpy()}
        mdpos = {d: i for i, d in enumerate(md.dates.strftime('%Y-%m-%d'))}
        self.prow = {mdpos[d]: k for k, d in enumerate(panel.dates)}
        self.coverage = coverage or config.UP_COVERAGE
        self.max_per_day = max_per_day if max_per_day is not None else config.UP_MAX_PER_DAY
        self.models = [model] + [m for m in other_models if m != model]
        if calls is not None:
            self.tau, self.calls = tau, {m: calls[m] for m in self.models}
            return
        calib = panel.days('calib')
        self.tau = {m: EV.coverage_threshold(panel.model(m)[calib][..., 2], self.coverage, self.max_per_day) for m in self.models}
        self.calls = {m: EV.up_calls(panel.model(m)[..., 2], self.tau[m], self.max_per_day) == 2 for m in self.models}

    def probs(self, t, model=None):
        k = self.prow.get(t)
        return None if k is None else self.panel.model(model or self.model)[k]

    def call_row(self, t, model=None):
        k = self.prow.get(t)
        return None if k is None else self.calls[model or self.model][k]

    def track_record(self, t, window=60):
        """Realized quality of the model's 'up' calls in the window before t."""
        rows = sorted(r for r in self.prow if r < t)[-window:]
        if not rows:
            return None
        hits = downs = n_calls = 0
        call_ret, all_ret, n_valid, up_all, down_all = [], [], 0, 0, 0
        lo, hi = self.label_thresholds
        for r in rows:
            fwd = self.md.close[r + 1] / self.md.close[r] - 1
            ok = np.isfinite(fwd)
            c = self.call_row(r) & ok
            n_calls += c.sum()
            hits += (fwd[c] >= hi).sum()
            downs += (fwd[c] < lo).sum()
            n_valid += ok.sum()
            up_all += (fwd[ok] >= hi).sum()
            down_all += (fwd[ok] < lo).sum()
            if c.any():
                call_ret.append(np.mean(fwd[c]))
            all_ret.append(np.mean(fwd[ok]))
        if n_calls == 0:
            return {'days': len(rows), 'calls': 0}
        prec, down = hits / n_calls, downs / n_calls
        base, base_down = up_all / max(n_valid, 1), down_all / max(n_valid, 1)
        return {'days': len(rows), 'calls': int(n_calls), 'calls_per_day': _r(n_calls / len(rows), 2),
                'share_of_calls_up': _r(prec, 3), 'share_of_calls_down': _r(down, 3),
                'net_lift_pp': _r(((prec - down) - (base - base_down)) * 100, 2),
                'mean_next_day_return_of_calls_pct': _r(np.mean(call_ret) * 100, 3) if call_ret else None,
                'mean_next_day_return_all_stocks_pct': _r(np.mean(all_ret) * 100, 3)}

    label_thresholds = (-0.004, 0.005)


@dataclass
class Context:
    """The current decision shared by the tools."""
    t: int = 0
    day_k: int = 0
    held: np.ndarray = None
    equity: float = 0.0
    initial_capital: float = 10_000.0
    peak_equity: float = 0.0
    equity_history: list = field(default_factory=list)
    entry: dict = field(default_factory=dict)
    tool_log: list = field(default_factory=list)


def make_tools(store, anon, ctx, costs=None, max_positions=None, max_weight=0.25):
    """LangChain tools of every role."""
    from langchain_core.tools import StructuredTool

    costs = costs or CostModel()
    max_positions = max_positions or config.DIRECTION_TOP_K
    N = store.N

    def ids_to_idx(stock_ids, limit=15):
        out, bad = [], []
        for sid in (stock_ids or [])[:limit]:
            i = anon.index(sid)
            (out if i is not None else bad).append(i if i is not None else sid)
        return out, bad

    def log(name, args):
        ctx.tool_log.append(name)

    def market_overview() -> str:
        """Equal-weight market index of the stock universe: returns over 1/5/20/60/120 days, distance from its
        50- and 200-day averages, drawdown from its peak, 20-day annualized volatility and its percentile vs the past year."""
        log('market_overview', {})
        t = ctx.t
        return json.dumps({'return_pct': {f'{k}d': _r(store.m_mom[k][t] * 100, 2) for k in (1, 5, 20, 60, 120)},
                           'distance_from_50d_avg_pct': _r(store.m_sma50[t] * 100, 2),
                           'distance_from_200d_avg_pct': _r(store.m_sma200[t] * 100, 2),
                           'drawdown_from_peak_pct': _r(store.m_dd[t] * 100, 2),
                           'volatility_20d_annualized_pct': _r(store.m_vol20[t] * 100, 1),
                           'volatility_percentile_vs_past_year': _r(store.m_vol_pct[t], 2)})

    def market_breadth() -> str:
        """Breadth of the universe today: share of stocks above their 50/200-day average, share that rose today,
        share at a new 52-week high / low."""
        log('market_breadth', {})
        t = ctx.t
        ok = np.isfinite(store.ret[t])
        return json.dumps({'share_above_50d_avg': _r(np.nanmean(store.sma50[t] > 0), 3),
                           'share_above_200d_avg': _r(np.nanmean(store.sma200[t] > 0), 3),
                           'share_up_today': _r(np.mean(store.ret[t][ok] > 0), 3),
                           'share_new_52w_high': _r(np.mean(store.hi52[t]), 3),
                           'share_new_52w_low': _r(np.mean(store.lo52[t]), 3)})

    def large_cap_index_trend() -> str:
        """A large-cap stock index (relative numbers only): returns over 5/20/60 days and distance from its 200-day average."""
        log('large_cap_index_trend', {})
        if store.bench is None:
            return json.dumps({'error': 'not available'})
        t = ctx.t
        return json.dumps({'return_pct': {f'{k}d': _r(store.bench['mom'][k][t] * 100, 2) for k in (5, 20, 60)},
                           'distance_from_200d_avg_pct': _r(store.bench['sma200'][t] * 100, 2)})

    def sector_overview() -> str:
        """Per sector: number of stocks, average 20- and 60-day return and share of stocks above their 50-day average."""
        log('sector_overview', {})
        t = ctx.t
        out = {}
        sec = np.array(store.sectors)
        for s in sorted(set(store.sectors)):
            m = sec == s
            out[s] = {'stocks': int(m.sum()), 'avg_return_20d_pct': _r(np.nanmean(store.mom[20][t][m]) * 100, 2),
                      'avg_return_60d_pct': _r(np.nanmean(store.mom[60][t][m]) * 100, 2),
                      'share_above_50d_avg': _r(np.nanmean(store.sma50[t][m] > 0), 2)}
        return json.dumps(out)

    def model_candidates(top_n: int = 15) -> str:
        """Today's stocks with the highest P(up) of the GNN direction model: P(up), P(down), within-day rank
        percentile, and whether it is an 'up' call (P(up) above the model's calibrated threshold, at most 5 per day)."""
        log('model_candidates', {'top_n': top_n})
        p, calls = store.probs(ctx.t), store.call_row(ctx.t)
        if p is None:
            return json.dumps({'error': 'no prediction today'})
        top_n = int(max(1, min(int(top_n), 30)))
        order = np.argsort(-np.nan_to_num(p[:, 2], nan=-1))[:top_n]
        pct = pd.Series(p[:, 2]).rank(pct=True).to_numpy()
        return json.dumps({'up_calls_today': int(calls.sum()),
                           'candidates': [{'id': anon.id(i), 'p_up': _r(p[i, 2], 3), 'p_down': _r(p[i, 0], 3),
                                           'rank_pct': _r(pct[i], 3), 'is_up_call': bool(calls[i]), 'sector': store.sectors[i]}
                                          for i in order]})

    def model_track_record(window: int = 60) -> str:
        """How the model's past 'up' calls turned out over the last `window` days (only finished days): share that
        went up / down, net lift in percentage points (0 = no skill) and the mean next-day return of the calls vs all stocks."""
        log('model_track_record', {'window': window})
        return json.dumps(store.track_record(ctx.t, int(max(10, min(int(window), 250)))) or {'error': 'no history'})

    def model_consensus(stock_ids: list[str]) -> str:
        """For the given stock ids: how many of the OTHER direction models also make an 'up' call today, and their average P(up)."""
        log('model_consensus', {'stock_ids': stock_ids})
        idx, bad = ids_to_idx(stock_ids)
        others = store.models[1:]
        out = {}
        for i in idx:
            votes = [bool(store.call_row(ctx.t, m)[i]) for m in others if store.call_row(ctx.t, m) is not None]
            pu = [store.probs(ctx.t, m)[i, 2] for m in others if store.probs(ctx.t, m) is not None]
            out[anon.id(i)] = {'other_models_up_calls': int(sum(votes)), 'other_models': len(votes),
                               'avg_p_up_other_models': _r(np.mean(pu), 3) if pu else None}
        return json.dumps({'consensus': out, 'unknown_ids': bad})

    def stock_technicals(stock_ids: list[str]) -> str:
        """Technical profile of the given stock ids: returns over 5/20/60/120 days, RSI(14), distance from the 50/200-day
        average, drawdown from the 52-week high, 20-day volatility, 60-day beta to the market, liquidity percentile, sector."""
        log('stock_technicals', {'stock_ids': stock_ids})
        idx, bad = ids_to_idx(stock_ids)
        t = ctx.t
        out = {anon.id(i): {'return_pct': {f'{k}d': _r(store.mom[k][t, i] * 100, 2) for k in (5, 20, 60, 120)},
                            'rsi14': _r(store.rsi14[t, i], 1), 'dist_50d_avg_pct': _r(store.sma50[t, i] * 100, 2),
                            'dist_200d_avg_pct': _r(store.sma200[t, i] * 100, 2),
                            'drawdown_from_52w_high_pct': _r(store.dd52[t, i] * 100, 2),
                            'volatility_20d_pct': _r(store.vol20[t, i] * 100, 1), 'beta_60d': _r(store.beta60[t, i], 2),
                            'liquidity_pct': _r(store.liq_pct[t, i], 2), 'sector': store.sectors[i]} for i in idx}
        return json.dumps({'stocks': out, 'unknown_ids': bad})

    def correlation_matrix(stock_ids: list[str]) -> str:
        """Pairwise 60-day correlation of the daily returns of the given stock ids (to avoid buying the same bet twice)."""
        log('correlation_matrix', {'stock_ids': stock_ids})
        idx, bad = ids_to_idx(stock_ids, limit=10)
        t = ctx.t
        r = store.ret[max(1, t - 59): t + 1][:, idx]
        c = pd.DataFrame(r).corr().to_numpy() if len(idx) > 1 else np.ones((len(idx), len(idx)))
        ids = [anon.id(i) for i in idx]
        pairs = {f"{ids[a]}-{ids[b]}": _r(c[a, b], 2) for a in range(len(ids)) for b in range(a + 1, len(ids))}
        return json.dumps({'correlations': pairs, 'unknown_ids': bad})

    def portfolio_status() -> str:
        """Current portfolio: holdings (id, weight, return since entry, days held), cash share, equity vs the initial
        capital, drawdown of the portfolio from its peak and its return over the last 20 days."""
        log('portfolio_status', {})
        t = ctx.t
        held = ctx.held if ctx.held is not None else np.zeros(N)
        pos = []
        for i in np.where(held > 1e-9)[0]:
            t0, px0 = ctx.entry.get(int(i), (t, store.md.close[t, i]))
            pos.append({'id': anon.id(i), 'weight': _r(held[i], 3), 'return_since_entry_pct': _r((store.md.close[t, i] / px0 - 1) * 100, 2),
                        'trading_days_held': int(t - t0)})
        past = [e for tt, e in ctx.equity_history if tt <= t - 20]
        r20 = (ctx.equity / past[-1] - 1) if past else None
        return json.dumps({'positions': pos, 'cash_share': _r(1 - held.sum(), 3),
                           'equity_vs_initial': _r(ctx.equity / ctx.initial_capital, 3),
                           'drawdown_from_peak_pct': _r((ctx.equity / max(ctx.peak_equity, 1e-9) - 1) * 100, 2),
                           'return_last_20d_pct': _r(r20 * 100, 2) if r20 is not None else None,
                           'limits': {'max_positions': max_positions, 'max_weight_per_stock': max_weight}})

    def position_risk(stock_ids: list[str]) -> str:
        """Risk of the given stock ids from the past year of daily returns: 1-day 95% value at risk, worst 1-day loss,
        20-day volatility and beta."""
        log('position_risk', {'stock_ids': stock_ids})
        idx, bad = ids_to_idx(stock_ids)
        t = ctx.t
        out = {anon.id(i): {'var95_1d_pct': _r(store.var95[t, i] * 100, 2), 'worst_1d_loss_1y_pct': _r(store.worst1y[t, i] * 100, 2),
                            'volatility_20d_pct': _r(store.vol20[t, i] * 100, 1), 'beta_60d': _r(store.beta60[t, i], 2)}
               for i in idx}
        return json.dumps({'risk': out, 'unknown_ids': bad})

    def estimate_costs(weights: dict[str, float]) -> str:
        """Estimated trading cost (commission + slippage) of moving from the current holdings to the given target
        weights {stock_id: weight}; also the turnover."""
        log('estimate_costs', {'weights': weights})
        w = np.zeros(N)
        for sid, v in (weights or {}).items():
            i = anon.index(sid)
            if i is not None:
                w[i] = max(0.0, float(v))
        held = ctx.held if ctx.held is not None else np.zeros(N)
        trade = (w - held) * ctx.equity
        cost = costs.cost(trade, store.md.close_split_adj[ctx.t]).sum()
        return json.dumps({'turnover': _r(np.abs(w - held).sum(), 3), 'cost_pct_of_portfolio': _r(cost / max(ctx.equity, 1e-9) * 100, 3)})

    T = StructuredTool.from_function
    market = [T(f) for f in (market_overview, market_breadth, large_cap_index_trend, sector_overview)]
    signal = [T(f) for f in (model_candidates, model_track_record, model_consensus, stock_technicals, correlation_matrix)]
    pm = [T(f) for f in (portfolio_status, model_candidates, stock_technicals, correlation_matrix, estimate_costs)]
    risk = [T(f) for f in (portfolio_status, position_risk, correlation_matrix, estimate_costs, market_overview)]
    return {'market': market, 'signal': signal, 'pm': pm, 'risk': risk}
