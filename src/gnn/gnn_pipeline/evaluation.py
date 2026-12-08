"""Backtest protocol."""
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config
from .backtest import (MarketView, StrategyParams, CostModel, DEFAULT_GRID, simulate, grid_search, benchmark_returns,
                       performance_metrics, bootstrap_ci, bootstrap_indices, probabilistic_sharpe, deflated_sharpe,
                       TRADING_DAYS)


@dataclass
class EvalSettings:
    selection_splits: tuple = ('calib',)
    objective: str = 'sharpe'
    executions: tuple = ('moc', 'next_open')
    grid: dict = field(default_factory=lambda: dict(DEFAULT_GRID))
    costs: CostModel = field(default_factory=CostModel)
    base: StrategyParams = field(default_factory=StrategyParams)
    n_boot: int = 2000


def _sim(panel, name, days, mv, params, costs):
    return simulate(panel.model(name)[days], panel.dates[days], mv, params, costs, name=name, hard=panel.classes(name)[days])


def select_params(panel, mv, name, settings, execution):
    days = panel.days(*settings.selection_splits)
    base = StrategyParams(**{**asdict(settings.base), 'execution': execution})
    return grid_search(panel.model(name)[days], panel.dates[days], mv, settings.grid, base, settings.costs,
                       settings.objective, hard=panel.classes(name)[days])


def evaluate(panel, md, names, settings=None, verbose=True):
    """Leaderboard, results and benchmarks of the contestants."""
    settings = settings or EvalSettings()
    mv = MarketView(md, panel.symbols)
    test = panel.days('test')
    results, tables, chosen_rows, rows = {}, {}, [], []
    for ex in settings.executions:
        for name in names:
            best, table = select_params(panel, mv, name, settings, ex)
            tables[(name, ex)] = table
            res = _sim(panel, name, test, mv, best, settings.costs)
            results[(name, ex)] = res
            chosen_rows.append({'contestant': name, 'execution': ex,
                                **{k: getattr(best, k) for k in settings.grid},
                                'selection sharpe': table.iloc[0]['sharpe']})
            if verbose:
                print(f"   {name:24s} {ex:9s} chosen on {'+'.join(settings.selection_splits)}: "
                      f"{ {k: getattr(best, k) for k in settings.grid} } -> test Sharpe {res.metrics['sharpe']:+.2f}")

    n_configs = len(next(iter(tables.values())))
    bench = {}
    for ex in settings.executions:
        for label, r in benchmark_returns(mv, panel.dates[test], ex).items():
            bench[(label, ex)] = r
            rows.append(_row(label, ex, r, settings, kind='benchmark'))
        n_total = n_configs * len(names)
        for name in names:
            res = results[(name, ex)]
            r = res.daily['net_ret'].to_numpy()
            row = _row(name, ex, r, settings, kind='model', metrics=res.metrics)
            row['DSR (own grid)'] = deflated_sharpe(r, n_configs)
            row['DSR (all contestants)'] = deflated_sharpe(r, n_total)
            u = bench[('Equal-weight universe', ex)]
            n = min(len(r), len(u))
            active = r[:n] - u[:n]
            row['IR vs equal-weight'] = float(active.mean() / active.std(ddof=1) * np.sqrt(TRADING_DAYS)) if active.std() > 0 else 0.0
            row['PSR (beats equal-weight)'] = probabilistic_sharpe(active)
            rows.append(row)
    board = pd.DataFrame(rows).sort_values(['execution', 'Sharpe'], ascending=[True, False]).reset_index(drop=True)
    return {'leaderboard': board, 'results': results, 'chosen': pd.DataFrame(chosen_rows), 'selection_tables': tables,
            'benchmarks': bench, 'n_configs': n_configs}


def _row(label, ex, r, settings, kind, metrics=None):
    m = metrics or performance_metrics(r)
    ci = bootstrap_ci(r, n_boot=settings.n_boot)
    row = {'contestant': label, 'execution': ex, 'kind': kind, 'CAGR': m['cagr'], 'Total return': m['total_return'],
           'Sharpe': m['sharpe'], 'Sharpe 95% CI': f"[{ci['sharpe_ci'][0]:+.2f}, {ci['sharpe_ci'][1]:+.2f}]",
           'Sortino': m['sortino'], 'Max drawdown': m['max_drawdown'], 'Calmar': m['calmar'], 'Volatility': m['volatility'],
           'PSR (SR>0)': probabilistic_sharpe(r), 'Days': m['days']}
    for k in ('avg_turnover', 'cost_drag_per_year', 'exposure', 'avg_positions', 'overnight_cagr', 'intraday_cagr'):
        if metrics and k in metrics:
            row[k] = metrics[k]
    return row


def sensitivity(panel, md, name, settings=None, split='test', execution='moc'):
    """Results of the whole grid, only for robustness."""
    settings = settings or EvalSettings()
    mv = MarketView(md, panel.symbols)
    days = panel.days(split)
    base = StrategyParams(**{**asdict(settings.base), 'execution': execution})
    _, table = grid_search(panel.model(name)[days], panel.dates[days], mv, settings.grid, base, settings.costs,
                           settings.objective, hard=panel.classes(name)[days])
    return table


def walk_forward_vs_static(static_panel, wf_panel, md, name, chosen_params, settings=None):
    """Walk-forward and static series on the same days."""
    settings = settings or EvalSettings()
    mv = MarketView(md, wf_panel.symbols)
    wf_days = wf_panel.days('test')
    order = np.argsort(wf_panel.dates[wf_days])
    wf_days = wf_days[order]
    dates = wf_panel.dates[wf_days]
    res_wf = simulate(wf_panel.model(name)[wf_days], dates, mv, chosen_params, settings.costs, name=f"{name} walk-forward",
                      hard=wf_panel.classes(name)[wf_days])
    pos = {d: i for i, d in enumerate(static_panel.dates)}
    st_days = np.array([pos[d] for d in dates if d in pos])
    res_st = simulate(static_panel.model(name)[st_days], static_panel.dates[st_days], MarketView(md, static_panel.symbols),
                      chosen_params, settings.costs, name=f"{name} static", hard=static_panel.classes(name)[st_days])
    return res_wf, res_st


def yearly_returns(result):
    d = result.daily.assign(year=pd.to_datetime(result.daily['date']).dt.year)
    return d.groupby('year')['net_ret'].apply(lambda r: float(np.prod(1 + r) - 1))


ZERO_COST = CostModel(per_share=0.0, min_per_order=0.0, max_pct_of_trade=0.0, slippage_bps=0.0)


def _params_from_chosen(chosen, name, execution, grid_keys):
    row = chosen[(chosen['contestant'] == name) & (chosen['execution'] == execution)].iloc[0]
    kw = {k: (None if pd.isna(row[k]) else row[k]) for k in grid_keys}
    kw['top_k'] = int(kw['top_k'])
    if kw.get('require_class') is not None:
        kw['require_class'] = int(kw['require_class'])
    kw['regime_filter'] = bool(kw['regime_filter'])
    return StrategyParams(execution=execution, **kw)


def sensitivity_variants(capital=10_000, big_capital=100_000):
    """Variants of the sensitivity analysis."""
    small, big = CostModel(initial_capital=capital), CostModel(initial_capital=big_capital)
    return [
        ('main: calib-chosen, $10k', 'chosen', small),
        ('calib-chosen, $100k', 'chosen', big),
        ('calib-chosen, zero cost (gross)', 'chosen', ZERO_COST),
        ('chosen on val+calib, $10k', 'val+calib', small),
        ('naive Top-20, $10k', dict(top_k=20), small),
        ('naive Top-20, $100k', dict(top_k=20), big),
        ('naive Top-20 + buffer 40, $10k', dict(top_k=20, hold_buffer=40), small),
        ('naive Top-20 + buffer 40, $100k', dict(top_k=20, hold_buffer=40), big),
        ('naive Top-5 + buffer 10, $100k', dict(top_k=5, hold_buffer=10), big),
    ]


def _summary(res, u):
    r = res.daily['net_ret'].to_numpy()
    n = min(len(r), len(u))
    active = r[:n] - u[:n]
    m = res.metrics
    return {'CAGR': m['cagr'], 'Sharpe': m['sharpe'], 'Max drawdown': m['max_drawdown'],
            'IR vs EW': float(active.mean() / active.std(ddof=1) * np.sqrt(TRADING_DAYS)) if active.std() > 0 else 0.0,
            'PSR beats EW': probabilistic_sharpe(active) if active.std() > 0 else np.nan,
            'turnover': m['avg_turnover'], 'cost/yr': m['cost_drag_per_year']}


def sensitivity_suite(panel, md, names, chosen, settings=None, variants=None, verbose=True):
    """Sensitivity table on the test block."""
    settings = settings or EvalSettings()
    variants = variants or sensitivity_variants()
    mv = MarketView(md, panel.symbols)
    test = panel.days('test')
    rows = []
    for ex in settings.executions:
        u = benchmark_returns(mv, panel.dates[test], ex)['Equal-weight universe']
        for label, rule, costs in variants:
            for name in names:
                if rule == 'chosen':
                    p = _params_from_chosen(chosen, name, ex, list(settings.grid))
                elif rule == 'val+calib':
                    s2 = EvalSettings(**{**settings.__dict__, 'selection_splits': ('val', 'calib')})
                    p, _ = select_params(panel, mv, name, s2, ex)
                else:
                    p = StrategyParams(execution=ex, **rule)
                res = _sim(panel, name, test, mv, p, costs)
                rows.append({'variant': label, 'execution': ex, 'contestant': name, **_summary(res, u)})
            if verbose:
                print(f"   {ex:9s} {label}")
        for label, r in benchmark_returns(mv, panel.dates[test], ex).items():
            m = performance_metrics(r)
            rows.append({'variant': 'benchmark', 'execution': ex, 'contestant': label, 'CAGR': m['cagr'],
                         'Sharpe': m['sharpe'], 'Max drawdown': m['max_drawdown']})
    return pd.DataFrame(rows)


def walk_forward_sensitivity(static_panel, wf_panel, md, names, variants=None, executions=('moc', 'next_open')):
    """Rule-based strategies on the walk-forward series."""
    variants = variants or [v for v in sensitivity_variants() if isinstance(v[1], dict)]
    rows = []
    wf_days = wf_panel.days('test')
    wf_days = wf_days[np.argsort(wf_panel.dates[wf_days])]
    dates = wf_panel.dates[wf_days]
    pos = {d: i for i, d in enumerate(static_panel.dates)}
    st_days = np.array([pos[d] for d in dates])
    mv = MarketView(md, wf_panel.symbols)
    for ex in executions:
        u = benchmark_returns(mv, dates, ex)['Equal-weight universe']
        for label, rule, costs in variants:
            p = StrategyParams(execution=ex, **rule)
            for name in names:
                r_wf = simulate(wf_panel.model(name)[wf_days], dates, mv, p, costs, hard=wf_panel.classes(name)[wf_days])
                r_st = simulate(static_panel.model(name)[st_days], dates, mv, p, costs, hard=static_panel.classes(name)[st_days])
                for kind, res in (('static', r_st), ('walk-forward', r_wf)):
                    rows.append({'variant': label, 'execution': ex, 'contestant': name, 'model': kind, **_summary(res, u)})
    return pd.DataFrame(rows)


def _daily_ic(scores, fwd):
    """Daily Spearman correlation of score and next-day return."""
    out = np.full(len(scores), np.nan)
    for i, (s, r) in enumerate(zip(scores, fwd)):
        ok = np.isfinite(s) & np.isfinite(r)
        if ok.sum() > 2 and np.std(s[ok]) > 0 and np.std(r[ok]) > 0:
            out[i] = spearmanr(s[ok], r[ok]).correlation
    return out


def compare_training_windows(panels, md, names, variants=None, executions=('moc', 'next_open')):
    """Compares models trained on different windows on common days."""
    variants = variants or [v for v in sensitivity_variants() if isinstance(v[1], dict)]
    symbols = next(iter(panels.values())).symbols
    for label, p in panels.items():
        if p.symbols != symbols:
            raise ValueError(f"'{label}' has a different stock universe: the panels cannot be compared")
    pos = {}
    for label, p in panels.items():
        t = p.days('test')
        pos[label] = dict(zip(p.dates[t], t))
    dates = np.array(sorted(set.intersection(*(set(d) for d in pos.values()))))
    idx = {label: np.array([pos[label][d] for d in dates]) for label in panels}
    years = pd.DatetimeIndex(pd.to_datetime(dates)).year

    sig_rows, year_rows = [], []
    for name in names:
        for label, p in panels.items():
            s, i = p.scores(name)[idx[label]], idx[label]
            ic = _daily_ic(s, p.fwd[i])
            ok = np.isfinite(ic)
            by_year = pd.Series(ic[ok]).groupby(years[ok]).mean()
            sig_rows.append({'model': name, 'window': label, 'rank IC': ic[ok].mean(),
                             'rank IC t': ic[ok].mean() / (ic[ok].std(ddof=1) / np.sqrt(ok.sum())),
                             'positive years': f"{int((by_year > 0).sum())}/{len(by_year)}", 'days': int(ok.sum())})
            year_rows += [{'model': name, 'window': label, 'year': y, 'rank IC': v} for y, v in by_year.items()]

    mv = MarketView(md, symbols)
    rows = []
    for ex in executions:
        u = benchmark_returns(mv, dates, ex)['Equal-weight universe']
        for vlabel, rule, costs in variants:
            p = StrategyParams(execution=ex, **rule)
            for name in names:
                for label, panel in panels.items():
                    i = idx[label]
                    res = simulate(panel.model(name)[i], dates, mv, p, costs, hard=panel.classes(name)[i])
                    rows.append({'variant': vlabel, 'execution': ex, 'contestant': name, 'window': label, **_summary(res, u)})
    return pd.DataFrame(sig_rows), pd.DataFrame(year_rows), pd.DataFrame(rows)


def coverage_threshold(p_up, coverage, max_per_day=None):
    """Threshold of P(up) that gives the requested share of 'up' calls."""
    from .metrics import capped_top_mask
    p = np.asarray(p_up, dtype=float)
    if max_per_day is None:
        q = p[np.isfinite(p)]
        return float(np.quantile(q, 1.0 - coverage))
    n = max(1, int(round(coverage * np.isfinite(p).sum())))
    return float(p[capped_top_mask(p, n, max_per_day)].min())


def up_calls(p_up, tau, max_per_day=None):
    """Class decisions: 2 for an 'up' call, otherwise 1."""
    p = np.nan_to_num(np.asarray(p_up, dtype=float), nan=-np.inf)
    call = p >= tau
    if max_per_day is not None:
        call &= np.argsort(np.argsort(-p, axis=-1, kind='stable'), axis=-1, kind='stable') < max_per_day
    return np.where(call, 2, 1)


def direction_params(execution, top_k=None, rebalance='daily', allocation='per_slot'):
    """Parameters of the fixed direction strategy."""
    return StrategyParams(top_k=top_k or config.DIRECTION_TOP_K, score='prob_up', require_class=2,
                          allocation=allocation, execution=execution, rebalance=rebalance)


def call_stats(p_up, labels, tau, n_boot=1000, seed=0, max_per_day=None):
    """Precision and lift of the 'up' calls with a bootstrap interval."""
    p_up, labels = np.asarray(p_up, dtype=float), np.asarray(labels)
    valid = labels >= 0
    calls = valid & (up_calls(p_up, tau, max_per_day) == 2)
    hits = calls & (labels == 2)
    n_calls, n_valid = calls.sum(), valid.sum()
    base = float((labels[valid] == 2).mean()) if n_valid else np.nan
    base_down = float((labels[valid] == 0).mean()) if n_valid else np.nan
    precision = float(hits.sum() / n_calls) if n_calls else np.nan
    down = float((calls & (labels == 0)).sum() / n_calls) if n_calls else np.nan
    out = {'tau': tau, 'calls': int(n_calls), 'calls/day': float(n_calls / len(labels)) if len(labels) else 0.0,
           'coverage': float(n_calls / n_valid) if n_valid else 0.0, 'days with calls': float((calls.sum(1) > 0).mean()),
           'precision': precision, 'base rate': base, 'lift': precision - base if n_calls else np.nan,
           'down rate': down, 'net lift': (precision - down) - (base - base_down) if n_calls else np.nan}
    if n_boot and n_calls and len(labels) > 20:
        idx = bootstrap_indices(len(labels), n_boot, seed=seed)
        c_day, h_day = calls.sum(1), hits.sum(1)
        up_day, v_day = ((labels == 2) & valid).sum(1), valid.sum(1)
        d_day, dn_day = (calls & (labels == 0)).sum(1), ((labels == 0) & valid).sum(1)
        c_b, v_b = np.maximum(c_day[idx].sum(1), 1), np.maximum(v_day[idx].sum(1), 1)
        prec_b, base_b = h_day[idx].sum(1) / c_b, up_day[idx].sum(1) / v_b
        net_b = (prec_b - d_day[idx].sum(1) / c_b) - (base_b - dn_day[idx].sum(1) / v_b)
        for key, b in (('lift', prec_b - base_b), ('net lift', net_b)):
            lo, hi = np.quantile(b, [0.025, 0.975])
            out[f'{key} 95% CI'] = f"[{lo * 100:+.1f}, {hi * 100:+.1f}] pp"
            out[f'P({key} <= 0)'] = float((b <= 0).mean())
    return out


def _direction_run(probs_test, dates, mv, tau, ex, costs, top_k=None, name='strategy', max_per_day=None, rebalance='daily',
                   allocation='per_slot'):
    params = direction_params(ex, top_k, rebalance, allocation)
    return simulate(probs_test, dates, mv, params, costs, name=name, hard=up_calls(probs_test[..., 2], tau, max_per_day))


def evaluate_direction(panel, md, names, thresholds, settings=None, coverage=None, top_k=None, grid=None, verbose=True,
                       max_per_day=None, rebalance='daily'):
    """The direction experiment on the static predictions."""
    from .ensembles import Target
    settings = settings or EvalSettings()
    coverage = coverage or config.UP_COVERAGE
    grid = grid or config.COVERAGE_GRID
    labels = Target('direction', thresholds).labels(panel.fwd)
    mv = MarketView(md, panel.symbols)
    calib, test = panel.days('calib'), panel.days('test')
    results, taus, sig_rows, grid_rows, choice_rows, rows = {}, {}, [], [], [], []
    for name in names:
        p_up = panel.model(name)[..., 2]
        taus[name] = {c: coverage_threshold(p_up[calib], c, max_per_day) for c in sorted(set(grid) | {coverage})}
        tau = taus[name][coverage]
        sig_rows.append({'contestant': name, **{f'calib {k}': v for k, v in call_stats(p_up[calib], labels[calib], tau, n_boot=0,
                                                                                      max_per_day=max_per_day).items()
                                                 if k in ('precision', 'lift', 'net lift')},
                         **call_stats(p_up[test], labels[test], tau, n_boot=settings.n_boot, max_per_day=max_per_day)})
        for ex in settings.executions:
            results[(name, ex)] = _direction_run(panel.model(name)[test], panel.dates[test], mv, tau, ex, settings.costs,
                                                 top_k, name, max_per_day, rebalance)
            best_c, best_sharpe = None, -np.inf
            for c in grid:
                t_c = taus[name][c]
                st = call_stats(p_up[test], labels[test], t_c, n_boot=0, max_per_day=max_per_day)
                r_test = _direction_run(panel.model(name)[test], panel.dates[test], mv, t_c, ex, settings.costs, top_k,
                                        max_per_day=max_per_day, rebalance=rebalance)
                r_cal = _direction_run(panel.model(name)[calib], panel.dates[calib], mv, t_c, ex, settings.costs, top_k,
                                       max_per_day=max_per_day, rebalance=rebalance)
                grid_rows.append({'contestant': name, 'execution': ex, 'coverage (calib)': c, 'test coverage': st['coverage'],
                                  'calls/day': st['calls/day'], 'precision': st['precision'], 'lift': st['lift'],
                                  'net lift': st['net lift'],
                                  'calib Sharpe': r_cal.metrics['sharpe'], 'CAGR': r_test.metrics['cagr'],
                                  'Sharpe': r_test.metrics['sharpe'], 'Max drawdown': r_test.metrics['max_drawdown']})
                if r_cal.metrics['sharpe'] > best_sharpe:
                    best_c, best_sharpe, best_res = c, r_cal.metrics['sharpe'], r_test
            choice_rows.append({'contestant': name, 'execution': ex, 'chosen coverage (calib Sharpe)': best_c,
                                'calib Sharpe': best_sharpe, 'test CAGR': best_res.metrics['cagr'],
                                'test Sharpe': best_res.metrics['sharpe'],
                                f'fixed {coverage:.0%}: test CAGR': results[(name, ex)].metrics['cagr'],
                                f'fixed {coverage:.0%}: test Sharpe': results[(name, ex)].metrics['sharpe']})
        if verbose:
            s = sig_rows[-1]
            print(f"   {name:24s} tau {tau:.3f} | test: {s['calls/day']:.1f} calls/day, precision {s['precision']:.1%} "
                  f"vs base {s['base rate']:.1%} -> lift {s['lift'] * 100:+.1f} pp, net lift {s['net lift'] * 100:+.1f} pp "
                  f"{s.get('net lift 95% CI', '')}")

    bench = {}
    for ex in settings.executions:
        for label, r in benchmark_returns(mv, panel.dates[test], ex).items():
            bench[(label, ex)] = r
            rows.append(_row(label, ex, r, settings, kind='benchmark'))
        for name in names:
            res = results[(name, ex)]
            r = res.daily['net_ret'].to_numpy()
            row = _row(name, ex, r, settings, kind='model', metrics=res.metrics)
            row['DSR (all contestants)'] = deflated_sharpe(r, len(names))
            u = bench[('Equal-weight universe', ex)]
            n = min(len(r), len(u))
            active = r[:n] - u[:n]
            row['IR vs equal-weight'] = float(active.mean() / active.std(ddof=1) * np.sqrt(TRADING_DAYS)) if active.std() > 0 else 0.0
            row['PSR (beats equal-weight)'] = probabilistic_sharpe(active) if active.std() > 0 else np.nan
            rows.append(row)
    board = pd.DataFrame(rows).sort_values(['execution', 'Sharpe'], ascending=[True, False]).reset_index(drop=True)
    return {'leaderboard': board, 'signals': pd.DataFrame(sig_rows), 'coverage_grid': pd.DataFrame(grid_rows),
            'calib_choice': pd.DataFrame(choice_rows), 'results': results, 'benchmarks': bench, 'taus': taus}


def direction_walk_forward(static_panel, wf_panel, md, names, thresholds, settings=None, coverage=None, top_k=None,
                           max_per_day=None, rebalance='daily'):
    """Walk-forward series of the direction strategy."""
    from .ensembles import Target
    settings = settings or EvalSettings()
    coverage = coverage or config.UP_COVERAGE
    target = Target('direction', thresholds)
    mv = MarketView(md, wf_panel.symbols)
    test = wf_panel.days('test')
    test = test[np.argsort(wf_panel.dates[test], kind='stable')]
    dates = wf_panel.dates[test]
    pos = {d: i for i, d in enumerate(static_panel.dates)}
    st_days = np.array([pos[d] for d in dates])
    labels = target.labels(wf_panel.fwd[test])
    rows, results = [], {}
    for name in names:
        p_wf = wf_panel.model(name)
        hard_wf = np.ones((len(test), p_wf.shape[1]), dtype=int)
        folds = wf_panel.folds[test]
        for f in np.unique(folds):
            tau_f = coverage_threshold(p_wf[wf_panel.days('calib', fold=f)][..., 2], coverage, max_per_day)
            sel = folds == f
            hard_wf[sel] = up_calls(p_wf[test[sel]][..., 2], tau_f, max_per_day)
        p_st = static_panel.model(name)
        tau_st = coverage_threshold(p_st[static_panel.days('calib')][..., 2], coverage, max_per_day)
        hard_st = up_calls(p_st[st_days][..., 2], tau_st, max_per_day)
        for kind, probs, hard in (('static', p_st[st_days], hard_st), ('walk-forward', p_wf[test], hard_wf)):
            calls = hard == 2
            valid = labels >= 0
            n_calls = (calls & valid).sum()
            precision = ((labels == 2) & calls & valid).sum() / max(n_calls, 1)
            down = ((labels == 0) & calls & valid).sum() / max(n_calls, 1)
            base, base_down = (labels[valid] == 2).mean(), (labels[valid] == 0).mean()
            for ex in settings.executions:
                res = simulate(probs, dates, mv, direction_params(ex, top_k, rebalance), settings.costs, name=f"{name} {kind}", hard=hard)
                results[(name, ex, kind)] = res
                u = benchmark_returns(mv, dates, ex)['Equal-weight universe']
                rows.append({'contestant': name, 'model': kind, 'execution': ex, 'calls/day': n_calls / len(dates),
                             'precision': precision, 'base rate': base, 'lift': precision - base,
                             'net lift': (precision - down) - (base - base_down), **_summary(res, u)})
    return pd.DataFrame(rows), results


def rule_sharpe_screen(panel, md, names, splits=('val', 'calib'), execution='next_open', coverage=None, max_per_day=None,
                       costs=None):
    """The fixed rule simulated on the val and calib days."""
    costs = costs or CostModel(initial_capital=10_000, slippage_bps=5.0)
    coverage = coverage or config.UP_COVERAGE
    days = np.sort(panel.days(*splits))
    mv = MarketView(md, panel.symbols)
    rows = []
    for name in names:
        p = panel.model(name)[days]
        tau = coverage_threshold(p[..., 2], coverage, max_per_day)
        calls = up_calls(p[..., 2], tau, max_per_day) == 2
        res = _direction_run(p, panel.dates[days], mv, tau, execution, costs, max_per_day=max_per_day)
        fwd = panel.fwd[days]
        rows.append({'model': name, 'sharpe': res.metrics['sharpe'], 'cagr': res.metrics['cagr'],
                     'call excess return %/day': float((np.nanmean(fwd[calls]) - np.nanmean(fwd)) * 100), 'days': len(days)})
    return pd.DataFrame(rows).sort_values('sharpe', ascending=False).reset_index(drop=True)


def signal_persistence(panel, md, names, thresholds, days=None, horizons=(1, 2, 3, 4, 5), coverage=None, max_per_day=None,
                       weekday=None):
    """How long an 'up' call keeps its edge."""
    from .ensembles import Target
    import warnings
    coverage = coverage or config.UP_COVERAGE
    max_per_day = config.UP_MAX_PER_DAY if max_per_day is None else max_per_day
    target = Target('direction', thresholds)
    days = panel.days('test') if days is None else np.asarray(days)
    if weekday is not None:
        days = days[pd.DatetimeIndex(pd.to_datetime(panel.dates[days])).weekday == weekday]
    mdpos = {d: i for i, d in enumerate(md.dates.strftime('%Y-%m-%d'))}
    t = np.array([mdpos[d] for d in panel.dates[days]])
    close, T = md.close, md.close.shape[0]
    rows = []
    for name in names:
        p = panel.model(name)
        tau = coverage_threshold(p[panel.days('calib')][..., 2], coverage, max_per_day)
        calls = up_calls(p[days][..., 2], tau, max_per_day) == 2
        cum_c, cum_u = np.zeros(len(days)), np.zeros(len(days))
        for h in horizons:
            ok_t = (t + h < T)[:, None]
            with np.errstate(invalid='ignore', divide='ignore'):
                r = np.where(ok_t, close[np.minimum(t + h, T - 1)] / close[np.minimum(t + h - 1, T - 1)] - 1, np.nan)
            valid = np.isfinite(r)
            c = calls & valid
            y = target.labels(r)
            n_c = c.sum()
            up_c, dn_c = ((y == 2) & c).sum(), ((y == 0) & c).sum()
            base_up, base_dn = (y[valid] == 2).mean(), (y[valid] == 0).mean()
            with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                day_call = np.where(c.sum(1) > 0, np.where(c, r, 0).sum(1) / np.maximum(c.sum(1), 1), np.nan)
                day_all = np.nanmean(r, 1)
            ex = day_call - day_all
            ok = np.isfinite(ex)
            cum_c = cum_c + np.nan_to_num(day_call)
            cum_u = cum_u + np.nan_to_num(day_all)
            rows.append({'model': name, 'horizon': h, 'decision days': int(len(days)),
                         'net lift (that day)': ((up_c - dn_c) / max(n_c, 1)) - (base_up - base_dn),
                         'excess return of calls (that day, bp)': np.mean(ex[ok]) * 1e4,
                         't-stat': np.mean(ex[ok]) / (np.std(ex[ok], ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 2 else np.nan,
                         'cumulative excess 1..h (bp)': np.mean((cum_c - cum_u)[ok]) * 1e4})
    return pd.DataFrame(rows)
