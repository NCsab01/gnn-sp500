"""agent_01 on the S&P 500 history, 2005-2026."""
from dataclasses import replace
from itertools import product
import numpy as np
import pandas as pd
from gnn_pipeline import pit, config
from gnn_pipeline import evaluation as EV
from gnn_pipeline.backtest import MarketView, CostModel, simulate, performance_metrics, bootstrap_ci, benchmark_returns, \
    deflated_sharpe
from gnn_pipeline.metrics import up_precision_at_coverage
from agents import AgentPolicy

CONTESTANTS = {m: f'{m}_direction_fv2_pit' for m in ['FastGraphSAGE', 'FastGCN', 'FastGAT', 'RTGCN', 'HybridLSTMGNN',
                                                    'DiffGraphTransformer', 'FinanceCost']}
CONTESTANTS.update({e: f'{e}_direction_fv2_pit' for e in ['ens_mean', 'ens_ic_weighted', 'ens_majority', 'ens_stack_logreg',
                                                          'ens_stack_gbdt', 'ens_stack_mlp', 'ens_moe']})
GRID = {'stop_loss': [None, 0.05], 'regime_filter': [False, True], 'regime_window': [200],
        'vol_target': [None, 0.15, 0.20, 0.25], 'vol_window': [60], 'dd_breaker': [None, -0.15]}
COSTS = CostModel(initial_capital=10_000, slippage_bps=5.0)
EX = 'next_open'
pool = pit.Pool(verbose=False)
preds = {k: pit.PITPredictions(f'predictions/{v}_predictions.parquet') for k, v in CONTESTANTS.items()}
dfs = {k: pd.read_parquet(f'predictions/{v}_predictions.parquet', columns=['fold', 'date', 'symbol', 'split', 'prob_down',
                                                                            'prob_neutral', 'prob_up', 'true_class'])
       for k, v in CONTESTANTS.items()}
syms = sorted(set().union(*[set(p.symbols) for p in preds.values()]) & set(pool.wide['Close'].columns))
first = min(dfs['FastGraphSAGE'].date)
md = pit.market_data(pool, syms, pd.Timestamp(first) - pd.Timedelta(days=400), pool.dates[-1])
mv = MarketView(md, syms)
mv.sectors = None
si = {s: i for i, s in enumerate(syms)}


def fold_grid(df, y, split, year_only=False):
    g = df[(df.fold == y) & (df.split == split)]
    if year_only:
        g = g[g.date.str.startswith(str(y))]
    d = np.array(sorted(g.date.unique()))
    di = {x: i for i, x in enumerate(d)}
    p = np.full((len(d), len(syms), 3), np.nan, dtype=np.float32)
    lab = np.full((len(d), len(syms)), -1)
    r, c = g.date.map(di).to_numpy(), g.symbol.map(si).to_numpy()
    ok = ~pd.isna(c)
    r, c = r[ok], c[ok].astype(int)
    p[r, c] = g[['prob_down', 'prob_neutral', 'prob_up']].to_numpy()[ok]
    lab[r, c] = g['true_class'].to_numpy()[ok]
    return d, p, lab


rows, chosen, daily = [], [], {}
for reb in ('weekly', 'monthly'):
    out = []
    for y in sorted(dfs['FastGraphSAGE'].fold.unique()):
        y = int(y)
        nl = {}
        for k, df in dfs.items():
            d, p, lab = fold_grid(df, y, 'calib')
            nl[k] = up_precision_at_coverage(p[..., 2], lab, config.UP_COVERAGE, config.UP_MAX_PER_DAY)['up_net_lift']
        best_k = max(nl, key=nl.get)
        dc, pc, _ = fold_grid(dfs[best_k], y, 'calib')
        tau = EV.coverage_threshold(pc[..., 2], config.UP_COVERAGE, config.UP_MAX_PER_DAY)
        hard_c = EV.up_calls(pc[..., 2], tau, config.UP_MAX_PER_DAY)
        base = EV.direction_params(EX, rebalance=reb)
        best_p, best_s = base, -np.inf
        keys = list(GRID)
        for vals in product(*(GRID[k] for k in keys)):
            prm = replace(base, **dict(zip(keys, vals)))
            r = simulate(pc, dc, mv, prm, COSTS, hard=hard_c)
            s = r.metrics['calmar'] if r.metrics['max_drawdown'] < 0 else r.metrics['cagr']
            if s > best_s:
                best_p, best_s = prm, s
        dt, pt, _ = fold_grid(dfs[best_k], y, 'test', year_only=True)
        hard_t = EV.up_calls(pt[..., 2], tau, config.UP_MAX_PER_DAY)
        agent = AgentPolicy(syms, keep_logs=False)
        res = simulate(pt, dt, mv, best_p, COSTS, hard=hard_t, policy=agent)
        if y == 2010:
            plain = simulate(pt, dt, mv, best_p, COSTS, hard=hard_t)
            assert np.allclose(res.daily['equity'], plain.daily['equity']), "agent differs from the engine"
        out.append(res.daily.assign(year=y))
        chosen.append({'rebalance': reb, 'year': y, 'predictor': best_k, 'calib net lift': nl[best_k],
                       **{k: getattr(best_p, k) for k in keys if k not in ('regime_window', 'vol_window')}, 'calib Calmar': best_s})
        print(reb, y, best_k, {k: getattr(best_p, k) for k in ('stop_loss', 'regime_filter', 'vol_target', 'dd_breaker')}, flush=True)
    d = pd.concat(out, ignore_index=True)
    daily[reb] = d
    x = d['net_ret'].to_numpy()
    m = performance_metrics(x)
    ci = bootstrap_ci(x, n_boot=1000)
    ref = preds['FastGraphSAGE']
    md_ref = pit.backtest_market_data(pool, ref)
    ew = pit.member_equal_weight(md_ref, ref, EX)
    pos = {dd: i for i, dd in enumerate(ref.dates)}
    e = np.array([ew[pos[dd]] if dd in pos and pos[dd] < len(ew) else 0.0 for dd in d['date']])
    a = x - e
    rows.append({'': f'agent_01 point-in-time ({reb})', 'CAGR': m['cagr'], 'Sharpe': m['sharpe'],
                 'Sharpe CI': f"[{ci['sharpe_ci'][0]:+.2f},{ci['sharpe_ci'][1]:+.2f}]", 'Max DD': m['max_drawdown'],
                 'vol': m['volatility'], 'invested': d['invested'].mean(), 't vs EW': a.mean() / a.std() * np.sqrt(len(a)),
                 'DSR (14 predictors x 32 configs)': deflated_sharpe(x, 14 * 32)})
    s = pd.Series(x, index=pd.to_datetime(d['date']))
    daily[reb + '_yearly'] = (1 + s).groupby(s.index.year).prod() - 1
mvb = MarketView(md, syms)
b = benchmark_returns(mvb, daily['weekly']['date'].to_numpy(), EX)
for k in ('SPY buy & hold',):
    m = performance_metrics(np.nan_to_num(b[k]))
    rows.append({'': k, 'CAGR': m['cagr'], 'Sharpe': m['sharpe'], 'Max DD': m['max_drawdown'], 'vol': m['volatility']})
T = pd.DataFrame(rows)
T.to_csv('backtest_results/agent01_pit_results_fv2.csv', index=False)
C = pd.DataFrame(chosen)
C.to_csv('backtest_results/agent01_pit_choices_fv2.csv', index=False)
pd.DataFrame({k: v for k, v in daily.items() if k.endswith('_yearly')}).T.to_csv('backtest_results/agent01_pit_yearly_fv2.csv')
pd.set_option('display.width', 250)
print(T.round(3).to_string(index=False))
print(C.groupby('rebalance').predictor.value_counts().to_string())
print(C.groupby('rebalance')[['regime_filter', 'stop_loss', 'vol_target', 'dd_breaker']].agg(lambda s: s.astype(str).value_counts().to_dict()).to_string())
