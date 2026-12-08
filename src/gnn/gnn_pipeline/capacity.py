"""Capacity experiment with larger model variants."""
import os
import json
import time

import numpy as np
import pandas as pd
import torch

from . import config
from .metrics import up_precision_at_coverage, daily_rank_ic

VARIANTS = {
    'x0.5': {'hidden_dim': 0.5},
    'x1': {},
    'x1.5': {'hidden_dim': 1.5},
    'x2': {'hidden_dim': 2.0},
    'x1_mlp4': {'mlp_layers': 4},
}
SEEDS = (0, 1, 2)


def variant_params(base, spec):
    p = dict(base)
    for k, v in spec.items():
        if k == 'hidden_dim':
            p[k] = int(max(32, round(base[k] * v / 32) * 32))
        else:
            p[k] = v
    return p


def file_name(model_name, tag, variant, seed):
    return f"{model_name}{tag}__{variant}__s{seed}"


def count_parameters(model_name, params, data):
    from .factory import build_model_instance
    m = build_model_instance(model_name, params, data.input_dim, data.static_dim)
    return int(sum(p.numel() for p in m.parameters()))


def run(model_name, experiment, out_dir, md=None, device=None, variants=None, seeds=SEEDS, settings=None, verbose=True):
    """Trains every (variant, seed) that is not finished yet."""
    from . import trainer
    from .data import load_market_data
    from .training import get_device
    variants = variants or list(VARIANTS)
    device = device or get_device()
    settings = settings or trainer.TrainSettings(monitor=experiment.objective, tag=experiment.tag, hpo_tag=experiment.tag,
                                                 weight_averaging='none')
    md = md or load_market_data(symbols=settings.symbols, verbose=False)
    base, trial = trainer.chosen_params(model_name, settings)
    os.makedirs(out_dir, exist_ok=True)
    data = trainer.PreparedData(md, base, device)
    summaries = []
    for var in variants:
        params = variant_params(base, VARIANTS[var])
        n_par = count_parameters(model_name, params, data)
        for seed in seeds:
            name = file_name(model_name, experiment.tag, var, seed)
            path = os.path.join(out_dir, f"{name}_predictions.parquet")
            meta_path = os.path.join(out_dir, f"{name}_summary.json")
            if os.path.exists(path) and os.path.exists(meta_path):
                summaries.append(json.load(open(meta_path, encoding='utf-8')))
                if verbose:
                    print(f"   {var:8s} seed {seed}: already done")
                continue
            t0 = time.time()
            rec = {'model': model_name, 'variant': var, 'seed': seed, 'hpo_trial': trial, 'n_parameters': n_par,
                   'hidden_dim': params['hidden_dim'], 'mlp_layers': params.get('mlp_layers')}
            try:
                model, res = trainer.train_single(model_name, params, data, settings, device, seed=settings.seed + 1000 * seed)
                df = trainer.predictions_frame(model, data, name, trainer._run_id(name))
                df.to_parquet(path, index=False)
                m = trainer.split_metrics(model, data)
                rec.update({'best_epoch': res.best_epoch, 'val_score': float(res.best_score),
                            'val_net_lift_capped': m.get('val', {}).get('up_net_lift_capped'),
                            'calib_net_lift_capped': m.get('calib', {}).get('up_net_lift_capped')})
                del model
            except (torch.cuda.OutOfMemoryError, FloatingPointError) as e:
                rec['failed'] = f"{type(e).__name__}: {str(e)[:200]}"
            rec['minutes'] = round((time.time() - t0) / 60, 1)
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(rec, f, indent=2, default=str)
            summaries.append(rec)
            trainer._cleanup()
            if verbose:
                print(f"   {var:8s} seed {seed}: {n_par:,} parameters | " +
                      (f"FAILED {rec['failed']}" if 'failed' in rec else
                       f"val net lift {rec['val_net_lift_capped']:+.4f}, calib {rec['calib_net_lift_capped']:+.4f}, "
                       f"epoch {rec['best_epoch']}") + f" | {rec['minutes']} min")
    return summaries


def evaluate(model_name, experiment, out_dir, md, thresholds, costs, executions=('next_open',), rebalances=('daily', 'weekly')):
    """Net lift, rank IC and backtest results per (variant, seed)."""
    from .predictions import available_predictions, build_panel
    from .ensembles import Target
    from . import evaluation as EV
    from .backtest import MarketView
    names = sorted(n for n in available_predictions(out_dir) if n.startswith(f"{model_name}{experiment.tag}__"))
    cap = experiment.max_calls_per_day
    rows = []
    for n in names:
        _, var, s = n.split('__')
        panel = build_panel([n], pred_dir=out_dir)
        p = panel.model(n)
        lab = Target('direction', thresholds).labels(panel.fwd)
        vc, calib, test = np.sort(panel.days('val', 'calib')), panel.days('calib'), panel.days('test')
        score = lambda d: up_precision_at_coverage(p[d][..., 2], lab[d], max_per_day=cap)['up_net_lift']
        row = {'variant': var, 'seed': int(s[1:]), 'val+calib net lift': score(vc), 'calib net lift': score(calib),
               'test net lift': score(test),
               'test rank IC': daily_rank_ic(p[test][..., 2] - p[test][..., 0], panel.fwd[test])[0]}
        mv = MarketView(md, panel.symbols)
        tau = EV.coverage_threshold(p[calib][..., 2], config.UP_COVERAGE, cap)
        for ex in executions:
            for reb in rebalances:
                r = EV._direction_run(p[test], panel.dates[test], mv, tau, ex, costs, max_per_day=cap, rebalance=reb)
                row[f'test CAGR {reb} {ex}'] = r.metrics['cagr']
                row[f'test Sharpe {reb} {ex}'] = r.metrics['sharpe']
        rows.append(row)
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs, runs
    order = [v for v in VARIANTS if v in set(runs.variant)]
    agg = runs.groupby('variant').agg(['mean', 'std', 'count']).loc[order]
    agg.columns = [f"{a} ({b})" for a, b in agg.columns]
    base = runs[runs.variant == 'x1']['val+calib net lift']
    verdict = {}
    for v in order:
        x = runs[runs.variant == v]['val+calib net lift']
        if v == 'x1' or len(x) < 2 or len(base) < 2:
            verdict[v] = 'reference' if v == 'x1' else 'n/a'
            continue
        diff = x.mean() - base.mean()
        se = np.sqrt(x.var(ddof=1) / len(x) + base.var(ddof=1) / len(base))
        verdict[v] = f"{'BETTER' if diff > 2 * se else ('worse' if diff < -2 * se else 'no clear difference')} " \
                     f"(diff {diff * 100:+.2f} pp, 2 SE = {2 * se * 100:.2f} pp)"
    agg['decision (val+calib, pre-registered)'] = pd.Series(verdict)
    return runs, agg
