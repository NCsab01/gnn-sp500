"""Hyperparameter optimization with time-series cross-validation."""
import os
import gc
import json
import time
import warnings
from dataclasses import dataclass, asdict, field

import numpy as np
import optuna
import torch

from . import config
from .data import load_market_data
from .snapshots import build_snapshots, snapshot_params
from .factory import build_model_instance
from .losses import build_criterion, class_weights_from_labels
from .training import fit, get_device, GraphStore
from .search_spaces import SEARCH_SPACES

HPO_DIR = os.environ.get('GNN_HPO_DIR', os.path.join(config.GNN_DIR, 'optuna_studies'))
BEST_PARAMS_DIR = os.environ.get('GNN_BEST_PARAMS_DIR', os.path.join(config.GNN_DIR, 'Best_Hyperparameters'))


@dataclass
class HPOSettings:
    n_trials: int = 500
    n_folds: int = 3
    fold_val_days: int = 120
    epochs: int = 35
    patience: int = 5
    objective: str = 'rank_ic'
    seed: int = config.SEED
    timeout_hours: float = None
    pruner_startup_trials: int = 10
    pruner_warmup_steps: int = 4
    symbols: list = field(default=None)
    tag: str = ''
    fixed_params: dict = None
    boundaries: dict = None


class FixedParamsTrial:
    """Optuna trial proxy that returns fixed parameters without searching them."""

    def __init__(self, trial, fixed):
        self._trial, self._fixed = trial, dict(fixed or {})

    def __getattr__(self, name):
        return getattr(self._trial, name)

    def _suggest(self, kind, name, *args, **kwargs):
        if name in self._fixed:
            return self._fixed[name]
        return getattr(self._trial, f"suggest_{kind}")(name, *args, **kwargs)

    def suggest_categorical(self, name, choices):
        return self._suggest('categorical', name, choices)

    def suggest_float(self, name, low, high, **kwargs):
        return self._suggest('float', name, low, high, **kwargs)

    def suggest_int(self, name, low, high, **kwargs):
        return self._suggest('int', name, low, high, **kwargs)


def cv_folds(train_data, n_folds, val_days, embargo=config.EMBARGO_DAYS, min_train_days=250):
    """Expanding-window folds over the train block."""
    n = len(train_data)
    folds = []
    for k in range(n_folds):
        val_end = n - (n_folds - 1 - k) * val_days
        val_start = val_end - val_days
        train_end = val_start - embargo
        if train_end < min_train_days:
            raise ValueError(f"Fold {k + 1}: only {train_end} training days; reduce n_folds or fold_val_days")
        folds.append((train_data[:train_end], train_data[val_start:val_end]))
    return folds


def fold_labels(store, train_pos, sp):
    """Labels [D, N] for one fold."""
    if sp['label_strategy'] != 'quantile':
        return store.y
    pool = store.daily_ret[train_pos].float().flatten()
    q = sp['quantile_cutoff']
    q_low, q_high = torch.quantile(pool, q), torch.quantile(pool, 1.0 - q)
    y = torch.ones_like(store.y)
    y[store.daily_ret < q_low] = 0
    y[store.daily_ret >= q_high] = 2
    return y


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_objective(model_name, md, settings, device, space=None):
    space = space or SEARCH_SPACES[model_name]

    def objective(trial):
        params = space(FixedParamsTrial(trial, settings.fixed_params) if settings.fixed_params else trial)
        params.update(settings.fixed_params or {})
        model = None
        try:
            snaps = build_snapshots(md, params, boundaries=settings.boundaries, only_splits=('train',), use_cache=False,
                                    verbose=False)
            store = GraphStore(snaps.select('train'), device)
            input_static_dim = snaps.static_dim
            del snaps
            fold_scores, fold_metrics, fold_epochs = [], [], []
            for f, (tr_pos, va_pos) in enumerate(cv_folds(list(range(store.num_days)), settings.n_folds,
                                                          settings.fold_val_days)):
                y = fold_labels(store, tr_pos, snapshot_params(params))
                tr, va = store.view(tr_pos, y), store.view(va_pos, y)
                weights = class_weights_from_labels(y[tr.positions].cpu().numpy().ravel()).to(device)
                criterion = build_criterion(model_name, params, weights)
                model = build_model_instance(model_name, params, store.x.shape[-1], input_static_dim).to(device)
                fold_best = [-np.inf]

                def on_epoch(epoch, metrics, f=f, fold_best=fold_best):
                    fold_best[0] = max(fold_best[0], metrics[settings.objective])
                    running = float(np.mean(fold_scores + [fold_best[0]]))
                    trial.report(running, f * settings.epochs + epoch)
                    if trial.should_prune():
                        trial.set_user_attr('pruned_at', f"fold {f + 1}, epoch {epoch}")
                        trial.set_user_attr('fold_scores', [float(s) for s in fold_scores])
                        raise optuna.TrialPruned()

                res = fit(model, tr, va, criterion, params, max_epochs=settings.epochs, patience=settings.patience,
                          monitor=settings.objective, seed=settings.seed + f, on_epoch=on_epoch)
                fold_scores.append(res.best_score)
                fold_metrics.append(res.best_metrics)
                fold_epochs.append(res.best_epoch)
                del model
                model = None
                _cleanup()

            trial.set_user_attr('fold_scores', [float(s) for s in fold_scores])
            trial.set_user_attr('fold_best_epochs', fold_epochs)
            for key in fold_metrics[0]:
                if key not in ('epoch',):
                    trial.set_user_attr(f'mean_{key}', float(np.mean([m[key] for m in fold_metrics])))
            return float(np.mean(fold_scores))
        except torch.cuda.OutOfMemoryError:
            trial.set_user_attr('failure', 'CUDA out of memory')
            print(f"  Trial #{trial.number} failed: GPU out of memory")
            return float('nan')
        except FloatingPointError as e:
            trial.set_user_attr('failure', str(e))
            print(f"  Trial #{trial.number} failed: {e}")
            return float('nan')
        finally:
            if model is not None:
                del model
            _cleanup()

    return objective


def study_paths(model_name, settings):
    name = f"{model_name}_{settings.objective}{settings.tag}"
    return name, os.path.join(HPO_DIR, f"{name}.db")


def run_study(model_name, settings=None, md=None, device=None):
    """Runs or resumes the Optuna study, then exports the best parameters."""
    settings = settings or HPOSettings()
    device = device or get_device()
    md = md or load_market_data(symbols=settings.symbols)
    os.makedirs(HPO_DIR, exist_ok=True)
    study_name, db_path = study_paths(model_name, settings)

    warnings.filterwarnings('ignore', category=optuna.exceptions.ExperimentalWarning)
    sampler = optuna.samplers.TPESampler(seed=settings.seed, multivariate=True, group=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=settings.pruner_startup_trials,
                                         n_warmup_steps=settings.pruner_warmup_steps)
    study = optuna.create_study(study_name=study_name, storage=f"sqlite:///{db_path}", load_if_exists=True,
                                direction='maximize', sampler=sampler, pruner=pruner)
    study.set_user_attr('settings', asdict(settings))
    study.set_user_attr('fixed_params', settings.fixed_params or {})
    study.set_user_attr('data_fingerprint', md.fingerprint)

    finished = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    remaining = settings.n_trials - len(finished)
    print(f"Study '{study_name}' | {len(finished)} trials already done, {max(remaining, 0)} to go | "
          f"objective: {settings.objective} | {settings.n_folds} folds x {settings.fold_val_days} val days | device: {device}"
          + (f" | fixed: {settings.fixed_params}" if settings.fixed_params else ""))
    if remaining > 0:
        t0 = time.time()
        study.optimize(make_objective(model_name, md, settings, device), n_trials=remaining,
                       timeout=settings.timeout_hours * 3600 if settings.timeout_hours else None,
                       gc_after_trial=True, show_progress_bar=True)
        print(f"{(time.time() - t0) / 60:.1f} min")
    export = export_results(study, model_name, settings, md)
    from .notify import send
    if export:
        send(f"HPO {study_name}: best {export['best_value']:+.4f} (trial #{export['best_trial_number']}), "
             f"{export['n_trials_complete']} complete / {export['n_trials_pruned']} pruned trials")
    return study


def export_results(study, model_name, settings, md, out_dir=None):
    """Writes the best parameters and all trials."""
    out_dir = out_dir or BEST_PARAMS_DIR
    os.makedirs(out_dir, exist_ok=True)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and np.isfinite(t.value)]
    if not completed:
        print("No completed trial yet, nothing exported.")
        return None
    best = max(completed, key=lambda t: t.value)
    fixed = settings.fixed_params or {}
    sp = snapshot_params({**best.params, **fixed})
    export = {
        'study_name': study.study_name,
        'model_name': model_name,
        'objective': settings.objective,
        'best_value': float(best.value),
        'best_trial_number': best.number,
        'fold_scores': best.user_attrs.get('fold_scores'),
        'mean_fold_metrics': {k[5:]: v for k, v in best.user_attrs.items() if k.startswith('mean_')},
        'n_trials_complete': len(completed),
        'n_trials_pruned': sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        'n_trials_failed': sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials),
        'provenance': {
            'data_fingerprint': md.fingerprint,
            'data_range': [md.date_str(0), md.date_str(-1)],
            'num_stocks': md.num_stocks,
            'split_boundaries': settings.boundaries or config.SPLIT_BOUNDARIES,
            'hpo_uses_only_split': 'train',
            'feature_version': config.FEATURE_VERSION,
            'settings': asdict(settings),
        },
        'fixed_params': fixed,
        'best_params': dict(best.params, **fixed, **{k: v for k, v in sp.items() if k not in best.params and k not in fixed}),
    }
    json_path = os.path.join(out_dir, f"{model_name}{settings.tag}_best_params.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(export, f, indent=4, default=str)
    csv_path = os.path.join(HPO_DIR, f"{study.study_name}_trials.csv")
    study.trials_dataframe().to_csv(csv_path, index=False)
    print(f"Best trial #{best.number}: {settings.objective} = {best.value:+.4f} | folds: "
          f"{[round(s, 4) for s in best.user_attrs.get('fold_scores', [])]}")
    print(f"{json_path}\n{csv_path}")
    return export


def status(hpo_dir=None):
    """Progress of every study."""
    import glob
    hpo_dir = hpo_dir or HPO_DIR
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    rows = []
    for db in sorted(glob.glob(os.path.join(hpo_dir, '*.db'))):
        name = os.path.splitext(os.path.basename(db))[0]
        try:
            study = optuna.load_study(study_name=name, storage=f"sqlite:///{db}")
        except Exception as e:
            rows.append(f"{name:40s} cannot be read: {e}")
            continue
        states = [t.state for t in study.trials]
        n = {s: states.count(s) for s in optuna.trial.TrialState}
        done = n[optuna.trial.TrialState.COMPLETE] + n[optuna.trial.TrialState.PRUNED]
        target = study.user_attrs.get('settings', {}).get('n_trials', '?')
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
                     and np.isfinite(t.value)]
        best = max(completed, key=lambda t: t.value) if completed else None
        finished = [t.datetime_complete for t in study.trials if t.datetime_complete is not None]
        last = max(finished).strftime('%Y-%m-%d %H:%M') if finished else '-'
        best_txt = f"best {best.value:+.4f} (#{best.number})" if best else "best -"
        rows.append(f"{name:40s} {done:4d}/{target} done | running {n[optuna.trial.TrialState.RUNNING]:2d} | "
                    f"failed {n[optuna.trial.TrialState.FAIL]:3d} | {best_txt:22s} | last trial {last}")
    print('\n'.join(rows) if rows else f"No studies in {hpo_dir}")


if __name__ == '__main__':
    status()
