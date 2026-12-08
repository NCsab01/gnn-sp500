"""Final training and prediction export."""
import os
import gc
import json
import time
import hashlib
from datetime import datetime
from dataclasses import dataclass, asdict, field

import numpy as np
import optuna
import pandas as pd
import torch

from . import config
from .data import load_market_data
from .snapshots import build_snapshots, snapshot_params
from .factory import build_model_instance
from .losses import build_criterion, class_weights_from_labels
from .training import GraphStore, fit, evaluate, predict, get_device, make_optimizer, train_one_epoch, set_seed
from . import hpo
from .predictions import walk_forward_kind

CHECKPOINT_DIR = os.environ.get('GNN_CHECKPOINT_DIR', os.path.join(config.GNN_DIR, 'checkpoints'))
PREDICTION_DIR = os.environ.get('GNN_PREDICTION_DIR', os.path.join(config.GNN_DIR, 'predictions'))
EXPORT_SPLITS = ('val', 'calib', 'test', 'live')


@dataclass
class TrainSettings:
    n_candidates: int = 3
    max_epochs: int = 200
    patience: int = 20
    monitor: str = 'rank_ic'
    weight_averaging: str = 'greedy_soup'
    soup_branches: int = 15
    soup_warmup_epochs: int = 15
    swa_start_ratio: float = 0.40
    swa_freq: int = 2
    seed: int = config.SEED
    allow_data_mismatch: bool = False
    symbols: list = field(default=None)
    tag: str = ''
    hpo_tag: str = ''


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_id(model_name):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{model_name}_{stamp}_{hashlib.sha1(f'{model_name}{time.time()}'.encode()).hexdigest()[:6]}"


def load_hpo_result(model_name, best_dir=None, tag=''):
    path = os.path.join(best_dir or hpo.BEST_PARAMS_DIR, f"{model_name}{tag}_best_params.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No HPO result for {model_name}: {path}. Run optimize_{model_name}.ipynb first.")
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def check_provenance(export, md, allow_mismatch=False):
    fp = export.get('provenance', {}).get('data_fingerprint')
    if fp == md.fingerprint:
        return True
    msg = (f"{export['model_name']}: the hyperparameters were tuned on data {fp}, but the current data is "
           f"{md.fingerprint}. Re-run the HPO on this data, or use the dataset the HPO used.")
    if not allow_mismatch:
        raise ValueError(msg)
    print(f"{msg} (allowed: allow_data_mismatch=True)")
    return False


def _full_params(params, fixed=None):
    params = {**params, **(fixed or {})}
    return dict(params, **{k: v for k, v in snapshot_params(params).items() if k not in params})


def candidate_configs(model_name, k, export, hpo_dir=None):
    """Top-k distinct trials of the study."""
    db = os.path.join(hpo_dir or hpo.HPO_DIR, f"{export['study_name']}.db")
    fixed = export.get('fixed_params') or {}
    if not os.path.exists(db) or k <= 1:
        if k > 1:
            print(f"{db} not found: using only the best trial of the JSON")
        return [{'trial_number': export['best_trial_number'], 'hpo_value': export['best_value'],
                 'fold_scores': export.get('fold_scores'), 'params': _full_params(export['best_params'], fixed)}]
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.load_study(study_name=export['study_name'], storage=f"sqlite:///{db}")
    trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
              and t.value is not None and np.isfinite(t.value)]
    trials.sort(key=lambda t: t.value, reverse=True)
    out, seen = [], set()
    for t in trials:
        key = json.dumps(t.params, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append({'trial_number': t.number, 'hpo_value': float(t.value),
                    'fold_scores': t.user_attrs.get('fold_scores'), 'params': _full_params(t.params, fixed)})
        if len(out) == k:
            break
    return out


class PreparedData:
    """Snapshots of one parameter set as GPU stores."""

    def __init__(self, md, params, device, boundaries=None):
        snaps = build_snapshots(md, params, boundaries=boundaries, use_cache=False, verbose=False)
        self.input_dim, self.static_dim = snaps.input_dim, snaps.static_dim
        self.symbols = snaps.symbols
        self.train = GraphStore(snaps.select('train'), device).view()
        self.export_store = GraphStore(snaps.select(*EXPORT_SPLITS), device)
        self.split = np.array(self.export_store.splits)
        self.val = self.view_of('val')
        y = self.train.store.y.cpu().numpy().ravel()
        self.class_weights = class_weights_from_labels(y).to(device)

    def view_of(self, *splits, y=None):
        pos = [i for i, s in enumerate(self.export_store.splits) if s in splits]
        return self.export_store.view(pos, y)


def recalibrate_batchnorm(model, view, batch_size=64):
    """Re-estimates the BatchNorm statistics on the train days."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in bns:
        m.train()
    use_amp = view.store.device.type == 'cuda'
    with torch.no_grad():
        for x, edge_index, edge_attr, _, _ in view.batches(batch_size):
            with torch.amp.autocast('cuda', enabled=use_amp):
                model(x, edge_index, edge_attr)
    for m, mom in zip(bns, momenta):
        m.momentum = mom
    model.eval()


def average_state_dicts(states):
    avg = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            avg[k] = sum(s[k] for s in states) / len(states)
        else:
            avg[k] = states[0][k].clone()
    return avg


def _new_model(model_name, params, data, device):
    return build_model_instance(model_name, params, data.input_dim, data.static_dim).to(device)


def _fit_robust(make_model, criterion, train_view, val_view, params, init_state=None, label='', **fit_kw):
    """fit() repeated once in fp32 if the loss is not finite."""
    for amp in (None, False):
        model = make_model()
        if init_state is not None:
            model.load_state_dict(init_state)
        try:
            res = fit(model, train_view, val_view, criterion, params, amp=amp, **fit_kw)
        except FloatingPointError:
            del model
            _cleanup()
            if amp is False:
                raise
            print(f"   {label}non-finite loss in the first epoch: retrying in full precision (fp32)")
            continue
        if res.diverged_epoch:
            print(f"   {label}non-finite loss at epoch {res.diverged_epoch}: stopped, best epoch {res.best_epoch} kept")
        return model, res


def train_single(model_name, params, data, settings, device, seed=None, train_view=None, val_view=None, verbose=False):
    """One training run with early stopping on the val block."""
    criterion = build_criterion(model_name, params, data.class_weights)
    model, res = _fit_robust(lambda: _new_model(model_name, params, data, device), criterion,
                             train_view or data.train, val_view or data.val, params,
                             max_epochs=settings.max_epochs, patience=settings.patience, monitor=settings.monitor,
                             seed=settings.seed if seed is None else seed, verbose=verbose)
    model.load_state_dict(res.best_state)
    return model, res


def weight_soup(model_name, params, data, settings, device, verbose=True):
    """Greedy or uniform weight soup."""
    criterion = build_criterion(model_name, params, data.class_weights)
    make = lambda: _new_model(model_name, params, data, device)
    base, res = _fit_robust(make, criterion, data.train, data.val, params, label='warm-up: ',
                            max_epochs=settings.soup_warmup_epochs, patience=settings.soup_warmup_epochs + 1,
                            monitor=settings.monitor, seed=settings.seed)
    warm = res.best_state if res.diverged_epoch else {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    del base

    branches = []
    for b in range(settings.soup_branches):
        try:
            model, res = _fit_robust(make, criterion, data.train, data.val, params, init_state=warm,
                                     label=f"branch {b + 1}: ",
                                     max_epochs=max(1, settings.max_epochs - settings.soup_warmup_epochs),
                                     patience=settings.patience, monitor=settings.monitor, seed=settings.seed + 137 * (b + 1))
        except FloatingPointError:
            print(f"   branch {b + 1}/{settings.soup_branches} diverged even in fp32: skipped")
            continue
        branches.append({'branch': b + 1, 'state': res.best_state, 'score': res.best_score,
                         'epoch': settings.soup_warmup_epochs + res.best_epoch})
        if verbose:
            print(f"   branch {b + 1:2d}/{settings.soup_branches}: val {settings.monitor} {res.best_score:+.4f} "
                  f"(epoch {settings.soup_warmup_epochs + res.best_epoch})")
        del model
        _cleanup()

    if not branches:
        raise FloatingPointError("every soup branch diverged")
    branches.sort(key=lambda r: r['score'], reverse=True)
    model = _new_model(model_name, params, data, device)

    def score_of(states):
        model.load_state_dict(average_state_dicts(states))
        recalibrate_batchnorm(model, data.train)
        return evaluate(model, data.val)[settings.monitor]

    if settings.weight_averaging == 'uniform_soup':
        accepted = branches
        soup_score = score_of([b['state'] for b in accepted])
    else:
        accepted = [branches[0]]
        soup_score = score_of([branches[0]['state']])
        for cand in branches[1:]:
            s = score_of([b['state'] for b in accepted + [cand]])
            if s >= soup_score:
                accepted.append(cand)
                soup_score = s
    model.load_state_dict(average_state_dicts([b['state'] for b in accepted]))
    recalibrate_batchnorm(model, data.train)
    info = {'strategy': settings.weight_averaging, 'accepted_branches': [b['branch'] for b in accepted],
            'branch_scores': {b['branch']: b['score'] for b in branches}, 'best_single_branch': branches[0]['score'],
            'soup_val_score': soup_score}
    if verbose:
        print(f"   {settings.weight_averaging}: {len(accepted)}/{len(branches)} branches, val {settings.monitor} "
              f"{soup_score:+.4f} (best single branch {branches[0]['score']:+.4f})")
    return model, info


def swa_train(model_name, params, data, settings, device, verbose=True):
    """Stochastic Weight Averaging (Izmailov et al., 2018)."""
    model = _new_model(model_name, params, data, device)
    criterion = build_criterion(model_name, params, data.class_weights).to(device)
    use_amp = torch.device(device).type == 'cuda'
    set_seed(settings.seed)
    optimizer = make_optimizer(model, params)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    gen = torch.Generator()
    gen.manual_seed(settings.seed)
    batch_size = int(params.get('batch_size', 64))
    swa_start = max(5, int(settings.max_epochs * settings.swa_start_ratio))
    stop_patience = max(settings.patience, 25)

    swa_state, n_avg = None, 0
    best_single, best_epoch, bad = -np.inf, 0, 0
    epoch = 0
    for epoch in range(1, settings.max_epochs + 1):
        try:
            train_one_epoch(model, data.train, criterion, optimizer, scaler, use_amp, batch_size, gen)
        except FloatingPointError:
            if swa_state is None:
                raise
            print(f"   SWA: non-finite loss at epoch {epoch}: stopped, {n_avg} snapshots averaged so far are used")
            break
        score = evaluate(model, data.val)[settings.monitor]
        if score > best_single:
            best_single, best_epoch, bad = score, epoch, 0
        else:
            bad += 1
        if epoch >= swa_start and (epoch - swa_start) % settings.swa_freq == 0:
            cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur
            else:
                for k in swa_state:
                    if swa_state[k].is_floating_point():
                        swa_state[k] = swa_state[k] * (n_avg / (n_avg + 1)) + cur[k] / (n_avg + 1)
            n_avg += 1
        if bad >= stop_patience and n_avg >= 5:
            break

    if swa_state is None:
        swa_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(swa_state)
    recalibrate_batchnorm(model, data.train)
    swa_score = evaluate(model, data.val)[settings.monitor]
    info = {'strategy': 'swa', 'swa_snapshots': n_avg, 'swa_start_epoch': swa_start, 'epochs_run': epoch,
            'best_single_epoch': best_epoch, 'best_single_epoch_score': best_single, 'soup_val_score': swa_score}
    if verbose:
        print(f"   SWA: {n_avg} snapshots from epoch {swa_start} (ran {epoch} epochs), val {settings.monitor} "
              f"{swa_score:+.4f} (best single epoch {best_single:+.4f} at {best_epoch})")
    return model, info


def average_weights(model_name, params, data, settings, device, verbose=True):
    """Weight averaging chosen in the settings."""
    if settings.weight_averaging == 'swa':
        return swa_train(model_name, params, data, settings, device, verbose)
    if settings.weight_averaging in ('greedy_soup', 'uniform_soup'):
        return weight_soup(model_name, params, data, settings, device, verbose)
    raise ValueError(f"Unknown weight_averaging '{settings.weight_averaging}'")


def predictions_frame(model, data, model_name, run_id, fold=None, view=None):
    """Long table of the predictions."""
    view = view or data.export_store.view()
    probs = predict(model, view)
    y, r = view.targets()
    pos = view.positions.cpu().numpy()
    D, N = y.shape
    store = data.export_store
    df = pd.DataFrame({
        'date': np.repeat([store.dates[i] for i in pos], N),
        'symbol': np.tile(data.symbols, D),
        'split': np.repeat([store.splits[i] for i in pos], N),
        'day_idx': np.repeat([store.day_idx[i] for i in pos], N),
        'prob_down': probs[..., 0].ravel(),
        'prob_neutral': probs[..., 1].ravel(),
        'prob_up': probs[..., 2].ravel(),
        'pred_class': probs.argmax(axis=-1).ravel(),
        'true_class': y.ravel(),
        'daily_ret': r.ravel(),
        'model': model_name,
        'run_id': run_id,
    })
    if fold is not None:
        df['fold'] = fold
    return df


def split_metrics(model, data, splits=('val', 'calib')):
    return {s: evaluate(model, data.view_of(s)) for s in splits if (data.split == s).any()}


def _save_checkpoint(model, model_name, params, data, extra, settings):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, f"{model_name}{settings.tag}.ckpt")
    torch.save({'model_name': model_name, 'model_state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                'hyperparameters': params, 'input_dim': data.input_dim, 'static_dim': data.static_dim,
                'saved_at': datetime.now().isoformat(), **extra}, path)
    return path


def run_model(model_name, settings=None, md=None, device=None, verbose=True):
    settings = settings or TrainSettings()
    device = device or get_device()
    md = md or load_market_data(symbols=settings.symbols, verbose=False)
    t0 = time.time()
    export = load_hpo_result(model_name, tag=settings.hpo_tag)
    check_provenance(export, md, settings.allow_data_mismatch)
    cands = candidate_configs(model_name, settings.n_candidates, export)
    print(f"\n{'=' * 90}\n{model_name}: {len(cands)} HPO configuration(s) -> selection on val {settings.monitor}\n{'=' * 90}")

    best = None
    for c in cands:
        data = PreparedData(md, c['params'], device)
        try:
            model, res = train_single(model_name, c['params'], data, settings, device)
        except FloatingPointError:
            c['val_score'], c['best_epoch'], c['failed'] = None, None, 'diverged (also in fp32)'
            print(f"   HPO trial #{c['trial_number']:<4d} HPO {c['hpo_value']:+.4f} -> diverged even in fp32: skipped")
            del data
            _cleanup()
            continue
        c['val_score'], c['best_epoch'] = float(res.best_score), res.best_epoch
        if res.diverged_epoch:
            c['diverged_epoch'] = res.diverged_epoch
        print(f"   HPO trial #{c['trial_number']:<4d} HPO {c['hpo_value']:+.4f} -> val {settings.monitor} "
              f"{res.best_score:+.4f} (epoch {res.best_epoch})")
        if best is None or c['val_score'] > best[0]['val_score']:
            if best is not None:
                del best
            best = (c, data, model)
        else:
            del data, model
        _cleanup()

    if best is None:
        raise FloatingPointError(f"{model_name}: every candidate configuration diverged")
    chosen, data, model = best
    print(f"   chosen: HPO trial #{chosen['trial_number']} (val {settings.monitor} {chosen['val_score']:+.4f})")
    soup_info = None
    if settings.weight_averaging != 'none':
        single_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        del model
        _cleanup()
        try:
            model, soup_info = average_weights(model_name, chosen['params'], data, settings, device, verbose)
        except FloatingPointError as e:
            model = _new_model(model_name, chosen['params'], data, device)
            soup_info = {'strategy': settings.weight_averaging, 'failed': str(e), 'soup_val_score': -np.inf}
            print(f"   {settings.weight_averaging} failed ({e}): the single run is used")
        if soup_info['soup_val_score'] < chosen['val_score']:
            model.load_state_dict(single_state)
            soup_info['used'] = 'single run'
            print(f"   ↩ single run kept: val {settings.monitor} {chosen['val_score']:+.4f} > "
                  f"{settings.weight_averaging} {soup_info['soup_val_score']:+.4f}")
        else:
            soup_info['used'] = 'soup'

    run_id = _run_id(model_name)
    metrics = split_metrics(model, data)
    df = predictions_frame(model, data, model_name, run_id)
    os.makedirs(PREDICTION_DIR, exist_ok=True)
    pred_path = os.path.join(PREDICTION_DIR, f"{model_name}{settings.tag}_predictions.parquet")
    df.to_parquet(pred_path, index=False)
    summary = {
        'model_name': model_name, 'run_id': run_id, 'data_fingerprint': md.fingerprint,
        'chosen_trial': chosen['trial_number'], 'candidates': [{k: v for k, v in c.items() if k != 'params'} for c in cands],
        'weight_averaging': soup_info, 'metrics': metrics, 'settings': asdict(settings),
        'split_boundaries': config.SPLIT_BOUNDARIES, 'predictions': os.path.basename(pred_path),
        'minutes': round((time.time() - t0) / 60, 1),
    }
    ckpt = _save_checkpoint(model, model_name, chosen['params'], data, {'run_id': run_id, 'summary': summary}, settings)
    with open(os.path.join(PREDICTION_DIR, f"{model_name}{settings.tag}_summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, default=str)
    print(f"   val:   {_fmt(metrics.get('val'))}\n   calib: {_fmt(metrics.get('calib'))}")
    print(f"   {pred_path} ({len(df):,} rows)\n   {ckpt}\n   {summary['minutes']} min")
    del model, data
    _cleanup()
    return summary


def _fmt(m):
    if not m:
        return '-'
    return (f"rank IC {m['rank_ic']:+.4f} (t {m['rank_ic_t']:.1f}) | top5 ret {m['top5_mean_return'] * 100:+.3f}%/day | "
            f"hybrid F0.5 {m['hybrid_f05']:.3f} | up lift {m['up_lift'] * 100:+.1f} pp, net {m['up_net_lift'] * 100:+.1f} pp, net <=5/day "
            f"{m['up_net_lift_capped'] * 100:+.1f} pp on {m['up_call_days_capped']} days "
            f"(up {m['up_precision']:.1%} / down {m['up_down_rate']:.1%} vs base {m['up_base_rate']:.1%})")


def _chosen_best_epoch(model_name, settings):
    """Early stopping epoch of the chosen configuration."""
    path = os.path.join(CHECKPOINT_DIR, f"{model_name}{settings.tag}.ckpt")
    summary = torch.load(path, map_location='cpu', weights_only=False)['summary']
    for c in summary['candidates']:
        if c['trial_number'] == summary['chosen_trial']:
            return max(1, int(c['best_epoch']))
    raise ValueError(f"chosen trial not found in the summary of {path}")


def chosen_params(model_name, settings):
    """Parameters chosen by the static run."""
    path = os.path.join(CHECKPOINT_DIR, f"{model_name}{settings.tag}.ckpt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run the static training of {model_name} first")
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return ckpt['hyperparameters'], ckpt['summary']['chosen_trial']


def run_shuffled_control(model_name, settings=None, md=None, device=None):
    """Trains the chosen configuration on shuffled labels."""
    settings = settings or TrainSettings()
    device = device or get_device()
    md = md or load_market_data(symbols=settings.symbols, verbose=False)
    params, trial = chosen_params(model_name, settings)
    epochs = _chosen_best_epoch(model_name, settings)
    data = PreparedData(md, params, device)
    gen = torch.Generator(device='cpu').manual_seed(settings.seed)

    def shuffled(y, positions):
        """Permutes the labels of the given days."""
        y = y.clone()
        block = y[positions].flatten()
        perm = torch.randperm(block.numel(), generator=gen).to(y.device)
        y[positions] = block[perm].view(len(positions), -1)
        return y

    tr = data.train.store.view(y=shuffled(data.train.store.y, data.train.positions))
    va = data.view_of('val', y=shuffled(data.export_store.y, data.val.positions))
    model = _new_model(model_name, params, data, device)
    criterion = build_criterion(model_name, params, data.class_weights)
    fit(model, tr, va, criterion, params, max_epochs=epochs, patience=epochs + 1, monitor=settings.monitor,
        seed=settings.seed)
    name = f"{model_name}_shuffled"
    run_id = _run_id(name)
    df = predictions_frame(model, data, name, run_id)
    os.makedirs(PREDICTION_DIR, exist_ok=True)
    path = os.path.join(PREDICTION_DIR, f"{name}{settings.tag}_predictions.parquet")
    df.to_parquet(path, index=False)
    print(f"Shuffled-label control of {model_name} (trial #{trial}, {epochs} epochs, no early stopping) | "
          f"real val: {_fmt(evaluate(model, data.val))}\n   {path}")
    del model, data
    _cleanup()
    return path


def walk_forward_boundaries(dates, first_test_year=2018, last_test_year=None, train_window_years=None):
    """Split boundaries of every walk-forward fold."""
    last_test_year = last_test_year or dates[-1].year
    first_train = pd.Timestamp(config.SPLIT_BOUNDARIES['train'])
    out = []
    for y in range(first_test_year, last_test_year + 1):
        val_start = pd.Timestamp(f"{y - 2}-07-01")
        train_start = first_train
        if train_window_years:
            train_start = max(first_train, val_start - pd.DateOffset(months=int(round(12 * train_window_years))))
        out.append((y, {'train': train_start.strftime('%Y-%m-%d'), 'val': val_start.strftime('%Y-%m-%d'),
                        'calib': f"{y - 1}-07-01", 'test': f"{y}-01-01"}))
    return out


def run_walk_forward(model_name, settings=None, md=None, device=None, first_test_year=2018, last_test_year=None,
                     weight_averaging='none', train_window_years=None):
    """Retrains the chosen configuration every year."""
    settings = settings or TrainSettings()
    device = device or get_device()
    md = md or load_market_data(symbols=settings.symbols, verbose=False)
    params, trial = chosen_params(model_name, settings)
    fold_settings = TrainSettings(**{**asdict(settings), 'weight_averaging': weight_averaging})
    kind = walk_forward_kind(train_window_years)
    run_id = _run_id(f"{model_name}_{kind}")
    frames, fold_summaries = [], []
    folds = walk_forward_boundaries(md.dates, first_test_year, last_test_year, train_window_years)
    window = f"sliding {train_window_years:g}y" if train_window_years else "expanding"
    print(f"\nWalk-forward {model_name} (HPO trial #{trial}, {window} window): {len(folds)} folds, "
          f"test years {folds[0][0]}-{folds[-1][0]}")
    for year, bounds in folds:
        t0 = time.time()
        data = PreparedData(md, params, device, boundaries=bounds)
        try:
            if weight_averaging == 'none':
                model, res = train_single(model_name, params, data, fold_settings, device)
                val_score = res.best_score
            else:
                model, info = average_weights(model_name, params, data, fold_settings, device, verbose=False)
                val_score = info['soup_val_score']
        except FloatingPointError as e:
            print(f"   {year}: diverged even in fp32 ({e}): this test year is MISSING from the walk-forward series")
            fold_summaries.append({'test_year': year, 'boundaries': bounds, 'failed': str(e)})
            del data
            _cleanup()
            continue
        days = [i for i, (s, d) in enumerate(zip(data.export_store.splits, data.export_store.dates))
                if s == 'calib' or (s == 'test' and d.startswith(str(year)))]
        df = predictions_frame(model, data, model_name, run_id, fold=year, view=data.export_store.view(days))
        frames.append(df)
        n_test = int((df['split'] == 'test').sum() / len(data.symbols))
        fold_summaries.append({'test_year': year, 'boundaries': bounds, 'val_score': float(val_score), 'test_days': n_test,
                               'minutes': round((time.time() - t0) / 60, 1)})
        print(f"   {year}: train {bounds['train']} -> {bounds['val']} | val {settings.monitor} {val_score:+.4f} | {n_test} test days "
              f"| {fold_summaries[-1]['minutes']} min")
        del model, data
        _cleanup()

    out = pd.concat(frames, ignore_index=True)
    os.makedirs(PREDICTION_DIR, exist_ok=True)
    path = os.path.join(PREDICTION_DIR, f"{model_name}{settings.tag}_{kind}_predictions.parquet")
    out.to_parquet(path, index=False)
    with open(os.path.join(PREDICTION_DIR, f"{model_name}{settings.tag}_{kind}_summary.json"), 'w', encoding='utf-8') as f:
        json.dump({'model_name': model_name, 'run_id': run_id, 'chosen_trial': trial, 'data_fingerprint': md.fingerprint,
                   'weight_averaging': weight_averaging,
                   'train_window_years': train_window_years, 'folds': fold_summaries}, f, indent=4, default=str)
    print(f"   {path} ({len(out):,} rows)")
    return path
