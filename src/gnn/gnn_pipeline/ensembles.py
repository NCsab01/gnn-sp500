"""Ensembles of the base models."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .labels import make_labels, NO_LABEL
from .metrics import daily_rank_ic, up_precision_at_coverage

TARGET_CUTOFF = 1.0 / 3.0


def target_labels(fwd):
    """Cross-sectional tercile labels of the next-day return."""
    return make_labels(fwd, 'cs_quantile', quantile_cutoff=TARGET_CUTOFF)


def direction_thresholds(md, cutoff=TARGET_CUTOFF, horizon=1):
    """Return thresholds of the direction labels from the train days."""
    from .splits import assign_splits
    from .labels import forward_returns
    fwd = forward_returns(md.close, horizon)
    pool = fwd[assign_splits(md.dates) == 'train'].ravel()
    pool = pool[np.isfinite(pool)]
    return float(np.quantile(pool, cutoff)), float(np.quantile(pool, 1.0 - cutoff))


class Target:
    """What the ensembles learn and how they (and their members) are scored."""

    def __init__(self, kind='ranking', thresholds=None, objective=None):
        from . import config
        if kind not in ('ranking', 'direction'):
            raise ValueError(f"Unknown target '{kind}'")
        if kind == 'direction' and thresholds is None:
            raise ValueError("the direction target needs thresholds (direction_thresholds(md))")
        self.kind, self.thresholds = kind, thresholds
        self.objective = objective or config.EXPERIMENTS['direction']['objective']
        self.max_per_day = config.UP_MAX_PER_DAY if self.objective.endswith('_capped') else None
        self.metric = 'rank IC' if kind == 'ranking' else ('net lift' + (f' (<= {self.max_per_day}/day)' if self.max_per_day else ''))

    def labels(self, fwd):
        if self.kind == 'ranking':
            return target_labels(fwd)
        lo, hi = self.thresholds
        y = np.ones(fwd.shape, dtype=np.int64)
        y[fwd < lo] = 0
        y[fwd >= hi] = 2
        y[~np.isfinite(fwd)] = NO_LABEL
        return y

    def score(self, probs, fwd):
        if self.kind == 'ranking':
            return daily_rank_ic(probs[..., 2] - probs[..., 0], fwd)[0]
        m = up_precision_at_coverage(probs[..., 2], self.labels(fwd), max_per_day=self.max_per_day)
        return m[self.objective.replace('_capped', '')]


RANKING = Target('ranking')


def member_ics(panel, days, names, target=RANKING):
    """Score of each member on the given days."""
    return {n: target.score(panel.model(n)[days], panel.fwd[days]) for n in names}


class Ensemble:
    """Base class of the ensembles."""
    name = 'ensemble'

    def __init__(self, members, min_member_ic=0.0, target=RANKING):
        self.all_members = list(members)
        self.min_member_ic = min_member_ic
        self.target = target
        self.members = list(members)
        self.member_ic = {}

    def _select_members(self, panel, days):
        self.member_ic = member_ics(panel, days, self.all_members, self.target)
        good = [m for m in self.all_members if self.member_ic[m] > self.min_member_ic]
        if len(good) < 2:
            good = sorted(self.all_members, key=lambda m: self.member_ic[m], reverse=True)[:2]
        self.members = good

    def _stack(self, panel, days):
        return np.stack([panel.model(m)[days] for m in self.members])

    def fit(self, panel, days):
        self._select_members(panel, days)
        self._fit(panel, days)
        return self

    def _fit(self, panel, days):
        pass

    def predict(self, panel, days):
        raise NotImplementedError

    def hard_classes(self, panel, days):
        """Optional class decision other than argmax."""
        return None


class MeanVoting(Ensemble):
    name = 'ens_mean'

    def predict(self, panel, days):
        return self._stack(panel, days).mean(axis=0)


class WeightedVoting(Ensemble):
    """Probability average weighted by the calib score of each member."""
    name = 'ens_ic_weighted'

    def _fit(self, panel, days):
        w = np.array([max(self.member_ic[m], 0.0) for m in self.members])
        self.weights = w / w.sum() if w.sum() > 0 else np.full(len(self.members), 1.0 / len(self.members))

    def predict(self, panel, days):
        return np.tensordot(self.weights, self._stack(panel, days), axes=1)


class MajorityVoting(Ensemble):
    """Vote shares as probabilities."""
    name = 'ens_majority'

    def __init__(self, members, min_member_ic=0.0, min_votes=None, target=RANKING):
        super().__init__(members, min_member_ic, target)
        self.min_votes = min_votes

    def _votes(self, panel, days):
        cls = self._stack(panel, days).argmax(axis=-1)
        return np.stack([(cls == c).sum(axis=0) for c in range(3)], axis=-1)

    def predict(self, panel, days):
        return self._votes(panel, days) / len(self.members)

    def hard_classes(self, panel, days):
        v = self._votes(panel, days)
        k = self.min_votes or (len(self.members) // 2 + 1)
        out = np.ones(v.shape[:2], dtype=np.int64)
        out[v[..., 0] >= k] = 0
        out[v[..., 2] >= k] = 2
        return out


def _meta_features(probs_stack):
    """Meta-features: member probabilities and within-day ranks."""
    M, d, N, _ = probs_stack.shape
    score = probs_stack[..., 2] - probs_stack[..., 0]
    rank = (np.argsort(np.argsort(score, axis=2), axis=2) + 0.5) / N
    feats = np.concatenate([probs_stack.transpose(1, 2, 0, 3).reshape(d * N, M * 3),
                            rank.transpose(1, 2, 0).reshape(d * N, M)], axis=1)
    return feats.astype(np.float32)


class Stacking(Ensemble):
    """Meta-classifier on the members' outputs."""

    def __init__(self, members, kind='logreg', min_member_ic=0.0, n_trials=20, seed=42, target=RANKING):
        super().__init__(members, min_member_ic, target)
        self.kind = kind
        self.n_trials = n_trials
        self.seed = seed
        self.name = f"ens_stack_{kind}"

    def _make(self, hp):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.neural_network import MLPClassifier
        if self.kind == 'logreg':
            return LogisticRegression(C=hp.get('C', 1.0), max_iter=2000)
        if self.kind == 'gbdt':
            return HistGradientBoostingClassifier(learning_rate=hp.get('learning_rate', 0.05), max_depth=hp.get('max_depth', 3),
                                                  max_iter=hp.get('max_iter', 150), l2_regularization=hp.get('l2', 1.0),
                                                  min_samples_leaf=hp.get('min_samples_leaf', 200), random_state=self.seed)
        if self.kind == 'mlp':
            hidden = tuple(int(h) for h in str(hp.get('hidden', '32-16')).split('-'))
            return MLPClassifier(hidden_layer_sizes=hidden, alpha=hp.get('alpha', 1e-3),
                                 learning_rate_init=hp.get('lr', 1e-3), max_iter=200, early_stopping=True,
                                 random_state=self.seed)
        raise ValueError(f"Unknown stacking kind '{self.kind}'")

    def _suggest(self, trial):
        if self.kind == 'logreg':
            return {'C': trial.suggest_float('C', 1e-3, 10.0, log=True)}
        if self.kind == 'gbdt':
            return {'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                    'max_depth': trial.suggest_int('max_depth', 2, 5),
                    'max_iter': trial.suggest_categorical('max_iter', [50, 100, 150, 250]),
                    'l2': trial.suggest_float('l2', 1e-3, 10.0, log=True),
                    'min_samples_leaf': trial.suggest_categorical('min_samples_leaf', [50, 100, 200, 500])}
        return {'hidden': trial.suggest_categorical('hidden', ['16', '32', '32-16', '64-32']),
                'alpha': trial.suggest_float('alpha', 1e-5, 1e-1, log=True),
                'lr': trial.suggest_float('lr', 1e-4, 1e-2, log=True)}

    def _xy(self, panel, days):
        X = _meta_features(self._stack(panel, days))
        y = self.target.labels(panel.fwd[days]).ravel()
        ok = y >= 0
        return X[ok], y[ok]

    def _fit(self, panel, days):
        import optuna
        X, y = self._xy(panel, days)
        self.hp = {}
        if self.n_trials and len(days) >= 40:
            cut = int(len(days) * 0.8)
            tr, va = days[:cut], days[cut:]
            Xtr, ytr = self._xy(panel, tr)
            Xva = _meta_features(self._stack(panel, va))

            def objective(trial):
                clf = self._make(self._suggest(trial)).fit(Xtr, ytr)
                p = clf.predict_proba(Xva).reshape(len(va), -1, 3)
                return self.target.score(p, panel.fwd[va])

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=self.seed))
            study.optimize(objective, n_trials=self.n_trials)
            self.hp = self._suggest(optuna.trial.FixedTrial(study.best_params))
        self.clf = self._make(self.hp).fit(X, y)

    def predict(self, panel, days):
        X = _meta_features(self._stack(panel, days))
        return self.clf.predict_proba(X).reshape(len(days), -1, 3).astype(np.float32)


def market_context(md, panel, days):
    """Market context of day t, known at the close of day t."""
    idx = np.searchsorted(md.dates.strftime('%Y-%m-%d').to_numpy(), panel.dates[days])
    close = md.close
    r1 = close[idx] / close[idx - 1] - 1
    r20 = close[idx] / close[idx - 20] - 1
    return np.stack([r1.mean(axis=1), r1.std(axis=1), r20.mean(axis=1)], axis=1)


class MixtureOfExperts(Ensemble):
    """Gating network over the members."""
    name = 'ens_moe'

    def __init__(self, members, md, min_member_ic=0.0, hidden=16, temperature=1.0, weight_decay=1e-2,
                 entropy_weight=1e-2, epochs=300, lr=1e-2, seed=42, target=RANKING):
        super().__init__(members, min_member_ic, target)
        self.md = md
        self.hidden, self.temperature, self.weight_decay = hidden, temperature, weight_decay
        self.entropy_weight, self.epochs, self.lr, self.seed = entropy_weight, epochs, lr, seed

    def _context(self, panel, days):
        ctx = market_context(self.md, panel, days)
        stack = self._stack(panel, days)
        divergence = (stack[..., 2] - stack[..., 0]).std(axis=0).mean(axis=1, keepdims=True)
        return np.concatenate([ctx, divergence], axis=1).astype(np.float32)

    def _forward(self, ctx, stack):
        g = torch.softmax(self.net(ctx) / self.temperature, dim=1)
        return torch.einsum('dm,mdnc->dnc', g, stack), g

    def _fit(self, panel, days):
        torch.manual_seed(self.seed)
        ctx = self._context(panel, days)
        self.mu, self.sd = ctx.mean(0), ctx.std(0) + 1e-8
        ctx_t = torch.tensor((ctx - self.mu) / self.sd)
        stack = torch.tensor(self._stack(panel, days))
        y = torch.tensor(self.target.labels(panel.fwd[days]))
        M = len(self.members)
        self.net = nn.Sequential(nn.Linear(ctx_t.shape[1], self.hidden), nn.Tanh(), nn.Linear(self.hidden, M))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        for _ in range(self.epochs):
            opt.zero_grad()
            mix, g = self._forward(ctx_t, stack)
            nll = nn.functional.nll_loss(torch.log(mix.clamp_min(1e-6)).reshape(-1, 3), y.reshape(-1), ignore_index=NO_LABEL)
            entropy = -(g * torch.log(g.clamp_min(1e-8))).sum(1).mean()
            (nll - self.entropy_weight * entropy).backward()
            opt.step()

    def predict(self, panel, days):
        ctx = torch.tensor((self._context(panel, days) - self.mu) / self.sd)
        with torch.no_grad():
            mix, _ = self._forward(ctx, torch.tensor(self._stack(panel, days)))
        return mix.numpy()


def fit_predict(make_ensemble, panel, fit_days, predict_days, n_blocks=5, embargo=2):
    """Out-of-fold probabilities on the fit days and predictions on the other days."""
    fit_days = np.asarray(fit_days)
    oof = np.zeros((len(fit_days), len(panel.symbols), 3), dtype=np.float32)
    oof_hard = None
    blocks = np.array_split(np.arange(len(fit_days)), n_blocks)
    for b in blocks:
        lo, hi = b[0] - embargo, b[-1] + embargo
        train_pos = np.array([i for i in range(len(fit_days)) if i < lo or i > hi])
        ens = make_ensemble().fit(panel, fit_days[train_pos])
        oof[b] = ens.predict(panel, fit_days[b])
        h = ens.hard_classes(panel, fit_days[b])
        if h is not None:
            oof_hard = np.ones(oof.shape[:2], dtype=np.int64) if oof_hard is None else oof_hard
            oof_hard[b] = h
    final = make_ensemble().fit(panel, fit_days)
    pred = final.predict(panel, predict_days)
    return oof, pred, final, oof_hard, final.hard_classes(panel, predict_days)


def ensemble_frame(panel, days, probs, name, run_id, hard=None, fold=None, target=RANKING):
    D, N = len(days), len(panel.symbols)
    fwd = panel.fwd[days]
    true = target.labels(fwd)
    true[panel.split[days] == 'live'] = -1
    df = pd.DataFrame({
        'date': np.repeat(panel.dates[days], N),
        'symbol': np.tile(panel.symbols, D),
        'split': np.repeat(panel.split[days], N),
        'prob_down': probs[..., 0].ravel(),
        'prob_neutral': probs[..., 1].ravel(),
        'prob_up': probs[..., 2].ravel(),
        'pred_class': (probs.argmax(-1) if hard is None else hard).ravel(),
        'true_class': true.ravel(),
        'daily_ret': fwd.ravel(),
        'model': name,
        'run_id': run_id,
    })
    if fold is not None:
        df['fold'] = fold
    return df


ENSEMBLE_NAMES = ['ens_mean', 'ens_ic_weighted', 'ens_majority', 'ens_stack_logreg', 'ens_stack_gbdt',
                  'ens_stack_mlp', 'ens_moe']


def make_factory(name, members, md, min_member_ic=0.0, stack_trials=20, seed=42, target=RANKING):
    if name == 'ens_mean':
        return lambda: MeanVoting(members, min_member_ic, target)
    if name == 'ens_ic_weighted':
        return lambda: WeightedVoting(members, min_member_ic, target)
    if name == 'ens_majority':
        return lambda: MajorityVoting(members, min_member_ic, target=target)
    if name.startswith('ens_stack_'):
        return lambda: Stacking(members, name[len('ens_stack_'):], min_member_ic, stack_trials, seed, target)
    if name == 'ens_moe':
        return lambda: MixtureOfExperts(members, md, min_member_ic, seed=seed, target=target)
    raise ValueError(f"Unknown ensemble '{name}'. Options: {ENSEMBLE_NAMES}")


def _save(frames, path):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.concat(frames, ignore_index=True).sort_values(['date', 'symbol'] if 'fold' not in frames[0]
                                                          else ['fold', 'date', 'symbol']).reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


def run_static(base_models, md, names=None, pred_dir=None, out_dir=None, min_member_ic=0.0, stack_trials=20, tag='', seed=42,
               target=RANKING, name_prefix=''):
    """Fits every ensemble on the calib block."""
    import os
    from datetime import datetime
    from .predictions import build_panel, PREDICTION_DIR
    out_dir = out_dir or pred_dir or PREDICTION_DIR
    panel = build_panel(base_models, pred_dir)
    calib, other = panel.days('calib'), panel.days('val', 'test', 'live')
    rows = []
    for name in names or ENSEMBLE_NAMES:
        out_name = f"{name_prefix}{name}"
        run_id = f"{out_name}_{datetime.now():%Y%m%d_%H%M%S}"
        oof, pred, ens, oof_hard, hard = fit_predict(make_factory(name, base_models, md, min_member_ic, stack_trials, seed, target),
                                                     panel, calib, other)
        path = os.path.join(out_dir, f"{out_name}{tag}_predictions.parquet")
        _save([ensemble_frame(panel, calib, oof, out_name, run_id, oof_hard, target=target),
               ensemble_frame(panel, other, pred, out_name, run_id, hard, target=target)], path)
        val = panel.days('val')
        val_pos = np.searchsorted(other, val)
        rows.append({'ensemble': out_name, 'members': ', '.join(ens.members),
                     f'calib {target.metric} (out-of-fold)': target.score(oof, panel.fwd[calib]),
                     f'val {target.metric}': target.score(pred[val_pos], panel.fwd[val]),
                     'file': os.path.basename(path)})
        print(f"   {out_name:18s} members: {', '.join(ens.members)}")
    val = panel.days('val')
    base_rows = [{'ensemble': f"(base) {m}", 'members': '',
                  f'calib {target.metric} (out-of-fold)': target.score(panel.model(m)[calib], panel.fwd[calib]),
                  f'val {target.metric}': target.score(panel.model(m)[val], panel.fwd[val]), 'file': ''}
                 for m in base_models]
    return pd.DataFrame(rows + base_rows)


def run_walk_forward(base_models, md, names=None, pred_dir=None, out_dir=None, min_member_ic=0.0, stack_trials=20, tag='', seed=42,
                     target=RANKING, name_prefix=''):
    """Fits on each fold's calib days and predicts its test year."""
    import os
    from datetime import datetime
    from .predictions import build_panel, PREDICTION_DIR
    out_dir = out_dir or pred_dir or PREDICTION_DIR
    panel = build_panel(base_models, pred_dir, kind='walkforward')
    folds = sorted(set(panel.folds.tolist()))
    for name in names or ENSEMBLE_NAMES:
        out_name = f"{name_prefix}{name}"
        run_id = f"{out_name}_wf_{datetime.now():%Y%m%d_%H%M%S}"
        frames = []
        for fold in folds:
            calib, test = panel.days('calib', fold=fold), panel.days('test', fold=fold)
            oof, pred, ens, oof_hard, hard = fit_predict(make_factory(name, base_models, md, min_member_ic, stack_trials, seed, target),
                                                         panel, calib, test)
            frames += [ensemble_frame(panel, calib, oof, out_name, run_id, oof_hard, fold=fold, target=target),
                       ensemble_frame(panel, test, pred, out_name, run_id, hard, fold=fold, target=target)]
        _save(frames, os.path.join(out_dir, f"{out_name}{tag}_walkforward_predictions.parquet"))
        print(f"   {out_name:18s} walk-forward: {len(folds)} folds ({folds[0]}-{folds[-1]})")
