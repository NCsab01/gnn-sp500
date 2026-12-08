"""Evaluation metrics."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import fbeta_score, f1_score

from . import config


def hybrid_f05(y_true, y_pred):
    """0.75 * F0.5(up) + 0.25 * F0.5(down)."""
    f05 = fbeta_score(y_true, y_pred, beta=0.5, labels=[0, 1, 2], average=None, zero_division=0)
    return float(0.75 * f05[2] + 0.25 * f05[0])


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0))


def signal_score(probs):
    """Score used for ranking stocks: P(up) - P(down)."""
    return probs[..., 2] - probs[..., 0]


def daily_rank_ic(scores, fwd_returns):
    """Mean (and t-stat) of the daily Spearman correlation between score and next-day return."""
    ics = []
    for s, r in zip(scores, fwd_returns):
        ok = np.isfinite(s) & np.isfinite(r)
        if not ok.all():
            s, r = s[ok], r[ok]
        if len(s) > 2 and np.std(s) > 0 and np.std(r) > 0:
            ics.append(spearmanr(s, r).correlation)
    ics = np.asarray(ics, dtype=float)
    if len(ics) == 0:
        return 0.0, 0.0
    t_stat = ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))) if len(ics) > 1 and ics.std() > 0 else 0.0
    return float(ics.mean()), float(t_stat)


def topk_stats(scores, labels, fwd_returns, k=5):
    """Precision and mean next-day return of the daily top-k stocks."""
    k = min(k, scores.shape[1])
    top = np.argsort(-np.where(np.isfinite(scores), scores, -np.inf), axis=1)[:, :k]
    prec = np.take_along_axis(labels, top, axis=1) == 2
    rets = np.take_along_axis(fwd_returns, top, axis=1)
    return float(prec.mean()), float(rets.mean())


def capped_top_mask(p, n, max_per_day=None):
    """Mask of the n highest values."""
    p = np.where(np.isfinite(p), p, -np.inf)
    eligible = np.isfinite(p)
    if max_per_day is not None:
        rank = np.argsort(np.argsort(-p, axis=1, kind='stable'), axis=1, kind='stable')
        eligible &= rank < max_per_day
    vals = np.where(eligible, p, -np.inf).ravel()
    n = int(min(n, eligible.sum()))
    mask = np.zeros(p.size, dtype=bool)
    if n > 0:
        mask[np.argpartition(-vals, n - 1)[:n]] = True
    return mask.reshape(p.shape)


def up_precision_at_coverage(p_up, labels, coverage=None, max_per_day=None):
    """Precision and lift of the 'up' calls at a fixed coverage."""
    coverage = config.UP_COVERAGE if coverage is None else coverage
    p, y = np.asarray(p_up, dtype=float), np.asarray(labels)
    if p.ndim != 2:
        if max_per_day is not None:
            raise ValueError("max_per_day needs [D, N] arrays")
        p, y = p.reshape(1, -1), y.reshape(1, -1)
    ok = (y >= 0) & np.isfinite(p)
    if not ok.any():
        return {'up_lift': 0.0, 'up_net_lift': 0.0, 'up_precision': 0.0, 'up_down_rate': 0.0, 'up_base_rate': 0.0,
                'up_threshold': np.nan, 'up_calls': 0, 'up_call_days': 0}
    n = max(1, int(round(coverage * ok.sum())))
    calls = capped_top_mask(np.where(ok, p, -np.inf), n, max_per_day)
    yv, yc = y[ok], y[calls]
    precision, base = float((yc == 2).mean()), float((yv == 2).mean())
    down, base_down = float((yc == 0).mean()), float((yv == 0).mean())
    return {'up_lift': precision - base, 'up_net_lift': (precision - down) - (base - base_down), 'up_precision': precision,
            'up_down_rate': down, 'up_base_rate': base, 'up_threshold': float(p[calls].min()), 'up_calls': int(calls.sum()),
            'up_call_days': int(calls.any(axis=1).sum())}


def evaluate_daily(probs, labels, fwd_returns, k=5):
    """Classification and ranking metrics of daily predictions."""
    probs, labels, fwd_returns = np.asarray(probs), np.asarray(labels), np.asarray(fwd_returns)
    preds = probs.argmax(axis=-1)
    scores = signal_score(probs)
    lab = labels >= 0
    if not lab.all():
        scores = np.where(lab, scores, np.nan)
        fwd_returns = np.where(lab, fwd_returns, np.nan)
    ic, ic_t = daily_rank_ic(scores, fwd_returns)
    prec_k, ret_k = topk_stats(scores, labels, np.nan_to_num(fwd_returns), k)
    return {
        'hybrid_f05': hybrid_f05(labels[lab], preds[lab]),
        'macro_f1': macro_f1(labels[lab], preds[lab]),
        'rank_ic': ic,
        'rank_ic_t': ic_t,
        f'top{k}_precision': prec_k,
        f'top{k}_mean_return': ret_k,
        **{key: v for key, v in up_precision_at_coverage(probs[..., 2], labels).items() if key != 'up_threshold'},
        **{f'{key}_capped': v for key, v in up_precision_at_coverage(probs[..., 2], labels, max_per_day=config.UP_MAX_PER_DAY).items()
           if key in ('up_lift', 'up_net_lift', 'up_precision', 'up_down_rate', 'up_call_days')},
    }
