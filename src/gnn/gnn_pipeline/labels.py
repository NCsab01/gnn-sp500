"""Next-day labels: 0 = down, 1 = neutral, 2 = up."""
import numpy as np

LABEL_STRATEGIES = ['fixed', 'quantile', 'cs_quantile']
NO_LABEL = -1


def next_day_returns(close):
    """fwd[t] = close[t+1] / close[t] - 1 (NaN on the last day)."""
    return forward_returns(close, 1)


def forward_returns(close, horizon=1):
    """Forward returns over the horizon."""
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    fwd = np.full_like(close, np.nan, dtype=float)
    fwd[:-horizon] = close[horizon:] / close[:-horizon] - 1.0
    return fwd


def make_labels(fwd, strategy='quantile', fixed_threshold=0.015, quantile_cutoff=0.333, fit_mask=None):
    """Direction labels with fixed, pooled quantile or cross-sectional thresholds."""
    labels = np.ones(fwd.shape, dtype=np.int64)
    if strategy == 'fixed':
        labels[fwd < -fixed_threshold] = 0
        labels[fwd >= fixed_threshold] = 2
    elif strategy == 'quantile':
        if fit_mask is None:
            raise ValueError("'quantile' labels need fit_mask (the train days) for the thresholds")
        pool = fwd[fit_mask].ravel()
        pool = pool[np.isfinite(pool)]
        q_low, q_high = np.quantile(pool, quantile_cutoff), np.quantile(pool, 1.0 - quantile_cutoff)
        labels[fwd < q_low] = 0
        labels[fwd >= q_high] = 2
    elif strategy == 'cs_quantile':
        with np.errstate(invalid='ignore'):
            n_valid = np.isfinite(fwd).sum(axis=1, keepdims=True)
            ranks = np.argsort(np.argsort(np.where(np.isfinite(fwd), fwd, np.inf), axis=1), axis=1)
            pct = (ranks + 0.5) / np.maximum(n_valid, 1)
        labels[pct < quantile_cutoff] = 0
        labels[pct > 1.0 - quantile_cutoff] = 2
    else:
        raise ValueError(f"Unknown label_strategy '{strategy}'. Options: {LABEL_STRATEGIES}")
    labels[~np.isfinite(fwd)] = NO_LABEL
    return labels
