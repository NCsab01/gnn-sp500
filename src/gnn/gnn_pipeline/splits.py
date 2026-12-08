"""Date-based train, val, calib and test splits with embargo."""
import numpy as np
import pandas as pd

from . import config

WARMUP = 'warmup'
EMBARGO = 'embargo'
LIVE = 'live'


def assign_splits(dates, boundaries=None, embargo=config.EMBARGO_DAYS, warmup=config.MAX_LOOKBACK):
    """Split of every trading day with embargo gaps."""
    boundaries = boundaries or config.SPLIT_BOUNDARIES
    dates = pd.DatetimeIndex(dates)
    blocks = sorted(((pd.Timestamp(d), name) for name, d in boundaries.items()), key=lambda x: x[0])
    split = np.full(len(dates), WARMUP, dtype=object)
    starts = []
    for (start, name), nxt in zip(blocks, blocks[1:] + [(None, None)]):
        mask = dates >= start
        if nxt[0] is not None:
            mask &= dates < nxt[0]
        split[mask] = name
        starts.append(int(np.searchsorted(dates.values, start.to_datetime64())))

    for s in starts[1:]:
        split[max(0, s - embargo): s] = EMBARGO
    split[:warmup] = WARMUP
    split[-1] = LIVE
    return split


def split_summary(dates, split):
    """First and last date and number of days of every block."""
    dates = pd.DatetimeIndex(dates)
    rows = []
    for name in pd.unique(split):
        idx = np.where(split == name)[0]
        rows.append({'split': name, 'first': dates[idx[0]].date(), 'last': dates[idx[-1]].date(), 'days': len(idx)})
    return pd.DataFrame(rows).sort_values('first').reset_index(drop=True)
