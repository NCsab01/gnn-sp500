"""Dynamic correlation graph."""
import numpy as np
import torch

from . import config


def log_returns(close):
    r = np.zeros_like(close)
    r[1:] = np.log(close[1:] / close[:-1])
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def rolling_neighbors(close, window=config.CORR_WINDOW, min_periods=config.CORR_MIN_PERIODS,
                      k_max=config.MAX_K_NEIGHBORS):
    """Strongest correlated neighbors of every stock on every day."""
    rets = log_returns(close)
    T, N = close.shape
    k_max = min(k_max, N - 1)
    nbr_idx = np.zeros((T, N, k_max), dtype=np.int64)
    nbr_corr = np.zeros((T, N, k_max), dtype=np.float32)
    for t in range(T):
        start = max(1, t + 1 - window)
        hist = rets[start: t + 1]
        if hist.shape[0] < min_periods:
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            c = np.abs(np.nan_to_num(np.corrcoef(hist, rowvar=False), nan=0.0))
        np.fill_diagonal(c, -1.0)
        idx = np.argsort(-c, axis=1)[:, :k_max]
        nbr_idx[t] = idx
        nbr_corr[t] = np.take_along_axis(c, idx, axis=1).clip(min=0.0)
    return nbr_idx, nbr_corr


def build_edges(nbr_idx_t, nbr_corr_t, k_neighbors, min_corr, min_degree):
    """Graph of one day."""
    k = min(k_neighbors, nbr_idx_t.shape[1])
    idx = nbr_idx_t[:, :k]
    corr = nbr_corr_t[:, :k]
    rank = np.arange(k)[None, :]
    keep = ((rank < min(min_degree, k)) | (corr >= min_corr)) & (corr > 0)
    targets = np.repeat(np.arange(idx.shape[0])[:, None], k, axis=1)[keep]
    sources = idx[keep]
    edge_index = torch.as_tensor(np.stack([sources, targets]), dtype=torch.long)
    edge_attr = torch.as_tensor(corr[keep], dtype=torch.float)
    return edge_index, edge_attr


def random_sources(edge_index, valid, rng):
    """Random graph with the same in-degrees and edge weights."""
    tgt = edge_index[1].numpy()
    if len(tgt) == 0:
        return edge_index
    cand = np.flatnonzero(valid) if valid is not None else np.arange(int(edge_index.max()) + 1)
    src = cand[rng.integers(0, len(cand), size=len(tgt))]
    same = src == tgt
    while same.any():
        src[same] = cand[rng.integers(0, len(cand), size=int(same.sum()))]
        same = src == tgt
    return torch.as_tensor(np.stack([src, tgt]), dtype=torch.long)
