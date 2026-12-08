"""Node features."""
import numpy as np
import pandas as pd
import pywt

from . import config

INDICATOR_NAMES = ['ret_1d', 'ret_5d', 'ret_20d', 'volatility_20d', 'sma_20_ratio', 'rsi_14', 'dollar_volume_z']
INDICATOR_NAMES_V2 = ['mom_12_1', 'ret_60d', 'dist_52w_high', 'beta_60', 'idio_vol_60', 'hl_range_20', 'gap_1d',
                      'intraday_1d', 'close_location', 'volume_ratio_20', 'rel_ret_5d', 'rank_mom_12_1', 'rank_ret_20d',
                      'rank_idio_vol', 'mkt_vol_20', 'mkt_ret_20', 'mkt_sma200_dist', 'mkt_breadth_50']
INDICATOR_NAMES_V3 = ['max_ret_21', 'skew_60', 'coskew_60', 'amihud_20', 'volume_trend_252', 'downside_beta_252',
                      'season_ret_21', 'rank_ret_5d']
FEATURE_SETS = ('v1', 'v2', 'v3')


def indicator_names(feature_set='v1'):
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Options: {FEATURE_SETS}")
    return (INDICATOR_NAMES + (INDICATOR_NAMES_V2 if feature_set in ('v2', 'v3') else [])
            + (INDICATOR_NAMES_V3 if feature_set == 'v3' else []))


def _market_close(md):
    """SPY close, or an equal-weight index if SPY is missing."""
    b = getattr(md, 'benchmarks', None) or {}
    if 'SPY' in b and b['SPY'] is not None and len(b['SPY']) == md.num_days:
        c = pd.Series(np.asarray(b['SPY']['Close'], dtype=float))
        if c.notna().mean() > 0.9:
            return c.ffill().bfill()
    r = pd.DataFrame(md.close).pct_change()
    if md.valid is not None:
        r = r.where(md.valid)
    return (1 + r.mean(axis=1).fillna(0.0)).cumprod()


def _cs_rank(df, valid=None):
    x = df.where(valid) if valid is not None else df
    return x.rank(axis=1, pct=True) - 0.5


def _v2_indicators(md, close, ret1):
    valid = pd.DataFrame(md.valid) if md.valid is not None else None
    out = {}
    out['mom_12_1'] = close.shift(21) / close.shift(252) - 1
    out['ret_60d'] = close.pct_change(60)
    out['dist_52w_high'] = close / close.rolling(252, min_periods=60).max() - 1
    m = _market_close(md).pct_change()
    cov = ret1.rolling(60, min_periods=40).cov(m)
    var_m = m.rolling(60, min_periods=40).var()
    beta = cov.div(var_m, axis=0)
    var_r = ret1.rolling(60, min_periods=40).var()
    out['beta_60'] = beta
    out['idio_vol_60'] = np.sqrt((var_r - beta.pow(2).mul(var_m, axis=0)).clip(lower=0))
    high, low, open_ = pd.DataFrame(md.high), pd.DataFrame(md.low), pd.DataFrame(md.open)
    out['hl_range_20'] = np.log(high / low).replace([np.inf, -np.inf], np.nan).rolling(20, min_periods=10).mean()
    out['gap_1d'] = open_ / close.shift(1) - 1
    out['intraday_1d'] = close / open_ - 1
    rng = (high - low).replace(0, np.nan)
    out['close_location'] = (close - low) / rng - 0.5
    vol = pd.DataFrame(md.volume).replace(0, np.nan)
    out['volume_ratio_20'] = np.log(vol / vol.rolling(20, min_periods=10).mean())
    out['rel_ret_5d'] = close.pct_change(5).sub(_market_close(md).pct_change(5), axis=0)
    out['rank_mom_12_1'] = _cs_rank(out['mom_12_1'], valid)
    out['rank_ret_20d'] = _cs_rank(close.pct_change(20), valid)
    out['rank_idio_vol'] = _cs_rank(out['idio_vol_60'], valid)
    mc = _market_close(md)
    mkt = {'mkt_vol_20': m.rolling(20, min_periods=10).std() * np.sqrt(252), 'mkt_ret_20': mc.pct_change(20),
           'mkt_sma200_dist': mc / mc.rolling(200, min_periods=50).mean() - 1}
    above = (close > close.rolling(50, min_periods=20).mean()).astype(float)
    if valid is not None:
        above = above.where(valid)
    mkt['mkt_breadth_50'] = above.mean(axis=1) - 0.5
    for k, v in mkt.items():
        out[k] = pd.DataFrame(np.repeat(v.to_numpy()[:, None], md.num_stocks, axis=1))
    return out


def _v3_indicators(md, close, ret1):
    valid = pd.DataFrame(md.valid) if md.valid is not None else None
    out = {}
    m = _market_close(md).pct_change()
    out['max_ret_21'] = ret1.rolling(21, min_periods=15).max()
    out['skew_60'] = ret1.rolling(60, min_periods=40).skew()
    m_dev2 = (m - m.rolling(60, min_periods=40).mean()) ** 2
    out['coskew_60'] = (ret1.rolling(60, min_periods=40).cov(m_dev2)
                        .div(ret1.rolling(60, min_periods=40).std(), axis=0)
                        .div(m.rolling(60, min_periods=40).var(), axis=0))
    dollar_vol = pd.DataFrame(md.close_split_adj * md.volume).replace(0, np.nan)
    amihud = np.log((ret1.abs() / dollar_vol).rolling(20, min_periods=10).mean() * 1e9)
    amihud = amihud.replace([np.inf, -np.inf], np.nan)
    if valid is not None:
        amihud = amihud.where(valid)
    out['amihud_20'] = amihud.sub(amihud.mean(axis=1), axis=0).div(amihud.std(axis=1) + 1e-8, axis=0)
    vol = pd.DataFrame(md.volume).replace(0, np.nan)
    out['volume_trend_252'] = np.log(vol.rolling(20, min_periods=10).mean() / vol.rolling(252, min_periods=60).mean())
    down = np.broadcast_to((m < 0).to_numpy()[:, None], ret1.shape)
    x = ret1.where(down)
    y = pd.DataFrame(np.where(x.notna(), m.to_numpy()[:, None], np.nan))
    n = x.notna().rolling(252, min_periods=60).sum()
    sx, sy = x.fillna(0).rolling(252, min_periods=60).sum(), y.fillna(0).rolling(252, min_periods=60).sum()
    sxy = (x * y).fillna(0).rolling(252, min_periods=60).sum()
    syy = (y * y).fillna(0).rolling(252, min_periods=60).sum()
    var_y = syy / n - (sy / n) ** 2
    out['downside_beta_252'] = ((sxy / n - sx / n * sy / n) / var_y.where(var_y > 0)).where(n >= 30)
    season = [close.shift(252 * k - 21) / close.shift(252 * k) - 1 for k in range(1, 6)]
    out['season_ret_21'] = pd.concat(season).groupby(level=0).mean().reindex(close.index)
    out['rank_ret_5d'] = _cs_rank(close.pct_change(5), valid)
    return out


def technical_indicators(md, feature_set='v1'):
    """Technical indicators [T, N, F], clipped to [-5, 5]."""
    close = pd.DataFrame(md.close)
    ind = {}
    ind['ret_1d'] = close.pct_change(1)
    ind['ret_5d'] = close.pct_change(5)
    ind['ret_20d'] = close.pct_change(20)
    ind['volatility_20d'] = ind['ret_1d'].rolling(window=20).std()
    sma_20 = close.rolling(window=20).mean()
    ind['sma_20_ratio'] = close / sma_20 - 1

    delta = close.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ema_up = up.ewm(com=13, adjust=False).mean()
    ema_down = down.ewm(com=13, adjust=False).mean()
    rs = ema_up / (ema_down + 1e-8)
    ind['rsi_14'] = (100 - (100 / (1 + rs))) / 100.0

    dollar_vol = np.log1p(md.close_split_adj * md.volume)
    dv = pd.DataFrame(dollar_vol).rolling(window=config.DOLLAR_VOLUME_WINDOW, min_periods=20).mean()
    if md.valid is not None:
        dv = dv.where(md.valid)
    ind['dollar_volume_z'] = dv.sub(dv.mean(axis=1), axis=0).div(dv.std(axis=1) + 1e-8, axis=0)

    if feature_set in ('v2', 'v3'):
        ind.update(_v2_indicators(md, close, ind['ret_1d']))
    if feature_set == 'v3':
        ind.update(_v3_indicators(md, close, ind['ret_1d']))
    out = np.stack([ind[k].to_numpy() for k in indicator_names(feature_set)], axis=-1)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -5.0, 5.0).astype(np.float32)


def price_window(close, t, lookback):
    """Z-scored price path of the last lookback days."""
    recent = close[t - lookback + 1: t + 1, :]
    m = recent.mean(axis=0)
    s = recent.std(axis=0) + 1e-6
    return np.nan_to_num((recent - m) / s).T


def wavelet_denoise_matrix(matrix, wavelet='db2', mode='soft'):
    """Wavelet denoising of one lookback window."""
    try:
        cA, cD = pywt.dwt(matrix, wavelet, axis=0)
        sigma = np.median(np.abs(cD), axis=0, keepdims=True) / 0.6745
        sigma = np.where(sigma > 0, sigma, np.std(cD, axis=0, keepdims=True) + 1e-6)
        thresh = sigma * np.sqrt(2 * np.log(max(2, matrix.shape[0])))
        cD_thresh = pywt.threshold(cD, value=thresh, mode=mode)
        clean_mat = pywt.idwt(cA, cD_thresh, wavelet, axis=0)[:matrix.shape[0], :]
        return np.nan_to_num(clean_mat)
    except Exception:
        return matrix


def compute_wavelet_features(matrix, wavelet='db2'):
    """Wavelet features of one window."""
    try:
        cA, cD = pywt.dwt(matrix, wavelet, axis=0)
        cD_energy = np.sum(cD ** 2, axis=0, keepdims=True).T
        cA_slope = (cA[-1:, :] - cA[:1, :]).T
        feats = np.hstack([cA.T, cD.T, cD_energy, cA_slope])
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return np.zeros((matrix.shape[1], 0))


def sector_onehot(sectors):
    """One-hot sector matrix and the sector names."""
    names = sorted(set(sectors))
    onehot = np.zeros((len(sectors), len(names)), dtype=np.float32)
    for i, s in enumerate(sectors):
        onehot[i, names.index(s)] = 1.0
    return onehot, names
