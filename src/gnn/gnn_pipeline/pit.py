"""S&P 500 experiment on the historical index membership."""
import os
import json
import time

import numpy as np
import pandas as pd
import torch

from . import config
from .data import MarketData, _fingerprint
from .snapshots import feature_validity
from .training import get_device, fit
from .losses import build_criterion

def _pit_dir():
    """Folder of the S&P 500 history data."""
    if os.environ.get('GNN_PIT_DIR'):
        return os.environ['GNN_PIT_DIR']
    cands = [os.path.join(r, 'datas', 'sp500_pit') for r in (config.PROJECT_ROOT, config.GNN_DIR, os.path.dirname(config.GNN_DIR))]
    return next((c for c in cands if os.path.exists(os.path.join(c, 'pit_ohlcv.parquet'))), cands[0])


PIT_DIR = _pit_dir()
PIT_FIRST_TEST_YEAR = 2005
PIT_TRAIN_WINDOW_YEARS = 4
PIT_HPO_END = '2003-07-01'
PIT_HPO_TRAIN_YEARS = 5
PIT_HPO_EVERY = 5
PIT_MIN_HISTORY_DAYS = 252
PIT_PRE_DAYS = 400
PIT_POST_DAYS = 10
PIT_MAX_STOCKS = int(os.environ.get('PIT_MAX_STOCKS', '0'))
PIT_UNIVERSE_FILE = os.environ.get('PIT_UNIVERSE_FILE')
PIT_SECTORS_FILE = os.environ.get('PIT_SECTORS_FILE')
PIT_TRAIN_START = os.environ.get('PIT_TRAIN_START')


def _fixed_universe():
    if not PIT_UNIVERSE_FILE:
        return None
    with open(PIT_UNIVERSE_FILE, encoding='utf-8') as f:
        return [x.strip() for x in f if x.strip() and not x.startswith('#')]


def _sectors(symbols):
    if not PIT_SECTORS_FILE:
        return None
    with open(PIT_SECTORS_FILE, encoding='utf-8') as f:
        info = json.load(f)
    return [str(info.get(s, info.get(s.replace('.', '-'), {})).get('sector', 'Unknown')) for s in symbols]
FIELDS = ['Open', 'High', 'Low', 'Close', 'Volume', 'CloseSplitAdj']


CLEAN_MAX_JUMP = 0.40
CLEAN_REVERT_TOL = 0.10
CLEAN_MAX_FIXES = 20


def clean_prices(wide, max_jump=CLEAN_MAX_JUMP, revert_tol=CLEAN_REVERT_TOL, max_fixes=CLEAN_MAX_FIXES):
    """Repairs obvious vendor errors in old Yahoo histories."""
    C, O, H, L = (wide[f].copy() for f in ('Close', 'Open', 'High', 'Low'))
    up, lo = 1 + max_jump, 1 / (1 + max_jump)
    prev, nxt = C.shift(1), C.shift(-1)
    jump = C / prev
    spike = ((jump > up) | (jump < lo)) & ((nxt / prev - 1).abs() <= revert_tol)
    fix_c = np.sqrt(prev * nxt)
    C = C.mask(spike, fix_c)
    for X in (O, H, L):
        X.mask(spike, C, inplace=True)
    prev = C.shift(1)
    bad_open = ((O / C > up) | (O / C < lo)) & ((O / prev > up) | (O / prev < lo))
    O = O.mask(bad_open, prev)
    top, bot = np.maximum(O, C), np.minimum(O, C)
    bad_hl = (H > top * up) | (L < bot * lo)
    H = H.mask(H > top * up, top)
    L = L.mask(L < bot * lo, bot)
    n = spike.sum() + bad_open.sum() + bad_hl.sum()
    drop = list(n[n > max_fixes].index)
    out = dict(wide)
    out.update({'Close': C, 'Open': O, 'High': H, 'Low': L})
    out = {f: x.drop(columns=drop) for f, x in out.items()}
    rep = pd.DataFrame({'close spikes': spike.sum(), 'bad opens': bad_open.sum(), 'bad high/low': bad_hl.sum(), 'total': n})
    rep['dropped'] = rep.index.isin(drop)
    return out, rep[rep['total'] > 0].sort_values('total', ascending=False)


class Pool:
    """All prices on the SPY trading calendar and the membership."""

    def __init__(self, pit_dir=None, sources=('yahoo', 'tiingo'), verbose=True, clean=True):
        d = pit_dir or PIT_DIR
        self.sources = tuple(sources)
        long = pd.read_parquet(os.path.join(d, 'pit_ohlcv.parquet'))
        long = long[long['source'].isin(self.sources)]
        bench = pd.read_parquet(os.path.join(d, 'benchmarks_ohlcv.parquet'))
        bench['Date'] = pd.to_datetime(bench['Date'])
        spy = bench[bench.symbol == 'SPY'].set_index('Date').sort_index()
        self.dates = pd.DatetimeIndex(spy.index)
        long['Date'] = pd.to_datetime(long['Date'])
        self.wide = {f: long.pivot(index='Date', columns='symbol', values=f).reindex(self.dates) for f in FIELDS}
        self.cleaning = None
        if clean:
            self.wide, self.cleaning = clean_prices(self.wide)
        self.symbols = list(self.wide['Close'].columns)
        self.benchmarks = {s: g.set_index('Date')[['Open', 'High', 'Low', 'Close', 'Volume']].reindex(self.dates)
                           for s, g in bench.groupby('symbol')}
        m = pd.read_csv(os.path.join(d, 'membership.csv'), parse_dates=['date']).sort_values('date')
        m['tickers'] = m['tickers'].str.split(',').apply(lambda t: [x.strip() for x in t if x.strip()])
        self.membership = m.reset_index(drop=True)
        sp = pd.read_csv(os.path.join(d, 'pit_symbols.csv'), parse_dates=['spell_start', 'spell_end'])
        self.spells = sp
        if verbose:
            print(f"Pool: {len(self.symbols)} tickers with prices ({'+'.join(self.sources)}), "
                  f"{self.dates[0].date()} -> {self.dates[-1].date()}"
                  + (f" | cleaning: {int(self.cleaning['total'].sum())} repairs in {len(self.cleaning)} tickers, "
                     f"{int(self.cleaning['dropped'].sum())} dropped" if self.cleaning is not None else ''))

    def members_on(self, date):
        """The index members on `date` (the last membership row on or before it)."""
        row = self.membership[self.membership.date <= pd.Timestamp(date)]
        return list(row.iloc[-1].tickers) if len(row) else list(self.membership.iloc[0].tickers)

    def covered(self, ticker, date):
        """True if the membership spell has prices."""
        s = self.spells
        r = s[(s.ticker == ticker) & (s.spell_start <= date) & (s.spell_end >= date)]
        return bool(len(r)) and r.iloc[0].source in self.sources and ticker in self.wide['Close'].columns

    def t_before(self, date):
        """Index of the last trading day strictly before `date`."""
        return int(np.searchsorted(self.dates.values, pd.Timestamp(str(date)).to_datetime64())) - 1


def universe(pool, date, min_history=PIT_MIN_HISTORY_DAYS):
    """Tradable members on the given date."""
    date = pd.Timestamp(date)
    t0 = pool.t_before(date)
    fixed = _fixed_universe()
    members = fixed if fixed is not None else pool.members_on(date)
    close = pool.wide['Close']
    with_data, used = [], []
    for t in members:
        if fixed is not None:
            if t not in close.columns:
                continue
        elif not pool.covered(t, date):
            continue
        with_data.append(t)
        hist = close[t].iloc[max(0, t0 - min_history + 1): t0 + 1]
        if len(hist) == min_history and hist.notna().all():
            used.append(t)
    if PIT_MAX_STOCKS:
        used = sorted(used)[:PIT_MAX_STOCKS]
    stats = {'date': date.date(), 'members': len(members), 'with_prices': len(with_data), 'used': len(used),
             'short_history': len(with_data) - len(used), 'no_prices': len(members) - len(with_data)}
    return sorted(used), stats


def market_data(pool, symbols, start, end, sectors=None):
    """MarketData of the symbols with a validity mask."""
    idx = (pool.dates >= pd.Timestamp(start)) & (pool.dates <= pd.Timestamp(end))
    dates = pool.dates[idx]
    w = {f: pool.wide[f].loc[dates, symbols] for f in FIELDS}
    valid = w['Close'].notna().to_numpy()
    mats = {}
    for f in FIELDS:
        x = w[f]
        mats[f] = (x.fillna(0.0) if f == 'Volume' else x.ffill().bfill()).to_numpy(dtype=np.float64)
    bench = {s: b.loc[dates] for s, b in pool.benchmarks.items()}
    md = MarketData(dates=pd.DatetimeIndex(dates), symbols=list(symbols), open=mats['Open'], high=mats['High'],
                    low=mats['Low'], close=mats['Close'], volume=mats['Volume'], close_split_adj=mats['CloseSplitAdj'],
                    sectors=sectors or ['Unknown'] * len(symbols), benchmarks=bench, valid=valid)
    md.fingerprint = _fingerprint(md)
    return md


def fold_boundaries(year, train_window_years=PIT_TRAIN_WINDOW_YEARS):
    """Sliding window boundaries of the fold of test year Y."""
    val = pd.Timestamp(f"{year - 2}-07-01")
    train = pd.Timestamp(PIT_TRAIN_START) if PIT_TRAIN_START else val - pd.DateOffset(years=int(train_window_years))
    return {'train': train.strftime('%Y-%m-%d'), 'val': val.strftime('%Y-%m-%d'),
            'calib': f"{year - 1}-07-01", 'test': f"{year}-01-01"}


def fold_market_data(pool, year, train_window_years=PIT_TRAIN_WINDOW_YEARS):
    """Market data, boundaries and universe stats of one fold."""
    b = fold_boundaries(year, train_window_years)
    syms, stats = universe(pool, f"{year}-01-01")
    t_train = pool.t_before(b['train']) + 1
    start = pool.dates[max(0, t_train - PIT_PRE_DAYS)]
    t_end = min(len(pool.dates) - 1, pool.t_before(f"{year + 1}-01-01") + PIT_POST_DAYS)
    md = market_data(pool, syms, start, pool.dates[t_end], sectors=_sectors(syms))
    return md, b, stats


def hpo_blocks(years, every=PIT_HPO_EVERY):
    """{block start year: HPO end date}."""
    first = min(years)
    return {b: f"{b - 2}-07-01" for b in range(first, max(years) + 1, every)}


def block_of(year, blocks):
    return max(b for b in blocks if b <= year)


def hpo_market_data(pool, hpo_end=PIT_HPO_END, train_years=PIT_HPO_TRAIN_YEARS):
    """Data of the HPO, only the days before hpo_end."""
    syms, stats = universe(pool, hpo_end)
    train = pd.Timestamp(hpo_end) - pd.DateOffset(years=train_years)
    t_train = pool.t_before(train) + 1
    start = pool.dates[max(0, t_train - PIT_PRE_DAYS)]
    md = market_data(pool, syms, start, pool.dates[pool.t_before(hpo_end)])
    return md, {'train': train.strftime('%Y-%m-%d'), 'val': hpo_end}, stats


def _fold_dir(name):
    from .trainer import PREDICTION_DIR
    d = os.path.join(PREDICTION_DIR, 'pit_folds', name)
    os.makedirs(d, exist_ok=True)
    return d


def _shuffled(y, positions, gen):
    y = y.clone()
    block = y[positions].flatten()
    keep = block >= 0
    vals = block[keep]
    block[keep] = vals[torch.randperm(vals.numel(), generator=gen).to(vals.device)]
    y[positions] = block.view(len(positions), -1)
    return y


def run_pit_walk_forward(model_name, params, pool, years, settings, name=None, control=False, device=None,
                         train_window_years=PIT_TRAIN_WINDOW_YEARS, retrain_every=1):
    """Trains the model per test year and saves the predictions (resumable)."""
    from .trainer import PreparedData, train_single, predictions_frame, _run_id, _new_model, _cleanup, PREDICTION_DIR
    device = device or get_device()
    name = name or f"{model_name}{'_shuffled' if control else ''}{settings.tag}_pit"
    real_name = f"{model_name}{settings.tag}_pit"
    fdir = _fold_dir(name)
    run_id = _run_id(name)
    summaries = []
    first = min(years)
    for year in years:
        p_year = params[year] if isinstance(params, dict) and year in params else params
        train_year = first + ((year - first) // retrain_every) * retrain_every
        out = os.path.join(fdir, f"{year}.parquet")
        meta_path = os.path.join(fdir, f"{year}.json")
        if os.path.exists(out) and os.path.exists(meta_path):
            with open(meta_path, encoding='utf-8') as f:
                summaries.append(json.load(f))
            print(f"   {year}: done earlier ({summaries[-1]['universe']['used']} stocks)")
            continue
        t0 = time.time()
        params_y = p_year
        md, bounds, stats = fold_market_data(pool, year, train_window_years)
        weights = os.path.join(fdir, f"{train_year}.pt")
        oom_retries = 0
        while True:
            try:
                data = PreparedData(md, params_y, device, boundaries=bounds)
                if train_year != year:
                    if not os.path.exists(weights):
                        raise FileNotFoundError(f"{weights} missing: run the folds from {train_year} first")
                    ck = torch.load(weights, map_location='cpu', weights_only=False)
                    params_y = ck['params']
                    model = _new_model(model_name, params_y, data, device)
                    model.load_state_dict(ck['state'])
                    val_score, epochs = float('nan'), int(ck['best_epoch'])
                elif not control:
                    model, res = train_single(model_name, params_y, data, settings, device)
                    val_score, epochs = float(res.best_score), int(res.best_epoch)
                else:
                    real_meta = os.path.join(_fold_dir(real_name), f"{year}.json")
                    epochs = json.load(open(real_meta, encoding='utf-8'))['best_epoch'] if os.path.exists(real_meta) else 10
                    gen = torch.Generator(device='cpu').manual_seed(settings.seed + year)
                    tr = data.train.store.view(y=_shuffled(data.train.store.y, data.train.positions, gen))
                    va = data.view_of('val', y=_shuffled(data.export_store.y, data.val.positions, gen))
                    model = _new_model(model_name, params_y, data, device)
                    fit(model, tr, va, build_criterion(model_name, params_y, data.class_weights), params_y, max_epochs=epochs,
                        patience=epochs + 1, monitor=settings.monitor, seed=settings.seed)
                    val_score = float('nan')
                break
            except torch.cuda.OutOfMemoryError:
                if oom_retries >= 3 or train_year != year:
                    raise
                oom_retries += 1
                model = data = None
                _cleanup()
                bs = int(params_y.get('batch_size', 64))
                params_y = {**params_y, 'batch_size': max(1, bs // 2)}
                from .notify import send
                msg = (f"{name} {year}: GPU out of memory, retry {oom_retries}/3 with batch_size "
                       f"{bs} -> {params_y['batch_size']}")
                print(f"   {msg}")
                send(msg)
                time.sleep(60)
        if train_year == year:
            torch.save({'state': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'params': params_y,
                        'best_epoch': epochs}, weights)
        days = [i for i, (s, d) in enumerate(zip(data.export_store.splits, data.export_store.dates))
                if s == 'calib' or (s == 'test' and d.startswith(str(year)))]
        df = predictions_frame(model, data, name, run_id, fold=year, view=data.export_store.view(days))
        ok = feature_validity(md)
        pos = {d: i for i, d in enumerate(md.dates.strftime('%Y-%m-%d'))}
        sym = {s: i for i, s in enumerate(md.symbols)}
        valid = ok[df['date'].map(pos).to_numpy(), df['symbol'].map(sym).to_numpy()]
        df.loc[~valid, ['prob_down', 'prob_neutral', 'prob_up']] = np.nan
        df['valid'] = valid
        df.to_parquet(out, index=False)
        summary = {'test_year': year, 'trained_in': train_year, 'boundaries': bounds, 'universe': {k: (str(v) if k == 'date' else v) for k, v in stats.items()},
                   'val_score': val_score, 'best_epoch': epochs, 'test_days': int((df['split'] == 'test').sum() / len(md.symbols)),
                   'oom_retries': oom_retries, 'batch_size': params_y.get('batch_size'),
                   'minutes': round((time.time() - t0) / 60, 1)}
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
        summaries.append(summary)
        from .notify import send
        send(f"{name} | {year} done ({len(summaries)}/{len(years)}): {stats['used']} stocks, val {val_score:+.4f} "
             f"(epoch {epochs}), {summary['minutes']} min")
        print(f"   {year}: {stats['used']} stocks ({stats['no_prices']} members without prices, {stats['short_history']} too new) | "
              f"train {bounds['train']} -> {bounds['val']} | val {settings.monitor} {val_score:+.4f} (epoch {epochs}) | "
              f"{summary['minutes']} min")
        del model, data
        _cleanup()
    frames = [pd.read_parquet(os.path.join(fdir, f"{y}.parquet")) for y in years if os.path.exists(os.path.join(fdir, f"{y}.parquet"))]
    path = os.path.join(PREDICTION_DIR, f"{name}_predictions.parquet")
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)
    with open(os.path.join(PREDICTION_DIR, f"{name}_summary.json"), 'w', encoding='utf-8') as f:
        json.dump({'model_name': model_name, 'name': name, 'control': control, 'params': params, 'retrain_every': retrain_every,
                   'sources': list(pool.sources), 'train_window_years': train_window_years, 'folds': summaries},
                  f, indent=2, default=str)
    print(f"   {path}")
    from .notify import send
    send(f"{name}: all {len(summaries)} years finished")
    return path


class PITPredictions:
    """Test predictions of all folds with the threshold of every fold."""

    def __init__(self, path, coverage=None, max_per_day=None):
        from .evaluation import coverage_threshold
        coverage = coverage or config.UP_COVERAGE
        max_per_day = config.UP_MAX_PER_DAY if max_per_day is None else max_per_day
        df = pd.read_parquet(path)
        test = df[df['split'] == 'test']
        self.dates = np.array(sorted(test['date'].unique()))
        self.symbols = sorted(df['symbol'].unique())
        D, N = len(self.dates), len(self.symbols)
        di = {d: i for i, d in enumerate(self.dates)}
        si = {s: i for i, s in enumerate(self.symbols)}
        self.probs = np.full((D, N, 3), np.nan, dtype=np.float32)
        self.member = np.zeros((D, N), dtype=bool)
        r, c = test['date'].map(di).to_numpy(), test['symbol'].map(si).to_numpy()
        self.probs[r, c] = test[['prob_down', 'prob_neutral', 'prob_up']].to_numpy()
        self.member[r, c] = True
        self.fold = np.zeros(D, dtype=int)
        self.fold[r] = test['fold'].to_numpy()
        self.taus = {}
        for y, g in df[df['split'] == 'calib'].groupby('fold'):
            dd = sorted(g['date'].unique())
            ss = sorted(g['symbol'].unique())
            p = g.pivot(index='date', columns='symbol', values='prob_up').reindex(index=dd, columns=ss).to_numpy()
            self.taus[int(y)] = coverage_threshold(p, coverage, max_per_day)
        self.max_per_day = max_per_day

    def hard(self):
        """'up' calls of every test day."""
        from .evaluation import up_calls
        out = np.ones(self.probs.shape[:2], dtype=int)
        for y, tau in self.taus.items():
            m = self.fold == y
            out[m] = up_calls(self.probs[m][..., 2], tau, self.max_per_day)
        return out


def backtest_market_data(pool, pred):
    """Market data of every predicted symbol over the test period."""
    keep = [i for i, s in enumerate(pred.symbols) if s in pool.wide['Close'].columns]
    if len(keep) < len(pred.symbols):
        print(f"   {len(pred.symbols) - len(keep)} symbols without (clean) prices removed from the predictions: "
              f"{[s for s in pred.symbols if s not in pool.wide['Close'].columns]}")
        pred.symbols = [pred.symbols[i] for i in keep]
        pred.probs, pred.member = pred.probs[:, keep], pred.member[:, keep]
    t0 = pool.t_before(pred.dates[0]) - 5
    t1 = min(len(pool.dates) - 1, pool.t_before(pd.Timestamp(str(pred.dates[-1])) + pd.Timedelta(days=1)) + PIT_POST_DAYS)
    return market_data(pool, pred.symbols, pool.dates[max(0, t0)], pool.dates[t1])


def member_equal_weight(md, pred, execution='next_open'):
    """Equal-weight portfolio of the year's members."""
    pos = {d: i for i, d in enumerate(md.dates.strftime('%Y-%m-%d'))}
    t = np.array([pos[d] for d in pred.dates])
    if execution == 'moc':
        ok = t + 1 < len(md.close)
        r = md.close[t[ok] + 1] / md.close[t[ok]] - 1
    else:
        ok = t + 2 < len(md.open)
        r = md.open[t[ok] + 2] / md.open[t[ok] + 1] - 1
    return np.array([np.nanmean(row[m]) if m.any() else 0.0 for row, m in zip(r, pred.member[ok])])
