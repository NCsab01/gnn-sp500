"""Daily S&P 500 membership since 1996 and the OHLCV prices of every member, delisted ones included."""
import os
import sys
import json
import time
import ssl
import zipfile
import argparse
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'sp500_pit')
START = '1996-01-01'
MEMBERSHIP_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                  "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
TIINGO_TICKERS_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
TIINGO_PRICES_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices?startDate={start}&format=json"
TIINGO_PER_HOUR = 50
TIINGO_MAX_SYMBOLS = 480
BENCHMARKS = ['SPY', 'RSP']
COVER_TOLERANCE_DAYS = 10
MIN_OVERLAP_DAYS = 365
COLS = ['Open', 'High', 'Low', 'Close', 'Volume', 'CloseSplitAdj']

RENAMES = {}


def _ssl_context():
    """SSL context with certifi's CA bundle when it is installed."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def path(*p):
    return os.path.join(OUT, *p)


def download_membership():
    os.makedirs(OUT, exist_ok=True)
    dst = path('membership.csv')
    urllib.request.urlretrieve(MEMBERSHIP_URL, dst)
    m = load_membership()
    print(f"membership: {len(m)} rows, {m.date.iloc[0].date()} -> {m.date.iloc[-1].date()}, "
          f"{m.tickers.apply(len).min()}-{m.tickers.apply(len).max()} members per row -> {dst}")


def load_membership():
    m = pd.read_csv(path('membership.csv'), parse_dates=['date']).sort_values('date').reset_index(drop=True)
    m['tickers'] = m['tickers'].str.split(',').apply(lambda t: sorted(set(x.strip() for x in t if x.strip())))
    return m


def membership_spells(m, end=None):
    """{ticker: [(first date, last date)]} of the continuous membership periods."""
    end = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
    spells, open_ = {}, {}
    dates = list(m.date) + [end]
    for k, (d, ts) in enumerate(zip(m.date, m.tickers)):
        nxt = dates[k + 1]
        cur = set(ts)
        for t in list(open_):
            if t not in cur:
                spells.setdefault(t, []).append((open_.pop(t), d - pd.Timedelta(days=1)))
        for t in cur:
            open_.setdefault(t, d)
        if k == len(m) - 1:
            for t, s in open_.items():
                spells.setdefault(t, []).append((s, nxt))
    return spells


def yahoo_symbol(ticker):
    return ticker.replace('.', '-')


def _yahoo_frames(df, chunk):
    """yf.download output -> {symbol: DataFrame}."""
    out = {}
    multi = isinstance(df.columns, pd.MultiIndex)
    for s in chunk:
        try:
            g = pd.DataFrame({c: (df[c][s] if multi else df[c]) for c in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']})
        except KeyError:
            continue
        g = g.dropna(subset=['Close'])
        if g.empty:
            continue
        f = (g['Adj Close'] / g['Close']).fillna(1.0)
        o = g[['Open', 'High', 'Low', 'Close']].mul(f, axis=0)
        o['Volume'] = g['Volume']
        o['CloseSplitAdj'] = g['Close']
        out[s] = o
    return out


def download_yahoo():
    import yfinance as yf
    m = load_membership()
    tickers = sorted(set(t for ts in m.tickers for t in ts) | set(RENAMES.values()))
    syms = sorted(set(yahoo_symbol(t) for t in tickers)) + BENCHMARKS
    frames = {}
    for k in range(0, len(syms), 60):
        chunk = syms[k:k + 60]
        for attempt in range(3):
            try:
                df = yf.download(chunk, start=START, auto_adjust=False, progress=False, threads=True, group_by='column')
                break
            except Exception as e:
                print('  retry:', e)
                time.sleep(10 * (attempt + 1))
        frames.update(_yahoo_frames(df, chunk))
        print(f"  Yahoo {min(k + 60, len(syms))}/{len(syms)} | with data: {len(frames)}", flush=True)
        time.sleep(1)
    long = pd.concat([f.assign(symbol=s) for s, f in frames.items()]).rename_axis('Date').reset_index()
    long['Date'] = pd.to_datetime(long['Date']).dt.tz_localize(None).dt.normalize()
    long.to_parquet(path('yahoo_raw.parquet'), index=False)
    print(f"Yahoo: {len(frames)} of {len(syms)} symbols have data -> {path('yahoo_raw.parquet')}")


def covers(first, last, spells):
    """True if a price history covers every membership spell of the ticker."""
    if first is None or pd.isna(first):
        return False
    tol = pd.Timedelta(days=COVER_TOLERANCE_DAYS)
    recent = pd.Timestamp.today().normalize() - pd.Timedelta(days=7)
    for s, e in spells:
        end = min(e, recent)
        if first > end - pd.Timedelta(days=MIN_OVERLAP_DAYS) or last < end - tol:
            return False
    return True


def _ranges(long):
    g = long.groupby('symbol')['Date']
    return g.min(), g.max()


def tiingo_supported():
    dst = path('tiingo_supported_tickers.zip')
    if not os.path.exists(dst):
        with urllib.request.urlopen(TIINGO_TICKERS_URL, context=_ssl_context()) as r, open(dst, 'wb') as f:
            f.write(r.read())
    st = pd.read_csv(zipfile.ZipFile(dst).open('supported_tickers.csv'), parse_dates=['startDate', 'endDate'])
    st = st[st.priceCurrency.eq('USD') & st.assetType.eq('Stock')]
    st['ticker'] = st['ticker'].astype(str).str.upper()
    return st


def tiingo_todo():
    """Members whose spell Yahoo does not cover but Tiingo does."""
    m = load_membership()
    spells = membership_spells(m)
    y = pd.read_parquet(path('yahoo_raw.parquet'))
    yf_first, yf_last = _ranges(y)
    st = tiingo_supported()
    todo = []
    for t, sp in spells.items():
        s = yahoo_symbol(t)
        rows = st[st.ticker.isin({t.upper(), s.upper()})]
        for spell in sp:
            if covers(yf_first.get(s), yf_last.get(s), [spell]):
                continue
            if any(covers(r.startDate, r.endDate if pd.notna(r.endDate) else pd.Timestamp.today(), [spell])
                   for r in rows.itertuples()):
                todo.append(t)
                break
    return sorted(todo)


def download_tiingo():
    key = os.environ.get('TIINGO_API_KEY')
    if not key:
        sys.exit("TIINGO_API_KEY is not set (create a free account at tiingo.com, then: setx TIINGO_API_KEY \"<token>\" "
                 "and open a new terminal)")
    os.makedirs(path('tiingo_raw'), exist_ok=True)
    todo = tiingo_todo()
    done = {os.path.splitext(f)[0] for f in os.listdir(path('tiingo_raw'))}
    left = [t for t in todo if t not in done]
    print(f"Tiingo: {len(todo)} tickers needed, {len(todo) - len(left)} already downloaded, {len(left)} to go "
          f"(~{len(left) / TIINGO_PER_HOUR:.1f} h at {TIINGO_PER_HOUR} requests/hour)")
    if len(todo) > TIINGO_MAX_SYMBOLS:
        print(f"more than {TIINGO_MAX_SYMBOLS} symbols: only the first {TIINGO_MAX_SYMBOLS} this month (free-tier limit)")
        left = [t for t in left if todo.index(t) < TIINGO_MAX_SYMBOLS]
    pause = 3600.0 / TIINGO_PER_HOUR + 1.0
    for k, t in enumerate(left):
        url = TIINGO_PRICES_URL.format(ticker=yahoo_symbol(t).lower(), start=START)
        req = urllib.request.Request(url, headers={'Content-Type': 'application/json', 'Authorization': f'Token {key}'})
        try:
            with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print("  rate limit reached: waiting 1 hour")
                time.sleep(3600)
                continue
            if e.code in (401, 403):
                sys.exit(f"HTTP {e.code} from Tiingo: the API token is wrong or not allowed (check TIINGO_API_KEY)")
            data = {'error': f"HTTP {e.code}"}
        except Exception as e:
            print(f"  [{k + 1}/{len(left)}] {t}: network error, will be retried next run ({e})", flush=True)
            time.sleep(pause)
            continue
        with open(path('tiingo_raw', f"{t}.json"), 'w', encoding='utf-8') as f:
            json.dump(data, f)
        n = len(data) if isinstance(data, list) else 0
        print(f"  [{k + 1}/{len(left)}] {t}: {n} days" + (f" ({data.get('error')})" if isinstance(data, dict) else ''), flush=True)
        if k < len(left) - 1:
            time.sleep(pause)


def tiingo_long():
    rows = []
    d = path('tiingo_raw')
    if not os.path.isdir(d):
        return pd.DataFrame(columns=['Date', 'symbol'] + COLS)
    for f in sorted(os.listdir(d)):
        with open(os.path.join(d, f), encoding='utf-8') as fh:
            data = json.load(fh)
        if not isinstance(data, list) or not data:
            continue
        g = pd.DataFrame(data)
        g['Date'] = pd.to_datetime(g['date']).dt.tz_localize(None).dt.normalize()
        g = g.sort_values('Date')
        later = g['splitFactor'][::-1].cumprod()[::-1].shift(-1).fillna(1.0)
        o = pd.DataFrame({'Date': g['Date'], 'Open': g['adjOpen'], 'High': g['adjHigh'], 'Low': g['adjLow'],
                          'Close': g['adjClose'], 'Volume': g['volume'] * later, 'CloseSplitAdj': g['close'] / later})
        rows.append(o.assign(symbol=os.path.splitext(f)[0]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['Date', 'symbol'] + COLS)


def spell_source(sym, ticker, date):
    """Price source of the spell that contains date ('yahoo', 'tiingo' or 'missing')."""
    r = sym[(sym.ticker == ticker) & (pd.to_datetime(sym.spell_start) <= date) & (pd.to_datetime(sym.spell_end) >= date)]
    return r.iloc[0].source if len(r) else 'missing'


def merge():
    m = load_membership()
    spells = membership_spells(m)
    y = pd.read_parquet(path('yahoo_raw.parquet'))
    bench = y[y.symbol.isin(BENCHMARKS)]
    y = y[~y.symbol.isin(BENCHMARKS)]
    ti = tiingo_long()
    y_first, y_last = _ranges(y)
    t_first, t_last = _ranges(ti) if len(ti) else ({}, {})
    parts, rows = [], []
    for t, sp in sorted(spells.items()):
        src_sym = RENAMES.get(t, t)
        ys = yahoo_symbol(src_sym)
        used = {}
        for s_, e_ in sp:
            if covers(y_first.get(ys), y_last.get(ys), [(s_, e_)]):
                src = 'yahoo'
            elif covers(t_first.get(t), t_last.get(t), [(s_, e_)]):
                src = 'tiingo'
            else:
                src = 'missing'
            rows.append({'ticker': t, 'spell_start': s_.date(), 'spell_end': e_.date(), 'source': src,
                         'renamed_from': src_sym if src_sym != t else '', 'yahoo_first': y_first.get(ys),
                         'tiingo_first': t_first.get(t) if len(ti) else None})
            if src != 'missing':
                used.setdefault(src, []).append(s_)
        for src in ('yahoo', 'tiingo'):
            if src in used:
                g = y[y.symbol == ys] if src == 'yahoo' else ti[ti.symbol == t]
                parts.append(g.assign(symbol=t, source=src))
                for r in rows:
                    if r['ticker'] == t and r['source'] not in ('missing', src):
                        r['source'] = 'missing'
                break
    pit = pd.concat(parts, ignore_index=True)[['Date', 'symbol', 'source'] + COLS]
    pit.to_parquet(path('pit_ohlcv.parquet'), index=False)
    bench.to_parquet(path('benchmarks_ohlcv.parquet'), index=False)
    sym = pd.DataFrame(rows)
    sym.to_csv(path('pit_symbols.csv'), index=False)

    cov = []
    for yr in range(1997, pd.Timestamp.today().year + 1):
        d = pd.Timestamp(f"{yr}-01-01")
        row = m[m.date <= d]
        mem = row.iloc[-1].tickers if len(row) else m.iloc[0].tickers
        src = [spell_source(sym, t, d) for t in mem]
        cov.append({'year': yr, 'members': len(mem), 'yahoo': src.count('yahoo'), 'tiingo': src.count('tiingo'),
                    'missing': len(mem) - src.count('yahoo') - src.count('tiingo')})
    cov = pd.DataFrame(cov)
    cov['covered'] = 1 - cov['missing'] / cov['members']
    cov.to_csv(path('coverage_by_year.csv'), index=False)
    print(cov.to_string(index=False, formatters={'covered': '{:.1%}'.format}))

    print(f"\n{len(pit):,} rows, {pit.symbol.nunique()} tickers -> {path('pit_ohlcv.parquet')}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['membership', 'yahoo', 'tiingo', 'merge', 'all'])
    a = ap.parse_args()
    steps = ['membership', 'yahoo', 'tiingo', 'merge'] if a.step == 'all' else [a.step]
    for s in steps:
        print(f"\n===== {s}")
        {'membership': download_membership, 'yahoo': download_yahoo, 'tiingo': download_tiingo, 'merge': merge}[s]()
