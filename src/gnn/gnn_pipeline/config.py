"""Central settings of the GNN pipeline."""
import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
GNN_DIR = os.path.dirname(PACKAGE_DIR)
PROJECT_ROOT = os.path.abspath(os.path.join(GNN_DIR, '..', '..'))

OHLCV_FILENAME = 'all_ohlcv_15y.parquet'
BENCHMARK_FILENAME = 'benchmarks_ohlcv_15y.parquet'
INFO_FILENAME = 'all_company_info_15y.json'


def get_data_dir():
    """Data folder: GNN_DATA_DIR, the project layout or the working directory."""
    candidates = [
        os.environ.get('GNN_DATA_DIR'),
        os.path.join(PROJECT_ROOT, 'datas', 'company_data_parquet_15y'),
        os.getcwd(),
    ]
    for c in candidates:
        if c and os.path.exists(os.path.join(c, OHLCV_FILENAME)):
            return c
    raise FileNotFoundError(
        f"Cannot find {OHLCV_FILENAME}. Run datas/data_collector.py, or set GNN_DATA_DIR. Tried: {[c for c in candidates if c]}"
    )


SPLIT_BOUNDARIES = {
    'train': '2011-10-01',
    'val':   '2016-01-01',
    'calib': '2017-01-01',
    'test':  '2017-07-01',
}
EMBARGO_DAYS = 5

MAX_LOOKBACK = 100
CORR_WINDOW = 252
CORR_MIN_PERIODS = 60
MAX_K_NEIGHBORS = 16
DOLLAR_VOLUME_WINDOW = 60

NUM_CLASSES = 3
SEED = 42

CACHE_DIR = os.path.join(GNN_DIR, 'precompute_cache')
FEATURE_VERSION = 1

UP_COVERAGE = 0.02
DIRECTION_TOP_K = 5
UP_MAX_PER_DAY = DIRECTION_TOP_K
COVERAGE_GRID = (0.01, 0.02, 0.03, 0.05)

DIRECTION_LABELS = {'label_strategy': 'quantile', 'quantile_cutoff': 0.333}
EXPERIMENTS = {
    'ranking': {'tag': '', 'objective': 'rank_ic', 'fixed_params': None, 'max_calls_per_day': None},
    'direction': {'tag': '_direction', 'objective': 'up_net_lift_capped', 'fixed_params': DIRECTION_LABELS,
                  'max_calls_per_day': UP_MAX_PER_DAY},
    'direction_weekly': {'tag': '_dir5d', 'objective': 'up_net_lift_capped',
                         'fixed_params': {**DIRECTION_LABELS, 'label_horizon': 5}, 'max_calls_per_day': UP_MAX_PER_DAY,
                         'horizon': 5, 'rebalance': 'weekly'},
    'direction_uncapped': {'tag': '_uplift', 'objective': 'up_net_lift', 'fixed_params': DIRECTION_LABELS,
                           'max_calls_per_day': None},
}


class Experiment:
    def __init__(self, name):
        if name not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment '{name}'. Options: {list(EXPERIMENTS)}")
        self.name = name
        self.tag = EXPERIMENTS[name]['tag']
        self.objective = EXPERIMENTS[name]['objective']
        self.fixed_params = EXPERIMENTS[name]['fixed_params']
        self.max_calls_per_day = EXPERIMENTS[name]['max_calls_per_day']
        self.horizon = EXPERIMENTS[name].get('horizon', 1)
        self.rebalance = EXPERIMENTS[name].get('rebalance', 'daily')

    @property
    def is_direction(self):
        return self.name.startswith('direction')

    def __repr__(self):
        return (f"Experiment('{self.name}': objective={self.objective}, file suffix='{self.tag}', fixed={self.fixed_params}, "
                f"max calls/day={self.max_calls_per_day}, horizon={self.horizon}d, rebalance={self.rebalance})")


def get_experiment(name=None):
    """The experiment of this run."""
    return Experiment(name or os.environ.get('GNN_EXPERIMENT') or 'ranking')


def experiment_tags():
    """File suffixes of the experiments."""
    return [e['tag'] for e in EXPERIMENTS.values() if e['tag']]
