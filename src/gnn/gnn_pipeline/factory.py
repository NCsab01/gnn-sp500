"""Builds models from hyperparameter dicts."""
import inspect

from .models import MODEL_CLASSES, init_weights
from .snapshots import SNAPSHOT_KEYS

MODEL_NAMES = ['DiffGraphTransformer', 'FastGAT', 'FastGCN', 'FastGraphSAGE', 'FinanceCost', 'HybridLSTMGNN', 'RTGCN']

FINANCECOST_BASES = ('FastGAT', 'FastGCN')

ALIASES = {
    'gat_dropout': 'dropout',
    'gcn_dropout': 'dropout',
    'sage_dropout': 'dropout',
    'use_layer_norm': 'use_norm',
}

TRAINING_KEYS = {'learning_rate', 'weight_decay', 'batch_size', 'optimizer', 'loss_weighting', 'label_smoothing',
                 'weight_init', 'epochs'}
LOSS_KEYS = {'penalty_missed', 'crash_ratio', 'penalty_crash', 'penalty_neutral', 'blend_alpha'}
META_KEYS = {'model_type'}
_AUTO_ARGS = {'self', 'full_input_dim', 'static_dim', 'num_classes', 'lookback'}


def canonicalize_params(params):
    """Applies ALIASES."""
    out = {}
    for k, v in params.items():
        key = ALIASES.get(k, k)
        if key in out and out[key] != v:
            raise ValueError(f"Conflicting values for '{key}' (given as both '{k}' and another name): {out[key]} vs {v}")
        out[key] = v
    return out


def resolve_architecture(model_name, params):
    """Model name -> (architecture name, model class)."""
    if model_name == 'FinanceCost':
        base = params.get('model_type', 'FastGAT')
        if base not in FINANCECOST_BASES:
            raise ValueError(f"FinanceCost model_type must be one of {FINANCECOST_BASES}, got '{base}'")
        return base, MODEL_CLASSES[base]
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model '{model_name}'. Options: {MODEL_NAMES}")
    return model_name, MODEL_CLASSES[model_name]


def model_kwargs(model_name, params, strict=True):
    """Splits a params dict into the constructor arguments of the model."""
    params = canonicalize_params(params)
    arch, cls = resolve_architecture(model_name, params)
    accepted = set(inspect.signature(cls.__init__).parameters) - _AUTO_ARGS
    known_other = SNAPSHOT_KEYS | TRAINING_KEYS | LOSS_KEYS | META_KEYS
    unknown = sorted(k for k in params if k not in accepted and k not in known_other)
    if unknown and strict:
        raise ValueError(f"{model_name} ({arch}): unknown hyperparameter(s) {unknown}. "
                         f"Model arguments: {sorted(accepted)}")
    kwargs = {k: params[k] for k in accepted if k in params}
    defaulted = sorted(accepted - set(kwargs))
    return arch, cls, kwargs, defaulted


def build_model_instance(model_name, params, full_input_dim, static_dim, strict=True, verbose=False):
    """Builds and initializes a model."""
    arch, cls, kwargs, defaulted = model_kwargs(model_name, params, strict)
    lookback = params.get('lookback_window', 20)
    model = cls(full_input_dim=full_input_dim, static_dim=static_dim, lookback=lookback, **kwargs)
    init_weights(model, params.get('weight_init', 'default'))
    if verbose:
        print(f"{model_name} -> {arch} | {sum(p.numel() for p in model.parameters()):,} parameters"
              + (f" | class defaults used for: {defaulted}" if defaulted else ""))
    return model
