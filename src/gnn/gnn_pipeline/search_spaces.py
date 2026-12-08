"""Optuna search spaces of the 7 models."""
LOOKBACKS = [10, 15, 20, 30, 50, 100]
ACTIVATIONS = ['elu', 'leaky_relu', 'gelu', 'relu', 'silu']
WEIGHT_INITS = ['default', 'xavier_uniform', 'xavier_normal', 'kaiming_uniform', 'kaiming_normal', 'orthogonal']


def suggest_snapshot(trial, lookbacks=LOOKBACKS):
    p = {'label_strategy': trial.suggest_categorical('label_strategy', ['fixed', 'quantile', 'cs_quantile'])}
    if p['label_strategy'] == 'fixed':
        p['fixed_threshold'] = trial.suggest_categorical('fixed_threshold', [0.010, 0.012, 0.015, 0.018, 0.020, 0.025])
    else:
        p['quantile_cutoff'] = trial.suggest_categorical('quantile_cutoff', [0.10, 0.15, 0.20, 0.25, 0.30, 0.333])
    p['lookback_window'] = trial.suggest_categorical('lookback_window', lookbacks)
    p['k_neighbors'] = trial.suggest_categorical('k_neighbors', [3, 4, 5, 6, 8, 10, 12, 14, 16])
    p['min_corr'] = trial.suggest_categorical('min_corr', [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60])
    p['min_degree'] = trial.suggest_categorical('min_degree', [0, 1, 2, 3])
    p['use_wavelet_smoothing'] = trial.suggest_categorical('use_wavelet_smoothing', [False, True])
    p['use_wavelet_features'] = trial.suggest_categorical('use_wavelet_features', [False, True])
    if p['use_wavelet_smoothing'] or p['use_wavelet_features']:
        p['wavelet_family'] = trial.suggest_categorical('wavelet_family', ['db2', 'haar'])
    return p


def suggest_training(trial, batch_sizes=(32, 64, 128, 256), finance_loss=False):
    p = {
        'learning_rate': trial.suggest_float('learning_rate', 1e-6, 1e-2, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True),
        'batch_size': trial.suggest_categorical('batch_size', list(batch_sizes)),
        'optimizer': trial.suggest_categorical('optimizer', ['Adam', 'AdamW']),
        'weight_init': trial.suggest_categorical('weight_init', WEIGHT_INITS),
    }
    if not finance_loss:
        p['loss_weighting'] = trial.suggest_categorical('loss_weighting', [True, False])
        p['label_smoothing'] = trial.suggest_float('label_smoothing', 0.0, 0.15)
    return p


def suggest_temporal(trial):
    p = {'temporal_module': trial.suggest_categorical('temporal_module', ['none', 'cnn1d', 'lstm', 'cnn_lstm'])}
    if p['temporal_module'] in ('cnn1d', 'cnn_lstm'):
        p['cnn_kernel'] = trial.suggest_categorical('cnn_kernel', [3, 5])
    if p['temporal_module'] in ('lstm', 'cnn_lstm'):
        p['lstm_layers'] = trial.suggest_categorical('lstm_layers', [1, 2])
        p['lstm_bidir'] = trial.suggest_categorical('lstm_bidir', [False, True])
    if p['temporal_module'] != 'none':
        p['temp_hidden'] = trial.suggest_categorical('temp_hidden', [16, 32, 64])
    return p


def suggest_head(trial, max_dropout=0.70):
    return {
        'mlp_layers': trial.suggest_categorical('mlp_layers', [1, 2, 3]),
        'mlp_norm': trial.suggest_categorical('mlp_norm', ['batch_norm', 'layer_norm', 'none']),
        'mlp_dropout': trial.suggest_float('mlp_dropout', 0.0, max_dropout),
    }


def _common_body(trial, max_dropout=0.70):
    return {
        'activation': trial.suggest_categorical('activation', ACTIVATIONS),
        'residual': trial.suggest_categorical('residual', [True, False]),
        'use_norm': trial.suggest_categorical('use_norm', [True, False]),
        'dropout': trial.suggest_float('dropout', 0.0, max_dropout),
    }


def fastgat_space(trial):
    p = {**suggest_snapshot(trial), **suggest_temporal(trial)}
    p['num_layers'] = trial.suggest_categorical('num_layers', [1, 2, 3, 4, 5, 6])
    p['heads'] = trial.suggest_categorical('heads', [1, 2, 4, 8, 16])
    p['hidden_dim'] = trial.suggest_categorical('hidden_dim', [64, 128, 256, 512, 768, 1024])
    p.update(_common_body(trial))
    p.update(suggest_head(trial))
    p.update(suggest_training(trial))
    return p


def fastgcn_space(trial):
    p = {**suggest_snapshot(trial), **suggest_temporal(trial)}
    p['num_layers'] = trial.suggest_categorical('num_layers', [1, 2, 3, 4, 5])
    p['hidden_dim'] = trial.suggest_categorical('hidden_dim', [64, 128, 256, 512, 768])
    p['normalize'] = trial.suggest_categorical('normalize', [True, False])
    p.update(_common_body(trial))
    p.update(suggest_head(trial))
    p.update(suggest_training(trial))
    return p


def fastgraphsage_space(trial):
    p = {**suggest_snapshot(trial), **suggest_temporal(trial)}
    p['num_layers'] = trial.suggest_categorical('num_layers', [1, 2, 3, 4, 5])
    p['aggr'] = trial.suggest_categorical('aggr', ['mean', 'max', 'add'])
    p['hidden_dim'] = trial.suggest_categorical('hidden_dim', [64, 128, 256, 512, 768])
    p.update(_common_body(trial))
    p.update(suggest_head(trial))
    p.update(suggest_training(trial))
    return p


def rtgcn_space(trial):
    p = suggest_snapshot(trial, lookbacks=[10, 15, 20, 30, 40, 50])
    p['temporal_type'] = trial.suggest_categorical('temporal_type', ['GRU', 'LSTM'])
    p['temporal_hidden'] = trial.suggest_categorical('temporal_hidden', [16, 32, 64, 128])
    p['temporal_layers'] = trial.suggest_categorical('temporal_layers', [1, 2])
    p['gcn_layers'] = trial.suggest_categorical('gcn_layers', [1, 2, 3, 4])
    p['hidden_dim'] = trial.suggest_categorical('hidden_dim', [32, 64, 128, 256, 512])
    p.update(_common_body(trial, max_dropout=0.60))
    p.update(suggest_head(trial))
    p.update(suggest_training(trial, batch_sizes=(16, 32, 64)))
    return p


def hybridlstmgnn_space(trial):
    p = suggest_snapshot(trial)
    p['lstm_hidden'] = trial.suggest_categorical('lstm_hidden', [16, 32, 64, 128])
    p['lstm_layers'] = trial.suggest_categorical('lstm_layers', [1, 2])
    p['bidirectional'] = trial.suggest_categorical('bidirectional', [False, True])
    p['spatial_type'] = trial.suggest_categorical('spatial_type', ['GAT', 'GCN'])
    p['spatial_layers'] = trial.suggest_categorical('spatial_layers', [1, 2, 3])
    if p['spatial_type'] == 'GAT':
        p['heads'] = trial.suggest_categorical('heads', [1, 2, 4, 8])
    p['spatial_hidden'] = trial.suggest_categorical('spatial_hidden', [32, 64, 128, 256, 512])
    p['fusion_dim'] = trial.suggest_categorical('fusion_dim', [32, 64, 128, 256])
    p.update(_common_body(trial, max_dropout=0.60))
    p.update(suggest_head(trial))
    p.update(suggest_training(trial))
    return p


def diffgraphtransformer_space(trial):
    p = suggest_snapshot(trial)
    p['num_layers'] = trial.suggest_categorical('num_layers', [1, 2, 3, 4])
    p['heads'] = trial.suggest_categorical('heads', [1, 2, 4, 8])
    p['hidden_dim'] = trial.suggest_categorical('hidden_dim', [64, 128, 256, 512])
    p['init_lambda'] = trial.suggest_categorical('init_lambda', [0.2, 0.4, 0.6, 0.8, 0.9])
    p.update(_common_body(trial, max_dropout=0.60))
    p.update(suggest_head(trial))
    p.update(suggest_training(trial))
    return p


def financecost_space(trial):
    """FastGAT or FastGCN with the blended finance loss."""
    p = {**suggest_snapshot(trial), **suggest_temporal(trial)}
    p['penalty_missed'] = trial.suggest_float('penalty_missed', 2.0, 10.0)
    p['crash_ratio'] = trial.suggest_float('crash_ratio', 1.0, 3.0)
    p['penalty_neutral'] = trial.suggest_float('penalty_neutral', 0.5, 2.0)
    p['blend_alpha'] = trial.suggest_float('blend_alpha', 0.3, 0.7)
    p['model_type'] = trial.suggest_categorical('model_type', ['FastGAT', 'FastGCN'])
    p['num_layers'] = trial.suggest_categorical('num_layers', [1, 2, 3, 4, 5, 6])
    p['hidden_dim'] = trial.suggest_categorical('hidden_dim', [64, 128, 256, 512, 768, 1024])
    if p['model_type'] == 'FastGAT':
        p['heads'] = trial.suggest_categorical('heads', [1, 2, 4, 8, 16])
    else:
        p['normalize'] = trial.suggest_categorical('normalize', [True, False])
    p.update(_common_body(trial))
    p.update(suggest_head(trial))
    p.update(suggest_training(trial, finance_loss=True))
    return p


SEARCH_SPACES = {
    'FastGAT': fastgat_space,
    'FastGCN': fastgcn_space,
    'FastGraphSAGE': fastgraphsage_space,
    'RTGCN': rtgcn_space,
    'HybridLSTMGNN': hybridlstmgnn_space,
    'DiffGraphTransformer': diffgraphtransformer_space,
    'FinanceCost': financecost_space,
}
