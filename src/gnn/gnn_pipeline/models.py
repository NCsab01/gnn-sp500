"""The 7 GNN architectures."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv

from . import config

ACTIVATIONS = {
    'leaky_relu': lambda: nn.LeakyReLU(0.2),
    'silu': nn.SiLU,
    'relu': nn.ReLU,
    'elu': nn.ELU,
    'gelu': nn.GELU,
    'mish': nn.Mish,
}


def get_activation(name):
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation '{name}'. Options: {list(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


class TemporalExtractor(nn.Module):
    """Encoder of the raw price window."""

    def __init__(self, extractor_type='none', lookback=20, hidden_dim=32, kernel_size=3, layers=1, bidirectional=False):
        super().__init__()
        if extractor_type not in ('none', 'cnn1d', 'lstm', 'cnn_lstm'):
            raise ValueError(f"Unknown temporal_module '{extractor_type}'")
        self.extractor_type = extractor_type
        self.bidirectional = bidirectional
        padding = kernel_size // 2
        if extractor_type == 'cnn1d':
            self.cnn = nn.Sequential(nn.Conv1d(1, hidden_dim, kernel_size, padding=padding),
                                     nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.AdaptiveAvgPool1d(1))
            self.out_dim = hidden_dim
        elif extractor_type == 'lstm':
            self.lstm = nn.LSTM(1, hidden_dim, num_layers=layers, batch_first=True, bidirectional=bidirectional)
            self.out_dim = hidden_dim * (2 if bidirectional else 1)
        elif extractor_type == 'cnn_lstm':
            self.cnn = nn.Sequential(nn.Conv1d(1, hidden_dim, kernel_size, padding=padding),
                                     nn.BatchNorm1d(hidden_dim), nn.GELU())
            self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=layers, batch_first=True, bidirectional=bidirectional)
            self.out_dim = hidden_dim * (2 if bidirectional else 1)
        else:
            self.out_dim = lookback

    def _last_hidden(self, h_n):
        return torch.cat([h_n[-2], h_n[-1]], dim=1) if self.bidirectional else h_n[-1]

    def forward(self, raw_seq):
        raw_seq = raw_seq.contiguous()
        if self.extractor_type == 'none':
            return raw_seq
        if self.extractor_type == 'cnn1d':
            return self.cnn(raw_seq.unsqueeze(1)).squeeze(-1)
        if self.extractor_type == 'lstm':
            _, (h_n, _) = self.lstm(raw_seq.unsqueeze(-1))
            return self._last_hidden(h_n)
        h_cnn = self.cnn(raw_seq.unsqueeze(1)).transpose(1, 2)
        _, (h_n, _) = self.lstm(h_cnn)
        return self._last_hidden(h_n)


def build_mlp_head(mlp_in, hidden_dim, num_classes, mlp_layers, mlp_norm, mlp_dropout, act):
    def get_norm(dim):
        if mlp_norm == 'batch_norm':
            return nn.BatchNorm1d(dim)
        if mlp_norm == 'layer_norm':
            return nn.LayerNorm(dim)
        return nn.Identity()

    if mlp_layers == 1:
        return nn.Sequential(get_norm(mlp_in), nn.Dropout(mlp_dropout), nn.Linear(mlp_in, num_classes))
    if mlp_layers == 2:
        mid = max(16, hidden_dim // 2)
        return nn.Sequential(nn.Linear(mlp_in, mid), get_norm(mid), act, nn.Dropout(mlp_dropout), nn.Linear(mid, num_classes))
    mid1 = max(32, hidden_dim // 2)
    mid2 = max(16, hidden_dim // 4)
    if mlp_layers >= 4:
        mid3 = max(16, hidden_dim // 8)
        return nn.Sequential(nn.Linear(mlp_in, mid1), get_norm(mid1), act, nn.Dropout(mlp_dropout),
                             nn.Linear(mid1, mid2), get_norm(mid2), act, nn.Dropout(mlp_dropout * 0.7),
                             nn.Linear(mid2, mid3), get_norm(mid3), act, nn.Dropout(mlp_dropout * 0.5),
                             nn.Linear(mid3, num_classes))
    return nn.Sequential(nn.Linear(mlp_in, mid1), get_norm(mid1), act, nn.Dropout(mlp_dropout),
                         nn.Linear(mid1, mid2), get_norm(mid2), act, nn.Dropout(mlp_dropout * 0.7),
                         nn.Linear(mid2, num_classes))


def init_weights(model, init_type='default'):
    if init_type == 'default':
        return model
    inits = {
        'xavier_uniform': nn.init.xavier_uniform_,
        'xavier_normal': nn.init.xavier_normal_,
        'kaiming_uniform': lambda p: nn.init.kaiming_uniform_(p, nonlinearity='relu'),
        'kaiming_normal': lambda p: nn.init.kaiming_normal_(p, nonlinearity='relu'),
        'orthogonal': nn.init.orthogonal_,
    }
    if init_type not in inits:
        raise ValueError(f"Unknown weight_init '{init_type}'. Options: {['default'] + list(inits)}")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bias' in name:
            nn.init.zeros_(param)
        elif param.dim() >= 2:
            inits[init_type](param)
    return model


class _StackedGraphModel(nn.Module):
    """Shared skeleton of FastGAT, FastGCN and FastGraphSAGE."""

    def __init__(self, full_input_dim, static_dim, lookback, hidden_dim, num_classes, num_layers, activation,
                 residual, use_norm, mlp_layers, mlp_norm, dropout, mlp_dropout,
                 temporal_module, temp_hidden, cnn_kernel, lstm_layers, lstm_bidir):
        super().__init__()
        self.static_dim = static_dim
        self.lookback = lookback
        self.residual = residual
        self.use_norm = use_norm
        self.dropout = dropout
        self.act = get_activation(activation)
        self.temp_ext = TemporalExtractor(temporal_module, lookback, temp_hidden, cnn_kernel, lstm_layers, lstm_bidir)
        in_dim = full_input_dim - lookback + self.temp_ext.out_dim

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        dims = [in_dim]
        for i in range(num_layers):
            conv, out_dim = self._make_conv(dims[-1], i)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(out_dim) if use_norm else nn.Identity())
            dims.append(out_dim)
        self.res_proj = nn.Linear(in_dim, dims[1]) if (residual and in_dim != dims[1]) else None
        self.classifier = build_mlp_head(dims[-1] + static_dim, hidden_dim, num_classes, mlp_layers, mlp_norm,
                                         mlp_dropout, self.act)

    def _make_conv(self, in_dim, layer_idx):
        raise NotImplementedError

    def _conv(self, conv, h, edge_index, edge_attr):
        return conv(h, edge_index)

    def forward(self, x, edge_index, edge_attr=None):
        static_f = x[:, :self.static_dim]
        raw_p = x[:, self.static_dim: self.static_dim + self.lookback]
        rest_f = x[:, self.static_dim + self.lookback:]
        h = torch.cat([static_f, self.temp_ext(raw_p), rest_f], dim=1)
        for i, conv in enumerate(self.convs):
            h_next = self.act(self.norms[i](self._conv(conv, h, edge_index, edge_attr)))
            h_next = F.dropout(h_next, p=self.dropout, training=self.training)
            if self.residual:
                if i == 0 and self.res_proj is not None:
                    h_next = h_next + self.res_proj(h)
                elif h.shape == h_next.shape:
                    h_next = h_next + h
            h = h_next
        return self.classifier(torch.cat([h, static_f], dim=1))


class FastGAT(_StackedGraphModel):
    def __init__(self, full_input_dim, static_dim, lookback=20, hidden_dim=64, num_classes=config.NUM_CLASSES,
                 heads=2, num_layers=2, activation='gelu', residual=True, use_norm=True, mlp_layers=2,
                 mlp_norm='batch_norm', dropout=0.2, mlp_dropout=0.3, temporal_module='none', temp_hidden=32,
                 cnn_kernel=3, lstm_layers=1, lstm_bidir=False):
        self.heads = heads
        self.head_dim = max(1, hidden_dim // heads)
        self.att_dropout = dropout
        super().__init__(full_input_dim, static_dim, lookback, hidden_dim, num_classes, num_layers, activation,
                         residual, use_norm, mlp_layers, mlp_norm, dropout, mlp_dropout,
                         temporal_module, temp_hidden, cnn_kernel, lstm_layers, lstm_bidir)

    def _make_conv(self, in_dim, layer_idx):
        conv = GATConv(in_dim, self.head_dim, heads=self.heads, dropout=self.att_dropout, add_self_loops=True)
        return conv, self.head_dim * self.heads


class FastGCN(_StackedGraphModel):
    def __init__(self, full_input_dim, static_dim, lookback=20, hidden_dim=64, num_classes=config.NUM_CLASSES,
                 num_layers=2, normalize=True, activation='gelu', residual=True, use_norm=True, mlp_layers=2,
                 mlp_norm='batch_norm', dropout=0.2, mlp_dropout=0.3, temporal_module='none', temp_hidden=32,
                 cnn_kernel=3, lstm_layers=1, lstm_bidir=False):
        self.normalize = normalize
        self.hidden = hidden_dim
        super().__init__(full_input_dim, static_dim, lookback, hidden_dim, num_classes, num_layers, activation,
                         residual, use_norm, mlp_layers, mlp_norm, dropout, mlp_dropout,
                         temporal_module, temp_hidden, cnn_kernel, lstm_layers, lstm_bidir)

    def _make_conv(self, in_dim, layer_idx):
        return GCNConv(in_dim, self.hidden, normalize=self.normalize), self.hidden

    def _conv(self, conv, h, edge_index, edge_attr):
        return conv(h, edge_index, edge_weight=edge_attr)


class FastGraphSAGE(_StackedGraphModel):
    def __init__(self, full_input_dim, static_dim, lookback=20, hidden_dim=64, num_classes=config.NUM_CLASSES,
                 num_layers=2, aggr='mean', activation='gelu', residual=True, use_norm=True, mlp_layers=2,
                 mlp_norm='batch_norm', dropout=0.2, mlp_dropout=0.3, temporal_module='none', temp_hidden=32,
                 cnn_kernel=3, lstm_layers=1, lstm_bidir=False):
        self.aggr = aggr
        self.hidden = hidden_dim
        super().__init__(full_input_dim, static_dim, lookback, hidden_dim, num_classes, num_layers, activation,
                         residual, use_norm, mlp_layers, mlp_norm, dropout, mlp_dropout,
                         temporal_module, temp_hidden, cnn_kernel, lstm_layers, lstm_bidir)

    def _make_conv(self, in_dim, layer_idx):
        return SAGEConv(in_dim, self.hidden, aggr=self.aggr), self.hidden


class RTGCN(nn.Module):
    def __init__(self, full_input_dim, static_dim, lookback=20, temporal_type='GRU', temporal_hidden=32,
                 temporal_layers=1, gcn_layers=2, hidden_dim=64, num_classes=config.NUM_CLASSES, activation='gelu',
                 residual=True, use_norm=True, mlp_layers=2, mlp_norm='batch_norm', dropout=0.2, mlp_dropout=0.3):
        super().__init__()
        if temporal_type not in ('GRU', 'LSTM'):
            raise ValueError(f"Unknown temporal_type '{temporal_type}'")
        self.static_dim = static_dim
        self.lookback = lookback
        self.temporal_type = temporal_type
        self.residual = residual
        self.dropout = dropout
        self.act = get_activation(activation)
        rnn = nn.LSTM if temporal_type == 'LSTM' else nn.GRU
        self.temporal_enc = rnn(input_size=1, hidden_size=temporal_hidden, num_layers=temporal_layers, batch_first=True)

        node_in_dim = static_dim + temporal_hidden + max(0, full_input_dim - static_dim - lookback)
        self.gcn_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(gcn_layers):
            self.gcn_convs.append(GCNConv(node_in_dim if i == 0 else hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim) if use_norm else nn.Identity())
        self.skip_proj = nn.Linear(node_in_dim, hidden_dim) if (residual and node_in_dim != hidden_dim) else None
        self.classifier = build_mlp_head(hidden_dim + static_dim, hidden_dim, num_classes, mlp_layers, mlp_norm,
                                         mlp_dropout, self.act)

    def forward(self, x, edge_index, edge_attr=None):
        seq = x[:, self.static_dim: self.static_dim + self.lookback].contiguous().unsqueeze(-1)
        out = self.temporal_enc(seq)
        h_temp = (out[1][0] if self.temporal_type == 'LSTM' else out[1])[-1]
        static_f = x[:, :self.static_dim].contiguous()
        h = torch.cat([static_f, h_temp, x[:, self.static_dim + self.lookback:].contiguous()], dim=1)
        for i, conv in enumerate(self.gcn_convs):
            h_next = self.act(self.norms[i](conv(h, edge_index, edge_weight=edge_attr)))
            h_next = F.dropout(h_next, p=self.dropout, training=self.training)
            if self.residual:
                if i == 0 and self.skip_proj is not None:
                    h_next = h_next + self.skip_proj(h)
                elif h.shape == h_next.shape:
                    h_next = h_next + h
            h = h_next
        return self.classifier(torch.cat([h, static_f], dim=1))


class HybridLSTMGNN(nn.Module):
    def __init__(self, full_input_dim, static_dim, lookback=20, lstm_hidden=32, lstm_layers=1, bidirectional=False,
                 spatial_type='GAT', spatial_layers=2, heads=2, spatial_hidden=64, fusion_dim=64,
                 num_classes=config.NUM_CLASSES, activation='gelu', residual=True, use_norm=True, mlp_layers=2,
                 mlp_norm='batch_norm', dropout=0.2, mlp_dropout=0.3):
        super().__init__()
        if spatial_type not in ('GAT', 'GCN'):
            raise ValueError(f"Unknown spatial_type '{spatial_type}'")
        self.static_dim = static_dim
        self.lookback = lookback
        self.spatial_type = spatial_type
        self.residual = residual
        self.bidirectional = bidirectional
        self.act = get_activation(activation)

        self.lstm = nn.LSTM(1, lstm_hidden, num_layers=lstm_layers, batch_first=True, bidirectional=bidirectional)
        lstm_dim = lstm_hidden * (2 if bidirectional else 1)

        self.spatial_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        sp_dim = full_input_dim
        for _ in range(spatial_layers):
            if spatial_type == 'GAT':
                h_dim = max(1, spatial_hidden // heads)
                self.spatial_convs.append(GATConv(sp_dim, h_dim, heads=heads, dropout=dropout, add_self_loops=True))
                sp_dim = h_dim * heads
            else:
                self.spatial_convs.append(GCNConv(sp_dim, spatial_hidden))
                sp_dim = spatial_hidden
            self.norms.append(nn.LayerNorm(sp_dim) if use_norm else nn.Identity())

        self.fusion = nn.Sequential(nn.Linear(lstm_dim + sp_dim + static_dim, fusion_dim),
                                    nn.LayerNorm(fusion_dim) if use_norm else nn.Identity(), self.act, nn.Dropout(dropout))
        self.classifier = build_mlp_head(fusion_dim, fusion_dim, num_classes, mlp_layers, mlp_norm, mlp_dropout, self.act)

    def forward(self, x, edge_index, edge_attr=None):
        seq = x[:, self.static_dim: self.static_dim + self.lookback].contiguous().unsqueeze(-1)
        _, (h_lstm, _) = self.lstm(seq)
        h_temp = torch.cat([h_lstm[-2], h_lstm[-1]], dim=1) if self.bidirectional else h_lstm[-1]

        h_graph = x
        for i, conv in enumerate(self.spatial_convs):
            if self.spatial_type == 'GCN':
                h_next = conv(h_graph, edge_index, edge_weight=edge_attr)
            else:
                h_next = conv(h_graph, edge_index)
            h_next = self.act(self.norms[i](h_next))
            h_graph = h_next + h_graph if (self.residual and h_graph.shape == h_next.shape) else h_next

        fused = torch.cat([h_temp, h_graph, x[:, :self.static_dim]], dim=1)
        return self.classifier(self.fusion(fused))


class DiffGraphBlock(nn.Module):
    """Differential graph attention block (h1 - lambda * h2)."""

    def __init__(self, in_dim, out_dim, heads=4, init_lambda=0.8, dropout=0.2, act=None, use_norm=True):
        super().__init__()
        head_dim = max(8, out_dim // heads)
        self.out_dim = head_dim * heads
        self.gat1 = GATConv(in_dim, head_dim, heads=heads, concat=True, dropout=dropout, add_self_loops=True)
        self.gat2 = GATConv(in_dim, head_dim, heads=heads, concat=True, dropout=dropout, add_self_loops=True)
        self.lambda_param = nn.Parameter(torch.tensor(float(init_lambda)))
        self.norm = nn.LayerNorm(self.out_dim) if use_norm else nn.Identity()
        self.act = act if act is not None else nn.GELU()
        self.skip = nn.Linear(in_dim, self.out_dim) if in_dim != self.out_dim else nn.Identity()

    def forward(self, h, edge_index):
        lam = torch.clamp(self.lambda_param, 0.05, 0.95)
        h_diff = self.norm(self.gat1(h, edge_index) - lam * self.gat2(h, edge_index))
        return self.act(h_diff + self.skip(h))


class DiffGraphTransformer(nn.Module):
    def __init__(self, full_input_dim, static_dim, lookback=20, hidden_dim=128, num_classes=config.NUM_CLASSES,
                 heads=4, num_layers=2, init_lambda=0.8, activation='gelu', residual=True, mlp_layers=2,
                 mlp_norm='batch_norm', dropout=0.2, mlp_dropout=0.3, use_norm=True):
        super().__init__()
        self.static_dim = static_dim
        self.residual = residual
        self.act = get_activation(activation)
        self.node_proj = nn.Linear(full_input_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        dim = hidden_dim
        for _ in range(num_layers):
            block = DiffGraphBlock(dim, hidden_dim, heads, init_lambda, dropout, self.act, use_norm)
            self.blocks.append(block)
            dim = block.out_dim
        self.classifier = build_mlp_head(dim + static_dim, hidden_dim, num_classes, mlp_layers, mlp_norm, mlp_dropout, self.act)

    def forward(self, x, edge_index, edge_attr=None):
        h = self.act(self.node_proj(x))
        for block in self.blocks:
            h_next = block(h, edge_index)
            h = h + h_next if (self.residual and h.shape == h_next.shape) else h_next
        return self.classifier(torch.cat([h, x[:, :self.static_dim]], dim=1))


MODEL_CLASSES = {
    'FastGAT': FastGAT,
    'FastGCN': FastGCN,
    'FastGraphSAGE': FastGraphSAGE,
    'RTGCN': RTGCN,
    'HybridLSTMGNN': HybridLSTMGNN,
    'DiffGraphTransformer': DiffGraphTransformer,
}
