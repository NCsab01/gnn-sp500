"""Training and evaluation loop."""
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from . import config
from .metrics import evaluate_daily

CLIP_NORM = 0.5


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GraphStore:
    """All snapshots as stacked tensors on one device."""

    def __init__(self, data, device):
        self.device = torch.device(device)
        self.num_days = len(data)
        self.num_nodes = int(data[0].x.shape[0])
        self.x = torch.stack([d.x for d in data]).to(self.device)
        self.y = torch.stack([d.y for d in data]).to(self.device)
        self.daily_ret = torch.stack([d.daily_ret for d in data]).to(self.device)
        counts = torch.tensor([d.edge_index.shape[1] for d in data])
        self.edge_index = torch.cat([d.edge_index for d in data], dim=1).to(self.device)
        self.edge_attr = torch.cat([d.edge_attr for d in data]).to(self.device)
        self.edge_day = torch.repeat_interleave(torch.arange(self.num_days), counts).to(self.device)
        self.day_idx = [d.day_idx for d in data]
        self.dates = [d.date for d in data]
        self.splits = [d.split for d in data]

    def view(self, positions=None, y=None):
        """Subset of the days, optionally with other labels."""
        if positions is None:
            positions = range(self.num_days)
        return DayView(self, torch.as_tensor(list(positions), dtype=torch.long, device=self.device), y)


class DayView:
    """Subset of the days of a GraphStore."""

    def __init__(self, store, positions, y=None):
        self.store = store
        self.positions = positions
        self.y = store.y if y is None else y

    def __len__(self):
        return len(self.positions)

    @property
    def dates(self):
        return [self.store.dates[i] for i in self.positions.tolist()]

    def batch(self, pos):
        """Batch of the given store positions."""
        st = self.store
        n = st.num_nodes
        slot = torch.full((st.num_days,), -1, dtype=torch.long, device=st.device)
        slot[pos] = torch.arange(len(pos), device=st.device)
        edge_slot = slot[st.edge_day]
        keep = edge_slot >= 0
        edge_index = st.edge_index[:, keep] + edge_slot[keep] * n
        x = st.x[pos].reshape(len(pos) * n, -1)
        return x, edge_index, st.edge_attr[keep], self.y[pos].reshape(-1), len(pos)

    def batches(self, batch_size, shuffle=False, generator=None):
        if shuffle:
            order = self.positions[torch.randperm(len(self.positions), generator=generator).to(self.positions.device)]
        else:
            order = self.positions
        for i in range(0, len(order), batch_size):
            yield self.batch(order[i:i + batch_size])

    def targets(self):
        """Labels and next-day returns of the days."""
        return (self.y[self.positions].cpu().numpy(), self.store.daily_ret[self.positions].cpu().numpy())


def as_view(data, device=None):
    """DayView from a DayView or a list of snapshots."""
    if isinstance(data, DayView):
        return data
    return GraphStore(data, device or get_device()).view()


def to_device(data, device):
    return [d.to(device) for d in data]


def make_loader(data, batch_size, shuffle, seed=None):
    gen = None
    if shuffle:
        gen = torch.Generator()
        gen.manual_seed(config.SEED if seed is None else seed)
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=gen)


def make_optimizer(model, params):
    lr = params.get('learning_rate', 1e-3)
    wd = params.get('weight_decay', 1e-4)
    name = params.get('optimizer', 'Adam')
    if name == 'AdamW':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == 'Adam':
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer '{name}'")


def train_one_epoch(model, view, criterion, optimizer, scaler, use_amp, batch_size, generator=None):
    model.train()
    total = torch.zeros((), device=view.store.device)
    n = 0
    for x, edge_index, edge_attr, y, _ in view.batches(batch_size, shuffle=True, generator=generator):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=use_amp):
            out = model(x, edge_index, edge_attr)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach().float()
        n += 1
    mean_loss = (total / max(n, 1)).item()
    if not np.isfinite(mean_loss):
        raise FloatingPointError("non-finite training loss")
    return mean_loss


@torch.no_grad()
def predict(model, data, use_amp=False, batch_size=64):
    """Softmax probabilities [D, N, 3] in date order."""
    view = as_view(data, next(model.parameters()).device)
    model.eval()
    out = []
    for x, edge_index, edge_attr, _, num_graphs in view.batches(batch_size):
        with torch.amp.autocast('cuda', enabled=use_amp):
            logits = model(x, edge_index, edge_attr)
        out.append(F.softmax(logits.float(), dim=1).view(num_graphs, -1, logits.shape[-1]))
    return torch.cat(out).cpu().numpy()


def stack_targets(data):
    """Labels [D, N] and next-day returns [D, N]."""
    if isinstance(data, DayView):
        return data.targets()
    return (np.stack([d.y.cpu().numpy() for d in data]), np.stack([d.daily_ret.cpu().numpy() for d in data]))


def evaluate(model, data, use_amp=False, k=5):
    view = as_view(data, next(model.parameters()).device)
    probs = predict(model, view, use_amp)
    y, r = view.targets()
    return evaluate_daily(probs, y, r, k=k)


@dataclass
class FitResult:
    best_state: dict
    best_score: float
    best_epoch: int
    best_metrics: dict
    history: list = field(default_factory=list)
    diverged_epoch: int = None


def fit(model, train_data, val_data, criterion, params, max_epochs=100, patience=10, monitor='rank_ic',
        seed=config.SEED, on_epoch=None, verbose=False, amp=None):
    """Trains with early stopping on the monitored metric."""
    device = next(model.parameters()).device
    use_amp = device.type == 'cuda' and (amp is None or amp)
    train_view, val_view = as_view(train_data, device), as_view(val_data, device)
    set_seed(seed)
    criterion = criterion.to(device)
    optimizer = make_optimizer(model, params)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    gen = torch.Generator()
    gen.manual_seed(seed)
    batch_size = int(params.get('batch_size', 64))

    best = FitResult(best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                     best_score=-np.inf, best_epoch=0, best_metrics={})
    bad_epochs = 0
    for epoch in range(1, max_epochs + 1):
        try:
            train_loss = train_one_epoch(model, train_view, criterion, optimizer, scaler, use_amp, batch_size, gen)
        except FloatingPointError:
            if best.best_epoch == 0:
                raise
            best.diverged_epoch = epoch
            if verbose:
                print(f"  epoch {epoch:3d} | non-finite loss: stopped, best state of epoch {best.best_epoch} kept")
            break
        metrics = evaluate(model, val_view)
        metrics['train_loss'] = train_loss
        metrics['epoch'] = epoch
        best.history.append(metrics)
        score = metrics[monitor]
        if score > best.best_score:
            best.best_score, best.best_epoch, best.best_metrics = score, epoch, dict(metrics)
            best.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if verbose:
            print(f"  epoch {epoch:3d} | loss {train_loss:.4f} | {monitor} {score:+.4f} | best {best.best_score:+.4f} (ep {best.best_epoch})")
        if on_epoch is not None:
            on_epoch(epoch, metrics)
        if bad_epochs >= patience:
            break
    return best
