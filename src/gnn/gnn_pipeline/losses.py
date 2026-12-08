"""Loss functions."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .labels import NO_LABEL


class ParametricFinanceLoss(nn.Module):
    """Expected misclassification cost: sum_c p(c) * cost[true, c]."""

    def __init__(self, penalty_crash=10.0, penalty_missed=5.0, penalty_neutral=1.0):
        super().__init__()
        cost_matrix = torch.tensor([
            [0.0, penalty_neutral, penalty_crash],
            [penalty_neutral, 0.0, penalty_neutral],
            [penalty_missed, penalty_neutral, 0.0],
        ], dtype=torch.float32)
        self.register_buffer('cost_matrix', cost_matrix)

    def forward(self, logits, targets):
        keep = targets != NO_LABEL
        if not keep.all():
            logits, targets = logits[keep], targets[keep]
            if targets.numel() == 0:
                return logits.sum() * 0.0
        probs = F.softmax(logits.float(), dim=1)
        return torch.mean(torch.sum(probs * self.cost_matrix[targets], dim=1))


class BlendedLoss(nn.Module):
    """alpha * CrossEntropy + (1 - alpha) * finance loss."""

    def __init__(self, ce, finance, alpha):
        super().__init__()
        self.ce = ce
        self.finance = finance
        self.alpha = float(alpha)

    def forward(self, logits, targets):
        return self.alpha * self.ce(logits, targets) + (1.0 - self.alpha) * self.finance(logits, targets)


def class_weights_from_labels(y, num_classes=config.NUM_CLASSES):
    """Inverse-frequency class weights from the train labels."""
    y = np.asarray(y)
    counts = np.bincount(y[y >= 0], minlength=num_classes)
    return torch.tensor(len(y) / (num_classes * (counts + 1e-6)), dtype=torch.float)


def uses_finance_loss(model_name, params):
    return model_name == 'FinanceCost' or 'crash_ratio' in params or 'penalty_crash' in params


def build_criterion(model_name, params, class_weights=None):
    if uses_finance_loss(model_name, params):
        p_missed = params.get('penalty_missed', 5.0)
        p_crash = p_missed * params['crash_ratio'] if 'crash_ratio' in params else params.get('penalty_crash', 10.0)
        finance = ParametricFinanceLoss(penalty_crash=p_crash, penalty_missed=p_missed,
                                        penalty_neutral=params.get('penalty_neutral', 1.0))
        if 'blend_alpha' in params:
            ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=params.get('label_smoothing', 0.05),
                                     ignore_index=NO_LABEL)
            return BlendedLoss(ce, finance, params['blend_alpha'])
        return finance
    weight = class_weights if params.get('loss_weighting', True) else None
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=params.get('label_smoothing', 0.0), ignore_index=NO_LABEL)
