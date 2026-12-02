"""Optimizer and learning rate schedule."""
from __future__ import annotations

import math
import torch
from torch.optim import AdamW

from utils.config import TrainConfig


_NO_DECAY_KEYWORDS = ("bias", "norm", "layer_scale", "lead_scale", "lead_shift", "exceedance_residual_scale")


def build_optimizer(model: torch.nn.Module, config: TrainConfig) -> AdamW:
    if not getattr(config, "weight_decay_exclude_norm_bias", False):
        return AdamW(
            model.parameters(),
            lr=config.peak_learning_rate,
            weight_decay=config.weight_decay,
        )
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if param.ndim <= 1 or any(key in lower for key in _NO_DECAY_KEYWORDS):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": config.weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return AdamW(groups, lr=config.peak_learning_rate)


def compute_lr_factor(
    epoch: int,
    warmup_epochs: int,
    total_epochs: int,
    peak_lr: float,
    final_lr: float,
) -> float:
    if epoch <= warmup_epochs:
        return epoch / max(warmup_epochs, 1)
    decay_ratio = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    min_ratio = final_lr / peak_lr
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * decay_ratio))


def compute_step_lr_factor(
    step: int,
    warmup_steps: int,
    total_steps: int,
    peak_lr: float,
    final_lr: float,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max(step, 1) / warmup_steps
    progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
    min_ratio = final_lr / peak_lr
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
