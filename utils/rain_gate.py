"""The same final precipitation gate for models, grid metrics, and plots."""
from __future__ import annotations

import numpy as np


def gate_rain_numpy(probability, amount, threshold, mode: str = "hard", ramp_width: float = 0.15):
    amount = np.maximum(amount, 0.0)
    if mode == "expected_log":
        amount = np.expm1(probability * np.log1p(amount))
    elif mode == "threshold_anchored":
        width = max(float(ramp_width), 1e-6)
        scale = np.clip((probability - threshold) / width, 0.0, 1.0)
        amount = scale * amount
    elif mode != "hard":
        raise ValueError(f"Unknown rain gate mode: {mode}")
    return np.where(probability >= threshold, amount, 0.0)


def gate_rain_torch(probability, amount, threshold, mode: str = "hard", ramp_width: float = 0.15):
    import torch
    amount = amount.clamp_min(0)
    if mode == "expected_log":
        amount = torch.expm1(probability * torch.log1p(amount))
    elif mode == "threshold_anchored":
        width = max(float(ramp_width), 1e-6)
        scale = ((probability - threshold) / width).clamp(0.0, 1.0)
        amount = scale * amount
    elif mode != "hard":
        raise ValueError(f"Unknown rain gate mode: {mode}")
    return torch.where(probability >= threshold, amount, torch.zeros_like(amount))
