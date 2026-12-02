"""Assemble 43-channel model input and apply physics-safe training augmentations."""
from __future__ import annotations

from typing import Any

import torch


def assemble_model_input(
    batch: dict[str, torch.Tensor],
    reflectivity_mean: torch.Tensor | None = None,
    reflectivity_std: torch.Tensor | None = None,
    *,
    clamp_normalized: tuple[float, float] | None = (-10.0, 15.0),
) -> torch.Tensor:
    """Normalize reflectivity and assemble 43-channel input:
    - 20 normalized reflectivity channels (2 bands × 10 levels)
    - 20 binary valid mask channels
    - 2 normalized lat/lon coordinate channels
    - 1 orbit direction channel
    """
    reflectivity = torch.nan_to_num(batch["x_reflectivity"].float(), nan=0.0, posinf=0.0, neginf=0.0)
    valid = batch["x_valid"].bool()
    if reflectivity_mean is not None and reflectivity_std is not None:
        mean = reflectivity_mean.to(reflectivity.device).view(1, 1, 2, 10, 1, 1)
        std = reflectivity_std.to(reflectivity.device).view(1, 1, 2, 10, 1, 1).clamp_min(1e-6)
        normed = (reflectivity - mean) / std
        if clamp_normalized is not None:
            normed = normed.clamp(clamp_normalized[0], clamp_normalized[1])
        reflectivity = torch.where(valid, normed, torch.zeros_like(reflectivity))

    geo = torch.nan_to_num(batch["x_geo"].float(), nan=0.0, posinf=0.0, neginf=0.0)
    direction = torch.nan_to_num(batch["x_direction"].float(), nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(2)
    return torch.cat((
        reflectivity.reshape(reflectivity.shape[0], 3, 20, 64, 64),
        valid.float().reshape(valid.shape[0], 3, 20, 64, 64),
        geo,
        direction,
    ), dim=2)


def _shift_sample_pair(
    inp: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    dy: int,
    dx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dy == 0 and dx == 0:
        return inp, target, valid
    _, channels, h, w = inp.shape
    out_inp = torch.zeros_like(inp)
    out_tgt = torch.zeros_like(target)
    out_val = torch.zeros_like(valid)

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    out_inp[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = inp[:, :, src_y0:src_y1, src_x0:src_x1]
    if channels >= 42:
        # Preserve continuous lat/lon coordinate grid instead of zero-padding shifted borders
        out_inp[:, 40:42] = inp[:, 40:42]
    out_tgt[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = target[:, :, src_y0:src_y1, src_x0:src_x1]
    out_val[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = valid[:, :, src_y0:src_y1, src_x0:src_x1]
    return out_inp, out_tgt, out_val


def augment_training_batch(
    inputs: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    config: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply physics-safe online augmentations on GPU/CPU training batches.

    Preserves meteorological directional semantics (no flips/rotations that invert
    Coriolis/prevailing flow):
    1. Geo coordinate jitter to break exact lat/lon memorization
    2. Reflectivity Gaussian noise + channel calibration scale jitter on valid voxels
    3. Random vertical-level or 8x8 local swath cutout (zeros both reflectivity & valid)
    4. Small synchronous spatial translation with border y_valid masked out
    """
    if not getattr(config, "augment_enabled", False):
        return inputs, target, valid

    x = inputs.clone()
    y = target.clone()
    v = valid.clone()
    batch, steps, _, height, width = x.shape
    device = x.device

    # 1. Geo coordinate jitter (channels 40:42)
    geo_jitter = float(getattr(config, "augment_geo_jitter", 0.03))
    if geo_jitter > 0:
        delta_geo = (torch.rand((batch, 1, 2, 1, 1), device=device, dtype=x.dtype) * 2.0 - 1.0) * geo_jitter
        x[:, :, 40:42] = x[:, :, 40:42] + delta_geo

    # 2. Reflectivity scale & Gaussian noise strictly on valid radar voxels
    refl = x[:, :, 0:20]
    vmask = x[:, :, 20:40] > 0.5
    scale_jitter = float(getattr(config, "augment_reflectivity_scale_jitter", 0.04))
    if scale_jitter > 0:
        scale = 1.0 + (torch.rand((batch, 1, 20, 1, 1), device=device, dtype=x.dtype) * 2.0 - 1.0) * scale_jitter
        refl = refl * scale
    noise_std = float(getattr(config, "augment_reflectivity_noise_std", 0.05))
    if noise_std > 0:
        refl = refl + torch.randn_like(refl) * noise_std
    x[:, :, 0:20] = torch.where(vmask, refl, torch.zeros_like(refl))

    # 3. Random level dropout or local spatial block cutout (supports multi-block & variable size)
    cutout_prob = float(getattr(config, "augment_cutout_prob", 0.20))
    cutout_blocks_max = max(1, int(getattr(config, "augment_cutout_blocks_max", 1)))
    cutout_min_size = max(1, int(getattr(config, "augment_cutout_min_size", 8)))
    cutout_max_size = max(cutout_min_size, int(getattr(config, "augment_cutout_max_size", 8)))
    if cutout_prob > 0:
        for b in range(batch):
            if torch.rand((), device=device).item() < cutout_prob:
                if torch.rand((), device=device).item() < 0.5:
                    # Drop 1-2 vertical levels across Ku & Ka
                    n_drop = int(torch.randint(1, 3, (), device=device).item())
                    levels = torch.randperm(10, device=device)[:n_drop]
                    for lvl in levels.tolist():
                        x[b, :, lvl] = 0.0
                        x[b, :, 10 + lvl] = 0.0
                        x[b, :, 20 + lvl] = 0.0
                        x[b, :, 30 + lvl] = 0.0
                else:
                    # Mask one or more local spatial blocks in random input frames
                    n_blocks = (
                        int(torch.randint(1, cutout_blocks_max + 1, (), device=device).item())
                        if cutout_blocks_max > 1 else 1
                    )
                    for _ in range(n_blocks):
                        step_idx = int(torch.randint(0, steps, (), device=device).item())
                        bh = min(
                            int(torch.randint(cutout_min_size, cutout_max_size + 1, (), device=device).item())
                            if cutout_max_size > cutout_min_size else cutout_min_size,
                            height,
                        )
                        bw = min(
                            int(torch.randint(cutout_min_size, cutout_max_size + 1, (), device=device).item())
                            if cutout_max_size > cutout_min_size else cutout_min_size,
                            width,
                        )
                        ry = int(torch.randint(0, max(height - bh + 1, 1), (), device=device).item())
                        rx = int(torch.randint(0, max(width - bw + 1, 1), (), device=device).item())
                        x[b, step_idx, 0:40, ry:ry + bh, rx:rx + bw] = 0.0

    # 3b. Optional whole-frame drop of oldest frame (t-2) to improve near/uncovered generalization
    frame_drop_prob = float(getattr(config, "augment_frame_drop_prob", 0.0))
    if frame_drop_prob > 0 and steps > 1:
        for b in range(batch):
            if torch.rand((), device=device).item() < frame_drop_prob:
                x[b, 0, 0:40] = 0.0
                if x.shape[2] > 42:
                    x[b, 0, 42] = 0.0

    # 4. Small synchronous spatial shift (zero-pad & mask shifted-in border y_valid=0)
    shift_max = int(getattr(config, "augment_shift_max_px", 3))
    if shift_max > 0:
        for b in range(batch):
            dy = int(torch.randint(-shift_max, shift_max + 1, (), device=device).item())
            dx = int(torch.randint(-shift_max, shift_max + 1, (), device=device).item())
            if dy != 0 or dx != 0:
                x[b], y[b], v[b] = _shift_sample_pair(x[b], y[b], v[b], dy, dx)

    return x, y, v
