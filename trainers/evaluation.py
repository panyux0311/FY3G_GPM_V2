"""Deduplicated-grid evaluation and threshold optimization."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.gpm_dataset import FY3G3HDataset
from datasets.gpm_inputs import assemble_model_input
from metrics.gpm_metrics import GridMetrics
from metrics.thresholds import ZoneThresholdSearch
from schema import FORECAST_LEADS, GRID_SHAPE, PATCH_SIZE, TARGET_LEVELS
from utils.config import ProjectConfig
from utils.region import RegionBox, resolve_region
from utils.progress import should_disable_tqdm


def _resolve_eval_amp(device: torch.device, config: ProjectConfig | None) -> tuple[bool, torch.dtype]:
    if config is None or not getattr(config.train, "eval_use_amp", False) or device.type != "cuda":
        return False, torch.float32
    amp_str = getattr(config.train, "amp_dtype", "bfloat16").lower()
    if amp_str == "bfloat16":
        return True, torch.bfloat16
    if amp_str == "float16":
        return True, torch.float16
    return False, torch.float32


@lru_cache(maxsize=16)
def _patch_blend_weights(patch_size: int = 64, min_weight: float = 0.05) -> np.ndarray:
    if patch_size < 2 or not 0 < min_weight <= 1:
        raise ValueError("Blending requires patch_size >= 2 and min_weight in (0,1]")
    one = np.hanning(patch_size)
    window = np.outer(one, one)
    window = min_weight + (1 - min_weight) * window / max(float(window.max()), 1e-12)
    window.setflags(write=False)
    return window


def for_each_deduplicated_grid(
    model: torch.nn.Module,
    dataset: FY3G3HDataset,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_size: int,
    callback: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None],
    *,
    region: RegionBox | None = None,
    progress_desc: str | None = None,
    disable_tqdm: bool = False,
    criterion: torch.nn.Module | None = None,
    num_workers: int = 0,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> dict[str, float]:
    """Average overlapping patch predictions before emitting one complete time-grid."""
    model.eval()
    if region is None:
        region = getattr(dataset, "region", None)
    region_mask = region.grid_mask(GRID_SHAPE) if region and not region.is_full else None
    current = None
    state: dict[str, np.ndarray] | None = None
    loss_totals: dict[str, float] = {}
    loss_counts: dict[str, int] = {}
    blend_mode = getattr(model, "patch_blend_mode", "uniform")
    use_coverage_log = blend_mode == "hann_coverage"
    coverage_boost = float(getattr(model, "patch_blend_coverage_boost", 1.5))
    blend = (
        _patch_blend_weights(PATCH_SIZE, getattr(model, "patch_blend_min_weight", 0.05))
        if blend_mode in ("hann", "hann_coverage")
        else np.ones((PATCH_SIZE, PATCH_SIZE), np.float64)
    )

    def start() -> dict[str, np.ndarray]:
        surface_shape = (FORECAST_LEADS, TARGET_LEVELS, *GRID_SHAPE)
        return {
            "prob": np.zeros(surface_shape, np.float64),
            "amount": np.zeros(surface_shape, np.float64),
            "pred_weight": np.zeros(surface_shape, np.float64),
            "target": np.zeros(surface_shape, np.float64),
            "target_count": np.zeros(surface_shape, np.uint16),
            "zone": np.full(GRID_SHAPE, 2, np.int8),
        }

    def finish(value: dict[str, np.ndarray]) -> None:
        valid = value["target_count"] > 0
        has_pred = value["pred_weight"] > 0
        if use_coverage_log:
            avg_logit = np.divide(value["prob"], value["pred_weight"], out=np.zeros_like(value["prob"]), where=has_pred)
            prob = np.where(has_pred, 1.0 / (1.0 + np.exp(-np.clip(avg_logit, -20.0, 20.0))), 0.0)
            avg_log = np.divide(value["amount"], value["pred_weight"], out=np.zeros_like(value["amount"]), where=has_pred)
            amount = np.where(has_pred, np.expm1(np.clip(avg_log, 0.0, math.log1p(300.0))), 0.0)
        else:
            prob = np.divide(value["prob"], value["pred_weight"], out=np.zeros_like(value["prob"]), where=has_pred)
            amount = np.divide(value["amount"], value["pred_weight"], out=np.zeros_like(value["amount"]), where=has_pred)
        target = np.divide(value["target"], value["target_count"], out=np.zeros_like(value["target"]), where=valid)
        if region_mask is not None:
            valid &= region_mask
        callback(prob.astype(np.float32), amount.astype(np.float32), target.astype(np.float32), valid, value["zone"])

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda" and num_workers > 0),
    )
    cursor = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc=progress_desc, leave=False, disable=disable_tqdm or progress_desc is None):
            moved = {key: value.to(device) for key, value in batch.items() if key != "_sample_index"}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(assemble_model_input(moved, mean, std))
                if criterion is not None:
                    loss_values = criterion(outputs, moved["y_amount"], moved["y_valid"])
            if criterion is not None:
                batch_size_actual = len(batch["y_amount"])
                for key, value in loss_values.items():
                    if (key == "loss" or key.endswith("_loss")) and isinstance(value, torch.Tensor) and value.numel() == 1:
                        loss_totals[key] = loss_totals.get(key, 0.0) + float(value.item()) * batch_size_actual
                        loss_counts[key] = loss_counts.get(key, 0) + batch_size_actual
            prob = outputs["occurrence_probability"].float().cpu().numpy()
            amount = outputs["ungated_amount"].float().cpu().numpy()
            target = batch["y_amount"].numpy()
            valid = batch["y_valid"].numpy().astype(bool)
            zone = outputs["coverage_zone"].cpu().numpy()
            for index in range(len(prob)):
                sample_index = int(batch["_sample_index"][index]) if "_sample_index" in batch else cursor
                meta = dataset.metadata(sample_index)
                cursor += 1
                time = meta["forecast_time"]
                if current is not None and time != current:
                    finish(state)
                    state = start()
                if state is None:
                    state = start()
                current = time
                row, col = int(meta["grid_row"]), int(meta["grid_column"])
                area = (slice(row, row + PATCH_SIZE), slice(col, col + PATCH_SIZE))
                mask = valid[index]
                if use_coverage_log:
                    direct_mask = (zone[index] == 0).astype(np.float64)
                    patch_w = blend * (1.0 + coverage_boost * direct_mask)
                    p_clipped = np.clip(prob[index].astype(np.float64), 1e-6, 1.0 - 1e-6)
                    logit_p = np.log(p_clipped / (1.0 - p_clipped))
                    log_a = np.log1p(np.maximum(amount[index].astype(np.float64), 0.0))
                    state["prob"][(..., *area)] += logit_p * patch_w
                    state["amount"][(..., *area)] += log_a * patch_w
                    state["pred_weight"][(..., *area)] += patch_w
                else:
                    state["prob"][(..., *area)] += prob[index] * blend
                    state["amount"][(..., *area)] += amount[index] * blend
                    state["pred_weight"][(..., *area)] += blend
                state["target"][(..., *area)] += target[index] * mask
                state["target_count"][(..., *area)] += mask
                state["zone"][area] = np.minimum(state["zone"][area], zone[index])
    if state is not None:
        finish(state)
    return {key: total / loss_counts[key] for key, total in loss_totals.items()}


def tune_zone_thresholds(
    model: torch.nn.Module,
    dataset: FY3G3HDataset,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    config: ProjectConfig,
    *,
    criterion: torch.nn.Module | None = None,
    diagnostics_probability_threshold: float | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Search for optimal zone thresholds on a validation dataset and evaluate with those thresholds."""
    search = ZoneThresholdSearch(
        minimum_positive=config.train.min_metric_positive_voxels,
        threshold_min=config.train.threshold_min,
        threshold_max=config.train.threshold_max,
        threshold_step=config.train.threshold_step,
        far_max=config.train.validation_far_max,
        far_max_by_zone=config.train.validation_far_max_by_zone,
    )
    tqdm_disabled = should_disable_tqdm(config.train.disable_tqdm)
    eval_workers = int(getattr(config.train, "eval_num_workers", 0))
    amp_enabled, amp_dtype = _resolve_eval_amp(device, config)
    gate_mode = getattr(model, "rain_gate_mode", "hard")
    ramp_width = float(getattr(model, "rain_gate_ramp_width", 0.15))

    if getattr(config.train, "eval_single_pass", False):
        cached_files: list[Path] = []
        with TemporaryDirectory(prefix="fy3g_eval_") as tmp_dir:
            tmp_path = Path(tmp_dir)

            def cache_and_search(
                probability: np.ndarray, amount: np.ndarray, target: np.ndarray,
                valid: np.ndarray, zone: np.ndarray,
            ) -> None:
                search.update(probability, target, valid, zone)
                file_path = tmp_path / f"grid_{len(cached_files):05d}.npz"
                np.savez(file_path, p=probability, a=amount, t=target, v=valid, z=zone)
                cached_files.append(file_path)

            losses = for_each_deduplicated_grid(
                model, dataset, mean, std, device, config.train.microbatch_size,
                cache_and_search,
                region=resolve_region(config.data), progress_desc="Validation (single pass)", disable_tqdm=tqdm_disabled,
                criterion=criterion, num_workers=eval_workers,
                amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            )
            selection = search.best()
            thresholds = np.asarray(selection["thresholds"], dtype=np.float32)
            metrics = GridMetrics(thresholds, rain_gate_mode=gate_mode, rain_gate_ramp_width=ramp_width)
            fixed_thresholds = (
                np.full_like(thresholds, diagnostics_probability_threshold)
                if diagnostics_probability_threshold is not None else None
            )
            fixed_metrics = (
                GridMetrics(fixed_thresholds, rain_gate_mode=gate_mode, rain_gate_ramp_width=ramp_width)
                if fixed_thresholds is not None else None
            )
            for file_path in cached_files:
                with np.load(file_path) as data:
                    p, a, t, v, z = data["p"], data["a"], data["t"], data["v"], data["z"]
                metrics.update(p, a, t, v, z)
                if fixed_metrics is not None:
                    fixed_metrics.update(p, a, t, v, z)
    else:
        for_each_deduplicated_grid(
            model, dataset, mean, std, device, config.train.microbatch_size,
            lambda p, a, t, v, z: search.update(p, t, v, z),
            region=resolve_region(config.data), progress_desc="Validation thresholds", disable_tqdm=tqdm_disabled,
            num_workers=eval_workers, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        selection = search.best()
        thresholds = np.asarray(selection["thresholds"], dtype=np.float32)
        metrics = GridMetrics(thresholds, rain_gate_mode=gate_mode, rain_gate_ramp_width=ramp_width)
        fixed_thresholds = (
            np.full_like(thresholds, diagnostics_probability_threshold)
            if diagnostics_probability_threshold is not None else None
        )
        fixed_metrics = (
            GridMetrics(fixed_thresholds, rain_gate_mode=gate_mode, rain_gate_ramp_width=ramp_width)
            if fixed_thresholds is not None else None
        )

        def update_metrics(
            probability: np.ndarray, amount: np.ndarray, target: np.ndarray,
            valid: np.ndarray, zone: np.ndarray,
        ) -> None:
            metrics.update(probability, amount, target, valid, zone)
            if fixed_metrics is not None:
                fixed_metrics.update(probability, amount, target, valid, zone)

        losses = for_each_deduplicated_grid(
            model, dataset, mean, std, device, config.train.microbatch_size,
            update_metrics,
            region=resolve_region(config.data), progress_desc="Validation metrics", disable_tqdm=tqdm_disabled, criterion=criterion,
            num_workers=eval_workers, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )

    result = metrics.finish()
    result["threshold_selection"] = selection
    result["losses"] = losses
    if fixed_metrics is not None:
        fixed_result = fixed_metrics.finish()
        fixed_result["threshold_selection"] = {
            "status": "fixed",
            "thresholds": fixed_thresholds.tolist(),
        }
        result["fixed_threshold_metrics"] = fixed_result
    return result, thresholds


def evaluate_with_fixed_thresholds(
    model: torch.nn.Module,
    dataset: FY3G3HDataset,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    thresholds: np.ndarray,
    microbatch_size: int = 64,
    *,
    criterion: torch.nn.Module | None = None,
    region: RegionBox | None = None,
    progress_desc: str | None = None,
    disable_tqdm: bool = False,
    num_workers: int = 0,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Evaluate dataset using strictly fixed zone thresholds without searching or data leakage."""
    thresholds = np.asarray(thresholds, dtype=np.float32)
    metrics = GridMetrics(
        thresholds,
        rain_gate_mode=getattr(model, "rain_gate_mode", "hard"),
        rain_gate_ramp_width=float(getattr(model, "rain_gate_ramp_width", 0.15)),
    )
    losses = for_each_deduplicated_grid(
        model, dataset, mean, std, device, microbatch_size,
        lambda p, a, t, v, z: metrics.update(p, a, t, v, z),
        region=region, progress_desc=progress_desc, disable_tqdm=disable_tqdm, criterion=criterion,
        num_workers=num_workers, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )
    result = metrics.finish()
    result["losses"] = losses
    result["threshold_selection"] = {
        "status": "fixed",
        "thresholds": thresholds.tolist(),
    }
    return result


def evaluate_deduplicated(
    model: torch.nn.Module,
    dataset: FY3G3HDataset,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    config: ProjectConfig,
    *,
    criterion: torch.nn.Module | None = None,
    diagnostics_probability_threshold: float | None = None,
) -> dict[str, Any]:
    """Validation evaluation helper that searches for optimal thresholds and evaluates."""
    result, _ = tune_zone_thresholds(
        model, dataset, mean, std, device, config,
        criterion=criterion,
        diagnostics_probability_threshold=diagnostics_probability_threshold,
    )
    return result
