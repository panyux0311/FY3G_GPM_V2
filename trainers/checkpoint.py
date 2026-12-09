"""Checkpoint save and load utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import torch

from schema import DATASET_VERSION, FORECAST_LEADS, PATCH_SIZE, TARGET_LEVELS

CHECKPOINT_VERSION = DATASET_VERSION
OUTPUT_CONTRACT = [FORECAST_LEADS, TARGET_LEVELS, PATCH_SIZE, PATCH_SIZE]


def save_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    ema: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Any,
    inputs: dict[str, Any],
    targets: dict[str, Any],
    metrics: dict[str, Any] | None,
    best_score: float | None = None,
    history: list[dict[str, Any]] | None = None,
    training_state: dict[str, Any] | None = None,
    *,
    compact: bool = False,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    thresholds = (
        np.asarray(metrics["threshold_selection"]["thresholds"], np.float32)
        if metrics and "threshold_selection" in metrics
        else model.occurrence_thresholds_by_zone.detach().cpu().numpy()
    )
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "checkpoint_kind": "inference",
        "epoch": epoch,
        "model_state": model.state_dict(),
        "config": config.to_dict() if hasattr(config, "to_dict") else config,
        "input_statistics": inputs,
        "target_statistics": targets,
        "occurrence_thresholds_by_zone": thresholds,
        "output_contract": OUTPUT_CONTRACT,
        "metrics": metrics,
        "best_score": best_score,
        "history": history,
        "training_state": training_state,
    }
    data = payload["config"].get("data", {}) if isinstance(payload["config"], dict) else {}
    region = {key: data[key] for key in ("region_name", "region_lat", "region_lon") if key in data}
    if region:
        payload["region"] = region
    if not compact:
        payload["ema_state"] = ema.state_dict()
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: Path | str,
    device: torch.device,
) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION or payload.get("output_contract") != OUTPUT_CONTRACT:
        raise RuntimeError(f"Checkpoint must use dataset contract {DATASET_VERSION} and output shape {OUTPUT_CONTRACT}")
    return payload


def validate_checkpoint_dataset(payload: dict[str, Any], manifest_sha256: str) -> None:
    """Reject checkpoints trained with statistics from another dataset build."""
    for key in ("input_statistics", "target_statistics"):
        stored = payload.get(key, {}).get("manifest_sha256")
        if not manifest_sha256 or stored != manifest_sha256:
            raise ValueError(f"Checkpoint {key} manifest_sha256 does not match the selected dataset")


def validate_checkpoint_architecture(payload: dict[str, Any], architecture: str, model_config: Any = None) -> None:
    saved = payload.get("config", {}).get("model", {}).get("architecture")
    if saved != architecture:
        raise ValueError(f"Checkpoint architecture {saved!r} does not match configured {architecture!r}")
    if model_config is not None:
        stored = payload.get("config", {}).get("model", {})
        if architecture in ("alphapre", "exprecast", "earthformer", "predformer"):
            for name, field in model_config.__dataclass_fields__.items():
                if name.startswith(architecture + "_") and stored.get(name, field.default) != getattr(model_config, name):
                    raise ValueError(f"Checkpoint model.{name} differs from configuration")
        for name, default in (
            ("simvpv2_spectral_ap", False),
            ("simvpv2_dual_upsample", False),
            ("simvpv2_contrast_refine", False),
            ("simvpv2_multi_lead", False),
            ("simvpv2_use_groupnorm", False),
            ("simvpv2_physics_features", False),
            ("simvpv2_flow_skip", False),
            ("simvpv2_flow_max_displacement", 16.0),
            ("simvpv2_flow_max_displacement_by_lead", None),
            ("simvpv2_lead_embedding", False),
            ("exceedance_head_enabled", False),
            ("exceedance_coupled_amount", False),
            ("exceedance_thresholds_mm_h", [5.0, 10.0, 20.0]),
            ("rain_gate_mode", "hard"),
            ("rain_gate_ramp_width", 0.15),
            ("patch_blend_mode", "uniform"),
            ("patch_blend_min_weight", 0.05),
            ("patch_blend_coverage_boost", 1.5),
        ):
            if stored.get(name, default) != getattr(model_config, name):
                raise ValueError(f"Checkpoint model.{name} differs from configuration; use its original config or train a new model")


def validate_checkpoint_selection(payload: dict[str, Any], domain: str, score_mode: str = "csi") -> None:
    saved = payload.get("config", {}).get("train", {}).get("primary_selection_domain", "macro_all")
    state = payload.get("training_state") or {}
    if saved != domain or state.get("selection_domain", saved) != domain:
        raise ValueError("Checkpoint primary_selection_domain differs; start a new experiment instead of mixing selection scores")
    saved_mode = payload.get("config", {}).get("train", {}).get("selection_score_mode", "csi")
    if saved_mode != score_mode or state.get("selection_score_mode", saved_mode) != score_mode:
        raise ValueError("Checkpoint selection_score_mode differs; start a new experiment instead of mixing selection scores")
