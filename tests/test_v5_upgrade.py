"""Comprehensive regression and feature tests for the V5 architecture, SSIM loss, augmentation, sampler, and fast evaluation."""
from __future__ import annotations

from copy import deepcopy
import json
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.gpm_dataset import FY3G3HDataset
from datasets.gpm_inputs import assemble_model_input, augment_training_batch
from datasets.samplers import ForecastTimeRoundRobinBatchSampler, classify_stratified_patches
from losses.gpm_loss import V5PrecipitationLoss, build_loss
from metrics.gpm_metrics import compute_selection_score
from models import build_model, model_parameter_count
from schema import ARRAY_SPECS, DATASET_VERSION
from tests.test_evaluation_diagnostics import _PatchDataset, _PatchModel
from tests.test_loss import _mock_stats
from tests.test_training_diagnostics import _MemoryDataset
from trainers.checkpoint import load_checkpoint, validate_checkpoint_architecture, validate_checkpoint_selection
from trainers.evaluation import for_each_deduplicated_grid, tune_zone_thresholds
from trainers.gpm_trainer import GPMTrainer, copy_ema
from trainers.optimization import build_optimizer, compute_step_lr_factor
from utils.config import load_config
from utils.rain_gate import gate_rain_numpy, gate_rain_torch
from utils.target_transform import threshold_positive_counts

ROOT = Path(__file__).resolve().parents[1]
V5_CONFIG = ROOT / "configs/gpm_surface_v5.yaml"


def tiny_v5_config():
    return load_config(V5_CONFIG, overrides=[
        "train.device=cpu",
        "train.disable_tqdm=true",
        "train.epochs=2",
        "train.warmup_epochs=1",
        "train.effective_batch_size=2",
        "train.microbatch_size=2",
        "train.num_workers=0",
        "train.eval_num_workers=0",
        "train.eval_use_amp=false",
        "train.diagnostics_enabled=false",
        "model.simvpv2_hidden_spatial=8",
        "model.simvpv2_hidden_temporal=16",
        "model.simvpv2_spatial_layers=4",
        "model.simvpv2_temporal_layers=2",
    ])


def _v5_stats():
    stats = _mock_stats()
    # Add group_count matching intensity_edges_mm_h for [2.0, 5.0, 10.0] derivation
    counts = [[800, 100, 30, 20, 20, 15, 10, 5, 0, 0, 0]]
    stats["group_count"] = [counts, counts, counts]
    stats["rain_count"] = [[200], [200], [200]]
    stats["valid_count"] = [[1000], [1000], [1000]]
    return stats


class TestV5ConfigAndParams(unittest.TestCase):
    def test_v5_config_loads_and_parameter_count_is_reasonable(self):
        cfg = load_config(V5_CONFIG)
        self.assertEqual(cfg.model.simvpv2_hidden_spatial, 64)
        self.assertEqual(cfg.model.simvpv2_hidden_temporal, 256)
        self.assertEqual(cfg.model.simvpv2_temporal_layers, 6)
        self.assertTrue(cfg.model.simvpv2_use_groupnorm)
        self.assertTrue(cfg.model.simvpv2_physics_features)
        self.assertTrue(cfg.model.simvpv2_flow_skip)
        self.assertTrue(cfg.model.simvpv2_lead_embedding)
        self.assertTrue(cfg.model.exceedance_coupled_amount)
        self.assertEqual(cfg.model.exceedance_thresholds_mm_h, [2.0, 5.0, 10.0])
        self.assertEqual(cfg.model.rain_gate_mode, "threshold_anchored")
        self.assertEqual(cfg.model.patch_blend_mode, "hann_coverage")
        self.assertEqual(cfg.train.loss_version, "v5")
        self.assertEqual(cfg.train.selection_score_mode, "composite_v5")
        self.assertEqual(cfg.train.sampler_mode, "stratified_v5")

        model = build_model(cfg.model)
        params = model_parameter_count(model)["total"]
        self.assertGreater(params, 3_000_000)
        self.assertLess(params, 8_000_000)
        # Ensure BatchNorm2d is completely replaced by GroupNorm
        bn_modules = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        self.assertEqual(len(bn_modules), 0)

    def test_threshold_positive_counts_derived_from_group_count(self):
        stats = _v5_stats()
        counts = threshold_positive_counts(stats, [2.0, 5.0, 10.0])
        # Bins >=2: 20+15+10+5=50; >=5: 15+10+5=30; >=10: 10+5=15
        np.testing.assert_array_equal(counts[0, 0], np.array([50, 30, 15]))


class TestV5ModelAndRainGate(unittest.TestCase):
    def test_v5_forward_backward_flow_and_coupled_head(self):
        torch.manual_seed(14)
        cfg = tiny_v5_config()
        model = build_model(cfg.model)
        model.configure_target_transform(_v5_stats(), True)
        x = torch.randn(2, 3, 43, 64, 64)
        x[:, :, 20:40] = (torch.rand(2, 3, 20, 64, 64) > 0.5).float()
        out = model(x)

        self.assertEqual(tuple(out["prediction"].shape), (2, 3, 1, 64, 64))
        self.assertEqual(tuple(out["intensity_exceedance_logits"].shape), (2, 3, 1, 3, 64, 64))
        self.assertIn("predicted_flow", out)
        self.assertEqual(tuple(out["predicted_flow"].shape), (2, 3, 2, 16, 16))
        # Flow predictor starts at zero displacement
        torch.testing.assert_close(out["predicted_flow"], torch.zeros_like(out["predicted_flow"]))

        # Verify exceedance residual coupling passes gradient to exceedance_amount_residual
        out["amount_normalized"].sum().backward()
        self.assertIsNotNone(model.exceedance_amount_residual.weight.grad)
        self.assertGreater(float(model.exceedance_amount_residual.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(model.flow_predictor[-1].weight.grad)
        self.assertIsNotNone(model.lead_scale.grad)

    def test_threshold_anchored_gate_preserves_heavy_rain_core(self):
        p = np.array([0.40, 0.50, 0.575, 0.65, 0.90], dtype=np.float32)
        amt = np.full_like(p, 20.0)
        thr = np.full_like(p, 0.50)
        out_np = gate_rain_numpy(p, amt, thr, mode="threshold_anchored", ramp_width=0.15)
        out_pt = gate_rain_torch(
            torch.from_numpy(p), torch.from_numpy(amt), torch.from_numpy(thr),
            mode="threshold_anchored", ramp_width=0.15,
        ).numpy()
        np.testing.assert_allclose(out_np, out_pt, atol=1e-5)
        # Below threshold -> 0; at threshold -> 0; halfway -> 10; >= thr+0.15 -> exact 20.0 (no compression!)
        np.testing.assert_allclose(out_np, np.array([0.0, 0.0, 10.0, 20.0, 20.0], dtype=np.float32), atol=1e-5)


class TestV5LossAndSSIM(unittest.TestCase):
    def test_v5_loss_four_terms_zone_attenuation_and_ssim_identity(self):
        cfg = tiny_v5_config()
        criterion = build_loss(_v5_stats(), cfg.train, cfg.model)
        self.assertIsInstance(criterion, V5PrecipitationLoss)

        shape = (2, 3, 1, 32, 32)
        target = torch.zeros(shape)
        target[:, :, :, 8:24, 8:24] = 8.0
        valid = torch.ones(shape, dtype=torch.bool)

        # Perfect match should yield near-zero SSIM loss
        perfect_log = torch.log1p(target)
        perfect_outputs = {
            "occurrence_logits": torch.where(target >= 0.1, torch.full(shape, 6.0), torch.full(shape, -6.0)),
            "amount_normalized": criterion.transform.normalize_layer(target),
            "amount_log": perfect_log,
            "intensity_exceedance_logits": torch.zeros((2, 3, 1, 3, 32, 32)),
            "coverage_zone": torch.zeros((2, 32, 32), dtype=torch.long),
        }
        res_perfect = criterion(perfect_outputs, target, valid)
        self.assertLess(float(res_perfect["ssim_loss"].item()), 1e-5)

        # Zone attenuation check: uncovered (zone=2, weight=0.05) vs direct (zone=0, weight=1.0)
        def make_outputs(zone_val: int):
            return {
                "occurrence_logits": torch.full(shape, 0.2, requires_grad=True),
                "amount_normalized": torch.full(shape, -0.5, requires_grad=True),
                "amount_log": torch.full(shape, 0.6, requires_grad=True),
                "intensity_exceedance_logits": torch.zeros((2, 3, 1, 3, 32, 32), requires_grad=True),
                "coverage_zone": torch.full((2, 32, 32), zone_val, dtype=torch.long),
            }

        direct_out = make_outputs(0)
        uncov_out = make_outputs(2)
        res_direct = criterion(direct_out, target, valid)
        res_uncov = criterion(uncov_out, target, valid)
        for key in ("focal_loss", "rain_amount_loss", "ssim_loss", "exceedance_loss", "strong_fss_loss"):
            self.assertGreater(float(res_direct[key].detach()), 0.0)
            torch.testing.assert_close(res_uncov[key], res_direct[key] * 0.05, rtol=1e-4, atol=1e-5)

        # Backward finite and non-zero on all heads
        res_direct["loss"].backward()
        for key in ("occurrence_logits", "amount_normalized", "amount_log", "intensity_exceedance_logits"):
            self.assertTrue(torch.isfinite(direct_out[key].grad).all())
            self.assertGreater(float(direct_out[key].grad.abs().sum()), 0.0)

        # Empty valid mask produces exact 0 loss and finite gradients
        empty_out = make_outputs(0)
        res_empty = criterion(empty_out, target, torch.zeros_like(valid))
        self.assertEqual(float(res_empty["loss"].detach()), 0.0)
        res_empty["loss"].backward()
        self.assertTrue(torch.isfinite(empty_out["occurrence_logits"].grad).all())


class TestV5AugmentationSamplerAndEval(unittest.TestCase):
    def test_augmentation_preserves_invalid_masks_and_shifts_synchronously(self):
        cfg = tiny_v5_config().train
        torch.manual_seed(7)
        x = torch.zeros(4, 3, 43, 64, 64)
        x[:, :, 0:20, 20:40, 20:40] = 1.5
        x[:, :, 20:40, 20:40, 20:40] = 1.0
        x[:, :, 40:42] = 0.5
        y = torch.full((4, 3, 1, 64, 64), 3.0)
        v = torch.ones((4, 3, 1, 64, 64), dtype=torch.uint8)

        ax, ay, av = augment_training_batch(x, y, v, cfg)
        self.assertEqual(ax.shape, x.shape)
        self.assertEqual(ay.shape, y.shape)
        # Wherever radar valid mask is 0, reflectivity must remain strictly 0
        invalid_radar = ax[:, :, 20:40] < 0.5
        self.assertEqual(float(ax[:, :, 0:20][invalid_radar].abs().max()), 0.0)
        # Geo jitter changed geo coordinates
        self.assertFalse(torch.equal(ax[:, :, 40:42], x[:, :, 40:42]))

    def test_stratified_sampler_downsamples_background_and_oversamples_heavy_rain(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shard = root / "shards/train/shard_00000"
            shard.mkdir(parents=True)
            n = 6
            for name, (dtype, shape) in ARRAY_SPECS.items():
                arr = np.zeros((n, *shape), dtype=dtype)
                if name == "y_valid":
                    arr[:] = 1
                if name == "y_amount":
                    # 0,1: low-cov dry; 2,3: low-cov light rain (0.5 < 1.0 -> background)
                    arr[2:4] = 0.5
                    # 4: covered heavy rain (>= 2.0 -> oversample!)
                    arr[4] = 5.0
                    # 5: covered light rain (normal keep 1x)
                    arr[5] = 0.3
                np.save(shard / f"{name}.npy", arr)
            meta = []
            for i in range(n):
                frac = [0.0, 0.0, 0.0] if i < 4 else [0.3, 0.0, 0.0]
                meta.append(json.dumps({
                    "sample_id": f"s_{i}",
                    "forecast_time": f"2025-07-01T0{i}:00:00+00:00",
                    "grid_row": 0, "grid_column": 0,
                    "input_valid_fraction": frac,
                }))
            (shard / "metadata.jsonl").write_text("\n".join(meta) + "\n", encoding="utf-8")
            (shard / "shard_manifest.json").write_text(json.dumps({"status": "complete", "sample_count": n}), encoding="utf-8")

            ds = FY3G3HDataset(root, "train")
            try:
                bg, heavy = classify_stratified_patches(ds, disable_tqdm=True)
                self.assertEqual(bg, {0, 1, 2, 3})
                self.assertEqual(heavy, {4})
                groups = {f"t{i}": [i] for i in range(n)}
                sampler = ForecastTimeRoundRobinBatchSampler(
                    groups, batch_size=2, seed=14,
                    dry_uncovered_indices=bg, uncovered_patch_keep_ratio=0.25,
                    oversample_indices=heavy, oversample_factor=2,
                )
                # Kept bg=ceil(4*0.25)=1, normal=1 (idx 5), heavy=1*2=2 (idx 4) -> total 4
                self.assertEqual(sampler.sample_count, 4)
                emitted = [idx for batch in sampler for idx in batch]
                self.assertEqual(len(emitted), 4)
                self.assertEqual(emitted.count(4), 2)
                self.assertEqual(emitted.count(5), 1)
            finally:
                ds.close()

    def test_single_pass_matches_two_pass_and_hann_coverage_boosts_direct(self):
        class _ZonePatchDataset(torch.utils.data.Dataset):
            def __init__(self, records):
                self.records = records

            def __len__(self):
                return len(self.records)

            def __getitem__(self, idx):
                r = self.records[idx]
                return {
                    "x": torch.tensor([r["probability"], float(r["zone"])], dtype=torch.float32),
                    "y_amount": torch.full((3, 1, 64, 64), float(r["target"])),
                    "y_valid": torch.ones((3, 1, 64, 64), dtype=torch.bool),
                    "_sample_index": torch.tensor(idx, dtype=torch.int64),
                }

            def metadata(self, idx):
                return self.records[idx]

        class _ZonePatchModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_blend_mode = "hann_coverage"
                self.patch_blend_coverage_boost = 2.0
                self.rain_gate_mode = "threshold_anchored"
                self.rain_gate_ramp_width = 0.15

            def forward(self, x):
                p = x[:, 0].reshape(-1, 1, 1, 1, 1).expand(-1, 3, 1, 64, 64)
                z = x[:, 1].to(torch.int8).reshape(-1, 1, 1).expand(-1, 64, 64)
                return {"occurrence_probability": p, "ungated_amount": p * 10.0, "coverage_zone": z}

        records = [
            dict(forecast_time="t1", grid_row=0, grid_column=0, probability=0.8, target=5.0, zone=0),
            dict(forecast_time="t1", grid_row=32, grid_column=32, probability=0.2, target=5.0, zone=2),
        ]
        ds = _ZonePatchDataset(records)
        model = _ZonePatchModel()

        cfg_single = tiny_v5_config()
        cfg_single.train.eval_single_pass = True
        cfg_two = deepcopy(cfg_single)
        cfg_two.train.eval_single_pass = False

        with patch("trainers.evaluation.GRID_SHAPE", (96, 96)), patch(
            "trainers.evaluation.assemble_model_input", side_effect=lambda batch, *_: batch["x"]
        ):
            res_single, thr_single = tune_zone_thresholds(model, ds, None, None, torch.device("cpu"), cfg_single)
            res_two, thr_two = tune_zone_thresholds(model, ds, None, None, torch.device("cpu"), cfg_two)

        np.testing.assert_allclose(thr_single, thr_two)
        self.assertAlmostEqual(res_single["summary"]["mae_mm_h"], res_two["summary"]["mae_mm_h"], places=6)
        self.assertAlmostEqual(res_single["summary"]["csi"], res_two["summary"]["csi"], places=6)

        # Verify hann_coverage boosts the direct-covered patch over the uncovered patch at overlap (48, 48)
        stitched = []
        with patch("trainers.evaluation.GRID_SHAPE", (96, 96)), patch(
            "trainers.evaluation.assemble_model_input", side_effect=lambda batch, *_: batch["x"]
        ):
            for_each_deduplicated_grid(model, ds, None, None, torch.device("cpu"), 2, lambda *a: stitched.append(a))
        prob_grid = stitched[0][0]
        from trainers.evaluation import _patch_blend_weights
        win = _patch_blend_weights()
        w0 = float(win[48, 48]) * 3.0
        w1 = float(win[16, 16]) * 1.0
        expected_logit = (w0 * math.log(0.8 / 0.2) + w1 * math.log(0.2 / 0.8)) / (w0 + w1)
        expected_prob = 1.0 / (1.0 + math.exp(-expected_logit))
        self.assertAlmostEqual(float(prob_grid[0, 0, 48, 48]), expected_prob, places=5)
        self.assertGreater(float(prob_grid[0, 0, 48, 48]), 0.60)

    def test_composite_selection_score_optimizer_no_decay_and_ema_preserves_thresholds(self):
        summary = {"csi": 0.30, "csi_by_threshold": {"0.1": 0.40, "2": 0.20, "5": 0.10}}
        score = compute_selection_score(summary, mode="composite_v5", weights=[0.40, 0.35, 0.25])
        self.assertAlmostEqual(score, 0.40 * 0.40 + 0.35 * 0.20 + 0.25 * 0.10, places=6)

        cfg = tiny_v5_config()
        model = build_model(cfg.model)
        opt = build_optimizer(model, cfg.train)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], cfg.train.weight_decay)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)

        ema = deepcopy(model)
        custom_thr = np.full((3, 1, 3), 0.77, dtype=np.float32)
        ema.set_occurrence_thresholds_by_zone(custom_thr)
        copy_ema(ema, model, 0.99)
        np.testing.assert_allclose(ema.occurrence_thresholds_by_zone.numpy(), custom_thr)

        # Step LR schedule warms up and anneals smoothly
        self.assertAlmostEqual(compute_step_lr_factor(1, 10, 100, 1e-4, 5e-6), 0.1)
        self.assertAlmostEqual(compute_step_lr_factor(10, 10, 100, 1e-4, 5e-6), 1.0)
        self.assertAlmostEqual(compute_step_lr_factor(100, 10, 100, 1e-4, 5e-6), 0.05)

    def test_v5_two_epoch_end_to_end_training_and_compact_checkpoint(self):
        cfg = tiny_v5_config()
        stats = _v5_stats()
        model = build_model(cfg.model)
        model.configure_target_transform(stats, True)
        ema = deepcopy(model).eval()
        train_ds = _MemoryDataset()
        val_ds = _MemoryDataset()
        logger = logging.getLogger("test_v5_e2e")
        logger.handlers.clear()
        logger.addHandler(logging.NullHandler())

        with TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            ctx = SimpleNamespace(
                config=cfg,
                output_dir=out_dir,
                device=torch.device("cpu"),
                logger=logger,
                inputs={"manifest_sha256": "v5hash", "mean": [[0.0] * 10] * 2, "std": [[1.0] * 10] * 2},
                targets={**stats, "manifest_sha256": "v5hash"},
                mean=torch.zeros(2, 10),
                std=torch.ones(2, 10),
                model=model,
                ema=ema,
                optimizer=build_optimizer(model, cfg.train),
                criterion=build_loss(stats, cfg.train, cfg.model),
                train_dataset=train_ds,
                val_dataset=val_ds,
                train_loader=DataLoader(train_ds, batch_size=2, shuffle=False),
                train_diagnostic_dataset=None,
                diagnostic_audit=None,
                start_epoch=1,
                resume_checkpoint=None,
                resume_payload=None,
            )
            with patch("trainers.evaluation.GRID_SHAPE", (64, 64)):
                result = GPMTrainer(ctx).train()
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["epochs"], 2)

            best_path = out_dir / "checkpoints/best_balanced_inference.pt"
            resume_path = out_dir / "checkpoints/last_resume.pt"
            self.assertTrue(best_path.exists())
            self.assertTrue(resume_path.exists())

            best_payload = load_checkpoint(best_path, torch.device("cpu"))
            # Compact inference checkpoint omits optimizer_state & redundant ema_state
            self.assertNotIn("optimizer_state", best_payload)
            self.assertNotIn("ema_state", best_payload)
            validate_checkpoint_architecture(best_payload, "simvpv2", cfg.model)
            validate_checkpoint_selection(best_payload, "observable", "composite_v5")

            # Resume checkpoint retains full optimizer and ema state
            resume_payload = load_checkpoint(resume_path, torch.device("cpu"))
            self.assertIn("optimizer_state", resume_payload)
            self.assertIn("ema_state", resume_payload)
            self.assertGreater(resume_payload["training_state"]["global_step"], 0)

            # Restoring inference model from compact checkpoint works strictly
            restored = build_model(cfg.model)
            restored.configure_target_transform(best_payload["target_statistics"], True)
            restored.load_state_dict(best_payload.get("ema_state", best_payload["model_state"]), strict=True)


if __name__ == "__main__":
    unittest.main()
