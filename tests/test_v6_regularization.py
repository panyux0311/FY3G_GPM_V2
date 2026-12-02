"""Unit tests for V5.1 anti-overfitting config and V6 regularization/architecture fixes."""
from __future__ import annotations

from copy import deepcopy
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.gpm_dataset import FY3G3HDataset
from datasets.gpm_inputs import _shift_sample_pair, augment_training_batch
from datasets.samplers import classify_stratified_patches
from losses.gpm_loss import V5PrecipitationLoss, build_loss
from models import build_model
from schema import ARRAY_SPECS
from tests.test_training_diagnostics import _MemoryDataset
from tests.test_v5_upgrade import _v5_stats
from trainers.checkpoint import load_checkpoint, validate_checkpoint_architecture
from trainers.gpm_trainer import GPMTrainer
from trainers.optimization import build_optimizer
from utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
V5_CONFIG = ROOT / "configs/gpm_surface_v5.yaml"
V5_1_CONFIG = ROOT / "configs/gpm_surface_v5_1.yaml"
V6_CONFIG = ROOT / "configs/gpm_surface_v6.yaml"


def tiny_v6_config():
    return load_config(V6_CONFIG, overrides=[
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


class TestV51AndV6Configs(unittest.TestCase):
    def test_v5_1_config_values(self):
        cfg = load_config(V5_1_CONFIG)
        self.assertEqual(cfg.name, "gpm_surface_v5_1")
        self.assertEqual(cfg.model.simvpv2_drop_path, 0.25)
        self.assertEqual(cfg.model.simvpv2_skip_dropout, 0.0)
        self.assertFalse(cfg.model.exceedance_detach_coupling)
        self.assertIsNone(cfg.model.simvpv2_flow_max_displacement_by_lead)
        self.assertEqual(cfg.train.epochs, 15)
        self.assertEqual(cfg.train.warmup_epochs, 3)
        self.assertEqual(cfg.train.peak_learning_rate, 1e-4)
        self.assertEqual(cfg.train.ema_decay, 0.9985)
        self.assertEqual(cfg.train.weight_decay, 0.015)
        self.assertEqual(cfg.train.v5_reg_asym_boost, 0.30)
        self.assertEqual(cfg.train.v5_strong_weight, 0.20)
        self.assertEqual(cfg.train.exceedance_positive_weight_cap, 10.0)
        self.assertEqual(cfg.train.sampler_heavy_rain_oversample, 1)
        self.assertEqual(cfg.train.augment_geo_jitter, 0.08)
        self.assertEqual(cfg.train.augment_shift_max_px, 5)

    def test_v6_config_values(self):
        cfg = load_config(V6_CONFIG)
        self.assertEqual(cfg.name, "gpm_surface_v6")
        self.assertEqual(cfg.model.simvpv2_skip_dropout, 0.12)
        self.assertEqual(cfg.model.simvpv2_flow_max_displacement_by_lead, [4.0, 8.0, 12.0])
        self.assertTrue(cfg.model.exceedance_detach_coupling)
        self.assertEqual(cfg.model.exceedance_residual_dropout, 0.10)
        self.assertEqual(cfg.train.v5_flow_tv_weight, 0.015)
        self.assertEqual(cfg.train.v5_flow_mag_weight, 0.001)
        self.assertEqual(cfg.train.augment_cutout_blocks_max, 3)
        self.assertEqual(cfg.train.augment_cutout_min_size, 8)
        self.assertEqual(cfg.train.augment_cutout_max_size, 12)
        self.assertEqual(cfg.train.augment_frame_drop_prob, 0.10)
        self.assertEqual(cfg.train.sampler_heavy_rain_threshold, 5.0)
        self.assertEqual(cfg.train.sampler_heavy_rain_area_threshold, 2.0)
        self.assertEqual(cfg.train.sampler_heavy_rain_min_fraction, 0.005)
        self.assertEqual(cfg.train.sampler_heavy_rain_oversample, 2)

    def test_invalid_v6_config_options_rejected(self):
        invalid_overrides = [
            "model.simvpv2_flow_max_displacement_by_lead=[4.0,8.0]",
            "model.simvpv2_flow_max_displacement_by_lead=[4.0,0.0,12.0]",
            "model.simvpv2_skip_dropout=1.0",
            "model.exceedance_residual_dropout=-0.1",
            "train.v5_flow_tv_weight=-0.01",
            "train.v5_flow_mag_weight=-0.001",
            "train.augment_cutout_blocks_max=0",
            "train.augment_cutout_min_size=14",
            "train.augment_frame_drop_prob=1.5",
            "train.sampler_heavy_rain_min_fraction=1.2",
        ]
        for override in invalid_overrides:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    load_config(V6_CONFIG, overrides=[override])


class TestV6ModelRegularization(unittest.TestCase):
    def test_per_lead_flow_caps_and_state_dict_compatibility_with_v5(self):
        torch.manual_seed(14)
        cfg_v6 = tiny_v6_config()
        cfg_v5 = load_config(V5_CONFIG, overrides=[
            "model.simvpv2_hidden_spatial=8",
            "model.simvpv2_hidden_temporal=16",
            "model.simvpv2_spatial_layers=4",
            "model.simvpv2_temporal_layers=2",
        ])
        model_v6 = build_model(cfg_v6.model)
        model_v5 = build_model(cfg_v5.model)

        # Dropout2d & non-persistent per-lead flow buffer keep state_dict keys 100% compatible with v5
        self.assertEqual(set(model_v6.state_dict().keys()), set(model_v5.state_dict().keys()))
        model_v6.load_state_dict(model_v5.state_dict(), strict=True)

        # Verify Dropout2d modules are attached to skip_merge, mid_skip_merge, decoder_dropout, and exceedance residual
        self.assertTrue(any(isinstance(m, torch.nn.Dropout2d) for m in model_v6.skip_merge.modules()))
        self.assertTrue(any(isinstance(m, torch.nn.Dropout2d) for m in model_v6.mid_skip_merge.modules()))
        self.assertIsInstance(model_v6.decoder_dropout, torch.nn.Dropout2d)
        self.assertIsInstance(model_v6.exceedance_residual_dropout, torch.nn.Dropout2d)

        # Saturate flow predictor bias to verify exact per-lead displacement caps [4, 8, 12]
        with torch.no_grad():
            model_v6.flow_predictor[-1].bias.fill_(50.0)
        model_v6.eval()
        x = torch.randn(2, 3, 43, 64, 64)
        x[:, :, 20:40] = 1.0
        out = model_v6(x)
        flow = out["predicted_flow"]
        for lead_idx, cap in enumerate((4.0, 8.0, 12.0)):
            torch.testing.assert_close(
                flow[:, lead_idx],
                torch.full_like(flow[:, lead_idx], cap),
                atol=1e-4,
                rtol=1e-4,
            )

    def test_exceedance_detach_coupling_blocks_gradient_to_exceedance_head(self):
        torch.manual_seed(14)
        x = torch.randn(2, 3, 43, 64, 64)
        x[:, :, 20:40] = 1.0

        # Detached coupling (v6): amount loss must NOT backprop into exceedance_head
        cfg_detached = tiny_v6_config()
        cfg_detached.model.exceedance_detach_coupling = True
        cfg_detached.model.simvpv2_skip_dropout = 0.0
        cfg_detached.model.exceedance_residual_dropout = 0.0
        m_det = build_model(cfg_detached.model)
        m_det.configure_target_transform(_v5_stats(), True)
        out_det = m_det(x)
        out_det["amount_normalized"].sum().backward()
        self.assertIsNone(m_det.exceedance_head.weight.grad)
        self.assertIsNotNone(m_det.exceedance_amount_residual.weight.grad)
        self.assertGreater(float(m_det.exceedance_amount_residual.weight.grad.abs().sum()), 0.0)

        # Coupled without detach (v5): amount loss DOES backprop into exceedance_head
        cfg_coupled = deepcopy(cfg_detached)
        cfg_coupled.model.exceedance_detach_coupling = False
        m_cpl = build_model(cfg_coupled.model)
        m_cpl.load_state_dict(m_det.state_dict())
        out_cpl = m_cpl(x)
        out_cpl["amount_normalized"].sum().backward()
        self.assertIsNotNone(m_cpl.exceedance_head.weight.grad)
        self.assertGreater(float(m_cpl.exceedance_head.weight.grad.abs().sum()), 0.0)


class TestV6FlowRegularizationLoss(unittest.TestCase):
    def test_flow_tv_and_magnitude_regularization(self):
        cfg = tiny_v6_config()
        criterion = build_loss(_v5_stats(), cfg.train, cfg.model)
        self.assertIsInstance(criterion, V5PrecipitationLoss)
        self.assertAlmostEqual(criterion.flow_tv_weight, 0.015)
        self.assertAlmostEqual(criterion.flow_mag_weight, 0.001)

        shape = (2, 3, 1, 32, 32)
        target = torch.full(shape, 3.0)
        valid = torch.ones(shape, dtype=torch.bool)

        def base_outputs(flow: torch.Tensor):
            return {
                "occurrence_logits": torch.full(shape, 0.5, requires_grad=True),
                "amount_normalized": torch.full(shape, 0.2, requires_grad=True),
                "amount_log": torch.full(shape, 1.0, requires_grad=True),
                "intensity_exceedance_logits": torch.zeros((2, 3, 1, 3, 32, 32), requires_grad=True),
                "coverage_zone": torch.zeros((2, 32, 32), dtype=torch.long),
                "predicted_flow": flow,
            }

        # Spatially constant flow equal to per-lead caps [4, 8, 12] -> normalized=1.0 everywhere
        const_flow = torch.ones((2, 3, 2, 8, 8))
        const_flow[:, 0] *= 4.0
        const_flow[:, 1] *= 8.0
        const_flow[:, 2] *= 12.0
        const_flow.requires_grad_(True)
        res_const = criterion(base_outputs(const_flow), target, valid)
        self.assertAlmostEqual(float(res_const["flow_tv_loss"].item()), 0.0, places=6)
        self.assertAlmostEqual(float(res_const["flow_mag_loss"].item()), 1.0, places=6)
        self.assertAlmostEqual(float(res_const["flow_reg_loss"].item()), 0.001, places=6)

        # Spatially varying checkerboard flow -> positive TV & magnitude + valid gradients
        grid_y, grid_x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
        checker = (((grid_y + grid_x) % 2) * 2 - 1).float()
        noisy_flow = (checker.view(1, 1, 1, 8, 8).expand(2, 3, 2, 8, 8).clone() * 4.0).requires_grad_(True)
        res_noisy = criterion(base_outputs(noisy_flow), target, valid)
        self.assertGreater(float(res_noisy["flow_tv_loss"].item()), 0.0)
        self.assertGreater(float(res_noisy["flow_mag_loss"].item()), 0.0)
        expected_reg = 0.015 * res_noisy["flow_tv_loss"] + 0.001 * res_noisy["flow_mag_loss"]
        torch.testing.assert_close(res_noisy["flow_reg_loss"], expected_reg)
        res_noisy["loss"].backward()
        self.assertIsNotNone(noisy_flow.grad)
        self.assertTrue(torch.isfinite(noisy_flow.grad).all())
        self.assertGreater(float(noisy_flow.grad.abs().sum()), 0.0)

        # Empty valid mask yields exact 0 flow reg and total loss
        empty_flow = noisy_flow.detach().clone().requires_grad_(True)
        res_empty = criterion(base_outputs(empty_flow), target, torch.zeros_like(valid))
        self.assertEqual(float(res_empty["flow_reg_loss"].item()), 0.0)
        self.assertEqual(float(res_empty["loss"].item()), 0.0)
        res_empty["loss"].backward()
        self.assertTrue(torch.isfinite(empty_flow.grad).all())


class TestV6SamplerAndAugmentation(unittest.TestCase):
    def test_shift_preserves_continuous_geo_channels_without_zero_border(self):
        inp = torch.zeros(3, 43, 64, 64)
        inp[:, 0:20] = 2.0
        inp[:, 20:40] = 1.0
        # Build a non-zero lat/lon ramp in channels 40:42
        ramp_y = torch.linspace(0.2, 0.8, 64).view(1, 1, 64, 1).expand(3, 1, 64, 64)
        ramp_x = torch.linspace(-0.8, -0.2, 64).view(1, 1, 1, 64).expand(3, 1, 64, 64)
        inp[:, 40:41] = ramp_y
        inp[:, 41:42] = ramp_x
        inp[:, 42] = 1.0
        tgt = torch.full((3, 1, 64, 64), 5.0)
        val = torch.ones((3, 1, 64, 64), dtype=torch.uint8)

        out_inp, out_tgt, out_val = _shift_sample_pair(inp, tgt, val, dy=4, dx=-3)
        # Radar & valid border rows/cols are zeroed out
        self.assertEqual(float(out_inp[:, 0:40, :4, :].abs().max()), 0.0)
        self.assertEqual(float(out_inp[:, 0:40, :, -3:].abs().max()), 0.0)
        self.assertEqual(float(out_val[:, :, :4, :].max()), 0.0)
        self.assertEqual(float(out_tgt[:, :, :4, :].max()), 0.0)
        # Lat/lon channels 40:42 are preserved continuously with NO zero border artifact
        torch.testing.assert_close(out_inp[:, 40:42], inp[:, 40:42])
        self.assertGreater(float(out_inp[:, 40:42, :4, :].abs().min()), 0.1)

    def test_frame_drop_and_multi_block_cutout(self):
        cfg = tiny_v6_config().train
        cfg.augment_geo_jitter = 0.0
        cfg.augment_reflectivity_noise_std = 0.0
        cfg.augment_reflectivity_scale_jitter = 0.0
        cfg.augment_shift_max_px = 0
        cfg.augment_cutout_prob = 1.0
        cfg.augment_cutout_blocks_max = 3
        cfg.augment_cutout_min_size = 8
        cfg.augment_cutout_max_size = 12
        cfg.augment_frame_drop_prob = 1.0

        torch.manual_seed(42)
        x = torch.ones(4, 3, 43, 64, 64)
        x[:, :, 40:42] = 0.75
        y = torch.ones(4, 3, 1, 64, 64)
        v = torch.ones(4, 3, 1, 64, 64, dtype=torch.uint8)

        ax, _, _ = augment_training_batch(x, y, v, cfg)
        # Frame 0 (t-2) radar & orbit direction fully dropped, but lat/lon preserved
        self.assertEqual(float(ax[:, 0, 0:40].abs().max()), 0.0)
        self.assertEqual(float(ax[:, 0, 42].abs().max()), 0.0)
        torch.testing.assert_close(ax[:, 0, 40:42], x[:, 0, 40:42])
        # Frames 1 and 2 remain mostly intact (not dropped)
        self.assertGreater(float(ax[:, 1:3, 20:40].mean()), 0.5)
        # Invalid radar mask strictly forces zero reflectivity
        invalid_radar = ax[:, :, 20:40] < 0.5
        self.assertEqual(float(ax[:, :, 0:20][invalid_radar].abs().max()), 0.0)

    def test_refined_stratified_sampler_requires_peak_and_area_fraction(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shard = root / "shards/train/shard_00000"
            shard.mkdir(parents=True)
            n = 4
            for name, (dtype, shape) in ARRAY_SPECS.items():
                arr = np.zeros((n, *shape), dtype=dtype)
                if name == "y_valid":
                    arr[:] = 1
                if name == "y_amount":
                    # 0: covered, single noisy pixel >= 5.0 (area fraction = 1/12288 < 0.005 -> NOT oversampled)
                    arr[0, 0, 0, 0, 0] = 6.0
                    # 1: covered, peak=6.0 AND 2% pixels >= 2.0 (> 0.005 -> OVERSAMPLED)
                    arr[1, 0, 0, :16, :16] = 2.5
                    arr[1, 0, 0, 0, 0] = 6.0
                    # 2: covered, broad moderate rain peak=4.0 (< 5.0 -> NOT oversampled)
                    arr[2, :, :, :32, :32] = 4.0
                    # 3: low-cov dry -> background
                    arr[3] = 0.0
                np.save(shard / f"{name}.npy", arr)
            meta = []
            for i in range(n):
                frac = [0.0, 0.0, 0.0] if i == 3 else [0.3, 0.0, 0.0]
                meta.append(json.dumps({
                    "sample_id": f"s_{i}",
                    "forecast_time": f"2025-07-01T0{i}:00:00+00:00",
                    "grid_row": 0,
                    "grid_column": 0,
                    "input_valid_fraction": frac,
                }))
            (shard / "metadata.jsonl").write_text("\n".join(meta) + "\n", encoding="utf-8")
            (shard / "shard_manifest.json").write_text(
                json.dumps({"status": "complete", "sample_count": n}), encoding="utf-8"
            )

            with FY3G3HDataset(root, "train") as ds:
                bg, heavy = classify_stratified_patches(
                    ds,
                    heavy_rain_threshold=5.0,
                    heavy_rain_area_threshold=2.0,
                    heavy_rain_min_fraction=0.005,
                    disable_tqdm=True,
                )
                self.assertEqual(bg, {3})
                self.assertEqual(heavy, {1})


class TestV6EndToEndTrainingAndCheckpoint(unittest.TestCase):
    def test_v6_two_epoch_training_and_checkpoint_flow_cap_validation(self):
        cfg = tiny_v6_config()
        stats = _v5_stats()
        model = build_model(cfg.model)
        model.configure_target_transform(stats, True)
        ema = deepcopy(model).eval()
        train_ds = _MemoryDataset()
        val_ds = _MemoryDataset()
        logger = logging.getLogger("test_v6_e2e")
        logger.handlers.clear()
        logger.addHandler(logging.NullHandler())

        with TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            ctx = SimpleNamespace(
                config=cfg,
                output_dir=out_dir,
                device=torch.device("cpu"),
                logger=logger,
                inputs={"manifest_sha256": "v6hash", "mean": [[0.0] * 10] * 2, "std": [[1.0] * 10] * 2},
                targets={**stats, "manifest_sha256": "v6hash"},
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
            payload = load_checkpoint(best_path, torch.device("cpu"))
            validate_checkpoint_architecture(payload, "simvpv2", cfg.model)

            # Mismatched per-lead flow caps must be rejected
            wrong_cfg = deepcopy(cfg)
            wrong_cfg.model.simvpv2_flow_max_displacement_by_lead = [3.0, 6.0, 9.0]
            with self.assertRaises(ValueError):
                validate_checkpoint_architecture(payload, "simvpv2", wrong_cfg.model)

            # Strict state_dict reload succeeds
            restored = build_model(cfg.model)
            restored.configure_target_transform(payload["target_statistics"], True)
            restored.load_state_dict(payload["model_state"], strict=True)


if __name__ == "__main__":
    unittest.main()
