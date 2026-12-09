import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch

from models import build_model
from losses.gpm_loss import build_loss
from tests.test_v5_upgrade import ROOT, _v5_stats
from trainers.checkpoint import validate_checkpoint_architecture
from utils.config import load_config


FLAGS = ("simvpv2_spectral_ap", "simvpv2_dual_upsample", "simvpv2_contrast_refine")
SMALL = ["model.simvpv2_hidden_spatial=8", "model.simvpv2_hidden_temporal=16",
         "model.simvpv2_temporal_layers=2"]


class TestSimVPv2V7(unittest.TestCase):
    def test_china_recipes(self):
        for version in ("v5_1", "v7"):
            cfg = load_config(ROOT / f"configs/gpm_china_simvpv2_{version}.yaml")
            self.assertEqual(cfg.data.region_name, "china")
            self.assertEqual(list(cfg.data.region_lat), [15, 55])
            self.assertEqual(list(cfg.data.region_lon), [72, 136])
            for flag in FLAGS:
                self.assertEqual(getattr(cfg.model, flag), version == "v7")
            self.assertEqual(cfg.train.v5_freq_weight, 0.05 if version == "v7" else 0.0)

    def test_legacy_strict_load_and_forward(self):
        path = ROOT / "configs/gpm_surface_v5_1.yaml"
        cfg = load_config(path, SMALL)
        legacy = build_model(cfg.model).eval()
        stored = asdict(cfg.model)
        for flag in FLAGS:
            del stored[flag]
        payload = {"config": {"model": stored}}
        explicit = load_config(path, SMALL + [f"model.{flag}=false" for flag in FLAGS])
        validate_checkpoint_architecture(payload, "simvpv2", explicit.model)
        model = build_model(explicit.model).eval()
        self.assertEqual(model.state_dict().keys(), legacy.state_dict().keys())
        model.load_state_dict(legacy.state_dict(), strict=True)
        x = torch.randn(1, 3, 43, 64, 64)
        with torch.no_grad(), patch("torch.fft.rfft2", side_effect=AssertionError):
            expected, actual = legacy(x), model(x)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            criterion = build_loss(_v5_stats(), explicit.train, explicit.model)
            target = torch.ones_like(actual["amount_log"])
            self.assertNotIn("freq_loss", criterion(actual, target, target.bool()))
        for flag in FLAGS:
            cfg = load_config(path, SMALL + [f"model.{flag}=true"])
            with self.assertRaisesRegex(ValueError, flag):
                validate_checkpoint_architecture(payload, "simvpv2", cfg.model)

    def test_forward_backward_with_frequency_loss(self):
        cfg = load_config(ROOT / "configs/gpm_china_simvpv2_v7.yaml", SMALL)
        stats = _v5_stats()
        for amp in (False, True):
            with self.subTest(bfloat16=amp):
                model = build_model(cfg.model)
                model.configure_target_transform(stats, True)
                criterion = build_loss(stats, cfg.train, cfg.model)
                x = torch.randn(1, 3, 43, 64, 64)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                    outputs = model(x)
                    target = torch.rand_like(outputs["amount_log"], dtype=torch.float32)
                    valid = target > 0.25
                    losses = criterion(outputs, target, valid)
                for value in outputs.values():
                    self.assertTrue(value.isfinite().all())
                pred_log = outputs["amount_log"].float().flatten(1, 2)
                mask = valid.flatten(1, 2)
                pred = torch.fft.rfft2(pred_log * mask, norm="ortho").abs().log1p()
                truth = torch.fft.rfft2(target.flatten(1, 2).log1p() * mask, norm="ortho").abs().log1p()
                error = torch.nn.functional.smooth_l1_loss(pred, truth, reduction="none", beta=0.25)
                torch.testing.assert_close(losses["freq_loss"], (error.mean((0, 2, 3)) * criterion.channel_weight).mean())
                self.assertTrue(losses["loss"].isfinite())
                losses["loss"].backward()
                for param in model.parameters():
                    if param.grad is not None:
                        self.assertTrue(param.grad.isfinite().all())
                for param in (model.spectral_ap.spectral_scale, model.dual_upsample["0"].gate.weight,
                              model.contrast_scale):
                    self.assertGreater(param.grad.abs().sum().item(), 0)
