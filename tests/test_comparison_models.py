"""Integration coverage for the four China-region comparison runs."""
from pathlib import Path
import unittest

import torch

from losses.gpm_loss import build_loss, V5PrecipitationLoss
from models import build_model, model_parameter_count
from tests.test_v5_upgrade import _v5_stats
from utils.config import load_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NAMES = ("alphapre", "exprecast", "earthformer", "predformer")
FORECAST_KEYS = {"prediction", "occurrence_logits", "occurrence_probability", "amount_log",
                 "amount_normalized", "ungated_amount", "occurrence_threshold_map"}


class ComparisonModelsTest(unittest.TestCase):
    def test_china_configs(self):
        for name in NAMES:
            with self.subTest(name=name):
                cfg = load_config(CONFIGS / f"gpm_china_{name}.yaml")
                self.assertEqual(cfg.model.architecture, name)
                self.assertEqual(cfg.data.region_name, "china")
                self.assertEqual(cfg.data.region_lat, [15., 55.])
                self.assertEqual(cfg.data.region_lon, [72., 136.])
                count = model_parameter_count(build_model(cfg.model))["total"]
                self.assertTrue(4_000_000 <= count <= 7_000_000, count)

    def test_forecast_and_backward(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        for name in NAMES:
            for multi, amp in ((True, True), (False, False)):
                with self.subTest(name=name, multi=multi, amp=amp):
                    cfg = load_config(CONFIGS / f"gpm_china_{name}.yaml")
                    cfg.model.simvpv2_multi_lead = multi
                    cfg.model.simvpv2_physics_features = multi
                    cfg.model.simvpv2_drop_path = 0.
                    model = build_model(cfg.model)
                    x = torch.randn(1, 3, 43, 64, 64, requires_grad=True)
                    with self.assertRaises(ValueError):
                        model(x[:, :2])
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        out = model(x)
                    self.assertEqual(set(out), FORECAST_KEYS | {"feature", "coverage_zone", "intensity_exceedance_logits"})
                    shape = (1, 3, 1, 64, 64)
                    for key in FORECAST_KEYS:
                        self.assertEqual(out[key].shape, shape)
                    self.assertEqual(out["coverage_zone"].shape, (1, 64, 64))
                    self.assertEqual(out["feature"].shape, (1, cfg.model.distillation_channels, 16, 16))
                    self.assertEqual(out["intensity_exceedance_logits"].shape, (1, 3, 1, 3, 64, 64))
                    for value in out.values():
                        self.assertTrue(value.isfinite().all())
                    criterion = build_loss(_v5_stats(), cfg.train, cfg.model)
                    self.assertIsInstance(criterion, V5PrecipitationLoss)
                    target = torch.rand(shape) * 12
                    loss = criterion(out, target, torch.ones_like(target, dtype=torch.bool))["loss"]
                    loss.backward()
                    self.assertTrue(x.grad.isfinite().all())
                    self.assertGreater(x.grad.abs().sum().item(), 0.)

    def test_training_mode_multibatch_with_drop_path(self):
        from models.SimVPv2 import DropPath

        drop = DropPath(0.25).train()
        for shape in ((4, 4, 32), (4, 3, 16, 32), (4, 3, 8, 8, 32)):
            tensor = torch.ones(shape)
            out = drop(tensor)
            self.assertEqual(out.shape, shape)

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        for name in NAMES:
            with self.subTest(name=name):
                cfg = load_config(CONFIGS / f"gpm_china_{name}.yaml")
                if name != "alphapre":
                    self.assertGreater(cfg.model.simvpv2_drop_path, 0.0)
                model = build_model(cfg.model)
                model.train()
                x = torch.randn(4, 3, 43, 64, 64, requires_grad=True)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=True):
                    out = model(x)
                self.assertEqual(out["prediction"].shape, (4, 3, 1, 64, 64))
                loss = out["occurrence_logits"].float().mean() + out["amount_log"].float().mean()
                loss.backward()
                self.assertTrue(x.grad.isfinite().all())
