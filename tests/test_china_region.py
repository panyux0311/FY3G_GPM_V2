import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from datasets.gpm_dataset import FY3G3HDataset
from schema import GRID_SHAPE
from tests.test_dataset import _create_mock_dataset
from tests.test_evaluation_grid import _ConstantModel, _EdgeDataset
from trainers.evaluation import for_each_deduplicated_grid
from utils.config import DataConsumerConfig, ProjectConfig
from utils.region import resolve_region
from visualization.gpm import plot_surface_leads


class TestChinaRegion(unittest.TestCase):
    def setUp(self):
        self.region = resolve_region(DataConsumerConfig(region_name="china"))

    def test_geometry(self):
        region = self.region
        self.assertEqual(region.grid_bounds(), (150, 550, 120, 760))
        self.assertEqual(region.extent, (72, 136, 15, 55))
        self.assertEqual(region.grid_bounds(grid_shape=(200, 250)), (150, 200, 120, 250))
        expected = np.zeros(GRID_SHAPE, bool)
        expected[150:550, 120:760] = True
        np.testing.assert_array_equal(region.grid_mask(), expected)
        for row, col in [(86, 57), (87, 56), (87, 57), (150, 120), (549, 759), (550, 760)]:
            with self.subTest(row=row, col=col):
                pixels = np.pad(expected, ((0, 64), (0, 64)))[row:row + 64, col:col + 64]
                self.assertEqual(region.patch_intersects(row, col), pixels.any())
                np.testing.assert_array_equal(region.patch_mask(row, col), pixels)

    def test_config(self):
        config = ProjectConfig()
        self.assertTrue(resolve_region(config.data).is_full)
        config.data.region_name = "china"
        config.data.region_lat = [20, 30]
        self.assertEqual(resolve_region(config.data).extent, (72, 136, 20, 30))
        for bounds in [[14, 14], [55, 15], [-1, 55], [15, 61], [15]]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                config.data.region_lat = bounds
                config.validate()

    def test_dataset_metadata_filter_and_validity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_mock_dataset(root)
            shard = root / "shards/train/shard_00000"
            coords = [(86, 120), (87, 57), (200, 200), (550, 120)]
            metadata = [json.dumps(dict(grid_row=r, grid_column=c)) for r, c in coords]
            (shard / "metadata.jsonl").write_text("\n".join(metadata))
            valid = np.load(shard / "y_valid.npy")
            valid.fill(1)
            valid[2, ..., 0, 0] = 0
            np.save(shard / "y_valid.npy", valid)
            with patch("numpy.load", side_effect=AssertionError("array read during init")):
                dataset = FY3G3HDataset(root, "train", region=self.region)
            with dataset:
                self.assertEqual(dataset.index, [(0, 1), (0, 2)])
                boundary = np.zeros_like(valid[1])
                boundary[..., -1, -1] = 1
                np.testing.assert_array_equal(dataset[0]["y_valid"], boundary)
                np.testing.assert_array_equal(dataset[1]["y_valid"], valid[2])

    def test_grid_callback(self):
        expected = np.zeros(GRID_SHAPE, bool)
        expected[517:550, 759] = True
        dataset = _EdgeDataset()
        with patch.object(dataset, "metadata", return_value=dict(grid_row=517, grid_column=759, forecast_time="t")):
            expected[517:550, 759] = True
            grids = []
            for_each_deduplicated_grid(
                _ConstantModel(), dataset, torch.zeros(2, 10), torch.ones(2, 10),
                torch.device("cpu"), 1, lambda p, a, t, v, z: grids.append(v), region=self.region,
            )
        self.assertEqual(len(grids), 1)
        np.testing.assert_array_equal(grids[0], np.broadcast_to(expected, (3, 1, *GRID_SHAPE)))

    def test_plot_extent_and_pngs(self):
        from matplotlib.axes import Axes

        values = np.zeros((3, 1, *GRID_SHAPE), np.float32)
        zone = np.zeros(GRID_SHAPE, np.int8)
        imshow = Axes.imshow
        with TemporaryDirectory() as tmp, patch.object(Axes, "imshow", autospec=True, side_effect=imshow) as images:
            paths = plot_surface_leads(values, values, values, values == 0, zone, np.zeros((3, 1, 3)),
                                       tmp, region=self.region)
            self.assertEqual(len(paths), 3)
            for path in paths:
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(images.call_count, 9)
            for call in images.call_args_list:
                self.assertEqual(call.args[1].shape, (400, 640))
                self.assertEqual(call.kwargs["extent"], self.region.extent)

