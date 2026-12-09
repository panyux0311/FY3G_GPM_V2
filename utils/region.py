"""Geographic study bounds on the existing East Asia grid."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from typing import TYPE_CHECKING

import numpy as np

from schema import GRID_DEGREES, GRID_SHAPE, PATCH_SIZE

if TYPE_CHECKING:
    from utils.config import DataConsumerConfig

RAW_REGION_LAT = (0.0, 60.0)
RAW_REGION_LON = (60.0, 150.0)
CHINA_REGION_LAT = (15.0, 55.0)
CHINA_REGION_LON = (72.0, 136.0)


@dataclass(frozen=True)
class RegionBox:
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    @property
    def extent(self) -> tuple[float, float, float, float]:
        return self.lon_min, self.lon_max, self.lat_min, self.lat_max

    @property
    def is_full(self) -> bool:
        return self.extent == (*RAW_REGION_LON, *RAW_REGION_LAT)

    @lru_cache(maxsize=64)
    def grid_bounds(self, grid_degrees: float = GRID_DEGREES, grid_shape: tuple[int, int] = GRID_SHAPE) -> tuple[int, int, int, int]:
        def index(value: float, origin: float, size: int) -> int:
            return max(0, min(size, ceil(round((value - origin) / grid_degrees, 10))))

        return (index(self.lat_min, RAW_REGION_LAT[0], grid_shape[0]),
                index(self.lat_max, RAW_REGION_LAT[0], grid_shape[0]),
                index(self.lon_min, RAW_REGION_LON[0], grid_shape[1]),
                index(self.lon_max, RAW_REGION_LON[0], grid_shape[1]))

    def patch_intersects(self, grid_row: int, grid_col: int, patch_size: int = PATCH_SIZE) -> bool:
        r0, r1, c0, c1 = self.grid_bounds()
        return (max(r0, grid_row) < min(r1, grid_row + patch_size)
                and max(c0, grid_col) < min(c1, grid_col + patch_size))

    def grid_mask(self, grid_shape: tuple[int, int] = GRID_SHAPE, grid_degrees: float = GRID_DEGREES) -> np.ndarray:
        r0, r1, c0, c1 = self.grid_bounds(grid_degrees, grid_shape)
        mask = np.zeros(grid_shape, dtype=bool)
        mask[r0:r1, c0:c1] = True
        return mask

    def patch_mask(self, grid_row: int, grid_col: int, patch_size: int = PATCH_SIZE) -> np.ndarray:
        r0, r1, c0, c1 = self.grid_bounds()
        mask = np.zeros((patch_size, patch_size), dtype=bool)
        mask[max(0, r0-grid_row):max(0, r1-grid_row), max(0, c0-grid_col):max(0, c1-grid_col)] = True
        return mask


def resolve_region(data_config: DataConsumerConfig) -> RegionBox:
    name = getattr(data_config, "region_name", "full")
    if name not in ("full", "china"):
        raise ValueError(f"Unknown region_name: {name!r}")

    def bounds(axis: str, raw: tuple[float, float], china: tuple[float, float]) -> tuple[float, float]:
        values = getattr(data_config, f"region_{axis}", None)
        if values is None:
            return china if name == "china" else raw
        if isinstance(values, (list, tuple)) and len(values) == 2:
            low, high = map(float, values)
            if raw[0] <= low < high <= raw[1]:
                return low, high
        raise ValueError(f"region_{axis} must contain increasing bounds within {raw}")

    return RegionBox(name, *bounds("lat", RAW_REGION_LAT, CHINA_REGION_LAT),
                     *bounds("lon", RAW_REGION_LON, CHINA_REGION_LON))
