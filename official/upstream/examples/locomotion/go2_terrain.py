"""Terrain geometry and command-line parameters for the Go2 environment."""

import math
from dataclasses import dataclass

import genesis as gs
import numpy as np


@dataclass(frozen=True)
class TerrainConfig:
    kind: str = "flat"
    slope_deg: float = 5.0
    rough_amplitude_m: float = 0.02
    seed: int = 1

    # A 20 s walk at 0.5 m/s covers 10 m. Leave room for overshoot and lateral drift.
    x_bounds = (-3.0, 18.0)
    y_bounds = (-5.0, 5.0)
    grid_m = 0.1
    edge_margin_m = 0.6
    rough_wavelength_m = (0.85, 1.8)

    def __post_init__(self):
        if self.kind not in ("flat", "slope", "rough"):
            raise ValueError(f"Unknown terrain: {self.kind}")
        if not math.isfinite(self.slope_deg) or not 0 <= self.slope_deg < 45:
            raise ValueError("Slope angle must be in [0, 45) degrees.")
        if not math.isfinite(self.rough_amplitude_m) or self.rough_amplitude_m < 0:
            raise ValueError("Rough terrain amplitude must be finite and nonnegative.")
        if self.seed < 0:
            raise ValueError("Terrain seed must be nonnegative.")

    @property
    def slope_rad(self):
        return math.radians(self.slope_deg) if self.kind == "slope" else 0.0

    def heights_m(self):
        x = np.linspace(*self.x_bounds, round((self.x_bounds[1] - self.x_bounds[0]) / self.grid_m) + 1)
        y = np.linspace(*self.y_bounds, round((self.y_bounds[1] - self.y_bounds[0]) / self.grid_m) + 1)
        if self.kind == "flat":
            return np.zeros((x.size, y.size))
        if self.kind == "slope":
            return np.broadcast_to(x[:, None] * math.tan(self.slope_rad), (x.size, y.size)).copy()

        rng = np.random.default_rng(self.seed)
        headings = rng.uniform(0.0, 2.0 * np.pi, size=8)
        wavelengths = rng.uniform(*self.rough_wavelength_m, size=8)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=8)
        distance = x[:, None, None] * np.cos(headings) + y[None, :, None] * np.sin(headings)
        heights = np.sin(2.0 * np.pi * distance / wavelengths + phases).sum(axis=2)
        heights -= heights.mean()
        return heights * (self.rough_amplitude_m / np.abs(heights).max())

    def morph(self):
        if self.kind == "flat":
            return gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True)
        return gs.morphs.Terrain(
            pos=(self.x_bounds[0], self.y_bounds[0], 0.0),
            height_field=self.heights_m(),
            horizontal_scale=self.grid_m,
            vertical_scale=1.0,  # The input grid already stores meters.
        )


def add_terrain_arguments(parser):
    parser.add_argument("--terrain", choices=("flat", "slope", "rough"), default=None)
    parser.add_argument("--slope-deg", type=float)
    parser.add_argument("--rough-amplitude", type=float, metavar="METERS")
    parser.add_argument("--terrain-seed", type=int)


def terrain_from_args(args, saved=None):
    config = dict(saved or {})
    overrides = {
        "kind": args.terrain,
        "slope_deg": args.slope_deg,
        "rough_amplitude_m": args.rough_amplitude,
        "seed": args.terrain_seed,
    }
    config.update({key: value for key, value in overrides.items() if value is not None})
    return TerrainConfig(**config)
