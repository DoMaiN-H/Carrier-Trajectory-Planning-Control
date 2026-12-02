"""SI-valued configuration and readers for the wave and motion datasets."""

from dataclasses import dataclass, replace
import json
from math import isfinite, pi
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _positive(*values):
    return all(isfinite(value) and value > 0.0 for value in values)


@dataclass(frozen=True)
class SeaState:
    height: float
    period: float

    def __post_init__(self):
        if not (isfinite(self.height) and self.height >= 0 and _positive(self.period)):
            raise ValueError("Wave height must be nonnegative and period must be positive")

    def with_overrides(self, **changes):
        return replace(self, **changes)


def load_sea_states(root=ROOT):
    cases = load_json(Path(root) / "data/literature/sea_states.json")["cases"]
    return {
        row["source_level"]: SeaState(row["significant_wave_height_m"], row["average_wave_period_s"])
        for row in cases
    }


def load_wave_test_seeds(root=ROOT):
    return load_json(Path(root) / "configs/wave_test_seeds.json")


def load_wave_elevation(root=ROOT):
    return load_json(Path(root) / "data/literature/wave_elevation.json")


def load_deck_motion(root=ROOT):
    """Return the archived schema in its original units, with angles in degrees."""
    return load_json(Path(root) / "data/simulation_v1/deck_motion.json")


def load_civil_motion_observations(root=ROOT):
    return load_json(Path(root) / "data/literature/civil_motion_observations.json")


def motion_samples_si(samples, columns):
    """Copy sample rows and convert the explicitly degree-valued columns to radians."""
    values = np.array(samples, dtype=float, copy=True)
    if values.ndim < 1 or values.shape[-1] != len(columns):
        raise ValueError("Motion samples and column metadata must have the same width")
    degree_columns = [index for index, name in enumerate(columns) if "deg" in name.split("_")]
    values[..., degree_columns] = np.deg2rad(values[..., degree_columns])
    return values


@dataclass(frozen=True)
class Articulation:
    """Axle and hitch geometry in metres, with signed offsets from each CG."""

    a: float
    b: float
    c_h: float
    a_a: float
    b_a: float
    evaluation_offset: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        offset = tuple(self.evaluation_offset)
        if not _positive(self.a + self.b, self.a_a + self.b_a):
            raise ValueError("Wheelbases must be positive")
        if len(offset) != 2 or not all(map(isfinite, (self.a, self.b, self.c_h, self.a_a, self.b_a, *offset))):
            raise ValueError("Geometry and evaluation point must be finite")
        object.__setattr__(self, "evaluation_offset", offset)

    @property
    def l_t(self):
        return self.a + self.b

    @property
    def l_a(self):
        return self.a_a + self.b_a

    @property
    def m1(self):
        return -self.c_h - self.b

    def with_overrides(self, **changes):
        return replace(self, **changes)


@dataclass(frozen=True)
class Body:
    mass: float
    height: float
    inertia: tuple[float, float, float]
    track: float

    def __post_init__(self):
        inertia = tuple(self.inertia)
        if len(inertia) != 3 or not _positive(self.mass, self.track, *inertia):
            raise ValueError("Mass, track width and all three moments of inertia must be positive")
        if not isfinite(self.height) or self.height < 0:
            raise ValueError("CG height must be finite and nonnegative")
        object.__setattr__(self, "inertia", inertia)


@dataclass(frozen=True)
class PlantConfig:
    geometry: Articulation
    tractor: Body
    trailer: Body
    hitch_height: float
    mu: float = 0.60
    roll_front_share: float = 0.5
    front_drive_share: float = 0.4
    front_brake_share: float = 0.4
    cornering_per_load: float = 8.0
    cornering_stiffness: tuple[float, float, float] | None = None
    rolling_resistance: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gravity: float = 9.81
    dt: float = 0.01
    velocity_eps: float = 0.05
    hold_enter: float = 0.02
    hold_exit: float = 0.04
    load_tolerance: float = 1e-3
    max_load_iterations: int = 12
    beta_limit: float = pi / 3
    relaxation_length: float = 0.0
    steering_lag: float = 0.0

    def __post_init__(self):
        if not _positive(self.mu, self.gravity, self.dt, self.velocity_eps,
                         self.load_tolerance, self.beta_limit, self.hold_exit, self.cornering_per_load):
            raise ValueError("Friction, scales and tolerances must be positive")
        if not 0 <= self.hold_enter < self.hold_exit or self.max_load_iterations < 1:
            raise ValueError("Invalid hold thresholds or iteration limit")
        for share in (self.roll_front_share, self.front_drive_share, self.front_brake_share):
            if not 0 <= share <= 1:
                raise ValueError("Load and drive shares must lie in [0, 1]")
        for value in (self.hitch_height, self.relaxation_length, self.steering_lag):
            if not isfinite(value) or value < 0:
                raise ValueError("Hitch height, relaxation length and steering lag must be nonnegative")
        for name in ("rolling_resistance", "cornering_stiffness"):
            values = getattr(self, name)
            if values is None and name == "cornering_stiffness":
                continue
            values = tuple(values)
            if len(values) != 3 or any(not isfinite(value) or value < 0 for value in values):
                raise ValueError(f"{name} must supply three finite nonnegative values")
            object.__setattr__(self, name, values)

    def with_overrides(self, **changes):
        return replace(self, **changes)
