"""SI-valued configuration and readers for the wave and motion datasets."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
from math import isfinite, pi
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


MODE_ALIASES: dict[str, str] = {"P_ora": "P_oracle", "C_ora": "C_oracle"}


def normalize_mode_alias(name: str) -> str:
    return MODE_ALIASES.get(name, name)


@dataclass(frozen=True)
class UniTransferConfig:
    period_s: float
    dt_s: float
    heave_K: float
    heave_tau_s: float
    roll_K_deg_per_m: float
    roll_tau_s: float
    pitch_K_deg_per_m: float
    pitch_tau_s: float


@dataclass(frozen=True)
class VesselHullConfig:
    displacement_t: float
    waterplane_coeff_Cw: float
    beam_ref_m: float
    length_ref_m: float


@dataclass(frozen=True)
class HeaveRAOConfig:
    added_mass_ratio_z: float
    xi_z: float
    smith_depth_z_m: float
    tau_lp_z_s: float
    gain_z: float


@dataclass(frozen=True)
class PitchRAOConfig:
    c_theta: float
    GM_L_m: float
    added_inertia_ratio_theta: float
    xi_theta: float
    smith_length_theta_m: float
    tau_lp_theta_s: float
    gain_theta: float


@dataclass(frozen=True)
class RollRAOConfig:
    c_phi: float
    GM_T_m: float
    added_inertia_ratio_phi: float
    xi_phi: float
    smith_depth_phi_m: float
    tau_lp_phi_s: float
    gain_phi: float


@dataclass(frozen=True)
class DirTransferConfig:
    period_s: float
    dt_s: float
    directional_spread_std_deg: float
    chi_primary_deg: float
    model_type: str
    ship_speed_m_s: float
    gravity_m_s2: float
    seawater_density_kg_m3: float
    vessel_hull: VesselHullConfig
    heave: HeaveRAOConfig
    pitch: PitchRAOConfig
    roll: RollRAOConfig
    heave_K: float
    heave_tau_z_s: float
    pitch_K_theta_deg: float
    pitch_tau_theta_s: float
    roll_K_phi_deg: float
    roll_omega_r_rad_s: float
    roll_zeta_r: float
    roll_tau_roll_lp_s: float

    def __post_init__(self):
        if self.model_type not in ("carrier_rao", "empirical_legacy"):
            raise ValueError(f"Unknown directional transfer model {self.model_type!r}")
        hull, heave, pitch, roll = self.vessel_hull, self.heave, self.pitch, self.roll
        positive = (
            self.period_s, self.dt_s, self.gravity_m_s2, self.seawater_density_kg_m3,
            hull.displacement_t, hull.waterplane_coeff_Cw, hull.beam_ref_m, hull.length_ref_m,
            heave.xi_z, heave.tau_lp_z_s, pitch.c_theta, pitch.GM_L_m, pitch.xi_theta,
            pitch.tau_lp_theta_s, roll.c_phi, roll.GM_T_m, roll.xi_phi, roll.tau_lp_phi_s,
            self.heave_tau_z_s, self.pitch_tau_theta_s, self.roll_omega_r_rad_s,
            self.roll_zeta_r, self.roll_tau_roll_lp_s,
        )
        nonnegative = (
            self.directional_spread_std_deg, self.ship_speed_m_s,
            heave.added_mass_ratio_z, heave.smith_depth_z_m, heave.gain_z,
            pitch.added_inertia_ratio_theta, pitch.smith_length_theta_m, pitch.gain_theta,
            roll.added_inertia_ratio_phi, roll.smith_depth_phi_m, roll.gain_phi,
        )
        if not all(isfinite(value) and value > 0 for value in positive):
            raise ValueError("Directional transfer periods, vessel dimensions, hydrostatics, and damping must be positive and finite")
        if not all(isfinite(value) and value >= 0 for value in nonnegative):
            raise ValueError("Directional spread, ship speed, added ratios, Smith lengths, and RAO gains must be nonnegative and finite")
        if hull.waterplane_coeff_Cw > 1 or not isfinite(self.chi_primary_deg):
            raise ValueError("Waterplane coefficient must be at most one and the heading must be finite")


@dataclass(frozen=True)
class WaveProtocolConfig:
    uni: UniTransferConfig
    dir: DirTransferConfig
    causal_history_window_s: float


@dataclass(frozen=True)
class DatasetPaths:
    sea_states: Path
    wave_test_seeds: Path
    wave_elevation: Path
    deck_motion: Path
    civil_motion_observations: Path
    params: Path
    scenes: Path
    corridors: Path
    deck_stations: Path


@dataclass(frozen=True)
class PredictorConfig:
    dt_sample_s: float
    history_window_s: float
    max_horizon_steps: int
    var_lag_candidates: tuple[int, ...]
    ridge_alpha_candidates: tuple[float, ...]
    fast_var_lag_candidates: tuple[int, ...]
    fast_ridge_alpha_candidates: tuple[float, ...]
    valid_horizon_range_s: tuple[float, float]
    hd_skill_ratio: float
    causal_envelope_quantile: float
    kelm_C_candidates: tuple[float, ...]
    kelm_gamma_candidates: tuple[float, ...]
    fast_kelm_C_candidates: tuple[float, ...]
    fast_kelm_gamma_candidates: tuple[float, ...]
    validation_stride: int
    fast_validation_stride: int
    kelm_max_samples: int
    fast_kelm_max_samples: int
    train_replicate: str
    val_replicate: str
    external_ship_validation: Path


def load_dataset_paths(root=ROOT) -> DatasetPaths:
    root = Path(root)
    seeds_path = root / "configs/wave_test_seeds.json"
    params_path = root / "configs/params_v1_v2_m0.json"
    scenes_path = root / "configs/scenes_s1_s2_s3.json"
    seeds = load_json(seeds_path) if seeds_path.is_file() else {}
    params = load_json(params_path) if params_path.is_file() else {}
    scenes = load_json(scenes_path) if scenes_path.is_file() else {}
    return DatasetPaths(
        sea_states=root / "data/literature/sea_states.json",
        wave_test_seeds=seeds_path,
        wave_elevation=root / (seeds.get("reference_wave_file") or "data/literature/wave_elevation.json"),
        deck_motion=root / (seeds.get("reference_deck_file") or "data/simulation_v1/deck_motion.json"),
        civil_motion_observations=root / (params.get("predictor", {}).get("external_ship_validation")
                                          or "data/literature/civil_motion_observations.json"),
        params=params_path,
        scenes=scenes_path,
        corridors=root / (scenes.get("corridors_path") or "configs/corridors_frozen.json"),
        deck_stations=root / "data/\u7532\u677f\u529f\u80fd\u7ad9\u4f4d\u4f4d\u59ff\u53c2\u6570.json",
    )


def load_wave_protocol(root=ROOT, *, path: Path | None = None) -> WaveProtocolConfig:
    path = Path(root) / "configs/wave_test_seeds.json" if path is None else Path(path)
    return _load_wave_protocol(path if path == ROOT / "configs/wave_test_seeds.json" else path.resolve())


@lru_cache(maxsize=None)
def _load_wave_protocol(path: Path) -> WaveProtocolConfig:
    protocol = load_json(path)["synthesis_protocol"]
    uni = protocol["legacy_unidirectional_transfer_M_uni"]
    direction = protocol["directional_wave_slope_transfer_M_dir"]
    legacy = direction["empirical_legacy"]
    dt = float(protocol["dt_s"])
    return WaveProtocolConfig(
        uni=UniTransferConfig(
            float(protocol["legacy_compatible_prefix_s"]), dt,
            float(uni["heave"]["K"]), float(uni["heave"]["tau_s"]),
            float(uni["roll"]["K_deg_per_m"]), float(uni["roll"]["tau_s"]),
            float(uni["pitch"]["K_deg_per_m"]), float(uni["pitch"]["tau_s"]),
        ),
        dir=DirTransferConfig(
            period_s=float(protocol["duration_s"]), dt_s=dt,
            directional_spread_std_deg=float(direction["directional_spread_std_deg"]),
            chi_primary_deg=float(direction["chi_primary_deg"]), model_type=direction["model_type"],
            ship_speed_m_s=float(direction["ship_speed_m_s"]), gravity_m_s2=float(direction["gravity_m_s2"]),
            seawater_density_kg_m3=float(direction["seawater_density_kg_m3"]),
            vessel_hull=VesselHullConfig(**direction["vessel_hull"]),
            heave=HeaveRAOConfig(**direction["heave"]),
            pitch=PitchRAOConfig(**direction["pitch"]),
            roll=RollRAOConfig(**direction["roll"]),
            heave_K=float(legacy["heave"]["K"]), heave_tau_z_s=float(legacy["heave"]["tau_z_s"]),
            pitch_K_theta_deg=float(legacy["pitch"]["K_theta_deg"]),
            pitch_tau_theta_s=float(legacy["pitch"]["tau_theta_s"]),
            roll_K_phi_deg=float(legacy["roll"]["K_phi_deg"]), roll_omega_r_rad_s=float(legacy["roll"]["omega_r_rad_s"]),
            roll_zeta_r=float(legacy["roll"]["zeta_r"]), roll_tau_roll_lp_s=float(legacy["roll"]["tau_roll_lp_s"]),
        ),
        causal_history_window_s=float(protocol["causal_history_window_s"]),
    )


def load_predictor_config(root=ROOT, *, params_path: Path | None = None,
                          seeds_path: Path | None = None) -> PredictorConfig:
    paths = load_dataset_paths(root)
    pred = load_json(paths.params if params_path is None else params_path)["predictor"]
    split = load_wave_test_seeds(root, path=paths.wave_test_seeds if seeds_path is None else seeds_path)["split_policy"]
    return PredictorConfig(
        dt_sample_s=float(pred["dt_sample_s"]),
        history_window_s=float(pred["history_window_s"]),
        max_horizon_steps=int(pred["max_horizon_steps"]),
        var_lag_candidates=tuple(pred["var_lag_candidates"]),
        ridge_alpha_candidates=tuple(pred["ridge_alpha_candidates"]),
        fast_var_lag_candidates=tuple(pred["fast_var_lag_candidates"]),
        fast_ridge_alpha_candidates=tuple(pred["fast_ridge_alpha_candidates"]),
        valid_horizon_range_s=tuple(pred["valid_horizon_range_s"]),
        hd_skill_ratio=float(pred["hd_skill_ratio"]),
        causal_envelope_quantile=float(pred["causal_envelope_quantile"]),
        kelm_C_candidates=tuple(pred["kelm_benchmark"]["C_candidates"]),
        kelm_gamma_candidates=tuple(pred["kelm_benchmark"]["gamma_candidates"]),
        fast_kelm_C_candidates=tuple(pred["fast_kelm_C_candidates"]),
        fast_kelm_gamma_candidates=tuple(pred["fast_kelm_gamma_candidates"]),
        validation_stride=int(pred["validation_stride"]),
        fast_validation_stride=int(pred["fast_validation_stride"]),
        kelm_max_samples=int(pred["kelm_max_samples"]),
        fast_kelm_max_samples=int(pred["fast_kelm_max_samples"]),
        train_replicate=split["train_dev"][0],
        val_replicate=split["validation_tuning"][0],
        external_ship_validation=Path(root) / pred["external_ship_validation"],
    )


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


def load_sea_states(root=ROOT, *, path: Path | None = None):
    cases = load_json(load_dataset_paths(root).sea_states if path is None else path)["cases"]
    return {
        row["source_level"]: SeaState(row["significant_wave_height_m"], row["average_wave_period_s"])
        for row in cases
    }


def load_wave_test_seeds(root=ROOT, *, path: Path | None = None):
    return load_json(load_dataset_paths(root).wave_test_seeds if path is None else path)


def load_wave_elevation(root=ROOT, *, path: Path | None = None):
    return load_json(load_dataset_paths(root).wave_elevation if path is None else path)


def load_deck_motion(root=ROOT, *, path: Path | None = None):
    """Return the archived schema in its original units, with angles in degrees."""
    return load_json(load_dataset_paths(root).deck_motion if path is None else path)


def load_civil_motion_observations(root=ROOT, *, path: Path | None = None):
    return load_json(load_dataset_paths(root).civil_motion_observations if path is None else path)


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
