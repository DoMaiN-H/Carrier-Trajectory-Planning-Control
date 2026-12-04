"""Deterministic paired experiments on generic moving platforms."""

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from enum import Enum
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing
from operator import index
import os
from pathlib import Path
import platform
from time import perf_counter
from typing import NamedTuple
from urllib.parse import quote

import numpy as np
import pandas as pd

from ..config import (
    ROOT, SeaState, load_predictor_config, load_sea_states, load_wave_protocol, load_wave_test_seeds,
    normalize_mode_alias,
)
from ..control import CKinConfig, ControllerMode, NMPCConfig, run_closed_loop_tracking
from ..control.nmpc import TrackingResult
from ..dynamics.plant import Plant, detect_lateral_sway
from ..environment.wave_deck import M_dir
from ..planning import (
    CheckpointLog, CorridorSafeBoxes, HomotopySTDPPlanner, PlanCost,
    PlanResult, PlanTrajectory, PlannerConfig, ReferenceSnapshot, RiskMode, Stage2Config,
    Stage2CorridorNLP, ThreeCheckpointReplanner,
)
from ..planning.stage2_nlp import ReferenceSegment
from ..prediction import (
    ConditionalDeckDistribution, DirectVARPredictor, benchmark_sea_state_predictors,
    extract_wave_channels, load_wave_trajectory,
)
from ..scenarios import ScenarioBundle
from ..prediction.predictors import ZeroMeanPredictor
from ..prediction.validation import _benchmark, _origins, _select_var
from ..scenario_binding import load_frozen_params


TRACK_A_GROUPS = ("P_flat+C0_mean", "P0+C0_mean", "P_env+C0_mean", "P1+C0_mean",
                  "P0+C1", "P_env+C1", "P1+C1", "P_ora+C_ora")
TRACK_B_LADDER = ("C_kin", "C0_zoh", "C0_mean", "C1", "C_oracle")
_PREDICTOR_DEFAULTS = load_predictor_config()
_HISTORY_DT = _PREDICTOR_DEFAULTS.dt_sample_s
_HISTORY_S = _PREDICTOR_DEFAULTS.history_window_s


def fit_deck_predictor_9d(sea_state, chi_deg, *, fast=True, root=ROOT,
                          predictor_config=None) -> tuple[DirectVARPredictor, float]:
    """Calibrate and fit a predictor for all nine motion channels at one heading."""
    cfg = load_predictor_config(root) if predictor_config is None else predictor_config
    chi = np.deg2rad(chi_deg)
    if isinstance(sea_state, SeaState):
        # Use the archived split's independent seeds to generate train/validation
        # waves for a custom climate, with the same causal calibration protocol.
        seeds_by_level = load_wave_test_seeds(root)["sea_states"]
        seeds = seeds_by_level[min(seeds_by_level, key=int)]
        protocol = load_wave_protocol(root).dir
        train, validation = [
            extract_wave_channels(M_dir(sea_state, seeds[replicate], chi, protocol=protocol), cfg.dt_sample_s, 9)
            for replicate in (cfg.train_replicate, cfg.val_replicate)
        ]
        prefix = "fast_" if fast else ""
        stride = getattr(cfg, prefix + "validation_stride")
        horizon = cfg.max_horizon_steps
        model = _select_var(train, validation, horizon, getattr(cfg, prefix + "var_lag_candidates"),
                            getattr(cfg, prefix + "ridge_alpha_candidates"), stride)
        start = round(cfg.history_window_s / cfg.dt_sample_s) - 1
        origins = _origins(validation, model.p, horizon, start, stride)
        bench = _benchmark(validation, origins, {"Direct-VAR": model}, horizon, cfg.dt_sample_s,
                           cfg.history_window_s, {}, skill_ratio=cfg.hd_skill_ratio)
        return model, float(np.clip(bench.H_d, *cfg.valid_horizon_range_s))
    bench = benchmark_sea_state_predictors(sea_state, chi=chi, channels=9, config=cfg, fast=fast, root=root)
    wave = load_wave_trajectory(sea_state, cfg.train_replicate, chi, root)
    train = extract_wave_channels(wave, cfg.dt_sample_s, 9)
    selected = bench.selected_parameters
    model = DirectVARPredictor(selected["p"], selected["alpha"], cfg.max_horizon_steps).fit(train)
    return model, float(np.clip(bench.H_d, *cfg.valid_horizon_range_s))


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    track: str
    scene_id: str
    group: str
    planner_mode: str
    controller_mode: str
    sea_state: int | str | SeaState
    replicate_id: int | str
    seed: int
    chi_deg: float
    t0_s: float
    mu: float
    w_D: float
    snapshot_source: str = "P_flat"
    overrides: dict = field(default_factory=dict)


@dataclass
class TrialRecord:
    trial_id: str
    track: str
    scene_id: str
    group: str
    planner_mode: str
    controller_mode: str
    sea_state: int | str
    replicate_id: int | str
    seed: int
    chi_deg: float
    t0_s: float
    mu: float
    w_D: float
    snapshot_source: str | None = None
    snapshot_id: str | None = None
    corridor_id: str | None = None
    plan_success: bool = False
    stage2_success: bool = False
    tracking_success: bool = False
    failure_category: str | None = None
    failure_reason: str | None = None
    arc_length_m: float = np.nan
    total_time_s: float = np.nan
    wait_time_switch_s: float = np.nan
    num_reversals: int | None = None
    peak_rho_tilde: float = np.nan
    peak_rho_crit_window: float = np.nan
    peak_rho_wheel: float = np.nan
    peak_rho_reverse_leg: float = np.nan
    min_solid_clearance_m: float = np.nan
    min_deck_edge_margin_m: float = np.nan
    swept_area_m2: float = np.nan
    max_beta_deg: float = np.nan
    e_rms_norm: float = np.nan
    e_perp_rms_m: float = np.nan
    e_parallel_rms_m: float = np.nan
    e_psi_rms_deg: float = np.nan
    terminal_e_p_m: float = np.nan
    terminal_e_psi_deg: float = np.nan
    terminal_passed: bool = False
    offload_events: int = 0
    instability_flag: bool = False
    collided: bool = False
    deck_violated: bool = False
    hold_failed: bool = False
    solver_failures: int = 0
    xi_norm_median: float = np.nan
    eta_norm_median: float = np.nan
    plan_solve_time_s: float = np.nan
    stage2_solve_time_s: float = np.nan
    control_step_median_ms: float = np.nan
    wall_time_s: float = np.nan


def _trial_record(spec):
    sea = spec.sea_state
    label = f"Hs={sea.height:g} m, T={sea.period:g} s" if isinstance(sea, SeaState) else sea
    return TrialRecord(spec.trial_id, spec.track, spec.scene_id, spec.group, spec.planner_mode,
                       spec.controller_mode, label, spec.replicate_id, spec.seed, spec.chi_deg,
                       spec.t0_s, spec.mu, spec.w_D)


def _motion(spec, sea_states):
    sea = spec.sea_state
    if not isinstance(sea, SeaState):
        if sea_states is None:
            sea_states = load_sea_states()
        if sea not in sea_states and isinstance(sea, str):
            level = sea.upper().removeprefix("SS")
            if level.isdecimal():
                sea = int(level)
        sea = sea_states[sea]
    return M_dir(sea, spec.seed, np.deg2rad(spec.chi_deg))


def _trial_plant(bundle, spec):
    cfg = bundle.plant_config
    changes = dict(spec.overrides)
    frame = bundle.frame
    if "z_deck" in changes:
        # z_deck is the map surface's height above the oscillation origin.
        frame = replace(frame, map_origin=(*frame.map_origin[:2], -float(changes.pop("z_deck"))))
    for alias, body in (("mass_t", "tractor"), ("mass_a", "trailer")):
        if alias in changes:
            changes[body] = replace(changes.get(body, getattr(cfg, body)), mass=changes.pop(alias))
    changes["mu"] = spec.mu
    return replace(cfg, **changes), frame


def _history(motion, departure, predictor=None, *, history_dt=_HISTORY_DT, history_window_s=_HISTORY_S):
    count = max(getattr(predictor, "p", 1), round(history_window_s / history_dt))
    return motion.sample_at(departure - history_dt * np.arange(count-1, -1, -1))


class _DepartureForecastMotion:
    """Give a frozen Track B planner actual samples only through departure."""

    def __init__(self, motion, departure, predictor, horizon, *,
                 history_dt=_HISTORY_DT, history_window_s=_HISTORY_S):
        self.motion, self.departure = motion, departure
        self.distribution = ConditionalDeckDistribution(
            _history(motion, departure, predictor, history_dt=history_dt, history_window_s=history_window_s),
            predictor, horizon, history_dt,
        )

    def sample_at(self, times):
        times = np.asarray(times, dtype=float)
        past = times <= self.departure
        samples = np.empty((*times.shape, 9))
        if np.any(past):
            samples[past] = self.motion.sample_at(times[past])
        if np.any(~past):
            samples[~past] = self.distribution.moments(times[~past] - self.departure)[0]
        return samples


def _refine(stage, plan, mode, motion, predictor, horizon, *, history_dt, history_window_s):
    # Stage-2 has two native sources. Constant causal nominal inputs are the
    # zero-horizon special case of its forecast source.
    trajectory = plan.trajectory
    history_options = dict(history_dt=history_dt, history_window_s=history_window_s)
    if mode is RiskMode.P1:
        return stage.solve(trajectory, source_mode="P1", deck_motion=motion, predictor=predictor,
                           H_d=horizon, **history_options)
    if mode in (RiskMode.P0, RiskMode.P_env):
        departure = trajectory.t[0]
        history = _history(motion, departure, **history_options)
        nominal = history[-1] if mode is RiskMode.P0 else history.mean(axis=0)
        snapshot = stage.solve(trajectory, source_mode="P1", history_samples=nominal[None],
                               predictor=ZeroMeanPredictor(), H_d=0., **history_options)
        identity = sha256(f"{mode.value}:{snapshot.snapshot_id}".encode()).hexdigest()
        return replace(snapshot, source_mode=mode.value, snapshot_id=identity)
    # The oracle planner and controller have truth access. Stage-2 still uses
    # a causal flat nominal, as in the zero-leakage reference contract.
    return stage.solve(trajectory, source_mode="P_flat", **history_options)


def _plan_trial(bundle, spec, *, planner_config, predictor, H_d, sea_states, frozen,
                history_dt, history_window_s, risk_quantile):
    mode = RiskMode(normalize_mode_alias(spec.planner_mode))
    plant, frame = _trial_plant(bundle, spec)
    motion = _motion(spec, sea_states)
    plan_motion = (_DepartureForecastMotion(motion, spec.t0_s, predictor, H_d,
                                           history_dt=history_dt, history_window_s=history_window_s)
                   if frozen and mode is RiskMode.P1 else motion)
    sdf = bundle.sdf if bundle.sdf is not None else bundle.scene.sdf(bundle.sdf_resolution)
    config = replace(planner_config, w_D=spec.w_D)
    planner = HomotopySTDPPlanner(bundle.scene, plant, bundle.footprints, config, sdf=sdf)
    rg = load_frozen_params()["planner_hybrid_astar"].get("risk_guided_corridor", {})
    augment = (bool(rg.get("enabled_for_custom_scenes", False))
               and bool(getattr(bundle, "allow_risk_corridor", False))
               and mode in (RiskMode.P0, RiskMode.P_env, RiskMode.P1))
    replanner = ThreeCheckpointReplanner(planner, frame, mode, predictor, H_d,
                                        dt=history_dt, window_s=history_window_s, quantile=risk_quantile,
                                        augment_risk_corridor=augment,
                                        risk_corridor_weight=float(rg.get("risk_weight", 3.0)),
                                        risk_cache_grid=tuple(int(v) for v in rg.get("cache_grid", (9, 5, 12))),
                                        risk_corridor_max_expansions=int(rg.get("max_expansions", 3000)))
    plan = replanner.plan(bundle.corridors, plan_motion, x_gate=bundle.x_gate, t0=spec.t0_s)
    return plan, mode, plant, frame, motion, sdf


def plan_only_trial(bundle, spec, *, planner_config, predictor=None, H_d=0.0, sea_states=None,
                    history_dt=None, history_window_s=None, risk_quantile=None) -> PlanResult:
    """Run Stage-1 for one waveform and return its plan without refining or tracking."""
    plan, *_ = _plan_trial(
        bundle, spec, planner_config=planner_config, predictor=predictor, H_d=H_d,
        sea_states=sea_states, frozen=False,
        history_dt=_HISTORY_DT if history_dt is None else history_dt,
        history_window_s=_HISTORY_S if history_window_s is None else history_window_s,
        risk_quantile=_PREDICTOR_DEFAULTS.causal_envelope_quantile if risk_quantile is None else risk_quantile,
    )
    return plan


def _plan_and_refine(bundle, spec, record, *, planner_config, stage2_config, predictor, H_d,
                     sea_states, frozen, history_dt, history_window_s, risk_quantile):
    plan = snapshot = stage = motion = None
    started = perf_counter()
    try:
        plan, mode, plant, frame, motion, sdf = _plan_trial(
            bundle, spec, planner_config=planner_config, predictor=predictor, H_d=H_d,
            sea_states=sea_states, frozen=frozen, history_dt=history_dt,
            history_window_s=history_window_s, risk_quantile=risk_quantile,
        )
    except Exception as exc:
        record.plan_solve_time_s = perf_counter() - started
        record.failure_category = "PLANNING_ERROR"
        record.failure_reason = f"{type(exc).__name__}: {exc}"
        return plan, snapshot, stage, motion
    record.plan_success, record.corridor_id = plan.success, plan.corridor_id
    record.plan_solve_time_s = plan.solve_time_s
    if not plan.success:
        record.failure_category, record.failure_reason = "PLAN_FAILED", plan.failure_reason
        return plan, snapshot, stage, motion
    for name in ("arc_length_m", "total_time_s", "wait_time_switch_s", "num_reversals", "peak_rho_tilde",
                 "min_solid_clearance_m", "min_deck_edge_margin_m", "swept_area_m2"):
        setattr(record, name, getattr(plan, name))
    record.max_beta_deg = float(np.rad2deg(np.max(np.abs(plan.trajectory.beta))))

    started = perf_counter()
    try:
        stage = Stage2CorridorNLP(bundle.scene, plant, bundle.footprints, stage2_config, sdf=sdf, frame=frame)
        snapshot = _refine(stage, plan, mode, motion, predictor, H_d,
                           history_dt=history_dt, history_window_s=history_window_s)
    except Exception as exc:
        record.stage2_solve_time_s = perf_counter() - started
        record.failure_category = "STAGE2_ERROR"
        record.failure_reason = f"{type(exc).__name__}: {exc}"
        return plan, snapshot, stage, motion
    record.stage2_success, record.snapshot_id = snapshot.success, snapshot.snapshot_id
    record.stage2_solve_time_s = snapshot.solve_time_s
    if not snapshot.success:
        record.failure_category, record.failure_reason = "STAGE2_FAILED", snapshot.failure_reason
    return plan, snapshot, stage, motion


class _MeasuredPlant(Plant):
    """Collect actual adhesion demand at the plant substep resolution."""

    def __init__(self, config, frame):
        super().__init__(config, frame)
        self.adhesion = []

    def step(self, state, *args, **kwargs):
        following, diagnostics = super().step(state, *args, **kwargs)
        self.adhesion.append((state.t, float(np.max(diagnostics.wheels.rho_demand))))
        return following, diagnostics


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _track(record, stage, plan, snapshot, motion, *, nmpc_config, ckin_config, predictor, H_d,
           history_dt, history_window_s):
    plant = _MeasuredPlant(stage.plant, stage.model.frame)
    try:
        controller = normalize_mode_alias(record.controller_mode)
        result = run_closed_loop_tracking(
            plant, stage.scene, stage.footprints, snapshot, motion, controller, config=nmpc_config,
            ckin_config=ckin_config, predictor=predictor, H_d=H_d, symbolic_model=stage.model,
            history_dt=history_dt, history_window_s=history_window_s,
        )
    except Exception as exc:
        record.failure_category = "TRACKING_ERROR"
        record.failure_reason = f"{type(exc).__name__}: {exc}"
        return None
    for name in ("min_solid_clearance_m", "min_deck_edge_margin_m", "offload_events", "collided",
                 "deck_violated", "hold_failed", "solver_failures", "terminal_e_p_m",
                 "terminal_e_psi_deg", "terminal_passed"):
        setattr(record, name, getattr(result, name))
    record.instability_flag = (any("JACKKNIFE" in flags for flags in result.plant_flags)
                               or detect_lateral_sway(result.e_beta_rad))
    record.failure_category = result.failure_category or ("INSTABILITY" if record.instability_flag else None)
    record.tracking_success = record.failure_category is None
    record.e_rms_norm = _rms(result.error_norm)
    record.e_perp_rms_m, record.e_parallel_rms_m = _rms(result.e_perp_m), _rms(result.e_parallel_m)
    record.e_psi_rms_deg = float(np.rad2deg(_rms(result.e_psi_rad)))
    record.xi_norm_median, record.eta_norm_median = (float(np.median(v[:-1]))
                                                    for v in (result.xi_norm, result.eta_norm))
    observed_times = result.solve_time_s[:-1]
    measured = observed_times[np.isfinite(observed_times) & (observed_times > 0.)]
    if len(measured):
        record.control_step_median_ms = float(1000 * np.median(measured))

    # The disturbance and command belong to the interval starting at this time.
    times, demand = np.asarray(plant.adhesion).T
    indices = np.searchsorted(snapshot.t[1:], times + 1e-9, side="right").clip(max=len(snapshot.t)-2)
    reverse = snapshot.phase[indices] == "reverse"
    record.peak_rho_wheel = float(np.max(demand))
    if np.any(reverse):
        record.peak_rho_reverse_leg = float(np.max(demand[reverse]))
    switch = next((entry.t_c for entry in plan.checkpoint_logs if entry.event.startswith("ckpt3")), None)
    if switch is not None:
        critical = (times >= switch - 1e-9) & (times <= switch + H_d + 1e-9)
        if np.any(critical):
            record.peak_rho_crit_window = float(np.max(demand[critical]))
    return result


def run_single_trial(bundle, spec, *, planner_config, stage2_config, nmpc_config, ckin_config,
                     predictor, H_d, save_trace_path=None, sea_states=None, history_dt=None,
                     history_window_s=None, risk_quantile=None) -> tuple[TrialRecord, "TrialTrace"]:
    """Plan and replay one waveform, retaining rows for all three failure stages."""
    history_dt = _HISTORY_DT if history_dt is None else history_dt
    history_window_s = _HISTORY_S if history_window_s is None else history_window_s
    risk_quantile = _PREDICTOR_DEFAULTS.causal_envelope_quantile if risk_quantile is None else risk_quantile
    started = perf_counter()
    record = _trial_record(spec)
    plan, snapshot, stage, motion = _plan_and_refine(
        bundle, spec, record, planner_config=planner_config, stage2_config=stage2_config,
        predictor=predictor, H_d=H_d, sea_states=sea_states, frozen=False,
        history_dt=history_dt, history_window_s=history_window_s, risk_quantile=risk_quantile,
    )
    tracking = None
    if record.stage2_success:
        tracking = _track(record, stage, plan, snapshot, motion, nmpc_config=nmpc_config,
                          ckin_config=ckin_config, predictor=predictor, H_d=H_d,
                          history_dt=history_dt, history_window_s=history_window_s)
    record.wall_time_s = perf_counter() - started
    trace = TrialTrace(plan, snapshot, tracking)
    if save_trace_path is not None:
        save_trace_npz(save_trace_path, *trace)
    return record, trace


def run_track_a_trial(bundle, spec, *, planner_config, stage2_config, nmpc_config,
                      ckin_config, predictor, H_d, save_trace_path=None, sea_states=None,
                      history_dt=None, history_window_s=None, risk_quantile=None):
    record, _ = run_single_trial(
        bundle, spec, planner_config=planner_config, stage2_config=stage2_config,
        nmpc_config=nmpc_config, ckin_config=ckin_config, predictor=predictor, H_d=H_d,
        save_trace_path=save_trace_path, sea_states=sea_states,
        history_dt=history_dt, history_window_s=history_window_s, risk_quantile=risk_quantile,
    )
    return record


def run_multi_controller_trial(
    bundle, spec, controllers, *, planner_config, stage2_config, nmpc_config, ckin_config,
    predictor, H_d, sea_states=None, history_dt=None, history_window_s=None, risk_quantile=None,
    save_trace_dir=None,
) -> tuple[PlanResult | None, ReferenceSnapshot | None, dict[str, tuple[TrialRecord, TrackingResult | None]]]:
    """Replay controllers in input order on one Stage-2 snapshot and wave realization."""
    controllers = tuple(ControllerMode(normalize_mode_alias(mode)).value for mode in controllers)
    if not controllers or len(set(controllers)) != len(controllers):
        raise ValueError("Provide one or more distinct controller modes")
    history_dt = _HISTORY_DT if history_dt is None else history_dt
    history_window_s = _HISTORY_S if history_window_s is None else history_window_s
    risk_quantile = _PREDICTOR_DEFAULTS.causal_envelope_quantile if risk_quantile is None else risk_quantile
    base = _trial_record(spec)
    base.snapshot_source = normalize_mode_alias(spec.planner_mode)
    started = perf_counter()
    plan, snapshot, stage, motion = _plan_and_refine(
        bundle, spec, base, planner_config=planner_config, stage2_config=stage2_config,
        predictor=predictor, H_d=H_d, sea_states=sea_states, frozen=False,
        history_dt=history_dt, history_window_s=history_window_s, risk_quantile=risk_quantile,
    )
    shared_s = perf_counter() - started
    results = {}
    for controller in controllers:
        started = perf_counter()
        record = replace(base, trial_id=f"{base.trial_id}__{controller}", controller_mode=controller,
                         group=f"{base.snapshot_source}+{controller}")
        tracking = None
        if record.stage2_success:
            tracking = _track(record, stage, plan, snapshot, motion, nmpc_config=nmpc_config,
                              ckin_config=ckin_config, predictor=predictor, H_d=H_d,
                              history_dt=history_dt, history_window_s=history_window_s)
        record.wall_time_s = shared_s + perf_counter() - started
        if save_trace_dir is not None:
            save_trace_npz(_trace_path(save_trace_dir, record.trial_id), plan, snapshot, tracking)
        results[controller] = (record, tracking)
    return plan, snapshot, results


def run_track_b_ladder_for_waveform(bundle, base_spec, *, controllers=TRACK_B_LADDER,
                                   snapshot_source="P_flat", planner_config, stage2_config,
                                   nmpc_config, ckin_config, predictor, H_d, save_trace_dir=None,
                                   sea_states=None, history_dt=None, history_window_s=None,
                                   risk_quantile=None):
    """Build one causal snapshot and replay each mode using one realization."""
    history_dt = _HISTORY_DT if history_dt is None else history_dt
    history_window_s = _HISTORY_S if history_window_s is None else history_window_s
    risk_quantile = _PREDICTOR_DEFAULTS.causal_envelope_quantile if risk_quantile is None else risk_quantile
    if snapshot_source not in ("P_flat", "P1"):
        raise ValueError("Track B snapshot_source must be P_flat or P1")
    controllers = tuple(ControllerMode(normalize_mode_alias(mode)).value for mode in controllers)
    if len(set(controllers)) != len(controllers):
        raise ValueError("Each Track B controller may appear once per waveform")
    if not controllers:
        return []
    started = perf_counter()
    spec = replace(base_spec, planner_mode=snapshot_source)
    base = _trial_record(spec)
    base.snapshot_source = snapshot_source
    plan, snapshot, stage, motion = _plan_and_refine(
        bundle, spec, base, planner_config=planner_config, stage2_config=stage2_config,
        predictor=predictor, H_d=H_d, sea_states=sea_states, frozen=True,
        history_dt=history_dt, history_window_s=history_window_s, risk_quantile=risk_quantile,
    )
    shared_s = perf_counter() - started
    records = []
    for controller in controllers:
        started = perf_counter()
        record = replace(base, trial_id=f"{base.trial_id}__{controller}", track="Track_B",
                         group=controller, controller_mode=controller)
        tracking = None
        if record.stage2_success:
            tracking = _track(record, stage, plan, snapshot, motion, nmpc_config=nmpc_config,
                              ckin_config=ckin_config, predictor=predictor, H_d=H_d,
                              history_dt=history_dt, history_window_s=history_window_s)
        record.wall_time_s = shared_s + perf_counter() - started
        if save_trace_dir is not None:
            save_trace_npz(_trace_path(save_trace_dir, record.trial_id), plan, snapshot, tracking)
        records.append(record)
    return records


def _trace_path(directory, trial_id):
    # Keep names inside the destination even when an identifier contains slashes.
    return Path(directory) / f"trial-{quote(str(trial_id), safe='')}.npz"


_WORKER_INPUTS = None


def _init_worker(bundles, options, controllers, trace_dir):
    global _WORKER_INPUTS
    _WORKER_INPUTS = bundles, options, controllers, trace_dir


def _run_job(spec, bundles, options, controllers, trace_dir):
    bundle = bundles[spec.scene_id]
    options = options.copy()
    for name in ("predictor", "H_d"):
        if isinstance(options[name], Mapping):
            options[name] = options[name][spec.sea_state]
    if spec.track == "Track_A":
        trace = None if trace_dir is None else _trace_path(trace_dir, spec.trial_id)
        return [run_track_a_trial(bundle, spec, save_trace_path=trace, **options)]
    if spec.track == "Track_B":
        return run_track_b_ladder_for_waveform(bundle, spec, controllers=controllers,
                                              snapshot_source=spec.snapshot_source,
                                              save_trace_dir=trace_dir, **options)
    raise ValueError(f"Unknown experiment track: {spec.track}")


def _run_worker(spec):
    return _run_job(spec, *_WORKER_INPUTS)


def run_experiment_batch(bundles, jobs, *, n_workers=1, output_dir=None, planner_config=PlannerConfig(),
                         stage2_config=Stage2Config(), nmpc_config=NMPCConfig(), ckin_config=CKinConfig(),
                         predictor=None, H_d=0., controllers=TRACK_B_LADDER, save_traces=False, sea_states=None,
                         history_dt=None, history_window_s=None, risk_quantile=None):
    """Run one Track A trial or one Track B ladder per job, preserving job order.

    A predictor and horizon can be shared or supplied by sea-state label.
    Waveforms use the job seed, so scheduling cannot change paired realizations.
    """
    started = perf_counter()
    n_workers = index(n_workers)
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if save_traces and output_dir is None:
        raise ValueError("Saving batch traces requires an output_dir")
    jobs, controllers = tuple(jobs), tuple(controllers)
    if any(job.track == "Track_B" for job in jobs):
        controllers = tuple(ControllerMode(normalize_mode_alias(mode)).value for mode in controllers)
    identifiers = []
    for job in jobs:
        if job.track == "Track_B":
            identifiers.extend(f"{job.trial_id}__{mode}".casefold() for mode in controllers)
        else:
            identifiers.append(str(job.trial_id).casefold())
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Trial identifiers must be unique after expanding Track B controllers")
    if isinstance(bundles, ScenarioBundle):
        bundles = (bundles,)
    if not isinstance(bundles, Mapping):
        supplied = tuple(bundles)
        bundles = {bundle.scene_id: bundle for bundle in supplied}
        if len(bundles) != len(supplied):
            raise ValueError("Scenario identifiers must be unique")
    output_dir = None if output_dir is None else Path(output_dir)
    trace_dir = output_dir / "traces" if save_traces else None
    options = dict(planner_config=planner_config, stage2_config=stage2_config, nmpc_config=nmpc_config,
                   ckin_config=ckin_config, predictor=predictor, H_d=H_d, sea_states=sea_states,
                   history_dt=history_dt, history_window_s=history_window_s, risk_quantile=risk_quantile)
    inputs = (dict(bundles), options, controllers, trace_dir)
    if n_workers == 1 or not jobs:
        rows = [record for job in jobs for record in _run_job(job, *inputs)]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=inputs) as pool:
            rows = [record for ladder in pool.map(_run_worker, jobs) for record in ladder]
    table = pd.DataFrame.from_records((asdict(record) for record in rows),
                                      columns=[entry.name for entry in fields(TrialRecord)])
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_dir / "trials_summary.csv", index=False)
        metadata = {"python": platform.python_version(), "cpu_count": os.cpu_count(),
                    "wall_time_s": perf_counter() - started, "n_workers": n_workers}
        for package in ("numpy", "scipy", "casadi", "shapely", "pandas", "matplotlib"):
            metadata[package] = version(package)
        (output_dir / "environment_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                              encoding="utf-8")
    return table


class TrialTrace(NamedTuple):
    plan_result: PlanResult | None
    snapshot: ReferenceSnapshot | None
    tracking_result: TrackingResult | None


_TRACE_TYPES = {cls.__name__: cls for cls in (
    PlanResult, PlanTrajectory, PlanCost, CheckpointLog, ReferenceSnapshot, ReferenceSegment,
    CorridorSafeBoxes, TrackingResult,
)}


def save_trace_npz(path, plan_result, snapshot, tracking_result):
    """Write all trace fields with named NumPy arrays and a typed JSON manifest."""
    arrays = {}

    def pack(value, key):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError(f"Trace field {key} has an unsupported object array")
            arrays[key] = value
            return {"array": key}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Enum):
            return {"controller": value.value}
        if is_dataclass(value):
            return {"type": type(value).__name__,
                    "fields": {f.name: pack(getattr(value, f.name), f"{key}.{f.name}") for f in fields(value)}}
        if isinstance(value, tuple):
            return [pack(item, f"{key}.{i}") for i, item in enumerate(value)]
        return value

    trace = TrialTrace(plan_result, snapshot, tracking_result)
    manifest = {name: pack(value, name) for name, value in zip(TrialTrace._fields, trace)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, manifest=np.array(json.dumps({"version": 1, "trace": manifest})), **arrays)


def load_trace_npz(path):
    """Reconstruct immutable snapshots and the original typed trace results."""
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(archive["manifest"].item())
        if manifest["version"] != 1:
            raise ValueError("Unsupported trace format version")

        def unpack(value):
            if isinstance(value, list):
                return tuple(map(unpack, value))
            if isinstance(value, dict):
                if "array" in value:
                    return archive[value["array"]]
                if "controller" in value:
                    return ControllerMode(value["controller"])
                cls = _TRACE_TYPES[value["type"]]
                return cls(**{key: unpack(item) for key, item in value["fields"].items()})
            return value

        return TrialTrace(*(unpack(manifest["trace"][name]) for name in TrialTrace._fields))
