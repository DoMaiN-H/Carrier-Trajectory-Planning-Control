"""Run one standalone planning and closed-loop tracking experiment."""

from __future__ import annotations

# ==================== 顶部配置区 ====================
# 冻结场景优先。设为 None 时使用起终点，自动匹配已有冻结任务。
SCENE_PRESET: str | None = None
START_POSE: str | dict = "T03"
# START_POSE = {"x": 201.5, "y": 25.0, "psi_deg": 0.0, "beta_deg": 0.0, "frame": "E"}
GOAL_POSE: str | dict = "P07"
# GOAL_POSE = {"x": 55.0, "y": 64.0, "psi_deg": -90.0, "beta_deg": 0.0, "frame": "E"}
OCCUPIED_STATIONS: tuple[str, ...] | None = None  # None 使用场景默认值，() 表示无额外停放飞机

# 海况与实验方法。海况也可填 {"height": 3.0, "period": 8.0}，单位为 m 和 s。
SEA_STATE: int | dict = 5
REPLICATE_ID: str | None = "r3"
WAVE_SEED: int | None = None  # 指定种子时优先使用种子
WAVE_HEADING_DEG: float = 45.0
DEPARTURE_T0_S: float = 120.0
MU: float = 0.60
W_D: float | None = None
PLANNER_MODE: str = "P1"
COMPARE_PLANNER_MODES: tuple[str, ...] = ()  # 仅计算额外 Stage-1 规划，用于图 1
CONTROLLER_MODES: tuple[str, ...] = ("C1",)  # 各控制器使用同一 Stage-2 参考
FAST_PREDICTOR: bool = True

# 图表与轨迹输出。关闭保存时仍可显示三张图。
LANG: str = "zh"
SAVE_FIGURES: bool | str = True  # True、False 或 "ask"
SHOW_FIGURES: bool | str = "auto"  # True、False 或 "auto"
OUTPUT_DIR: str = "results/single_experiment"
FIGURE_FORMATS: tuple[str, ...] = ("png", "pdf")
FIGURE_DPI: int = 600
SAVE_TRACE: bool = False
# ===================================================

import argparse
from dataclasses import replace
import json
from math import isfinite
import os
from pathlib import Path
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cts_sim.config import SeaState, load_sea_states, load_wave_test_seeds, normalize_mode_alias
from cts_sim.control import ControllerMode
from cts_sim.experiments import (
    TrialSpec, finalize_figures, fit_deck_predictor_9d, plan_only_trial, plot_path_planning_results,
    plot_tracking_control_response, plot_trajectory_tracking_schematic, run_multi_controller_trial,
)
from cts_sim.planning import RiskMode
from cts_sim.scenario_binding import (
    build_ckin_config, build_custom_deck_bundle, build_custom_station_overlays, build_nmpc_config,
    build_planner_config, build_stage2_config, resolve_deck_pose,
)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-preset", default=SCENE_PRESET, help="Frozen scene ID")
    parser.add_argument("--start", default=START_POSE, help="Station ID or [E: or M:]x,y,psi_deg[,beta_deg]")
    parser.add_argument("--goal", default=GOAL_POSE, help="Station ID or [E: or M:]x,y,psi_deg[,beta_deg]")
    parser.add_argument("--occupied", nargs="*", default=OCCUPIED_STATIONS, help="Parked stations, comma or space separated")
    parser.add_argument("--sea-state", default=SEA_STATE, help='Integer level or JSON {"height": Hs, "period": T}')
    parser.add_argument("--replicate", default=REPLICATE_ID)
    parser.add_argument("--seed", type=int, default=WAVE_SEED)
    parser.add_argument("--chi", type=float, default=WAVE_HEADING_DEG, help="Wave heading in degrees")
    parser.add_argument("--t0", type=float, default=DEPARTURE_T0_S, help="Departure time in seconds")
    parser.add_argument("--mu", type=float, default=MU)
    parser.add_argument("--w-d", type=float, default=W_D)
    parser.add_argument("--planner", default=PLANNER_MODE)
    parser.add_argument("--compare-planners", nargs="*", default=COMPARE_PLANNER_MODES)
    parser.add_argument("--controllers", nargs="+", default=CONTROLLER_MODES)
    parser.add_argument("--full-predictor", dest="fast_predictor", action="store_false", default=FAST_PREDICTOR)
    parser.add_argument("--lang", choices=("zh", "en"), default=LANG)
    saving = parser.add_mutually_exclusive_group()
    saving.add_argument("--save-figures", dest="save_figures", action="store_true")
    saving.add_argument("--no-save-figures", dest="save_figures", action="store_false")
    saving.add_argument("--ask-save", dest="save_figures", action="store_const", const="ask")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--show", dest="show_figures", action="store_true")
    display.add_argument("--no-show", dest="show_figures", action="store_false")
    parser.set_defaults(save_figures=SAVE_FIGURES, show_figures=SHOW_FIGURES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--formats", nargs="+", default=FIGURE_FORMATS, help="png, pdf, or svg")
    parser.add_argument("--dpi", type=int, default=FIGURE_DPI)
    parser.add_argument("--save-trace", action="store_true", default=SAVE_TRACE)
    return parser


def _items(values):
    return tuple(item.strip() for value in values for item in value.split(",") if item.strip())


def _wave_options(level, replicate, seed):
    states = load_sea_states()
    raw = json.loads(level) if isinstance(level, str) and level.lstrip().startswith("{") else level
    if isinstance(raw, dict):
        try:
            sea = SeaState(float(raw["height"]), float(raw["period"]))
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError('Custom sea state requires numeric "height" and "period"') from exc
    else:
        sea = int(str(raw).upper().removeprefix("SS"))
        if sea not in states:
            raise ValueError(f"Unknown sea state {raw!r}; expected one of {tuple(states)}")
    trace_rep = replicate if replicate is not None else "manual"
    if seed is None:
        table = load_wave_test_seeds()["sea_states"]
        # A custom climate has no archived waveform. Reuse the first level's
        # replicate seed while generating the waveform with the new climate.
        seed_level = min(table, key=int) if isinstance(sea, SeaState) else str(sea)
        try:
            seed = int(table[seed_level][trace_rep])
        except KeyError as exc:
            raise ValueError(f"No archived seed for sea state {sea} replicate {trace_rep!r}; supply --seed") from exc
    if seed < 0:
        raise ValueError("Wave seed must be nonnegative")
    return sea, trace_rep, seed


def _summary(scene_id, planner, results):
    print(f"\n{scene_id} | {planner}")
    print(f"{'Controller':<14} {'Plan':<6} {'Stage-2':<8} {'Track':<7} {'e_p (m)':>9} {'e_psi (deg)':>12} "
          f"{'Solid (m)':>10} {'Edge (m)':>9} {'Terminal':>9}")
    for name, (record, _) in results.items():
        marks = ["OK" if flag else "--" for flag in (record.plan_success, record.stage2_success, record.tracking_success)]
        verdict = "Pass" if record.terminal_passed else "Fail"
        print(f"{name:<14} {marks[0]:<6} {marks[1]:<8} {marks[2]:<7} {record.terminal_e_p_m:9.3f} "
              f"{record.terminal_e_psi_deg:12.3f} {record.min_solid_clearance_m:10.3f} "
              f"{record.min_deck_edge_margin_m:9.3f} {verdict:>9}")
        if record.failure_category:
            detail = f" · {record.failure_reason}" if record.failure_reason else ""
            print(f"  {record.failure_category}{detail}")


def run_from_args(argv: list[str] | None = None) -> dict:
    """Run an experiment and return plans, shared reference, results and figures."""
    args = _parser().parse_args(argv)
    planner = RiskMode(normalize_mode_alias(args.planner)).value
    compared = tuple(dict.fromkeys(RiskMode(normalize_mode_alias(mode)).value
                                   for mode in _items(args.compare_planners)))
    controllers = tuple(ControllerMode(normalize_mode_alias(mode)).value for mode in _items(args.controllers))
    if not controllers or len(set(controllers)) != len(controllers):
        raise ValueError("Provide one or more distinct controller modes")
    formats = _items(args.formats)
    if args.dpi <= 0 or not formats or any(fmt not in ("png", "pdf", "svg") for fmt in formats):
        raise ValueError("Use positive DPI and select png, pdf, or svg figure formats")
    if not all(map(isfinite, (args.chi, args.t0, args.mu))) or args.t0 < 0 or args.mu <= 0:
        raise ValueError("Use finite heading, nonnegative departure time and positive friction")
    sea, replicate, seed = _wave_options(args.sea_state, args.replicate, args.seed)
    occupied = None if args.occupied is None else _items(args.occupied)
    planner_config = build_planner_config(w_D=args.w_d)
    stage2_config = build_stage2_config()
    bundle = build_custom_deck_bundle(
        args.start, args.goal, occupied_stations=occupied, scene_preset=args.scene_preset,
        planner_w_D=planner_config.w_D, wave_heading_deg=args.chi,
    )
    needs_predictor = "P1" in (planner, *compared) or "C1" in controllers
    predictor, horizon = (fit_deck_predictor_9d(sea, args.chi, fast=args.fast_predictor)
                          if needs_predictor else (None, 0.))
    spec = TrialSpec(
        trial_id=f"{bundle.scene_id}_{replicate}_{seed}_t{args.t0:g}_chi{args.chi:g}_{planner}",
        track="Standalone", scene_id=bundle.scene_id, group=f"{planner}+{controllers[0]}",
        planner_mode=planner, controller_mode=controllers[0], sea_state=sea, replicate_id=replicate,
        seed=seed, chi_deg=args.chi, t0_s=args.t0, mu=args.mu, w_D=planner_config.w_D,
        snapshot_source=planner,
    )
    options = dict(planner_config=planner_config, predictor=predictor, H_d=horizon)
    plan, snapshot, results = run_multi_controller_trial(
        bundle, spec, controllers, stage2_config=stage2_config, nmpc_config=build_nmpc_config(),
        ckin_config=build_ckin_config(), save_trace_dir=args.output_dir / "traces" if args.save_trace else None,
        **options,
    )
    _summary(bundle.scene_id, planner, results)
    plans = {planner: plan} if plan is not None else {}
    for mode in compared:
        if mode not in plans and mode != planner:
            plans[mode] = plan_only_trial(bundle, replace(spec, planner_mode=mode), **options)
    tracking = {mode: result for mode, (_, result) in results.items() if result is not None}
    figures = {}
    if plans:
        overlays, start_label, goal_label = build_custom_station_overlays(
            args.start, args.goal, occupied_stations=occupied, scene_preset=args.scene_preset,
            plant_config=bundle.plant_config, lang=args.lang, sdf_resolution=bundle.sdf_resolution,
        )
        common = dict(station_overlays=overlays, start_label=start_label, goal_label=goal_label, lang=args.lang)
        geometry = (bundle.scene, bundle.footprints, bundle.plant_config)
        endpoint_points = ({role: resolve_deck_pose(value, bundle.plant_config).p_E
                            for role, value in (("start", args.start), ("goal", args.goal))}
                           if bundle.scene_id.startswith("CUSTOM_") else None)
        figures["fig1_path_planning"] = plot_path_planning_results(
            *geometry, plans, endpoint_points=endpoint_points, **common,
        )
        if snapshot is not None and snapshot.success and tracking:
            figures["fig2_trajectory_tracking"] = plot_trajectory_tracking_schematic(
                *geometry, snapshot, tracking, position_tol_m=stage2_config.position_tol_m,
                heading_tol_deg=stage2_config.heading_tol_deg, **common,
            )
            figures["fig3_control_response"] = plot_tracking_control_response(
                tracking, snapshot=snapshot, rho_plan_max=planner_config.rho_plan_max, lang=args.lang,
            )
    saved = finalize_figures(figures, save=args.save_figures, output_dir=args.output_dir,
                             show=args.show_figures, formats=formats, dpi=args.dpi)
    for path in (path for paths in saved.values() for path in paths):
        print(f"Saved {path}")
    return dict(bundle=bundle, plan=plan, plans=plans, snapshot=snapshot, results=results,
                figures=figures, saved_paths=saved)


def main() -> int:
    try:
        run = run_from_args()
    except ValueError as exc:
        print(f"Simulation configuration error: {exc}", file=sys.stderr)
        return 2
    return int(not all(record.tracking_success for record, _ in run["results"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
