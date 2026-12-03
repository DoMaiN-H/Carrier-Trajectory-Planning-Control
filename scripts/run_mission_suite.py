"""Benchmark numbered station pairs on the default full-deck geometry."""

from __future__ import annotations

# ==================== 顶部配置区 ====================
CONFIG_PATH = "configs/mission_suite.json"
MISSION_IDS: tuple[str, ...] | None = None
OCCUPIED_STATIONS: tuple[str, ...] | None = None
SEA_STATES: tuple[int, ...] | None = None
REPLICATE_ID: str | None = None
DEPARTURE_T0_S: float | None = None
MU: float | None = None
W_D: float | None = None
TRACK_A_GROUPS: tuple[str, ...] | None = None
TRACK_B_CONTROLLERS: tuple[str, ...] | None = None
WORKERS: int = 6
FAST_PREDICTOR: bool | None = None
LANG: str = "zh"
SAVE_FIGURES: bool = True
FIGURE_SEA_STATE: int | None = None
FIGURE_FORMATS: tuple[str, ...] | None = None
FIGURE_DPI: int | None = None
SAVE_TRACES: bool = True
OUTPUT_DIR: str = "results/mission_suite"
# ===================================================

import argparse
from dataclasses import replace
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import unquote

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from cts_sim.config import ROOT, load_json, load_wave_test_seeds, normalize_mode_alias
from cts_sim.control import ControllerMode
from cts_sim.experiments.plotting import (
    finalize_figures,
    plot_path_planning_results,
    plot_tracking_control_response,
    plot_trajectory_tracking_schematic,
)
from cts_sim.experiments.runner import (
    TrialSpec,
    fit_deck_predictor_9d,
    load_trace_npz,
    run_experiment_batch,
)
from cts_sim.planning import RiskMode
from cts_sim.scenario_binding import (
    build_ckin_config,
    build_custom_deck_bundle,
    build_custom_station_overlays,
    build_nmpc_config,
    build_planner_config,
    build_stage2_config,
)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / CONFIG_PATH)
    parser.add_argument("--missions", nargs="+", default=MISSION_IDS, help="Select numbered mission IDs.")
    parser.add_argument("--sea-states", nargs="+", type=int, default=SEA_STATES)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / OUTPUT_DIR)
    parser.add_argument("--lang", choices=("zh", "en"), default=LANG)
    parser.add_argument("--figure-sea-state", type=int, default=FIGURE_SEA_STATE)
    parser.add_argument("--no-figures", dest="save_figures", action="store_false", default=SAVE_FIGURES)
    parser.add_argument("--save-traces", action=argparse.BooleanOptionalAction, default=SAVE_TRACES)
    predictor = parser.add_mutually_exclusive_group()
    predictor.add_argument("--full-predictor", dest="fast_predictor", action="store_false")
    predictor.add_argument("--fast-predictor", dest="fast_predictor", action="store_true")
    parser.set_defaults(fast_predictor=FAST_PREDICTOR)
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=FIGURE_FORMATS)
    parser.add_argument("--dpi", type=int, default=FIGURE_DPI)
    parser.add_argument("--mu", type=float, default=MU)
    parser.add_argument("--t0", type=float, default=DEPARTURE_T0_S, help="Departure time in seconds.")
    parser.add_argument("--replicate", default=REPLICATE_ID)
    parser.add_argument("--w-d", type=float, default=W_D, help="Override the planner adhesion risk weight.")
    args = parser.parse_args(argv)

    try:
        doc = load_json(args.config)
        if doc["version"] != "1.0":
            raise ValueError("Mission suite config must use version 1.0")
        missions = {mission["id"]: mission for mission in doc["missions"]}
        if len(missions) != len(doc["missions"]) or not missions:
            raise ValueError("Configure one or more missions with unique IDs")
        args.missions = tuple(dict.fromkeys(args.missions if args.missions is not None else missions))
        if not args.missions:
            raise ValueError("Select at least one mission")
        selected = [missions[mission_id] for mission_id in args.missions]
        for mission in selected:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", mission["id"]):
                raise ValueError(f"Invalid mission ID {mission['id']!r}")
            headings = tuple(map(float, mission["wave_headings_deg"]))
            if not (1 <= len(headings) <= 2 and len(set(headings)) == len(headings)
                    and all(map(isfinite, headings))):
                raise ValueError(f"{mission['id']} needs one or two distinct finite wave headings")
        if len({mission["id"].casefold() for mission in selected}) != len(selected):
            raise ValueError("Mission IDs must be unique ignoring case")

        defaults = doc["defaults"]
        for name, key in (("sea_states", "sea_states"), ("replicate", "replicate_id"),
                          ("t0", "departure_t0_s"), ("mu", "mu"), ("formats", "figure_formats"),
                          ("dpi", "figure_dpi"), ("fast_predictor", "fast_predictor")):
            if getattr(args, name) is None:
                setattr(args, name, defaults[key])
        args.sea_states = tuple(dict.fromkeys(args.sea_states))
        if not args.sea_states:
            raise ValueError("Select at least one sea state")
        if args.figure_sea_state is None:
            preferred = defaults["figure_sea_state"]
            args.figure_sea_state = preferred if preferred in args.sea_states else args.sea_states[0]
        if args.save_figures and args.figure_sea_state not in args.sea_states:
            raise ValueError("--figure-sea-state must be included in --sea-states")
        if args.workers < 1 or args.dpi < 1 or not args.formats or set(args.formats) - {"png", "pdf", "svg"}:
            raise ValueError("Use positive workers and dpi, and select png, pdf or svg formats")
        if not (isfinite(args.mu) and args.mu > 0 and isfinite(args.t0) and args.t0 >= 0):
            raise ValueError("Use positive friction and a finite, nonnegative departure time")

        groups = defaults["track_a_groups"] if TRACK_A_GROUPS is None else TRACK_A_GROUPS
        args.track_a_groups = {}
        for group in groups:
            planner, controller = map(normalize_mode_alias, group.split("+"))
            args.track_a_groups[f"{planner}+{controller}"] = (RiskMode(planner).value,
                                                              ControllerMode(controller).value)
        controllers = defaults["track_b_controllers"] if TRACK_B_CONTROLLERS is None else TRACK_B_CONTROLLERS
        args.controllers = tuple(ControllerMode(normalize_mode_alias(mode)).value for mode in controllers)
        if not groups or len(args.track_a_groups) != len(groups):
            raise ValueError("Configure distinct Track A groups")
        if not args.controllers or len(set(args.controllers)) != len(args.controllers):
            raise ValueError("Configure distinct Track B controllers")
        args.snapshot_source = normalize_mode_alias(defaults["track_b_snapshot_source"])
        if args.snapshot_source not in ("P_flat", "P1"):
            raise ValueError("Track B snapshot source must be P_flat or P1")
        args.occupied_stations = (defaults.get("occupied_stations") if OCCUPIED_STATIONS is None
                                  else OCCUPIED_STATIONS)
        if args.w_d is None:
            args.w_d = defaults.get("w_d")
        seed_table = load_wave_test_seeds(ROOT)["sea_states"]
        seeds = {ss: int(seed_table[str(ss)][args.replicate]) for ss in args.sea_states}
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"Invalid mission suite settings ({exc})")
    return args, selected, seeds


def _build_jobs(missions, args, seeds, w_d):
    jobs = []
    for mission in missions:
        mission_id = mission["id"]
        for ss, seed in seeds.items():
            for heading in mission["wave_headings_deg"]:
                chi = float(heading)
                tag = f"{mission_id}_SS{ss}_{args.replicate}_t{args.t0:g}_mu{args.mu:g}_chi{chi:+g}"
                waveform = dict(scene_id=mission_id, sea_state=ss, replicate_id=args.replicate,
                                seed=seed, chi_deg=chi, t0_s=args.t0, mu=args.mu, w_D=w_d)
                for group, (planner, controller) in args.track_a_groups.items():
                    jobs.append(TrialSpec(f"{tag}_{group}", "Track_A", group=group, planner_mode=planner,
                                          controller_mode=controller, **waveform))
                jobs.append(TrialSpec(f"TrackB_{tag}_{args.snapshot_source}", "Track_B", group="Track_B",
                                      planner_mode=args.snapshot_source, controller_mode=args.controllers[0],
                                      snapshot_source=args.snapshot_source, **waveform))
    return jobs


def _run_batches(bundles, jobs, staging, args, planner_config, nmpc_config):
    by_heading = {}
    for job in jobs:
        by_heading.setdefault(job.chi_deg, []).append(job)
    tables, traces, batches = [], {}, []
    for index, (heading, group) in enumerate(by_heading.items()):
        directory = staging / f"heading-{index}"
        predictors, horizons, calibration = {}, {}, {}
        for ss in sorted({job.sea_state for job in group}):
            model, horizon = fit_deck_predictor_9d(ss, heading, fast=args.fast_predictor, root=ROOT)
            predictors[ss], horizons[ss] = model, horizon
            calibration[str(ss)] = {"p": int(model.p), "alpha": float(model.alpha), "H_d_s": horizon}
        print(f"Running {len(group)} jobs at χ={heading:+g}°", flush=True)
        tables.append(run_experiment_batch(
            {sid: bundles[sid] for sid in dict.fromkeys(job.scene_id for job in group)},
            group, output_dir=directory, n_workers=args.workers, predictor=predictors, H_d=horizons,
            planner_config=planner_config, stage2_config=build_stage2_config(), nmpc_config=nmpc_config,
            ckin_config=build_ckin_config(), controllers=args.controllers,
            save_traces=args.save_traces or args.save_figures,
        ))
        metadata = load_json(directory / "environment_metadata.json")
        batches.append({"chi_deg": heading, "predictors": calibration, "wall_time_s": metadata["wall_time_s"]})
        traces.update((unquote(path.stem.removeprefix("trial-")), path)
                      for path in (directory / "traces").glob("trial-*.npz"))
    order = [
        trial_id
        for job in jobs
        for trial_id in ([job.trial_id] if job.track == "Track_A" else
                         [f"{job.trial_id}__{controller}" for controller in args.controllers])
    ]
    table = pd.concat(tables, ignore_index=True).set_index("trial_id").loc[order].reset_index()
    return table, traces, {**metadata, "heading_batches": batches}


_PASS_RATES = {
    "plan_success": "planning_pass_rate",
    "stage2_success": "stage2_pass_rate",
    "tracking_success": "tracking_pass_rate",
    "terminal_passed": "terminal_pass_rate",
}
_METRIC_REDUCTIONS = {
    "min_solid_clearance_m": "min",
    "min_deck_edge_margin_m": "min",
    "peak_rho_tilde": "max",
    "peak_rho_wheel": "max",
    "terminal_e_p_m": "mean",
    "terminal_e_psi_deg": "mean",
    "e_perp_rms_m": "mean",
    "e_rms_norm": "mean",
    "control_step_median_ms": "median",
    "solver_failures": "sum",
}


def _summarize(table):
    summary = {"Track_A": [], "Track_B": []}
    for (track, mission_id, ss, method), rows in table.groupby(
        ["track", "scene_id", "sea_state", "group"], sort=False,
    ):
        result = dict(mission_id=mission_id, sea_state=int(ss), method=method, trials=len(rows),
                      wave_headings_deg=[float(chi) for chi in rows["chi_deg"].unique()])
        result.update((rate, float(rows[flag].mean())) for flag, rate in _PASS_RATES.items())
        observed = {}
        for metric, reduction in _METRIC_REDUCTIONS.items():
            values = rows[metric].dropna()
            values = values[values.map(isfinite)]
            if metric == "solver_failures":
                values = values[rows.loc[values.index, "terminal_e_p_m"].map(isfinite)]
            observed[metric] = len(values)
            result[metric] = None if values.empty else float(values.agg(reduction))
        result["observations"] = observed
        summary[track].append(result)
    return summary


def _write_summaries(summary, staging):
    (staging / "mission_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    lines = [
        "# Mission suite summary", "",
        "Pass rates use all trials at the configured headings. Clearances are minima of recorded values "
        "(planning clearance is retained when tracking yields no result). Adhesion peaks are maxima. "
        "Errors are means of observed trial values. Control step time is the median of trial medians. "
        "Solver failures are summed over trials with tracking results.", "",
    ]
    columns = ["mission_id", "sea_state", "method", "trials", *_PASS_RATES.values(), *_METRIC_REDUCTIONS]
    for track, rows in summary["tracks"].items():
        lines.extend([f"## {track.replace('_', ' ')}", "", "| " + " | ".join(columns) + " |",
                      "| " + " | ".join("---" for _ in columns) + " |"])
        for row in rows:
            items = [row[name] for name in columns]
            lines.append("| " + " | ".join(
                "—" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)
                for value in items
            ) + " |")
        lines.append("")
    if summary["figure_notes"]:
        lines.extend(["## Figure availability", "", *(f"- {note}" for note in summary["figure_notes"]), ""])
    (staging / "mission_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _save_figures(missions, bundles, table, traces, staging, args, planner_config, nmpc_config):
    notes = []
    for mission in missions:
        mission_id = mission["id"]
        bundle = bundles[mission_id]
        rows = table.loc[table["scene_id"].eq(mission_id) & table["sea_state"].eq(args.figure_sea_state)]
        track_a = rows.loc[rows["track"].eq("Track_A")]
        headings = bundle.wave_headings_deg
        panels = {}
        for chi in headings:
            plans = {}
            for row in track_a.loc[track_a["chi_deg"].eq(chi)].itertuples(index=False):
                plan = load_trace_npz(traces[row.trial_id]).plan_result
                if plan is not None:
                    plans.setdefault(row.planner_mode, plan)
            panels[chi] = plans
        overlays, start_label, goal_label = build_custom_station_overlays(
            mission["start"], mission["goal"], occupied_stations=args.occupied_stations,
            plant_config=bundle.plant_config, sdf_resolution=bundle.sdf_resolution, lang=args.lang,
        )
        geometry = (bundle.scene, bundle.footprints, bundle.plant_config)
        title = f"{mission[f'title_{args.lang}']} (SS{args.figure_sea_state})"
        style = dict(lang=args.lang, station_overlays=overlays, start_label=start_label, goal_label=goal_label)
        figures = {"fig1_path_planning": plot_path_planning_results(*geometry, panels, title_suffix=title, **style)}

        track_b = rows.loc[rows["track"].eq("Track_B") & rows["chi_deg"].eq(headings[0])]
        results, snapshot = {}, None
        for row in track_b.itertuples(index=False):
            trace = load_trace_npz(traces[row.trial_id])
            if trace.tracking_result is not None:
                results[row.controller_mode] = trace.tracking_result
                snapshot = trace.snapshot
        if len(results) < len(args.controllers):
            missing = ", ".join(mode for mode in args.controllers if mode not in results)
            notes.append(f"{mission_id} SS{args.figure_sea_state}: no Track B trajectory for {missing}.")
        if results:
            title = f"{title} χ={headings[0]:+g}°"
            figures["fig2_trajectory_tracking"] = plot_trajectory_tracking_schematic(
                *geometry, snapshot, results, title_suffix=title, **style,
                position_tol_m=nmpc_config.position_tol_m,
                heading_tol_deg=nmpc_config.heading_tol_deg,
            )
            figures["fig3_control_response"] = plot_tracking_control_response(
                results, snapshot=snapshot, lang=args.lang, title_suffix=title,
                rho_plan_max=planner_config.rho_plan_max,
            )
        finalize_figures(figures, output_dir=staging / "figures" / mission_id,
                         show=False, formats=args.formats, dpi=args.dpi)
    return notes


def run_suite_from_args(argv=None) -> dict:
    """Run the selected missions and return their canonical table and summary."""
    started = perf_counter()
    args, missions, seeds = _parse_args(argv)
    planner_config = build_planner_config(w_D=args.w_d)
    nmpc_config = build_nmpc_config()
    bundles = {}
    for mission in missions:
        mission_id = mission["id"]
        print(f"Building {mission_id}", flush=True)
        bundle = build_custom_deck_bundle(mission["start"], mission["goal"],
                                          occupied_stations=args.occupied_stations,
                                          planner_w_D=planner_config.w_D)
        bundles[mission_id] = replace(bundle, scene_id=mission_id,
                                      wave_headings_deg=tuple(map(float, mission["wave_headings_deg"])))
    jobs = _build_jobs(missions, args, seeds, planner_config.w_D)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="cts-missions-", dir=output) as temporary:
        staging = Path(temporary)
        table, traces, metadata = _run_batches(bundles, jobs, staging, args, planner_config, nmpc_config)
        table.to_csv(staging / "trials_summary.csv", index=False)
        figure_notes = (_save_figures(missions, bundles, table, traces, staging, args, planner_config, nmpc_config)
                        if args.save_figures else [])
        summary = {
            "version": "1.0",
            "missions": missions,
            "settings": {
                "sea_states": args.sea_states, "replicate_id": args.replicate, "departure_t0_s": args.t0,
                "mu": args.mu, "w_D": planner_config.w_D, "occupied_stations": args.occupied_stations,
                "track_a_groups": list(args.track_a_groups), "track_b_controllers": args.controllers,
                "track_b_snapshot_source": args.snapshot_source, "fast_predictor": args.fast_predictor,
                "figure_sea_state": args.figure_sea_state if args.save_figures else None,
                "save_traces": args.save_traces,
            },
            "tracks": _summarize(table),
            "metric_reductions": _METRIC_REDUCTIONS,
            "figure_notes": figure_notes,
        }
        _write_summaries(summary, staging)
        metadata["wall_time_s"] = perf_counter() - started
        (staging / "environment_metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        for name in ("trials_summary.csv", "mission_summary.md", "mission_summary.json", "environment_metadata.json"):
            (staging / name).replace(output / name)
        for path in (staging / "figures").glob("*/*"):
            destination = output / path.relative_to(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.replace(destination)
        if args.save_traces:
            trace_dir = output / "traces"
            trace_dir.mkdir(exist_ok=True)
            for path in traces.values():
                path.replace(trace_dir / path.name)
    for note in figure_notes:
        print(note)
    print(f"Wrote {len(table)} trial rows to {output}")
    return {"table": table, "summary": summary, "metadata": metadata, "output_dir": output}


if __name__ == "__main__":
    run_suite_from_args()
