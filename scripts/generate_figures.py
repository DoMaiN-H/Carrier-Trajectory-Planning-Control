"""CLI entrypoint for preregistered statistical analysis and bilingual SCI publication figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from cts_sim.config import ROOT, load_sea_states, load_wave_protocol, load_wave_test_seeds
from cts_sim.environment.wave_deck import M_dir
from cts_sim.experiments.plotting import (
    COLUMN_DOUBLE_MM,
    format_support_summary_table,
    plot_control_response_and_pareto,
    plot_path_planning_results,
    plot_tracking_error_comparison,
    plot_wave_and_deck_motion,
)
from cts_sim.experiments.runner import load_trace_npz
from cts_sim.experiments.stats import (
    _binary_flags,
    build_failure_and_timing_table,
    evaluate_endpoints_by_scene,
)
from cts_sim.scenario_binding import (
    build_scenario_bundle, build_scene_station_overlays, format_scene_title, load_frozen_params,
)


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        from dataclasses import asdict
        return _jsonify(asdict(obj))
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _representative_waveform(rows, preferences):
    """Select one waveform shared by all available headings."""
    for column, preferred in preferences.items():
        if rows.empty:
            break
        values = rows[column]
        selected = preferred if values.eq(preferred).any() else (
            values.max() if column == "sea_state" else values.iloc[0]
        )
        rows = rows.loc[values.eq(selected)]
    return rows


def _representative_snapshot(rows, preferences):
    rows = rows.dropna(subset=["snapshot_id"])
    if rows.empty:
        return rows
    nmpc = rows.loc[rows["controller_mode"].ne("C_kin")]
    healthy = (_binary_flags(nmpc["tracking_success"])
               & pd.to_numeric(nmpc["solver_failures"], errors="coerce").eq(0))
    health_by_snapshot = healthy.groupby(nmpc["snapshot_id"], sort=False).all()
    healthy_rows = rows.loc[rows["snapshot_id"].isin(health_by_snapshot[health_by_snapshot].index)]
    preferred = _representative_waveform(healthy_rows if not healthy_rows.empty else rows, preferences)
    return rows.loc[rows["snapshot_id"].eq(preferred["snapshot_id"].iloc[0])]


def _tracking_annotations(scene_endpoints, overall):
    tracking = scene_endpoints.get("Q3_tracking", {})
    continuous = tracking.get("terminal_e_p_m")
    binary = tracking.get("terminal_passed")
    n = continuous.n_valid if continuous is not None else binary.n_total if binary is not None else 0
    return scene_endpoints if n >= 2 else overall


def main() -> None:
    params = load_frozen_params(ROOT)
    preset = params["experiment_presets"]
    seeds = load_wave_test_seeds(ROOT)
    split = seeds["split_policy"]
    protocol = load_wave_protocol(ROOT)
    contact = params["vehicle_sets"]["M0"]["tire_and_contact"]
    terminal = params["terminal_acceptance"]
    rho_plan_max = params["planner_hybrid_astar"]["tight_planning_limits"]["rho_plan_max"]
    primary = protocol.dir.chi_primary_deg
    reversal = seeds["synthesis_protocol"]["directional_wave_slope_transfer_M_dir"]["chi_reversal_deg"]

    parser = argparse.ArgumentParser(description="Generate preregistered statistics, support tables, and bilingual SCI figures.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory containing trials_summary.csv and optional traces/.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to <results-dir>/figures).")
    parser.add_argument("--langs", nargs="+", default=["zh", "en"], choices=["zh", "en"])
    parser.add_argument("--headings", type=float, nargs="+", help="Restrict figures to these encounter headings (degrees).")
    parser.add_argument("--sea-state", type=int, help=f"Sea-state filter (default representative: {preset['smoke_sea_state']}).",
                        default=argparse.SUPPRESS)
    parser.add_argument("--t0", type=float, default=argparse.SUPPRESS, help="Departure-time filter in seconds.")
    parser.add_argument("--mu", type=float, default=argparse.SUPPRESS, help="Friction filter.")
    parser.add_argument("--replicate", default=argparse.SUPPRESS, help="Waveform replicate filter.")
    parser.add_argument("--snapshot-source", default=argparse.SUPPRESS, help="Track B reference-source filter.")
    parser.add_argument("--wave-window-s", type=float, default=protocol.causal_history_window_s)
    parser.add_argument("--wave-dt", type=float, default=preset["figure_wave_dt_s"])
    args = parser.parse_args()
    preferences = {
        "sea_state": preset["smoke_sea_state"], "t0_s": split["departure_t0_statistical_r3_r22_s"],
        "mu": contact["mu_nominal"], "replicate_id": split["heldout_golden_trace"][0],
    }
    filters = {column: getattr(args, flag) for flag, column in (
        ("sea_state", "sea_state"), ("t0", "t0_s"), ("mu", "mu"), ("replicate", "replicate_id"),
    ) if hasattr(args, flag)}
    preferences.update(filters)
    snapshot_source = getattr(args, "snapshot_source", preset["figure_snapshot_source"])

    out_dir = args.output_dir or (args.results_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = args.results_dir / "trials_summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"Expected trials_summary.csv at {summary_csv}")
    df = pd.read_csv(summary_csv)

    df_a = df[df["track"] == "Track_A"].copy()
    df_b = df[df["track"] == "Track_B"].copy()
    reports = evaluate_endpoints_by_scene(df_a, df_b)
    endpoints, by_scene = reports["overall"], reports["by_scene"]
    (out_dir / "preregistered_endpoints.json").write_text(
        json.dumps(_jsonify({**endpoints, "by_scene": by_scene}), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved preregistered endpoints report: {out_dir / 'preregistered_endpoints.json'}")

    failure_table = build_failure_and_timing_table(df)
    for lang in args.langs:
        md = format_support_summary_table(
            failure_table,
            lang=lang,
            output_csv=out_dir / f"support_table_summary_{lang}.csv",
            output_md=out_dir / f"support_table_summary_{lang}.md",
        )
        print(f"Saved support summary table ({lang}): {len(md.splitlines())} lines")

    figure_rows = df
    for column, value in filters.items():
        figure_rows = figure_rows.loc[figure_rows[column].eq(value)]
    if args.headings is not None:
        figure_rows = figure_rows.loc[figure_rows["chi_deg"].isin(args.headings)]
    figure_a = figure_rows.loc[figure_rows["track"].eq("Track_A")]
    figure_b = figure_rows.loc[figure_rows["track"].eq("Track_B")]
    if hasattr(args, "snapshot_source"):
        figure_b = figure_b.loc[figure_b["snapshot_source"].eq(snapshot_source)]

    # Support figure: independent of whether experiment traces were saved.
    sea_states_map = load_sea_states(ROOT)
    seen_ss: set[int] = set()
    for _, row in figure_rows.iterrows():
        try:
            ss_num = int(row["sea_state"])
        except (TypeError, ValueError):
            continue
        if ss_num in seen_ss or ss_num not in sea_states_map:
            continue
        seen_ss.add(ss_num)
        seed = int(row["seed"])
        chi_deg = float(row["chi_deg"])
        t0 = float(row["t0_s"])
        rep_id = str(row["replicate_id"])
        sea = sea_states_map[ss_num]
        motion = M_dir(sea, seed, np.deg2rad(chi_deg), protocol=protocol.dir)
        t_window = (t0, min(motion.period, t0 + args.wave_window_s))
        for lang in args.langs:
            suffix = (
                f"（SS{ss_num} {rep_id}，M_dir，χ={chi_deg:+.0f}°）"
                if lang == "zh"
                else f"(SS{ss_num} {rep_id}, M_dir, χ={chi_deg:+.0f}°)"
            )
            stem_wave = out_dir / f"fig_support_wave_and_deck_motion_SS{ss_num}_{lang}"
            plot_wave_and_deck_motion(
                motion,
                sea_state=sea,
                t_window=t_window,
                dt=args.wave_dt,
                title_suffix=suffix,
                lang=lang,
                output_stem=stem_wave,
            )
            print(f"Saved Support Wave & Deck Motion (SS{ss_num}, {lang}): {stem_wave}.pdf / .png")

    trace_dir = args.results_dir / "traces"
    if not trace_dir.exists():
        print("No traces/ directory found; statistical tables and wave plots are available.")
        return

    trace_paths = {
        unquote(path.stem.removeprefix("trial-")): path
        for path in sorted(trace_dir.glob("*.npz"))
    }

    # Core Figure Group 1: one matched waveform for each scene.
    for scene_id, rows in figure_a.groupby("scene_id", sort=False):
        sub_a = _representative_waveform(rows, preferences)
        bundle = build_scenario_bundle(scene_id, build_sdf=False)
        panels = {}
        headings = sub_a["chi_deg"].dropna().unique()
        representative_headings = [chi for chi in (primary, reversal) if chi in headings]
        representative_headings.extend(chi for chi in headings if chi not in representative_headings)
        for chi_val in representative_headings:
            panel_plans = {}
            sub_chi = sub_a[sub_a["chi_deg"] == chi_val]
            for row in sub_chi.itertuples(index=False):
                mode = str(row.planner_mode)
                path = trace_paths.get(str(row.trial_id))
                if mode not in panel_plans and path is not None:
                    plan = load_trace_npz(path).plan_result
                    if plan is not None:
                        panel_plans[mode] = plan
            if panel_plans:
                panels[f"{scene_id} (χ={chi_val:+.0f}°)"] = panel_plans
        panel_items = list(panels.items())
        for lang in args.langs if panel_items else ():
            overlays, start_lbl, goal_lbl = build_scene_station_overlays(scene_id, lang=lang, root=ROOT)
            for i in range(0, len(panel_items), 2):
                suffix = f"_part{i // 2 + 1}" if len(panel_items) > 2 else ""
                stem = out_dir / f"fig_group1_planning_{scene_id}_{lang}{suffix}"
                plot_path_planning_results(
                    bundle.scene,
                    bundle.footprints,
                    bundle.plant_config,
                    dict(panel_items[i:i + 2]),
                    lang=lang,
                    output_stem=stem,
                    station_overlays=overlays,
                    show_key_silhouettes=True,
                    start_label=start_lbl,
                    goal_label=goal_lbl,
                    width_mm=COLUMN_DOUBLE_MM,
                    title_suffix=format_scene_title(scene_id, lang=lang),
                )
                print(f"Saved Core Figure Group 1 ({scene_id}, {lang}): {stem}.pdf / .png")

    # Core Figure Groups 2 and 3: a common Track B reference for each scene.
    for scene_id, rows in figure_b.groupby("scene_id", sort=False):
        sub_b = _representative_snapshot(rows, {**preferences, "snapshot_source": snapshot_source})
        bundle = build_scenario_bundle(scene_id, build_sdf=False)
        results_by_mode = {}
        snapshot_obj = None
        for row in sub_b.itertuples(index=False):
            path = trace_paths.get(str(row.trial_id))
            if path is None:
                continue
            trace = load_trace_npz(path)
            if trace.tracking_result is not None:
                results_by_mode[str(row.controller_mode)] = trace.tracking_result
                if snapshot_obj is None:
                    snapshot_obj = trace.snapshot
        if not results_by_mode:
            print(f"No tracking traces for the selected {scene_id} snapshot.")
            continue

        scene_a = df_a.loc[df_a["scene_id"].eq(scene_id)]
        pareto_df = scene_a if not scene_a.empty else df_a
        threshold_df = None
        if len(scene_a[["sea_state", "mu"]].drop_duplicates()) > 1:
            waiting = scene_a.loc[scene_a["group"].eq("P1+C0_mean")]
            threshold_df = waiting if not waiting.empty else scene_a
        annotations = _tracking_annotations(by_scene.get(scene_id, {}), endpoints)

        for lang in args.langs:
            title = format_scene_title(scene_id, lang=lang)
            stem2 = out_dir / f"fig_group2_tracking_error_{scene_id}_{lang}"
            plot_tracking_error_comparison(
                results_by_mode,
                stats_annotations=annotations,
                lang=lang,
                output_stem=stem2,
                snapshot=snapshot_obj,
                position_tol_m=terminal["position_tolerance_m"],
                heading_tol_deg=terminal["heading_tolerance_deg"],
                plant_config=bundle.plant_config,
                title_suffix=title,
            )
            print(f"Saved Core Figure Group 2 ({scene_id}, {lang}): {stem2}.pdf / .png")

            stem3 = out_dir / f"fig_group3_control_response_{scene_id}_{lang}"
            plot_control_response_and_pareto(
                results_by_mode,
                pareto_df=pareto_df,
                rho_plan_max=rho_plan_max,
                threshold_df=threshold_df,
                lang=lang,
                output_stem=stem3,
                title_suffix=title,
            )
            print(f"Saved Core Figure Group 3 ({scene_id}, {lang}): {stem3}.pdf / .png")


if __name__ == "__main__":
    main()
