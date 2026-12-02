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

from cts_sim.config import ROOT, load_sea_states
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
    build_failure_and_timing_table,
    evaluate_endpoints_by_scene,
)
from cts_sim.scenario_binding import build_scenario_bundle, build_scene_station_overlays, format_scene_title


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


def _representative_waveform(rows):
    """Keep both headings on the same sea state, departure, friction and replicate."""
    ss_values = rows["sea_state"]
    ss = 5 if ss_values.eq(5).any() else ss_values.max()
    rows = rows.loc[ss_values.eq(ss)]
    for column, preferred in (("t0_s", 120.0), ("mu", 0.60), ("replicate_id", "r3")):
        if rows.empty:
            break
        values = rows[column]
        selected = preferred if values.eq(preferred).any() else values.iloc[0]
        rows = rows.loc[values.eq(selected)]
    return rows


def _representative_snapshot(rows):
    rows = rows.dropna(subset=["snapshot_id"])
    if rows.empty:
        return rows
    preferred = rows.loc[
        rows["sea_state"].eq(5) & rows["replicate_id"].eq("r3")
        & rows["t0_s"].eq(120.0) & rows["snapshot_source"].eq("P_flat")
    ]
    snapshot_id = (preferred if not preferred.empty else rows)["snapshot_id"].iloc[0]
    return rows.loc[rows["snapshot_id"].eq(snapshot_id)]


def _tracking_annotations(scene_endpoints, overall):
    tracking = scene_endpoints.get("Q3_tracking", {})
    continuous = tracking.get("terminal_e_p_m")
    binary = tracking.get("terminal_passed")
    n = continuous.n_valid if continuous is not None else binary.n_total if binary is not None else 0
    return scene_endpoints if n >= 2 else overall


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate preregistered statistics, support tables, and bilingual SCI figures.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory containing trials_summary.csv and optional traces/.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to <results-dir>/figures).")
    parser.add_argument("--langs", nargs="+", default=["zh", "en"], choices=["zh", "en"])
    args = parser.parse_args()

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

    # Support figure: independent of whether experiment traces were saved.
    sea_states_map = load_sea_states(ROOT)
    seen_ss: set[int] = set()
    for _, row in df.iterrows():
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
        motion = M_dir(sea, seed, np.deg2rad(chi_deg))
        t_window = (t0, min(motion.period, t0 + 120.0))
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
                dt=0.10,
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
    for scene_id, rows in df_a.groupby("scene_id", sort=False):
        sub_a = _representative_waveform(rows)
        bundle = build_scenario_bundle(scene_id, build_sdf=False)
        panels = {}
        headings = sub_a["chi_deg"].dropna().unique()
        representative_headings = [chi for chi in (45., -45.) if chi in headings] or list(headings[:1])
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
        if panels:
            for lang in args.langs:
                overlays, start_lbl, goal_lbl = build_scene_station_overlays(scene_id, lang=lang, root=ROOT)
                stem = out_dir / f"fig_group1_planning_{scene_id}_{lang}"
                plot_path_planning_results(
                    bundle.scene,
                    bundle.footprints,
                    bundle.plant_config,
                    panels,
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
    for scene_id, rows in df_b.groupby("scene_id", sort=False):
        sub_b = _representative_snapshot(rows)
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
                plant_config=bundle.plant_config,
                title_suffix=title,
            )
            print(f"Saved Core Figure Group 2 ({scene_id}, {lang}): {stem2}.pdf / .png")

            stem3 = out_dir / f"fig_group3_control_response_{scene_id}_{lang}"
            plot_control_response_and_pareto(
                results_by_mode,
                pareto_df=pareto_df,
                threshold_df=threshold_df,
                lang=lang,
                output_stem=stem3,
                title_suffix=title,
            )
            print(f"Saved Core Figure Group 3 ({scene_id}, {lang}): {stem3}.pdf / .png")


if __name__ == "__main__":
    main()
