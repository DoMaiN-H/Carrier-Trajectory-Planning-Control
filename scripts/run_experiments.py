"""Run the full-deck experiment suite and retained mechanism benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

# Prevent OpenBLAS / MKL / OpenMP thread-arena over-allocation under Windows spawn multiprocessing
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from cts_sim.config import ROOT, load_sea_states, load_wave_test_seeds
from cts_sim.experiments.runner import (
    TRACK_A_GROUPS,
    TRACK_B_LADDER,
    TrialSpec,
    run_experiment_batch,
)
from cts_sim.prediction.predictors import DirectVARPredictor
from cts_sim.prediction.validation import _wave, _wave_samples, benchmark_sea_state_predictors
from cts_sim.scenario_binding import (
    BENCHMARK_SCENES,
    PRIMARY_REAL_DECK_SCENES,
    build_ckin_config,
    build_nmpc_config,
    build_planner_config,
    build_scenario_bundle,
    build_stage2_config,
    load_frozen_scenes,
)


def _split_group(group: str) -> tuple[str, str]:
    p_part, c_part = group.split("+")
    p_map = {"P_ora": "P_oracle"}
    c_map = {"C_ora": "C_oracle"}
    return p_map.get(p_part, p_part), c_map.get(c_part, c_part)


def _fit_predictors_9d(sea_states: list[int], *, chi_rad: float, fast: bool) -> tuple[dict[int, DirectVARPredictor], dict[int, float]]:
    predictors: dict[int, DirectVARPredictor] = {}
    horizons: dict[int, float] = {}
    p_vals = (12, 24) if fast else (24, 32, 40)
    a_vals = (0.01, 0.1, 1.0) if fast else (0.01, 0.1, 1.0, 5.0)
    for ss in sea_states:
        bench = benchmark_sea_state_predictors(
            sea_state=ss,
            chi=chi_rad,
            dt=0.25,
            channels=9,
            max_horizon=32,
            p_values=p_vals,
            alpha_values=a_vals,
            C_values=(10.0,),
            gamma_values=(0.02,),
            stride=12 if fast else 4,
            kelm_max_samples=160,
            evaluation_replicate="r2",
        )
        p_sel = int(bench.selected_parameters["p"])
        a_sel = float(bench.selected_parameters["alpha"])
        train_9 = _wave_samples(_wave(ss, "r1", chi_rad, ROOT), 0.25, 9)
        predictors[ss] = DirectVARPredictor(p=p_sel, alpha=a_sel, max_horizon=32).fit(train_9)
        horizons[ss] = float(np.clip(bench.H_d, 5.0, 8.0))
        print(f"[Predictor 9D SS{ss}] p={p_sel}, alpha={a_sel}, H_d={horizons[ss]:.2f} s")
    return predictors, horizons


_REAL_MODES = ("real_smoke", "real_showcase", "real_golden", "full")
_SMOKE_GROUPS = ("P_flat+C0_mean", "P_env+C0_mean", "P1+C1")
_SINGLE_CORRIDOR_GROUPS = ("P_flat+C0_mean", "P_env+C0_mean", "P1+C0_mean", "P1+C1", "P_ora+C_ora")
_SHOWCASE_DUAL_GROUPS = ("P_flat+C0_mean", "P0+C0_mean", "P_env+C0_mean", "P1+C0_mean", "P1+C1", "P_ora+C_ora")


def _real_deck_jobs(mode, seeds_cfg, w_D):
    """Expand one real-deck preset into matched Track A trials and Track B snapshots."""
    split = seeds_cfg["split_policy"]
    reps = split["heldout_statistical_set"] if mode == "full" else ("r3",)
    sea_states = (5,) if mode in ("real_smoke", "real_showcase") else (3, 4, 5, 6)
    if mode == "full":
        departures = (split["departure_t0_statistical_r3_r22_s"],)
    elif mode == "real_golden":
        departures = split["departure_t0_golden_r3_s"]
    else:
        departures = (120.0,)
    friction = (0.60, 0.40) if mode == "full" else (0.60,)

    scenes = load_frozen_scenes()["scenes"]
    jobs = []
    for sid in PRIMARY_REAL_DECK_SCENES:
        scene = scenes[sid]
        headings = scene.get("wave_heading_pair_deg", (scene.get("wave_heading_deg", 45.0),))
        if mode == "real_smoke":
            groups = _SMOKE_GROUPS
        elif len(headings) == 1:
            groups = _SINGLE_CORRIDOR_GROUPS
        elif mode == "real_showcase":
            groups = _SHOWCASE_DUAL_GROUPS
        else:
            groups = TRACK_A_GROUPS
        for ss in sea_states:
            for rep in reps:
                seed = int(seeds_cfg["sea_states"][str(ss)][rep])
                for t0 in departures:
                    for mu in friction:
                        tag = f"{sid}_SS{ss}_{rep}_t{t0:g}_mu{mu:.2f}"
                        waveform = dict(scene_id=sid, sea_state=ss, replicate_id=rep, seed=seed,
                                        t0_s=float(t0), mu=mu, w_D=w_D)
                        for chi in headings:
                            for group in groups:
                                planner, controller = _split_group(group)
                                jobs.append(TrialSpec(
                                    trial_id=f"{tag}_chi{chi:+g}_{group}", track="Track_A", group=group,
                                    planner_mode=planner, controller_mode=controller, chi_deg=float(chi), **waveform,
                                ))
                        if mode == "real_smoke" and sid not in PRIMARY_REAL_DECK_SCENES[:2]:
                            continue
                        sources = ("P_flat", "P1") if mode == "full" and rep == "r3" and mu == 0.60 else ("P_flat",)
                        for source in sources:
                            jobs.append(TrialSpec(
                                trial_id=f"TrackB_{tag}_{source}", track="Track_B", group="Track_B",
                                planner_mode=source, controller_mode="C1", chi_deg=45.0,
                                snapshot_source=source, **waveform,
                            ))
    return jobs


def _dispatch_jobs(bundles, jobs, out_dir, *, chi_deg, fast, **options):
    sea_states = sorted({job.sea_state for job in jobs})
    predictor, horizons = _fit_predictors_9d(sea_states, chi_rad=np.deg2rad(chi_deg), fast=fast)
    used_bundles = {sid: bundles[sid] for sid in dict.fromkeys(job.scene_id for job in jobs)}
    return run_experiment_batch(
        used_bundles, jobs, output_dir=out_dir, predictor=predictor, H_d=horizons, **options,
    )


def _run_real_deck_batches(bundles, jobs, out_dir, *, fast, **options):
    """Fit each encounter heading on its own r1/r2 records and export one batch."""
    by_heading = {}
    for job in jobs:
        by_heading.setdefault(job.chi_deg, []).append(job)
    if len(by_heading) == 1:
        heading, group = next(iter(by_heading.items()))
        return _dispatch_jobs(bundles, group, out_dir, chi_deg=heading, fast=fast, **options)

    started = perf_counter()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="cts-headings-", dir=out_dir.parent) as temporary:
        staging = Path(temporary)
        groups = [staging / str(index) for index in range(len(by_heading))]
        tables = [
            _dispatch_jobs(bundles, group, directory, chi_deg=heading, fast=fast, **options)
            for (heading, group), directory in zip(by_heading.items(), groups)
        ]
        trial_order = [
            trial_id
            for job in jobs
            for trial_id in (
                [f"{job.trial_id}__{mode}" for mode in options["controllers"]]
                if job.track == "Track_B" else [job.trial_id]
            )
        ]
        table = pd.concat(tables, ignore_index=True).set_index("trial_id").loc[trial_order].reset_index()
        summary = staging / "trials_summary.csv"
        table.to_csv(summary, index=False)
        metadata_name = "environment_metadata.json"
        metadata = json.loads((groups[0] / metadata_name).read_text(encoding="utf-8"))
        metadata["wall_time_s"] = perf_counter() - started
        (staging / metadata_name).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        out_dir.mkdir(parents=True, exist_ok=True)
        if options["save_traces"]:
            traces = out_dir / "traces"
            traces.mkdir(exist_ok=True)
            for directory in groups:
                for path in (directory / "traces").glob("*.npz"):
                    path.replace(traces / path.name)
        (staging / metadata_name).replace(out_dir / metadata_name)
        summary.replace(out_dir / summary.name)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run moving-deck towbarless towing simulation experiments.")
    parser.add_argument(
        "--mode",
        choices=[*_REAL_MODES, "benchmark_golden", "benchmark_full", "smoke", "golden", "s3", "sensitivity"],
        default="smoke",
        help="Experiment suite preset.",
    )
    parser.add_argument("--scenes", nargs="*", help="Restrict the preset to the listed scene IDs.")
    parser.add_argument("--sea-states", nargs="*", type=int, help="Restrict the preset to the listed sea states.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (1..20).")
    parser.add_argument("--w-d", type=float, default=1.0, help="Locked adhesion risk weight w_D.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-traces", action="store_true", help="Save full .npz traces for plotting.")
    args = parser.parse_args()

    out_dir = args.output_dir or (ROOT / "results" / f"experiments_{args.mode}")
    seeds_cfg = load_wave_test_seeds(ROOT)
    sea_states_map = load_sea_states(ROOT)

    planner_cfg = build_planner_config(w_D=args.w_d)
    stage2_cfg = build_stage2_config()
    nmpc_cfg = build_nmpc_config()
    ckin_cfg = build_ckin_config()

    jobs: list[TrialSpec] = []

    if args.mode in _REAL_MODES:
        jobs = _real_deck_jobs(args.mode, seeds_cfg, args.w_d)
        save_traces = args.mode != "full" or args.save_traces

    elif args.mode == "smoke":
        # Fast end-to-end verification on frozen S1, S2, and S3 with SS5 r3
        seed = int(seeds_cfg["sea_states"]["5"]["r3"])
        for chi_deg in (45.0, -45.0):
            for grp in ("P_flat+C0_mean", "P_env+C0_mean", "P1+C1"):
                pm, cm = _split_group(grp)
                jobs.append(TrialSpec(
                    trial_id=f"S1_SS5_r3_chi{int(chi_deg):+d}_{grp}",
                    track="Track_A", scene_id="S1", group=grp, planner_mode=pm, controller_mode=cm,
                    sea_state=5, replicate_id="r3", seed=seed, chi_deg=chi_deg, t0_s=120.0, mu=0.60, w_D=args.w_d,
                ))
        for grp in ("P_env+C0_mean", "P1+C0_mean", "P1+C1"):
            pm, cm = _split_group(grp)
            jobs.append(TrialSpec(
                trial_id=f"S2_SS5_r3_{grp}",
                track="Track_A", scene_id="S2", group=grp, planner_mode=pm, controller_mode=cm,
                sea_state=5, replicate_id="r3", seed=seed, chi_deg=45.0, t0_s=120.0, mu=0.60, w_D=args.w_d,
            ))
        jobs.append(TrialSpec(
            trial_id="TrackB_S2_SS5_r3_Pflat",
            track="Track_B", scene_id="S2", group="Track_B", planner_mode="P_flat", controller_mode="C1",
            sea_state=5, replicate_id="r3", seed=seed, chi_deg=45.0, t0_s=120.0, mu=0.60, w_D=args.w_d,
            snapshot_source="P_flat",
        ))
        jobs.append(TrialSpec(
            trial_id="S3_SS4_r3_P1+C1",
            track="Track_A", scene_id="S3", group="P1+C1", planner_mode="P1", controller_mode="C1",
            sea_state=4, replicate_id="r3", seed=int(seeds_cfg["sea_states"]["4"]["r3"]),
            chi_deg=45.0, t0_s=120.0, mu=0.60, w_D=args.w_d,
        ))
        save_traces = True

    elif args.mode in ("golden", "benchmark_golden"):
        ss_list = [3, 4, 5, 6]
        t0_list = seeds_cfg["split_policy"]["departure_t0_golden_r3_s"]
        for ss in ss_list:
            seed = int(seeds_cfg["sea_states"][str(ss)]["r3"])
            for t0 in t0_list:
                for chi_deg in (45.0, -45.0):
                    for grp in TRACK_A_GROUPS:
                        pm, cm = _split_group(grp)
                        jobs.append(TrialSpec(
                            trial_id=f"S1_SS{ss}_r3_t{int(t0)}_chi{int(chi_deg):+d}_{grp}",
                            track="Track_A", scene_id="S1", group=grp, planner_mode=pm, controller_mode=cm,
                            sea_state=ss, replicate_id="r3", seed=seed, chi_deg=chi_deg, t0_s=float(t0), mu=0.60, w_D=args.w_d,
                        ))
                for grp in ("P_env+C0_mean", "P1+C0_mean", "P1+C1", "P_ora+C_ora"):
                    pm, cm = _split_group(grp)
                    jobs.append(TrialSpec(
                        trial_id=f"S2_SS{ss}_r3_t{int(t0)}_{grp}",
                        track="Track_A", scene_id="S2", group=grp, planner_mode=pm, controller_mode=cm,
                        sea_state=ss, replicate_id="r3", seed=seed, chi_deg=45.0, t0_s=float(t0), mu=0.60, w_D=args.w_d,
                    ))
                jobs.append(TrialSpec(
                    trial_id=f"TrackB_S2_SS{ss}_r3_t{int(t0)}_Pflat",
                    track="Track_B", scene_id="S2", group="Track_B", planner_mode="P_flat", controller_mode="C1",
                    sea_state=ss, replicate_id="r3", seed=seed, chi_deg=45.0, t0_s=float(t0), mu=0.60, w_D=args.w_d,
                    snapshot_source="P_flat",
                ))
        save_traces = True

    elif args.mode == "benchmark_full":
        ss_list = [3, 4, 5, 6]
        reps = seeds_cfg["split_policy"]["heldout_statistical_set"]
        t0 = float(seeds_cfg["split_policy"]["departure_t0_statistical_r3_r22_s"])
        for ss in ss_list:
            for rep in reps:
                seed = int(seeds_cfg["sea_states"][str(ss)][rep])
                for mu in (0.60, 0.40):
                    mu_tag = f"mu{int(round(mu * 100))}"
                    for chi_deg in (45.0, -45.0):
                        for grp in TRACK_A_GROUPS:
                            pm, cm = _split_group(grp)
                            jobs.append(TrialSpec(
                                trial_id=f"S1_SS{ss}_{rep}_{mu_tag}_chi{int(chi_deg):+d}_{grp}",
                                track="Track_A", scene_id="S1", group=grp, planner_mode=pm, controller_mode=cm,
                                sea_state=ss, replicate_id=rep, seed=seed, chi_deg=chi_deg, t0_s=t0, mu=mu, w_D=args.w_d,
                            ))
                    for grp in ("P_env+C0_mean", "P1+C0_mean", "P1+C1", "P_ora+C_ora"):
                        pm, cm = _split_group(grp)
                        jobs.append(TrialSpec(
                            trial_id=f"S2_SS{ss}_{rep}_{mu_tag}_{grp}",
                            track="Track_A", scene_id="S2", group=grp, planner_mode=pm, controller_mode=cm,
                            sea_state=ss, replicate_id=rep, seed=seed, chi_deg=45.0, t0_s=t0, mu=mu, w_D=args.w_d,
                        ))
                    jobs.append(TrialSpec(
                        trial_id=f"TrackB_S2_SS{ss}_{rep}_{mu_tag}_Pflat",
                        track="Track_B", scene_id="S2", group="Track_B", planner_mode="P_flat", controller_mode="C1",
                        sea_state=ss, replicate_id=rep, seed=seed, chi_deg=45.0, t0_s=t0, mu=mu, w_D=args.w_d,
                        snapshot_source="P_flat",
                    ))
                    if rep == "r3" and mu == 0.60:
                        jobs.append(TrialSpec(
                            trial_id=f"TrackB_S2_SS{ss}_{rep}_{mu_tag}_P1",
                            track="Track_B", scene_id="S2", group="Track_B", planner_mode="P1", controller_mode="C1",
                            sea_state=ss, replicate_id=rep, seed=seed, chi_deg=45.0, t0_s=t0, mu=mu, w_D=args.w_d,
                            snapshot_source="P1",
                        ))
        save_traces = args.save_traces

    elif args.mode == "s3":
        ss_list = [4, 5]
        for ss in ss_list:
            seed = int(seeds_cfg["sea_states"][str(ss)]["r3"])
            for grp in ("P_flat+C0_mean", "P_env+C0_mean", "P1+C1"):
                pm, cm = _split_group(grp)
                jobs.append(TrialSpec(
                    trial_id=f"S3_SS{ss}_r3_{grp}",
                    track="Track_A", scene_id="S3", group=grp, planner_mode=pm, controller_mode=cm,
                    sea_state=ss, replicate_id="r3", seed=seed, chi_deg=45.0, t0_s=120.0, mu=0.60, w_D=args.w_d,
                ))
        save_traces = True

    else:  # sensitivity
        seed = int(seeds_cfg["sea_states"]["5"]["r3"])
        variants = [
            ("wD0", "S1", 0.60, 0.0, 45.0, {}),
            ("mT8000", "S2", 0.60, args.w_d, 45.0, {"mass_t": 8000.0}),
            ("mT12000", "S2", 0.60, args.w_d, 45.0, {"mass_t": 12000.0}),
            ("rwd", "S2", 0.60, args.w_d, 45.0, {"front_drive_share": 0.0, "front_brake_share": 0.35}),
            ("mu050", "S2", 0.50, args.w_d, 45.0, {}),
            ("zdeck0", "S1", 0.60, args.w_d, 45.0, {"z_deck": 0.0}),
            ("mA20000", "S2", 0.60, args.w_d, 45.0, {"mass_a": 20000.0}),
            ("chi0", "S1", 0.60, args.w_d, 0.0, {}),
            ("chi90", "S1", 0.60, args.w_d, 90.0, {}),
            ("relax035", "S2", 0.60, args.w_d, 45.0, {"relaxation_length": 0.35}),
            ("relax050", "S2", 0.60, args.w_d, 45.0, {"relaxation_length": 0.50}),
        ]
        for tag, sid, mu, wd, chi, ov in variants:
            jobs.append(TrialSpec(
                trial_id=f"Sens_{tag}_{sid}_SS5_r3_P1+C1",
                track="Track_A", scene_id=sid, group="P1+C1", planner_mode="P1", controller_mode="C1",
                sea_state=5, replicate_id="r3", seed=seed, chi_deg=chi, t0_s=120.0, mu=mu, w_D=wd, overrides=ov,
            ))
        save_traces = args.save_traces

    valid_scenes = {*BENCHMARK_SCENES, "S3", *PRIMARY_REAL_DECK_SCENES}
    if args.scenes is not None:
        unknown = set(args.scenes) - valid_scenes
        if unknown:
            parser.error(f"Unknown scene IDs: {', '.join(sorted(unknown))}")
        jobs = [job for job in jobs if job.scene_id in args.scenes]
    if args.sea_states is not None:
        jobs = [job for job in jobs if job.sea_state in args.sea_states]
    if not jobs:
        parser.error("The selected scene and sea-state filters leave no trials in this preset.")

    bundles = {sid: build_scenario_bundle(sid) for sid in dict.fromkeys(job.scene_id for job in jobs)}
    print(f"Dispatching {len(jobs)} jobs (mode={args.mode}, workers={args.workers}) -> {out_dir}")
    options = dict(
        n_workers=args.workers,
        planner_config=planner_cfg,
        stage2_config=stage2_cfg,
        nmpc_config=nmpc_cfg,
        ckin_config=ckin_cfg,
        controllers=TRACK_B_LADDER,
        save_traces=save_traces,
        sea_states=sea_states_map,
        fast=args.mode in ("smoke", "s3", "real_smoke"),
    )
    if args.mode in _REAL_MODES:
        table = _run_real_deck_batches(bundles, jobs, out_dir, **options)
    else:
        table = _dispatch_jobs(bundles, jobs, out_dir, chi_deg=45.0, **options)
    print(table[["trial_id", "scene_id", "group", "corridor_id", "plan_success", "stage2_success",
                 "terminal_passed", "peak_rho_wheel", "terminal_e_p_m", "terminal_e_psi_deg"]].to_string(index=False))


if __name__ == "__main__":
    main()
