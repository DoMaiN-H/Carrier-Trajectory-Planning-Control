"""Integration tests for frozen V1/V2/M0 parameters, S1/S2/S3 scenes, and Step 0 Pilot."""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import Polygon

from cts_sim.config import ROOT, load_json, load_sea_states, load_wave_test_seeds
from cts_sim.dynamics.inverse_dynamics import evaluate_inverse_dynamics_batch
from cts_sim.dynamics.kinematics import generalized_reference, heading, left, wrap_angle
from cts_sim.environment.geometry import Scene, place_polygon
from cts_sim.environment.wave_deck import M_dir
from cts_sim.experiments.pilot_step0 import (
    run_step0_pilot,
    verify_m0_static_loads,
    verify_v1_kinematics,
    verify_v2_yaw_dynamics,
)
from cts_sim.planning.planner import HomotopySTDPPlanner, ThreeCheckpointReplanner
from cts_sim.planning.risk_field import AdhesionRiskEvaluator, RiskMode
from cts_sim.planning.stage2_nlp import _contact_boxes, compute_corridor_safe_boxes
from cts_sim.scenario_binding import (
    BENCHMARK_SCENES,
    PRIMARY_REAL_DECK_SCENES,
    build_m0_footprints,
    build_m0_plant_config,
    build_planner_config,
    build_scenario_bundle,
    build_scene_station_overlays,
    build_stage2_config,
    load_aircraft_polygons,
    load_deck_stations,
    load_frozen_scenes,
)
from scripts import run_experiments


def test_v1_v2_m0_frozen_configs_and_static_bottleneck():
    v1 = verify_v1_kinematics(ROOT)
    assert v1["passed"]
    assert np.isclose(v1["delta_lim_deg"], np.rad2deg(np.arctan(0.5)), atol=1e-9)

    v2 = verify_v2_yaw_dynamics(ROOT)
    assert v2["passed"]

    m0 = verify_m0_static_loads(ROOT)
    assert m0["passed"]
    assert np.isclose(m0["tractor_share_pct"], 32.367, atol=0.05)
    assert np.isclose(m0["tractor_rear_share_pct"], 18.985, atol=0.05)
    assert np.isclose(m0["aircraft_main_share_pct"], 67.633, atol=0.05)
    assert np.isclose(m0["aircraft_nose_hitch_ratio_pct"], 10.0, atol=1e-6)


def test_fa18ef_14disc_cover_encloses_outline_and_clears_bay():
    fp = build_m0_footprints(ROOT, use_two_layer_deck_boundary=False)
    assert len(fp.trailer_discs) == 12
    assert len(fp.tractor_discs) == 2

    # Sample every edge of the folded FA-18EF outline.
    coords = shapely.get_coordinates(fp.trailer_polygon.exterior)
    dense = np.vstack([np.linspace(coords[i], coords[i + 1], 20) for i in range(len(coords) - 1)])
    covered = np.zeros(len(dense), dtype=bool)
    for d in fp.trailer_discs:
        covered |= np.hypot(dense[:, 0] - d.x, dense[:, 1] - d.y) <= d.radius + 1e-12
    assert bool(np.all(covered))

    # Every tractor corner is inside the 2 tractor discs
    t_coords = shapely.get_coordinates(fp.tractor_polygon.exterior)
    t_cov = np.zeros(len(t_coords), dtype=bool)
    for d in fp.tractor_discs:
        t_cov |= np.hypot(t_coords[:, 0] - d.x, t_coords[:, 1] - d.y) <= d.radius + 1e-12
    assert bool(np.all(t_cov))

    # The full trailer cover clears both curbs inside the 12.8 m-wide S1 bay.
    max_y_reach = max(abs(d.y) + d.radius for d in fp.trailer_discs)
    assert 6.40 - max_y_reach > 1.50


def test_all_28_deck_stations_pairwise_and_t01_p11_support_exits():
    env = load_json(ROOT / "data" / "Carrier_Environment.json")
    regions = [
        region for key in ("parking_regions", "support_regions", "takeoff_regions")
        for region in env[key]
    ]
    env_poses = {r["id"]: (*r["center"], r["heading_deg"]) for r in regions}
    stations = load_deck_stations(ROOT)["站位"]
    station_poses = {
        s["编号"]: (s["x_deck_m"], s["y_deck_m"], s["theta_deck_deg"]) for s in stations
    }
    assert len(regions) == len(stations) == len(env_poses) == len(station_poses) == 28
    assert env_poses.keys() == station_poses.keys()
    for sid, (x, y, yaw) in env_poses.items():
        station_x, station_y, station_yaw = station_poses[sid]
        heading_error = (yaw - station_yaw + 180.0) % 360.0 - 180.0
        np.testing.assert_allclose(
            (x - station_x, y - station_y, heading_error), 0.0, atol=1e-2, rtol=0, err_msg=sid,
        )
    assert env_poses["T01"] == (102.5, 67.0, 0.0)
    assert station_poses["P11"][2] == -45.0

    # Static aircraft are placed at station evaluation point E.
    _, outline = load_aircraft_polygons(ROOT)
    aircraft = {
        sid: place_polygon(outline, (x, y), np.deg2rad(yaw))
        for sid, (x, y, yaw) in env_poses.items()
    }
    pairs = list(combinations(aircraft, 2))
    assert len(pairs) == 378
    for a, b in pairs:
        gap = aircraft[a].distance(aircraft[b])
        assert gap >= 2.50, (a, b, gap)
    assert aircraft["T01"].distance(aircraft["P09"]) >= 2.80

    occupied = ("P01", "P02", "P04", "P06", "P08", "P09", "P10", "P12", "P14", "P16", "S02", "S05")
    deck, island = Polygon(env["outer_boundary"]), Polygon(env["island"]["polygon"])
    plant = build_m0_plant_config(ROOT)
    fp = build_m0_footprints(ROOT, use_two_layer_deck_boundary=True, plant=plant)
    planner_cfg, stage2_cfg = build_planner_config(ROOT), build_stage2_config(ROOT)
    legs = [("T01", 12.0, 2.50), ("P11", 16.0, 1.20)]
    legs.extend((f"S{i:02}", 12.0, 2.0) for i in range(1, 9))
    scenes = {}
    for sid, length, min_clearance in legs:
        occupied_stations = tuple(s for s in occupied if s != sid)
        if occupied_stations not in scenes:
            solids = shapely.union_all([island, *(aircraft[s] for s in occupied_stations)])
            scene = Scene(deck, solids)
            scenes[occupied_stations] = scene, scene.sdf(0.15)
        scene, sdf = scenes[occupied_stations]
        x, y, heading_deg = env_poses[sid]
        yaw = np.deg2rad(heading_deg)
        axis = heading(yaw)
        ex, ey = plant.geometry.evaluation_offset
        main_gear = np.array([x, y]) - ex * axis - ey * left(axis)
        travel = np.linspace(0.0, length, round(length / 0.05) + 1)
        states = np.zeros((len(travel), 8))
        states[:, :2] = main_gear + travel[:, None] * axis
        states[:, 2] = yaw

        check, _ = fp._check_path(scene, None, states[:, :4], planner_cfg, plant, exact=True)
        assert check.feasible, (sid, check)
        # A straight translation can decrease the sampled gap by at most half a step.
        assert check.solid_clearance - travel[1] / 2 >= min_clearance, (sid, check.solid_clearance)
        boxes = compute_corridor_safe_boxes(sdf, states, fp, plant, stage2_cfg)
        assert boxes.x_min.shape == (len(states), 14), sid
        if sid == "T01":
            lower, upper = _contact_boxes(sdf, states, plant, stage2_cfg)
            assert lower.shape == upper.shape == (len(states), 7, 2)
            assert np.min(upper - lower) >= 2.0


def test_all_28_deck_stations_and_s1_s2_s3_corridors_feasible():
    stations = load_deck_stations(ROOT)["站位"]
    assert len(stations) == 28
    scenes_cfg = load_frozen_scenes(ROOT)["scenes"]
    p_cfg = build_planner_config(ROOT)

    for sid in ("S1", "S2", "S3"):
        bundle = build_scenario_bundle(sid, ROOT, build_sdf=True)
        goal_m = np.asarray(scenes_cfg[sid]["goal"]["p_M_m"], dtype=float)
        goal_psi = float(np.deg2rad(scenes_cfg[sid]["goal"]["psi_A_deg"]))
        for corr in bundle.corridors:
            assert 0 < corr.turn_gate(bundle.x_gate) < corr.forward.length
            poses = np.vstack([
                corr.forward.evaluate(np.linspace(0.0, corr.forward.length, 240))[0],
                corr.reverse.evaluate(np.linspace(0.0, corr.reverse.length, 80))[0],
            ])
            chk, _ = bundle.footprints._check_path(bundle.scene, None, poses, p_cfg, bundle.plant_config, exact=True)
            assert chk.feasible, f"{sid}/{corr.corridor_id} infeasible: {chk}"
            assert chk.solid_clearance >= 1.60
            assert chk.deck_clearance >= 6.0
            # Verify conservative SDF safe-box expansion for the Stage-2 Corridor NLP.
            boxes = compute_corridor_safe_boxes(bundle.sdf, poses, bundle.footprints, bundle.plant_config, build_stage2_config(ROOT))
            assert float(np.min(np.minimum(boxes.x_max - boxes.x_min, boxes.y_max - boxes.y_min))) >= 0.50
            ep = float(np.linalg.norm(corr.goal[:2] - goal_m))
            epsi = float(abs(np.arctan2(np.sin(corr.goal[2] - goal_psi), np.cos(corr.goal[2] - goal_psi))))
            assert ep < 0.05
            assert np.rad2deg(epsi) < 0.2


def test_step0_pilot_and_s1_wave_heading_corridor_flip(tmp_path):
    report = run_step0_pilot(output_dir=tmp_path, lang="zh", root=ROOT)
    assert report["v1_kinematics"]["passed"]
    assert report["v2_yaw_dynamics"]["passed"]
    assert report["m0_static_loads"]["passed"]
    assert report["s1_geometry"]["port_feasible"]
    assert report["s1_geometry"]["starboard_feasible"]
    assert 4.0 <= report["s1_geometry"]["forward_arc_diff_pct"] <= 10.0
    assert report["s2_geometry"]["feasible"]
    assert report["s3_geometry"]["feasible"]
    assert report["corridor_flip_verified"]
    assert (tmp_path / "pilot_report.json").exists()
    assert (tmp_path / "pilot_rho_maps.png").exists()

    # Verify causal P_env planner on frozen S1 succeeds and tracks the exact chi=+-45 risk shift
    s1 = build_scenario_bundle("S1", ROOT, sdf_resolution=0.5, build_sdf=True)
    sea5 = load_sea_states(ROOT)[5]
    seed_r2 = int(load_wave_test_seeds(ROOT)["sea_states"]["5"]["r2"])
    hist_t = 120.0 - 0.25 * np.arange(480)[::-1]
    w_pos = M_dir(sea5, seed_r2, np.deg2rad(45.0))
    w_neg = M_dir(sea5, seed_r2, np.deg2rad(-45.0))
    planner = HomotopySTDPPlanner(
        s1.scene, s1.plant_config, s1.footprints, build_planner_config(ROOT, w_D=5.0, corridor_step_m=12.0), sdf=s1.sdf
    )
    res_pos = planner.plan(s1.corridors, AdhesionRiskEvaluator(s1.plant_config, s1.frame, RiskMode.P_env, w_pos.sample_at(hist_t), t_c=120.0), t0=120.0)
    res_neg = planner.plan(s1.corridors, AdhesionRiskEvaluator(s1.plant_config, s1.frame, RiskMode.P_env, w_neg.sample_at(hist_t), t_c=120.0), t0=120.0)
    assert res_pos.success and res_neg.success
    # Port corridor bears higher spatial adhesion risk at chi=+45 than at chi=-45
    assert res_pos.peak_rho_tilde > res_neg.peak_rho_tilde


@pytest.fixture(scope="module")
def real_deck_bundles():
    return {sid: build_scenario_bundle(sid) for sid in PRIMARY_REAL_DECK_SCENES}


@pytest.mark.parametrize(("scene_id", "corridor_ids"), (
    ("M1_T03_P07", ("port_north", "starboard_south")),
    ("M2_P07_T04", ("m2_p07_t04_port",)),
    ("M3_P05_S03", ("m3_p05_s03",)),
    ("M4_P15_P13", ("m4_p15_p13",)),
))
def test_primary_full_deck_corridors(scene_id, corridor_ids, real_deck_bundles):
    bundle = real_deck_bundles[scene_id]
    assert tuple(corr.corridor_id for corr in bundle.corridors) == corridor_ids
    assert bundle.sdf_resolution == .15 and bundle.footprints.use_two_layer_deck_boundary
    assert bundle.frame.map_origin == (166.4, 39.0, -20.0)
    assert bundle.wave_headings_deg == ((45., -45.) if len(corridor_ids) == 2 else (45.,))
    planner_cfg = build_planner_config(ROOT)
    stage2_cfg = build_stage2_config(ROOT)
    for corr in bundle.corridors:
        fwd, steer_fwd, _, _ = corr.forward.evaluate(np.linspace(
            0.0, corr.forward.length, int(np.ceil(corr.forward.length / .20)) + 1,
        ))
        rev, steer_rev, _, _ = corr.reverse.evaluate(np.linspace(
            0.0, corr.reverse.length, int(np.ceil(corr.reverse.length / .20)) + 1,
        ))
        poses = np.vstack((fwd, rev))
        check, _ = bundle.footprints._check_path(
            bundle.scene, None, poses, planner_cfg, bundle.plant_config, exact=True,
        )
        assert check.feasible and check.solid_clearance >= 1.15
        assert check.deck_clearance >= (2.50 if scene_id == "M3_P05_S03" else 6.0)
        assert np.max(np.abs(steer_fwd)) <= np.deg2rad(27.5)
        assert np.all(steer_rev == 0)
        assert np.max(np.abs(poses[:, 3])) <= np.deg2rad(49.)
        assert corr.forward._rate_bound(0., corr.forward.length) <= .22
        boxes = compute_corridor_safe_boxes(bundle.sdf, poses, bundle.footprints, bundle.plant_config, stage2_cfg)
        assert np.min(np.minimum(boxes.x_max - boxes.x_min, boxes.y_max - boxes.y_min)) >= .50
        assert np.linalg.norm(corr.goal[:2] - bundle.goal_pose[:2]) < .05
        assert abs(np.rad2deg(wrap_angle(corr.goal[2] - bundle.goal_pose[2]))) < .20
        assert abs(np.rad2deg(corr.goal[3])) < .25
        assert 0 < corr.turn_gate(bundle.x_gate) < corr.forward.length
        if corr.corridor_id == "starboard_south":
            assert 285.0 <= corr.arc_length_m <= 322.0


@pytest.mark.parametrize("scene_id", ("S3", *PRIMARY_REAL_DECK_SCENES))
@pytest.mark.parametrize("lang", ("en", "zh"))
def test_full_deck_station_endpoints(scene_id, lang):
    config = load_frozen_scenes()["scenes"][scene_id]
    overlays, start_label, goal_label = build_scene_station_overlays(scene_id, lang=lang)
    for role, label, word in (
        ("start", start_label, "起点" if lang == "zh" else "Start"),
        ("goal", goal_label, "终点" if lang == "zh" else "Goal"),
    ):
        sid = config[f"{role}_station_id"]
        station, = (overlay for overlay in overlays if overlay.role == role)
        assert station.station_id == sid
        assert station.label == label == f"{sid} {word}"
        assert not any(
            overlay.category == "parking_occupied" and overlay.station_id in {sid, f"{sid}_craft"}
            for overlay in overlays
        )


def test_m1_causal_planning_and_spatial_risk_ordering(real_deck_bundles):
    bundle = real_deck_bundles["M1_T03_P07"]
    planner = HomotopySTDPPlanner(
        bundle.scene, bundle.plant_config, bundle.footprints, build_planner_config(ROOT), sdf=bundle.sdf,
    )
    t0 = 120.
    history_times = t0 - .25 * np.arange(480)[::-1]
    sea = load_sea_states(ROOT)[5]
    seed = int(load_wave_test_seeds(ROOT)["sea_states"]["5"]["r2"])
    matched_x = np.arange(90., 167.)
    references = {}
    expected_side = {"port_north": 1, "starboard_south": -1}
    for corr in bundle.corridors:
        fwd = corr.forward.evaluate(np.linspace(0., corr.forward.length, 1601))[0]
        outbound_end = np.argmax(fwd[:, 0])
        westbound = fwd[outbound_end:]
        westbound = westbound[np.argsort(westbound[:, 0])]
        # Use the same westbound heading and cruise speed on each lane so
        # the spatial comparison isolates deck position from steering.
        cruise_y = np.interp(matched_x, westbound[:, 0], westbound[:, 1])
        centered_y = cruise_y.mean() - bundle.frame.map_origin[1]
        assert centered_y * expected_side[corr.corridor_id] > 0
        if corr.corridor_id == "starboard_south":
            straight_lane = cruise_y[matched_x >= 110.]
            assert np.all((straight_lane >= 25.5) & (straight_lane <= 26.8))
        poses = np.column_stack((matched_x, cruise_y, np.full_like(matched_x, np.pi), np.zeros_like(matched_x)))
        references[corr.corridor_id] = generalized_reference(poses, 1.5, 0., 0., 0., bundle.plant_config.geometry)

    selected = set()
    for chi, higher in ((45., "port_north"), (-45., "starboard_south")):
        wave = M_dir(sea, seed, np.deg2rad(chi))
        history = wave.sample_at(history_times)
        peaks = {}
        for cid, (q, qd, qdd) in references.items():
            loads = evaluate_inverse_dynamics_batch(
                q[:, None, :], qd[:, None, :], qdd[:, None, :], 0., bundle.plant_config,
                deck=history, frame=bundle.frame,
            )
            peaks[cid] = np.max(loads.rho_wheel)
        assert max(peaks, key=peaks.get) == higher, peaks
        risk = AdhesionRiskEvaluator(bundle.plant_config, bundle.frame, RiskMode.P_env, history, t_c=t0)
        result = planner.plan(bundle.corridors, risk, x_gate=bundle.x_gate, t0=t0)
        assert result.success, result.failure_reason
        selected.add(result.corridor_id)
    assert selected == set(expected_side)


def test_m1_p1_uses_calibration_matched_to_wave_heading(real_deck_bundles):
    bundle = real_deck_bundles["M1_T03_P07"]
    planner = HomotopySTDPPlanner(
        bundle.scene, bundle.plant_config, bundle.footprints, build_planner_config(ROOT), sdf=bundle.sdf,
    )
    sea = load_sea_states()[5]
    seed = int(load_wave_test_seeds()["sea_states"]["5"]["r3"])
    for chi in bundle.wave_headings_deg:
        heading = np.deg2rad(chi)
        predictors, horizons = run_experiments._fit_predictors_9d([5], chi_rad=heading, fast=True)
        replanner = ThreeCheckpointReplanner(planner, bundle.frame, RiskMode.P1, predictors[5], horizons[5])
        motion = M_dir(sea, seed, heading)
        for corridor in bundle.corridors:
            result = replanner.plan(corridor, motion, x_gate=bundle.x_gate, t0=120.)
            assert result.success, (chi, corridor.corridor_id, result.failure_reason)
            assert len(result.checkpoint_logs) == 3


@pytest.mark.parametrize(("mode", "n_a", "n_b"), (
    ("real_smoke", 15, 2), ("real_showcase", 27, 4), ("real_golden", 496, 64), ("full", 4960, 656),
))
def test_primary_statistical_preset_matrix(mode, n_a, n_b):
    config = load_frozen_scenes()
    assert config["version"] == "3.0"
    assert tuple(config["primary_real_deck_scenes"]) == PRIMARY_REAL_DECK_SCENES
    assert tuple(config["benchmark_scenes"]) == BENCHMARK_SCENES
    jobs = run_experiments._real_deck_jobs(mode, load_wave_test_seeds(), 1.0)
    assert len({job.trial_id for job in jobs}) == len(jobs) == n_a + n_b
    assert {job.scene_id for job in jobs} == set(PRIMARY_REAL_DECK_SCENES)
    track_a = [job for job in jobs if job.track == "Track_A"]
    track_b = [job for job in jobs if job.track == "Track_B"]
    assert (len(track_a), len(track_b)) == (n_a, n_b)
    assert {job.chi_deg for job in track_a if job.scene_id == PRIMARY_REAL_DECK_SCENES[0]} == {45., -45.}
    assert {job.chi_deg for job in track_b} == {45.}
    assert all(job.replicate_id == "r3" and job.mu == .60 for job in track_b if job.snapshot_source == "P1")


def test_heading_batches_restore_trial_order_and_publish_shared_outputs(monkeypatch, tmp_path):
    sid = "M1_T03_P07"
    jobs = [job for job in run_experiments._real_deck_jobs("real_smoke", load_wave_test_seeds(), 1.)
            if job.scene_id == sid]
    headings = []

    def fit(sea_states, *, chi_rad, fast):
        assert sea_states == [5] and fast
        heading = round(np.rad2deg(chi_rad))
        headings.append(heading)
        return {5: heading}, {5: 8.}

    def run(bundles, batch, *, output_dir, predictor, H_d, controllers, save_traces):
        assert list(bundles) == [sid] and H_d == {5: 8.}
        assert predictor == {5: batch[0].chi_deg} and save_traces
        assert all(job.chi_deg == batch[0].chi_deg for job in batch)
        traces = output_dir / "traces"
        traces.mkdir(parents=True)
        (output_dir / "environment_metadata.json").write_text('{"n_workers": 1}', encoding="utf-8")
        trial_ids = [
            trial_id for job in batch
            for trial_id in ([f"{job.trial_id}__{mode}" for mode in controllers]
                             if job.track == "Track_B" else [job.trial_id])
        ]
        for trial_id in trial_ids:
            (traces / f"trial-{trial_id}.npz").touch()
        return pd.DataFrame({"trial_id": trial_ids, "chi_deg": batch[0].chi_deg})

    monkeypatch.setattr(run_experiments, "_fit_predictors_9d", fit)
    monkeypatch.setattr(run_experiments, "run_experiment_batch", run)
    out = tmp_path / "batch"
    table = run_experiments._run_real_deck_batches(
        {sid: object()}, jobs, out, fast=True, controllers=("C0_mean", "C1"), save_traces=True,
    )
    assert headings == [45, -45]
    assert table.trial_id.tolist() == [job.trial_id for job in jobs[:-1]] + [
        f"{jobs[-1].trial_id}__C0_mean", f"{jobs[-1].trial_id}__C1",
    ]
    pd.testing.assert_frame_equal(pd.read_csv(out / "trials_summary.csv"), table)
    assert set(path.stem for path in (out / "traces").glob("*.npz")) == {
        f"trial-{trial_id}" for trial_id in table.trial_id
    }
    metadata = json.loads((out / "environment_metadata.json").read_text(encoding="utf-8"))
    assert metadata["n_workers"] == 1 and metadata["wall_time_s"] > 0.
    assert list(tmp_path.iterdir()) == [out]
