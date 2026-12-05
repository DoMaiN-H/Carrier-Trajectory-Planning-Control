"""Standalone simulation, configuration bindings, and publication outputs."""

from dataclasses import asdict, replace
import io
from itertools import combinations
import json
import os
import pickle
import subprocess
import sys
from types import SimpleNamespace

import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import shapely
from shapely.geometry import box

from cts_sim import scenario_binding as binding
from cts_sim.config import ROOT, load_json, load_sea_states, load_wave_protocol
from cts_sim.control import ControllerMode, ImplicitRadauNMPC, NMPCConfig
from cts_sim.control.nmpc import _HorizonSolver
from cts_sim.dynamics._terms import wheel_contacts
from cts_sim.dynamics.kinematics import delta_limit, independent_to_generalized, reconstruct_pose, wrap_angle
from cts_sim.environment.geometry import Scene
from cts_sim.environment.wave_deck import M_dir, M_uni
from cts_sim.experiments import finalize_figures, plot_tracking_control_response
from cts_sim.experiments import runner
from cts_sim.experiments.plotting import LABELS, StationOverlay, _plot_pareto, plot_path_planning_results
from cts_sim.planning import AdhesionRiskEvaluator, PlanResult, PlanTrajectory, SpatialRiskCache, VehicleFootprints
from cts_sim.planning import corridor_synth
from cts_sim.planning.corridor_synth import _conservative_clearances
from scripts import generate_figures, run_mission_suite, run_simulation


FIGURES = ("fig1_path_planning", "fig2_trajectory_tracking", "fig3_control_response")


def _visible_text(artists):
    return [artist for artist in artists if artist.get_visible() and artist.get_text().strip()]


def _axis_text(axis):
    if not axis.axes.axison or not axis.get_visible():
        return []
    low, high = sorted(axis.get_view_interval())
    ticks = (*axis.get_major_ticks(), *axis.get_minor_ticks())
    labels = [label for tick in ticks if low <= tick.get_loc() <= high
              for label in (tick.label1, tick.label2)]
    return _visible_text([axis.label, axis.get_offset_text(), *labels])


def _panel_headings(ax):
    headings = _visible_text((ax._left_title, ax.title, ax._right_title))
    legend = ax.get_legend()
    if legend is not None and legend.get_visible():
        headings.append(legend)
    return headings


def _assert_inside_canvas(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    artists = [*_visible_text(fig.texts), *(legend for legend in fig.legends if legend.get_visible())]
    for ax in fig.axes:
        if ax.get_visible():
            artists.extend((*_axis_text(ax.xaxis), *_axis_text(ax.yaxis), *_panel_headings(ax)))
    for artist in artists:
        bbox = artist.get_window_extent(renderer)
        label = artist.get_text() if hasattr(artist, "get_text") else type(artist).__name__
        assert 0 <= bbox.x0 <= bbox.x1 <= width and 0 <= bbox.y0 <= bbox.y1 <= height, (label, bbox, fig.bbox)
    return renderer


def _assert_response_spacing(fig, renderer):
    panels = fig.axes[1:7]
    for upper, lower in zip(panels, panels[2:]):
        x_labels = [text.get_window_extent(renderer) for text in _axis_text(upper.xaxis)]
        # Include visible tick marks on the shared axes where labels are hidden.
        low, high = sorted(upper.get_xlim())
        x_labels.extend(tick.tick1line.get_window_extent(renderer) for tick in upper.xaxis.get_major_ticks()
                        if low <= tick.get_loc() <= high and tick.tick1line.get_visible())
        headings = [artist.get_window_extent(renderer) for artist in _panel_headings(lower)]
        if x_labels:
            gap = Bbox.union(x_labels).y0 - Bbox.union(headings).y1
            assert gap >= 4 * fig.dpi / 72, (lower.get_title(loc="left"), gap)
    for ax in panels:
        title = ax._left_title.get_window_extent(renderer)
        legend = ax.get_legend()
        if legend is not None:
            assert title.y0 - legend.get_window_extent(renderer).y1 >= 2 * fig.dpi / 72

    velocity, loads = panels[2:4]
    beta = fig.axes[-2]
    right_text = [artist.get_window_extent(renderer) for artist in _axis_text(beta.yaxis)]
    left_text = [artist.get_window_extent(renderer) for artist in _axis_text(loads.yaxis)]
    right_edge = max(velocity.bbox.x1, Bbox.union(right_text).x1)
    assert Bbox.union(left_text).x0 - right_edge >= 4 * fig.dpi / 72
    yaw_label = fig.axes[-1].yaxis.label.get_window_extent(renderer)
    assert fig.bbox.x1 - yaw_label.x1 >= 4 * fig.dpi / 72


def test_protocol_uses_configuration_and_generators_honor_overrides(tmp_path):
    path = ROOT / "configs/wave_test_seeds.json"
    doc = load_json(path)
    defaults = doc["synthesis_protocol"]
    protocol = load_wave_protocol()
    assert protocol.uni.period_s == defaults["legacy_compatible_prefix_s"]
    assert protocol.dir.period_s == defaults["duration_s"]
    assert protocol.uni.dt_s == protocol.dir.dt_s == defaults["dt_s"]
    assert protocol.causal_history_window_s == defaults["causal_history_window_s"]
    uni = defaults["legacy_unidirectional_transfer_M_uni"]
    direction = defaults["directional_wave_slope_transfer_M_dir"]
    assert protocol.uni.heave_K == uni["heave"]["K"]
    assert protocol.uni.roll_tau_s == uni["roll"]["tau_s"]
    assert protocol.uni.pitch_K_deg_per_m == uni["pitch"]["K_deg_per_m"]
    assert protocol.dir.directional_spread_std_deg == direction["directional_spread_std_deg"]
    assert protocol.dir.chi_primary_deg == direction["chi_primary_deg"]
    assert protocol.dir.model_type == direction["model_type"] == "carrier_rao"
    for key in ("ship_speed_m_s", "gravity_m_s2", "seawater_density_kg_m3"):
        assert getattr(protocol.dir, key) == direction[key]
    for key in ("vessel_hull", "heave", "pitch", "roll"):
        assert asdict(getattr(protocol.dir, key)) == direction[key]
    defaults["legacy_compatible_prefix_s"] = 60.
    defaults["duration_s"] = 90.
    uni["heave"]["K"] = 0.
    direction["roll"]["gain_phi"] = 0.
    override = tmp_path / "wave_protocol_override.json"
    override.write_text(json.dumps(doc), encoding="utf-8")
    custom = load_wave_protocol(path=override)
    sea = load_sea_states()[5]
    unidirectional = M_uni(sea, 123, protocol=custom.uni)
    directional = M_dir(sea, 123, np.pi / 4, protocol=custom.dir)
    assert unidirectional.period == 60.
    assert directional.period == 90.
    assert np.all(unidirectional.sample_at([1., 2.])[:, 0] == 0.)
    assert np.all(directional.sample_at([1., 2.])[:, [1, 4, 7]] == 0.)
    assert np.any(directional.sample_at([1., 2.])[:, 0] != 0.)


def test_directional_protocol_rejects_invalid_physical_parameters():
    protocol = load_wave_protocol().dir
    for override in (
        {"model_type": "unknown"}, {"period_s": 0.0}, {"ship_speed_m_s": -1.0},
        {"vessel_hull": replace(protocol.vessel_hull, displacement_t=0.0)},
        {"heave": replace(protocol.heave, xi_z=0.0)}, {"roll_omega_r_rad_s": 0.0},
    ):
        with pytest.raises(ValueError):
            replace(protocol, **override)


@pytest.mark.parametrize(("errors_deg", "flags", "unstable"), [
    ([0.0, 0.4, -0.6, 0.8, -0.2, 0.0], ("LATERAL_SWAY",), False),
    ([0.0, 3.0, -4.0, 5.5, 0.0, 0.0], (), True),
    ([0.0] * 6, ("JACKKNIFE",), True),
], ids=["intentional-s-bend", "diverging-error", "jackknife-at-zero-error"])
def test_track_classifies_closed_loop_instability(monkeypatch, errors_deg, flags, unstable):
    zeros = np.zeros(6)
    beta = np.deg2rad([0., -40., 2., -39., 40., 0.])
    beta_ref = beta - np.deg2rad(errors_deg)
    result = SimpleNamespace(
        e_beta_rad=beta - beta_ref, plant_flags=((), flags, (), (), (), ()),
        min_solid_clearance_m=1.0, min_deck_edge_margin_m=1.0, offload_events=0,
        collided=False, deck_violated=False, hold_failed=False, solver_failures=0,
        terminal_e_p_m=0.005, terminal_e_psi_deg=0.0, terminal_passed=True, failure_category=None,
        error_norm=zeros, e_perp_m=zeros, e_parallel_m=zeros, e_psi_rad=zeros,
        xi_norm=zeros, eta_norm=zeros, solve_time_s=zeros,
    )
    monkeypatch.setattr(runner, "run_closed_loop_tracking", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "_MeasuredPlant", lambda *_: SimpleNamespace(adhesion=[(0., 0.1)]))
    spec = runner.TrialSpec("test", "test", "S1", "test", "P_flat", "C0_mean", 5,
                            "r3", 123, 45., 120., .6, 1.)
    record = runner._trial_record(spec)
    stage = SimpleNamespace(plant=None, model=SimpleNamespace(frame=None), scene=None, footprints=None)
    snapshot = SimpleNamespace(t=np.arange(6.), phase=np.full(6, "forward"))
    returned = runner._track(
        record, stage, SimpleNamespace(checkpoint_logs=[]), snapshot, None,
        nmpc_config=None, ckin_config=None, predictor=None, H_d=6., history_dt=.25, history_window_s=120.,
    )
    assert returned is result
    assert record.terminal_passed
    assert record.instability_flag is unstable
    assert record.failure_category == ("INSTABILITY" if unstable else None)
    assert record.tracking_success is (not unstable)


def test_predictor_corridor_and_plant_config_bindings(monkeypatch):
    params = binding.load_frozen_params()
    pred = params["predictor"]
    split = load_json(ROOT / "configs/wave_test_seeds.json")["split_policy"]
    config = binding.build_predictor_config()
    for key in ("dt_sample_s", "history_window_s", "max_horizon_steps", "hd_skill_ratio",
                "causal_envelope_quantile", "validation_stride", "fast_validation_stride",
                "kelm_max_samples", "fast_kelm_max_samples"):
        assert getattr(config, key) == pred[key]
    for key in ("var_lag_candidates", "ridge_alpha_candidates", "fast_var_lag_candidates",
                "fast_ridge_alpha_candidates", "valid_horizon_range_s"):
        assert getattr(config, key) == tuple(pred[key])
    assert config.kelm_C_candidates == tuple(pred["kelm_benchmark"]["C_candidates"])
    assert config.kelm_gamma_candidates == tuple(pred["kelm_benchmark"]["gamma_candidates"])
    assert config.train_replicate == split["train_dev"][0]
    assert config.val_replicate == split["validation_tuning"][0]
    corridors = binding.load_frozen_corridors()
    assert corridors == load_json(ROOT / "configs/corridors_frozen.json")
    scene_ids = set(binding.load_frozen_scenes()["scenes"])
    assert len(scene_ids) == 7
    assert {name for name, rows in corridors.items() if isinstance(rows, list) and rows} == scene_ids

    plant = binding.build_m0_plant_config()
    bundle = binding.build_scenario_bundle("S1", build_sdf=False, plant_config=plant)
    spec = runner.TrialSpec("test", "test", "S1", "test", "P_flat", "C0_mean", 5, "r3", 123, 45., 120., .6, 1.,
                            overrides={"dt": .005})
    assert runner._trial_plant(bundle, spec)[0].dt == .005
    assert runner._trial_plant(replace(bundle, plant_config=plant.with_overrides(dt=.005)),
                               replace(spec, overrides={}))[0].dt == .005

    tractor = params["vehicle_sets"]["M0"]["tractor"]
    tractor["M1_off_axle_m"] = .37
    rectangle = dict(x_min=-1., x_max=5., y_min=-1., y_max=2.)
    tractor["outline_rect_m"]["bounds_about_hitch_H_m"] = rectangle
    monkeypatch.setattr(binding, "load_frozen_params", lambda *args, **kwargs: params)
    overridden = binding.build_m0_plant_config()
    assert overridden.geometry.c_h == pytest.approx(tractor["c_H_m"] - .37)
    discs = binding.build_m0_footprints(plant=overridden).tractor_discs
    assert len(discs) == 2
    np.testing.assert_allclose([(d.x, d.y, d.radius) for d in discs],
                               [(0.5, 0.5, np.hypot(1.5, 1.5)), (3.5, 0.5, np.hypot(1.5, 1.5))])


def test_resolve_deck_pose_and_frozen_priority():
    plant = binding.build_m0_plant_config()
    start = binding.resolve_deck_pose("T03", plant, role="start")
    goal = binding.resolve_deck_pose("p07", plant, role="goal")
    assert (start.station_id, goal.station_id) == ("T03", "P07")
    assert start.p_E == pytest.approx((201.5, 25.))
    assert goal.p_E == pytest.approx((55., 64.))
    assert start.label_zh == "T03 起点"
    assert goal.label_en == "P07 Goal"
    spec = {"x": 110., "y": 30., "psi_deg": -25., "beta_deg": 5.}
    pose = binding.resolve_deck_pose(spec, plant)
    for equivalent in ("110,30,-25,5", "E:110,30,-25,5", json.dumps(spec),
                       f"M:{pose.pose_M[0]},{pose.pose_M[1]},-25,5",
                       dict(x=pose.pose_M[0], y=pose.pose_M[1], psi_rad=pose.pose_M[2], beta_deg=5., frame="M")):
        other = binding.resolve_deck_pose(equivalent, plant)
        assert other.p_E == pytest.approx((110., 30.))
        np.testing.assert_allclose(other.pose_M, pose.pose_M)
        assert other.station_id is None
    np.testing.assert_allclose(binding.resolve_deck_pose("110,30,-25", plant).pose_M[:3], pose.pose_M[:3])
    frozen = binding.build_custom_deck_bundle("T03", "p07", wave_heading_deg=-45.)
    assert frozen.scene_id == "M1_T03_P07" and len(frozen.corridors) == 2
    assert frozen.wave_headings_deg == (-45.,)
    forced = binding.build_custom_deck_bundle("unknown", "unknown", scene_preset="S1")
    assert forced.scene_id == "S1"


@pytest.mark.parametrize("invalid", ["Z98", "N:1,2,3", "1,2", "{", {"x": 1, "y": 1},
                                     {"x": 50, "y": 20, "psi_deg": float("nan")}])
def test_invalid_pose_spec(invalid):
    with pytest.raises(ValueError, match=r"[Pp]ose|station"):
        binding.resolve_deck_pose(invalid, binding.build_m0_plant_config())


def test_custom_pose_rejects_collision_and_resolves_active_occupancy():
    with pytest.raises(ValueError, match="Start pose.*solid"):
        binding.build_custom_deck_bundle("M:65,8,0", "E:120,30,0")
    with pytest.raises(ValueError, match="Goal pose.*deck edge"):
        binding.build_custom_deck_bundle("E:120,30,0", "M:140,0,0")
    with pytest.raises(ValueError, match="Goal pose.*solid"):
        binding.build_custom_deck_bundle("E:120,30,0", "E:67,64,-90", occupied_stations=("p08",))
    overlays, start, goal = binding.build_custom_station_overlays("T04", "E:67,64,-90", lang="en")
    stations = {item.station_id: item for item in overlays}
    assert stations["P08"].category == "parking_empty" and stations["P08"].role is None
    assert stations["T04"].role == "start" and not any(item.role == "goal" for item in overlays)
    assert (start, goal) == ("T04 Start", "Goal (67, 64)")


def _assert_corridors(bundle):
    cfg = binding.build_planner_config()
    assert cfg.d_safe == cfg.d_edge == .80
    model = bundle.plant_config.geometry
    footprints = bundle.footprints
    for corridor in bundle.corridors:
        assert 0 < corridor.turn_gate(bundle.x_gate) < corridor.forward.length
        assert corridor.forward.steering(corridor.forward.length) == corridor.reverse.steering(0.) == 0.
        assert corridor.forward._rate_bound(0., corridor.forward.length) <= .28
        states = []
        for leg, bound in ((corridor.forward, cfg.delta_fwd_max),
                           (corridor.reverse, cfg.delta_rev_factor * delta_limit(model))):
            poses, steer, _, _ = leg.evaluate(np.linspace(0., leg.length, int(np.ceil(leg.length / .25)) + 1))
            assert np.max(np.abs(steer)) <= bound
            assert np.max(np.abs(poses[:, 3])) <= cfg.beta_max
            states.append(poses)
        states = np.concatenate(states)
        exact = footprints.check_path(bundle.scene, None, states, config=cfg, exact=True)
        assert exact.feasible
        points = reconstruct_pose(states, model)
        centers = np.concatenate((footprints.disc_coords(footprints.trailer_discs, points.p_M, states[:, 2]),
                                  footprints.disc_coords(footprints.tractor_discs, points.p_H, points.psi_T)), axis=1)
        radii = [disc.radius for disc in (*footprints.trailer_discs, *footprints.tractor_discs)]
        assert (bundle.sdf.lookup(centers, conservative=True) >= np.array(radii) + .8).all()
        q, _ = independent_to_generalized(np.column_stack((states, np.zeros_like(states))), model)
        wheels, hitch = wheel_contacts(q, bundle.plant_config)
        contacts = np.column_stack((wheels.reshape(len(states), 6, 2), hitch[:, None]))
        assert (bundle.sdf.lookup(contacts, layer="edge", conservative=True) >= .8).all()
        endpoints = reconstruct_pose(np.stack((bundle.goal_pose, corridor.goal)), model).p_E
        assert np.linalg.norm(endpoints[0] - endpoints[1]) <= .15
        assert abs(wrap_angle(corridor.goal[2] - bundle.goal_pose[2])) <= np.deg2rad(.5)
        assert abs(wrap_angle(corridor.goal[3] - bundle.goal_pose[3])) <= np.deg2rad(2.)


@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_explicit_route_end_to_end_and_three_figures(tmp_path, monkeypatch):
    unsaved = tmp_path / "unsaved"
    run = run_simulation.run_from_args([
        "--start", "E:110,30,0", "--goal", "E:130,30,0", "--occupied", "--planner", "P_flat",
        "--compare-planners", "P0", "--controllers", "C0_mean", "--lang", "zh",
        "--no-save-figures", "--no-show", "--output-dir", str(unsaved),
    ])
    assert run["bundle"].scene_id.startswith("CUSTOM_")
    _assert_corridors(run["bundle"])
    restored = pickle.loads(pickle.dumps(run["bundle"]))
    assert restored.scene_id == run["bundle"].scene_id and restored.x_gate == run["bundle"].x_gate
    assert run["plan"].success and run["snapshot"].success
    assert run["plans"]["P0"].success
    record, tracking = run["results"]["C0_mean"]
    assert tracking.snapshot_id == run["snapshot"].snapshot_id
    assert record.tracking_success and record.terminal_passed
    assert record.min_solid_clearance_m >= .80 and record.min_deck_edge_margin_m >= .80
    figures = run["figures"]
    assert tuple(figures) == FIGURES
    for name, figure in figures.items():
        renderer = _assert_inside_canvas(figure)
        if name == "fig3_control_response":
            assert len(figure.axes) == 9
            _assert_response_spacing(figure, renderer)
    empty = {name: [] for name in FIGURES}
    assert run["saved_paths"] == empty and not unsaved.exists()
    assert finalize_figures(figures, save=False, output_dir=unsaved, show=False) == empty
    assert not unsaved.exists()
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    ask = tmp_path / "ask_nontty"
    assert finalize_figures(figures, save="ask", output_dir=ask, show=False) == empty
    assert not ask.exists()
    saved = finalize_figures(figures, save=True, output_dir=tmp_path / "saved",
                             show=False, formats=("png",), dpi=150)
    assert tuple(saved) == FIGURES
    for name, paths in saved.items():
        assert len(paths) == 1 and paths[0].name == f"{name}.png"
        with Image.open(paths[0]) as image:
            assert image.width > 500 and image.height > 300
            image.verify()


@pytest.mark.parametrize(("modes", "lang"), [
    (("C1",), "zh"),
    (("C0_mean", "C1", "C_oracle"), "zh"),
    (tuple(mode.value for mode in ControllerMode), "en"),
])
@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_response_layout_and_twin_signals(modes, lang, tmp_path):
    """Render a signal range that produces negative heading ticks on the right edge."""
    t = np.linspace(120., 168., 161)
    phase = np.select([t < 145., t < 151.], ["forward", "hold"], default="reverse")
    time = t - t[0]
    x8_ref = np.zeros((len(t), 8))
    x8_ref[:, 4] = np.select([phase == "forward", phase == "reverse"], [1.25, -.70])
    u_ref = np.column_stack((3500 * x8_ref[:, 4], .15 * np.sin(time / 4)))
    results = {}
    for index, mode in enumerate(modes):
        wave = time / 5 + .35 * index
        x8 = x8_ref.copy()
        x8[:, 3] = np.deg2rad(17 * np.sin(wave))
        x8[:, 4] += .07 * np.sin(wave)
        results[mode] = SimpleNamespace(
            mode=ControllerMode(mode), t=t, phase=phase, x8_actual=x8, x8_ref=x8_ref,
            u_cmd=u_ref + np.column_stack((800 * np.sin(wave), .03 * np.cos(wave))), u_ref=u_ref,
            e_perp_m=.12 * np.cos(wave), e_psi_rad=np.deg2rad(.061 * np.sin(wave)),
            wheel_loads_6=np.array([12., 13., 24., 25., 64., 65.]) * 1000 + 2500 * np.sin(wave[:, None]),
            rho_wheel_max=.65 + .20 * np.sin(wave),
        )
    tracking = results["C1"] if len(modes) == 1 else results
    fig = plot_tracking_control_response(tracking, lang=lang)
    fig.set_dpi(150)
    renderer = _assert_inside_canvas(fig)
    _assert_response_spacing(fig, renderer)
    velocity, errors = fig.axes[3], fig.axes[6]
    beta, yaw = fig.axes[-2:]
    assert any(label.get_text().startswith(("-", "−")) for label in _axis_text(yaw.yaxis))
    assert [line.get_linestyle() for line in velocity.lines] == ["--"] + ["-"] * len(modes)
    assert [line.get_linestyle() for line in errors.lines] == [":"] + ["-"] * len(modes)
    for ax in (beta, yaw):
        assert [line.get_linestyle() for line in ax.lines] == ["-."] * len(modes)
    assert [text.get_text() for text in velocity.get_legend().get_texts()] == ["$v$", r"$v_{\mathrm{ref}}$", r"$\beta$"]
    assert [text.get_text() for text in errors.get_legend().get_texts()] == [r"$e_\perp$", r"$e_\psi$"]
    [path] = finalize_figures({"fig3_control_response": fig}, save=True, show=False,
                              output_dir=tmp_path, formats=("png",), dpi=150)["fig3_control_response"]
    with Image.open(path) as image:
        assert image.size == fig.canvas.get_width_height()
        image.verify()


def test_shared_snapshot_controller_order_and_aliases(monkeypatch):
    snapshot, motion, plan = object(), object(), object()
    calls = []

    def prepare(bundle, spec, record, **options):
        calls.append(("prepare", spec.planner_mode))
        record.stage2_success = True
        return plan, snapshot, object(), motion

    def track(record, stage, got_plan, got_snapshot, got_motion, **options):
        assert (got_plan, got_snapshot, got_motion) == (plan, snapshot, motion)
        calls.append(("track", record.controller_mode))
        return record.controller_mode

    monkeypatch.setattr(runner, "_plan_and_refine", prepare)
    monkeypatch.setattr(runner, "_track", track)
    spec = runner.TrialSpec("test", "test", "S1", "test", "P0", "C0_mean", 5, "r3", 123, 45., 120., .6, 1.)
    options = dict(planner_config=None, stage2_config=None, nmpc_config=None, ckin_config=None, predictor=None, H_d=0.)
    got_plan, got_snapshot, results = runner.run_multi_controller_trial(None, spec, ("C_ora", "C0_mean"), **options)
    assert (got_plan, got_snapshot) == (plan, snapshot)
    assert tuple(results) == ("C_oracle", "C0_mean")
    assert calls == [("prepare", "P0"), ("track", "C_oracle"), ("track", "C0_mean")]
    with pytest.raises(ValueError, match="distinct"):
        runner.run_multi_controller_trial(None, spec, ("C_ora", "C_oracle"), **options)


@pytest.mark.parametrize(("phase", "prior_phase", "speed", "bound"), [
    ("reverse", "forward", .08, .13),
    ("forward", "forward", -.001, -.10),
])
def test_nmpc_zero_crossing_bounds_and_cold_start_fallback(phase, prior_phase, speed, bound):
    cfg = NMPCConfig(N_steps=3)
    snapshot = SimpleNamespace(
        t=np.arange(5) * cfg.Ts, phase=(prior_phase, phase, phase, phase),
        x8=np.zeros((5, 8)), u=np.tile([100., .01], (4, 1)), radau_x8=None,
    )
    controller = object.__new__(ImplicitRadauNMPC)
    controller.config = cfg
    controller.snapshot = snapshot
    controller._warm = controller._multipliers = controller._last_k = None
    controller.horizon = lambda _: 3
    controller._terminal_weight = lambda _: np.eye(10)
    controller._box_bounds = lambda *_: (-np.ones((6, 2)), np.ones((6, 2)))

    def decision_bounds(direction):
        low, high = np.full((3, 24), -np.inf), np.full((3, 24), np.inf)
        (low if direction > 0 else high)[:, [4, 12]] = 0.
        return low, high

    def failed_solve(**kwargs):
        key = "ubx" if phase == "reverse" else "lbx"
        limits = kwargs[key].reshape(3, -1)[:, [4, 12]]
        np.testing.assert_allclose(limits, [[bound] * 2, [np.sign(bound) * .10] * 2, [0.] * 2])
        raise RuntimeError("Forced solver failure")

    def rollout(x, inputs, preview, dt):
        np.testing.assert_array_equal(inputs, snapshot.u[1:])
        candidate = np.zeros((3, 24))
        candidate[0, [4, 12]] = speed
        candidate[:, 16:18] = inputs / (cfg.F_d_max, cfg.delta_max)
        return candidate

    layout = SimpleNamespace(
        decision_bounds=decision_bounds, constraint_bounds=lambda *_: (np.zeros(1), np.zeros(1)),
        input_scale=np.array([cfg.F_d_max, cfg.delta_max]), slack_scale=1.,
    )
    solver = SimpleNamespace(layout=layout, solve=failed_solve, evaluate=lambda *_: (0., [0.]),
                             admissible=_HorizonSolver.admissible)
    controller._solver_for = lambda _: solver
    controller._rollout = rollout
    x = snapshot.x8[1].copy()
    x[4] = speed
    preview = np.zeros((6, 9))
    step = controller.command(x, 1, snapshot.u[0], preview)
    assert step.used_fallback and not step.solver_failed
    np.testing.assert_allclose(step.u, snapshot.u[1])

    controller._warm = controller._last_k = None
    solver.evaluate = lambda *_: (0., [1.])
    drift = -.36
    model_config = SimpleNamespace(tractor=SimpleNamespace(mass=1200.), trailer=SimpleNamespace(mass=1800.))
    controller.model = SimpleNamespace(config=model_config, rhs_fn=lambda *_: ([0.] * 4 + [drift],),
                                       solve_stages=lambda *_: np.tile(x, 2))
    step = controller.command(x, 1, snapshot.u[0], preview)
    assert step.solver_failed and not step.used_fallback
    assert step.u[0] == pytest.approx(-3000. * drift - cfg.hold_brake_gain * speed)


@pytest.mark.parametrize(("expand", "mehrotra"), [(True, False), (False, True)])
def test_nmpc_expansion_options_reach_ipopt(monkeypatch, expand, mehrotra):
    config = binding.build_nmpc_config(ipopt_expand=expand, ipopt_mehrotra=mehrotra)
    x, u, deck = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("deck", 9)
    slack = ca.SX.sym("slack", 6)
    node = ca.Function("test_node", [x, u, deck, slack], [x * 0, ca.SX.zeros(5, 1), x[:2]])
    footprints = SimpleNamespace(trailer_discs=(), tractor_discs=(None,), use_two_layer_deck_boundary=False)
    model = SimpleNamespace(config=SimpleNamespace(beta_limit=config.beta_max), _node_function=lambda *_: node)

    def capture(_name, _plugin, _problem, options):
        assert options["expand"] is expand
        assert options.get("ipopt.mehrotra_algorithm") == ("yes" if mehrotra else None)
        return object()

    monkeypatch.setattr(ca, "nlpsol", capture)
    _HorizonSolver(model, footprints, config, 2)


def test_representative_snapshot_prefers_all_healthy_nmpc_rows():
    rows = pd.DataFrame([
        ("preferred", 5, "C_kin", True, 0),
        ("preferred", 5, "C0_mean", False, 0),
        ("preferred", 5, "C1", True, 1),
        ("healthy", 4, "C_kin", False, 0),
        ("healthy", 4, "C0_mean", "True", "0"),
        ("healthy", 4, "C1", True, 0),
        ("healthy_fallback", 6, "C1", True, 0),
        ("kinematic_only", 5, "C_kin", True, 0),
    ], columns=["snapshot_id", "sea_state", "controller_mode", "tracking_success", "solver_failures"])
    preferred = generate_figures._representative_snapshot(rows, {"sea_state": 4})
    assert preferred["snapshot_id"].unique().tolist() == ["healthy"]
    assert set(preferred["controller_mode"]) == {"C_kin", "C0_mean", "C1"}
    assert generate_figures._representative_snapshot(rows, {"sea_state": 5})["snapshot_id"].iat[0] == "healthy_fallback"
    failed = rows.loc[rows["snapshot_id"].eq("preferred")]
    assert generate_figures._representative_snapshot(failed, {"sea_state": 5}).equals(failed)


def test_equal_pareto_times_use_plain_seconds():
    fig, ax = plt.subplots()
    _plot_pareto(ax, pd.DataFrame({"total_time_s": [154.1, 154.1 + 1e-10],
                                  "peak_rho_crit_window": [.8, .6]}), LABELS["en"])
    fig.canvas.draw()
    half = .015 * 154.1
    assert ax.get_xlim() == pytest.approx((154.1 - half, 154.1 + half))
    assert ax.xaxis.get_offset_text().get_text() == ""
    assert all("e" not in label.get_text() and float(label.get_text()) > 100 for label in ax.get_xticklabels())
    plt.close(fig)


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_dense_planning_panels_keep_station_labels_and_show_peak_risk(lang):
    scene = Scene(box(0., 0., 220., 75.), box(190., 50., 200., 55.))
    footprints = VehicleFootprints(box(-1., -.9, 2., .9), box(-1., -.8, 2., .8))
    plan = PlanTrajectory(
        np.arange(3.), np.array([24., 90., 147.]), np.full(3, 25.),
        *(np.zeros(3) for _ in range(4)), *(np.empty((3, 0)) for _ in range(3)),
        np.zeros(3), np.zeros(3),
    )
    methods = {
        "P_flat": PlanResult(True, plan, peak_rho_tilde=.79),
        "P_env": PlanResult(True, plan, peak_rho_tilde=.68),
        "P1": PlanResult(True, plan, peak_rho_tilde=.43),
    }
    stations = tuple(
        StationOverlay(f"{prefix}{i + 1:02d}", category, box(x - 5, y - 5, x + 5, y + 5), (x, y))
        for prefix, category, y, count in (("P", "parking_empty", 53., 16), ("S", "support", 18., 8))
        for i, x in enumerate(18. + 12. * np.arange(count))
    )
    fig = plot_path_planning_results(
        scene, footprints, binding.build_m0_plant_config(), {45.: methods, -45.: methods},
        lang=lang, station_overlays=stations, show_key_silhouettes=False,
    )
    renderer = _assert_inside_canvas(fig)
    for deck, summary in (fig.axes[1:3], fig.axes[3:5]):
        assert {text.get_text() for text in deck.texts} == {station.station_id for station in stations}
        assert all(text.get_fontsize() == pytest.approx(4.2) for text in deck.texts)
        assert all(text.get_position()[1] < 18. for text in deck.texts if text.get_text().startswith("S"))
        bounds = [text.get_window_extent(renderer) for text in deck.texts]
        assert not any(a.overlaps(b) for a, b in combinations(bounds, 2))
        table = summary.tables[0]
        assert table[0, 6].get_text().get_text() == LABELS[lang]["plan_rho"]
        assert [table[i, 6].get_text().get_text() for i in (1, 2, 3)] == ["0.79", "0.68", "0.43"]
        for cell in table.get_celld().values():
            text = cell.get_text().get_window_extent(renderer)
            area = cell.get_window_extent(renderer)
            assert area.x0 <= text.x0 <= text.x1 <= area.x1
            assert area.y0 <= text.y0 <= text.y1 <= area.y1
    plt.close(fig)


@pytest.mark.parametrize(("start", "goal", "save"), [("T03", "P07", False), ("T04", "P08", True)])
def test_standalone_cli(tmp_path, start, goal, save):
    output = tmp_path / "output"
    command = [
        sys.executable, "-W", "error:Glyph", str(ROOT / "scripts/run_simulation.py"),
        "--start", start, "--goal", goal, "--planner", "P_flat", "--controllers", "C0_mean",
        "--save-figures" if save else "--no-save-figures", "--no-show",
        "--formats", "png", "--dpi", "150", "--output-dir", str(output),
    ]
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    row = next(line.split() for line in result.stdout.splitlines() if line.startswith("C0_mean"))
    assert row[1:4] == ["OK", "OK", "OK"]
    assert float(row[6]) >= .80 and float(row[7]) >= .80 and row[8] == "Pass"
    if save:
        assert f"CUSTOM_{start}_{goal}" in result.stdout
        assert sorted(path.stem for path in output.iterdir()) == sorted(FIGURES)
        for name in FIGURES:
            with Image.open(output / f"{name}.png") as image:
                assert image.format == "PNG"
                image.verify()
    else:
        assert "M1_T03_P07" in result.stdout
        assert not output.exists()


MISSION_SUITE = load_json(ROOT / "configs/mission_suite.json")
PARKING_BAYS = {f"P{index:02d}" for index in range(1, 17)}


def test_mission_suite_config_and_heading_jobs():
    assert MISSION_SUITE["version"] == "1.0"
    assert binding.load_frozen_scenes()["default_occupied_stations"] == sorted(PARKING_BAYS)
    args, missions, seeds = run_mission_suite._parse_args([])
    assert [(m["id"], m["start"], m["goal"]) for m in missions] == [
        ("R1_T03_P07", "T03", "P07"),
        ("R2_P07_T04", "P07", "T04"),
        ("R3_P05_S03", "P05", "S03"),
        ("R4_S03_T04", "S03", "T04"),
        ("R5_P02_T02", "P02", "T02"),
        ("R6_T04_S04", "T04", "S04"),
        ("R7_P01_S02", "P01", "S02"),
        ("R8_P09_S05", "P09", "S05"),
        ("R9_P13_S08", "P13", "S08"),
        ("R10_P15_S06", "P15", "S06"),
    ]
    p_to_s = [mission for mission in missions
              if mission["start"].startswith("P") and mission["goal"].startswith("S")]
    assert [mission["id"] for mission in p_to_s] == [
        "R3_P05_S03", "R7_P01_S02", "R8_P09_S05", "R9_P13_S08", "R10_P15_S06",
    ]
    assert len({mission["start"] for mission in p_to_s}) == 5
    assert len({mission["goal"] for mission in p_to_s}) == 5
    assert args.figure_sea_state == 5 and args.dpi == 300
    assert args.formats == ["png", "pdf"] and args.fast_predictor
    assert args.snapshot_source == "P_flat"
    assert args.controllers == ("C_kin", "C0_zoh", "C0_mean", "C1")
    assert tuple(args.track_a_groups) == ("P_flat+C0_mean", "P_env+C0_mean", "P1+C1")
    jobs = run_mission_suite._build_jobs(missions, args, seeds, binding.build_planner_config().w_D)
    assert len({job.trial_id for job in jobs}) == len(jobs) == 132
    assert {job.sea_state for job in jobs} == {4, 5, 6}
    reverse = [job for job in jobs if job.chi_deg == -45.]
    assert len(reverse) == 12 and {job.scene_id for job in reverse} == {"R1_T03_P07"}
    for job in jobs:
        assert (job.seed, job.replicate_id, job.t0_s, job.mu) == (seeds[job.sea_state], "r3", 120., .6)
        if job.track == "Track_B":
            assert job.snapshot_source == "P_flat"


@pytest.mark.parametrize("mission", MISSION_SUITE["missions"], ids=lambda mission: mission["id"])
def test_mission_suite_corridors_and_active_occupancy(mission):
    start, goal = mission["start"], mission["goal"]
    bundle = binding.build_custom_deck_bundle(start, goal)
    overlays, _, _ = binding.build_custom_station_overlays(start, goal)
    occupied = [item for item in overlays if item.category == "parking_occupied"]
    assert {item.station_id for item in occupied} == PARKING_BAYS - {start, goal}
    island = next(item.polygon for item in overlays if item.category == "island")
    assert bundle.scene.solids.equals(shapely.union_all([island, *(item.polygon for item in occupied)]))
    if mission["id"] == "R1_T03_P07":
        assert bundle.scene_id == "M1_T03_P07"
        assert bundle.allow_risk_corridor is False
        assert {corridor.corridor_id for corridor in bundle.corridors} == {"port_north", "starboard_south"}
    else:
        assert bundle.scene_id == f"CUSTOM_{start}_{goal}"
        assert bundle.allow_risk_corridor is True
    cfg = binding.build_planner_config()
    assert cfg.d_safe == cfg.d_edge == .80
    assert bundle.corridors
    for corridor in bundle.corridors:
        poses = np.concatenate([
            leg.evaluate(np.linspace(0., leg.length, int(np.ceil(leg.length / .25)) + 1))[0]
            for leg in (corridor.forward, corridor.reverse)
        ])
        exact = bundle.footprints.check_path(bundle.scene, None, poses, config=cfg,
                                             plant=bundle.plant_config, exact=True)
        assert exact.feasible
        solid, edge = _conservative_clearances(bundle.sdf, bundle.footprints, bundle.plant_config, poses)
        assert solid.min() >= cfg.d_safe and edge.min() >= cfg.d_edge


def test_new_p_to_s_ss5_planning_differentiation():
    _, missions, seeds = run_mission_suite._parse_args([
        "--missions", "R10_P15_S06", "--sea-states", "5",
    ])
    mission, = missions
    bundle = binding.build_custom_deck_bundle(mission["start"], mission["goal"])
    bundle = replace(bundle, scene_id="R10_P15_S06")
    assert bundle.allow_risk_corridor is True
    cfg = binding.build_planner_config()
    predictor, horizon = runner.fit_deck_predictor_9d(5, 45.0, fast=True)
    plans = {}
    for mode in ("P_flat", "P_env", "P1"):
        trial = runner.TrialSpec(f"{bundle.scene_id}_{mode}", "Track_A", bundle.scene_id,
                                 mode, mode, "C0_mean", 5, "r3", seeds[5], 45.0, 120.0, 0.60, cfg.w_D)
        plan, *_ = runner._plan_trial(
            bundle, trial, planner_config=cfg, predictor=predictor, H_d=horizon, sea_states=None, frozen=False,
            history_dt=runner._HISTORY_DT, history_window_s=runner._HISTORY_S,
            risk_quantile=runner._PREDICTOR_DEFAULTS.causal_envelope_quantile,
        )
        assert plan.success is True, (mode, plan.failure_reason)
        plans[mode] = plan

    assert plans["P_flat"].corridor_id != "risk_guided"
    assert plans["P1"].corridor_id == "risk_guided"
    assert plans["P1"].wait_time_switch_s > 0.0


def test_ss5_planning_synthesizes_risk_guided_corridor_and_avoids_crest(monkeypatch):
    settings = binding.load_frozen_params()["planner_hybrid_astar"]
    cfg = binding.build_planner_config()
    assert cfg.w_peak == settings["cost"]["w_peak_default"] == 1.
    assert cfg.w_crit_peak == settings["cost"]["w_crit_peak_default"] == 1.2
    _, missions, seeds = run_mission_suite._parse_args(["--sea-states", "5"])
    missions = {mission["id"]: mission for mission in missions}
    predictor, horizon = runner.fit_deck_predictor_9d(5, 45.)
    synthesized = []
    synthesize = corridor_synth.synthesize_risk_guided_corridor

    def capture(scene, sdf, footprints, plant, start, goal, cache, **kwargs):
        assert isinstance(cache, SpatialRiskCache)
        assert cache.rho_tilde.shape == tuple(settings["risk_guided_corridor"]["cache_grid"])
        candidate, gate = synthesize(scene, sdf, footprints, plant, start, goal, cache, **kwargs)
        synthesized.append((candidate, gate))
        return candidate, gate

    monkeypatch.setattr(corridor_synth, "synthesize_risk_guided_corridor", capture)

    def evaluate(mission, modes):
        route = missions[mission]
        bundle = binding.build_custom_deck_bundle(route["start"], route["goal"])
        assert bundle.allow_risk_corridor is (mission == "R5_P02_T02")
        bundle = replace(bundle, scene_id=mission)
        for mode in modes:
            trial = runner.TrialSpec(mission, "Track_A", bundle.scene_id, mode, mode, "C0_mean",
                                     5, "r3", seeds[5], 45., 120., .6, cfg.w_D)
            plan, _, plant, frame, motion, _ = runner._plan_trial(
                bundle, trial, planner_config=cfg, predictor=predictor, H_d=horizon, sea_states=None, frozen=False,
                history_dt=runner._HISTORY_DT, history_window_s=runner._HISTORY_S,
                risk_quantile=runner._PREDICTOR_DEFAULTS.causal_envelope_quantile,
            )
            assert plan.success, plan.failure_reason
            yield plan, plant, frame, motion

    modes = ("P_env", "P1")
    flat, env, p1 = [plan for plan, *_ in evaluate("R5_P02_T02", ("P_flat", *modes))]
    assert flat.corridor_id != "risk_guided"
    assert env.corridor_id == p1.corridor_id == "risk_guided"
    assert len(synthesized) == 2
    for candidate, gate in synthesized:
        assert candidate is not None and candidate.corridor_id == "risk_guided"
        assert 0. < candidate.turn_gate(gate) < candidate.forward.length

    outcomes = []
    for plan, plant, frame, motion in evaluate("R1_T03_P07", modes):
        trajectory = plan.trajectory
        switch = plan.checkpoint_logs[-1].t_c
        window = (trajectory.t >= switch - 1e-9) & (trajectory.t <= switch + horizon + 1e-9)
        oracle = AdhesionRiskEvaluator(plant, frame, "P_oracle", trajectory=motion)
        realized = oracle.evaluate(trajectory.t[window], trajectory.q[window], trajectory.qd[window],
                                   trajectory.qdd[window], trajectory.delta[window])
        outcomes.append((plan, realized.rho_tilde.max()))
    assert len(synthesized) == 2
    (env, realized_env), (p1, realized_p1) = outcomes
    assert env.wait_time_switch_s == 0. < p1.wait_time_switch_s
    assert realized_p1 < realized_env


@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_mission_suite_smoke_with_temporary_traces(tmp_path, monkeypatch):
    output = tmp_path / "suite"
    saved = run_mission_suite.finalize_figures

    def check_and_save(figures, **options):
        assert tuple(figures) == FIGURES
        for figure in figures.values():
            figure.set_dpi(options["dpi"])
            _assert_inside_canvas(figure)
        return saved(figures, **options)

    monkeypatch.setattr(run_mission_suite, "finalize_figures", check_and_save)
    result = run_mission_suite.run_suite_from_args([
        "--missions", "R6_T04_S04", "--sea-states", "5", "--workers", "2",
        "--formats", "png", "--dpi", "150", "--no-save-traces", "--output-dir", str(output),
    ])
    trials = pd.read_csv(output / "trials_summary.csv")
    assert result["table"]["trial_id"].tolist() == trials["trial_id"].tolist()
    assert trials["scene_id"].unique().tolist() == ["R6_T04_S04"]
    assert trials["track"].value_counts().to_dict() == {"Track_B": 4, "Track_A": 3}
    track_b = trials[trials["track"].eq("Track_B")]
    assert track_b["snapshot_id"].notna().all() and track_b["snapshot_id"].nunique() == 1
    assert track_b["snapshot_source"].eq("P_flat").all()
    summary = load_json(output / "mission_summary.json")
    assert [len(summary["tracks"][track]) for track in ("Track_A", "Track_B")] == [3, 4]
    summary_track_b = {row["method"]: row for row in summary["tracks"]["Track_B"]}
    for row in track_b.itertuples():
        stats = summary_track_b[row.controller_mode]
        assert stats["trials"] == 1 and stats["tracking_pass_rate"] == float(row.tracking_success)
        assert stats["peak_rho_wheel"] == pytest.approx(row.peak_rho_wheel)
    metadata = load_json(output / "environment_metadata.json")
    assert metadata["heading_batches"][0]["chi_deg"] == 45.
    assert metadata["n_workers"] == 2
    assert {path.name for path in output.iterdir()} == {
        "trials_summary.csv", "mission_summary.md", "mission_summary.json", "environment_metadata.json", "figures",
    }
    for name in FIGURES:
        with Image.open(output / "figures" / "R6_T04_S04" / f"{name}.png") as image:
            assert image.format == "PNG" and image.width > 500 and image.height > 300
            image.verify()
