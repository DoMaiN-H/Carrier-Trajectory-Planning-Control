"""Standalone simulation, configuration bindings, and publication outputs."""

from dataclasses import replace
import io
import json
import os
import pickle
import subprocess
import sys
from types import SimpleNamespace

from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image
import pytest

from cts_sim import scenario_binding as binding
from cts_sim.config import ROOT, load_json, load_sea_states, load_wave_protocol
from cts_sim.control import ControllerMode
from cts_sim.dynamics._terms import wheel_contacts
from cts_sim.dynamics.kinematics import delta_limit, independent_to_generalized, reconstruct_pose, wrap_angle
from cts_sim.environment.wave_deck import M_dir, M_uni
from cts_sim.experiments import finalize_figures, plot_tracking_control_response
from cts_sim.experiments import runner
from scripts import run_simulation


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
    assert protocol.dir.heave_tau_z_s == direction["heave"]["tau_z_s"]
    assert protocol.dir.pitch_K_theta_deg == direction["pitch"]["K_theta_deg"]
    assert protocol.dir.roll_omega_r_rad_s == direction["roll"]["omega_r_rad_s"]
    assert protocol.dir.roll_zeta_r == direction["roll"]["zeta_r"]
    defaults["legacy_compatible_prefix_s"] = 60.
    defaults["duration_s"] = 90.
    uni["heave"]["K"] = 0.
    direction["roll"]["K_phi_deg"] = 0.
    override = tmp_path / "wave_protocol_override.json"
    override.write_text(json.dumps(doc), encoding="utf-8")
    custom = load_wave_protocol(path=override)
    sea = load_sea_states()[5]
    unidirectional = M_uni(sea, 123, protocol=custom.uni)
    directional = M_dir(sea, 123, np.pi / 4, protocol=custom.dir)
    assert unidirectional.period == 60.
    assert directional.period == 90.
    assert np.all(unidirectional.sample_at([1., 2.])[:, 0] == 0.)
    assert np.all(directional.sample_at([1., 2.])[:, 1] == 0.)
    assert np.any(directional.sample_at([1., 2.])[:, 0] != 0.)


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
