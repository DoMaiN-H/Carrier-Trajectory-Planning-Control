from dataclasses import fields, replace

import numpy as np
import pytest
from numpy.polynomial import Polynomial
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.spatial.distance import cdist
from shapely import union_all
from shapely.geometry import Polygon, box

from cts_sim.config import Articulation, Body, PlantConfig, load_sea_states, load_wave_test_seeds
from cts_sim.dynamics.inverse_dynamics import evaluate_inverse_dynamics_batch
from cts_sim.dynamics.kinematics import MotionPrimitive, delta_limit, generalized_reference, kinematic_rhs
from cts_sim.environment.frames import SurfaceFrame
from cts_sim.environment.geometry import Scene
from cts_sim.environment.wave_deck import DeckMotionTrajectory, M_dir
from cts_sim.planning import (
    AdhesionRiskEvaluator, HomotopySTDPPlanner, PlannerConfig, RiskMode, ThreeCheckpointReplanner,
    TimeExpandedHybridAStar, VehicleFootprints, build_smooth_corridor_path,
)
from cts_sim.planning.planner import _ScheduleLabel
from cts_sim.prediction import (
    ConditionalDeckDistribution, DampedHoldPredictor, DirectVARPredictor, OnlineAdaptiveRidgeVAR,
    RBFKELMPredictor, RecursiveVARPredictor, WienerSpectralPredictor, ZOHPredictor, ZeroMeanPredictor,
    benchmark_sea_state_predictors, calibrate_valid_horizon, evaluate_cross_sea_state_mismatch,
    evaluate_external_ship_observations, sigma_points_gaussian,
)


def plant(mu=0.6):
    return PlantConfig(Articulation(1., 1.4, -1.4, 2.4, 0.7),
                       Body(1900, 0.75, (500, 800, 1200), 1.6),
                       Body(2800, 1., (750, 2000, 2500), 1.9), 0.60, mu=mu)


def footprints():
    return VehicleFootprints(box(-2., -1.05, 2.4, 1.05), box(-0.3, -0.9, 3., 0.9))


def directional_wave(level, replicate, heading, height_factor=1.):
    sea = load_sea_states()[level]
    seed = load_wave_test_seeds()["sea_states"][str(level)][replicate]
    return M_dir(sea.with_overrides(height=sea.height * height_factor), seed, np.deg2rad(heading))


def motion_history(wave, t_c):
    return wave.sample_at(t_c - 0.25 * np.arange(479, -1, -1))


@pytest.mark.parametrize("channels", [3, 9])
def test_direct_and_recursive_var_preserve_affine_offset_and_covariance(channels):
    rng = np.random.default_rng(155)
    mean = np.arange(1, channels + 1, dtype=float)
    series = np.tile(mean, (600, 1))
    series[0] += rng.normal(size=channels)
    for i in range(1, len(series)):
        series[i] += 0.8 * (series[i - 1] - mean) + rng.normal(0, 0.1, channels)
    model = DirectVARPredictor(p=2, alpha=0.04, max_horizon=5).fit(series[:480])
    recursive = RecursiveVARPredictor(2, 0.04, 5).fit(series[:480])
    constant = DirectVARPredictor(2, 1., 5).fit(np.tile(mean, (64, 1)))
    np.testing.assert_allclose(constant.predict(series[:20]), np.tile(mean, (5, 1)))
    assert model.predict(series[:500]).shape == (5, channels)
    assert recursive.predict(series[:500]).shape == (5, channels)
    assert np.linalg.eigvalsh(model.residual_covariance_).min() > 0
    np.testing.assert_allclose(recursive.predict(series[:500], 1), recursive.one_step_.predict(series[:500]))
    inputs, outputs = series[:, :3], np.column_stack((series[:, :3] + 10, series[:, :3] - 20))
    rectangular = DirectVARPredictor(2, 0., 5).fit(inputs[:480], outputs[:480])
    forecast = rectangular.predict(inputs[:500])
    assert forecast.shape == (5, 6)
    np.testing.assert_allclose(forecast[:, :3] - forecast[:, 3:], 30.)
    k = np.arange(1, 475)
    residual = outputs[k[:, None] + np.arange(1, 6)] - rectangular.predict_lagged(inputs[k[:, None] - [0, 1]])
    np.testing.assert_allclose(rectangular.residual_covariance_[3], np.cov(residual[:, 3].T), atol=1e-13)


def test_baselines_online_window_and_strict_contiguous_calibration():
    history = np.column_stack((np.linspace(10, 20, 501), np.ones(501) * 4))
    expected_shape = (4, 2)
    np.testing.assert_array_equal(ZOHPredictor().predict(history, 4), np.tile(history[-1], (4, 1)))
    np.testing.assert_array_equal(ZeroMeanPredictor().predict(history, 4), np.zeros(expected_shape))
    damped = DampedHoldPredictor().predict(history, 4)
    assert np.all(np.diff(damped[:, 0]) < 0)
    np.testing.assert_array_equal(damped[:, 1], 4.)
    online = OnlineAdaptiveRidgeVAR(4, 0.2, 4)
    changed = history.copy()
    changed[:-480] *= -100
    np.testing.assert_array_equal(online.predict(history), online.predict(changed))
    offline = DirectVARPredictor(4, 0.2, 4).fit(history[-480:])
    np.testing.assert_array_equal(online.predict(history), offline.predict(history))
    var = [[0.95, 1.5], [0.96, 1.5], [0.3, 1.91], [0.3, 1.]]
    report = calibrate_valid_horizon(var, np.tile([1., 2.], (4, 1)), [1., 2.],
                                     np.tile([1., 2.], (4, 1)), dt=0.5)
    assert report.H_d == 2.
    np.testing.assert_array_equal(report.per_channel_s, [0.5, 1.])


def test_rbf_kelm_matches_the_regularized_kernel_system_and_selects_parameters():
    x = np.stack((np.sin(np.arange(170) / 11), np.cos(np.arange(170) / 13)), axis=1)
    model = RBFKELMPredictor.select(x[:100], x[100:], p=3, max_horizon=4, max_samples=40, stride=2,
                                   C_values=(1., 80.), gamma_values=(0.01, 0.07))
    assert model.C in (1., 80.) and model.gamma in (0.01, 0.07)
    assert model.centers_.shape == (40, 6)
    k = np.arange(2, 96, 2)
    k = k[np.linspace(0, len(k) - 1, 40, dtype=int)]
    y = x[k[:, None] + np.arange(1, 5)].reshape(len(k), -1)
    kernel = np.exp(-model.gamma * cdist(model.centers_, model.centers_, "sqeuclidean"))
    np.testing.assert_allclose((kernel + np.eye(len(k)) / model.C) @ model.dual_weights_, y, atol=2e-12)
    np.testing.assert_array_equal(model.predict(x[:110]), model.predict(x[:110].copy()))


def test_wiener_lag_sign_normal_equations_and_held_out_optimality():
    motion = directional_wave(4, "r3", 45)
    data = motion.sample_grid()[1][:, 1:4]
    model = WienerSpectralPredictor(motion, p=5, max_horizon=12, channels=3)
    lag = 7
    empirical = np.roll(data, -lag, axis=0).T @ data / len(data)
    np.testing.assert_allclose(model.autocovariance(0.25 * lag), empirical, atol=2e-14)
    np.testing.assert_allclose(model.autocovariance(-0.25 * lag), empirical.T, atol=2e-14)
    origins = np.arange(len(data))
    lagged = data[(origins[:, None] - np.arange(model.p)) % len(data)]
    expected = data[(origins[:, None] + np.arange(1, 13)) % len(data)]
    rmse = np.sqrt(np.mean((model.predict_lagged(lagged) - expected)**2, axis=0))
    np.testing.assert_allclose(rmse, model.theoretical_rmse_, rtol=0.003, atol=2e-6)
    nine = WienerSpectralPredictor(motion, p=4, max_horizon=4)
    assert nine.weights_.shape == (4, 9, 4, 9)
    assert nine.predict(motion.sample_at(np.arange(8) / 4)).shape == (4, 9)
    benchmark = benchmark_sea_state_predictors(4, evaluation_replicate="r3", max_horizon=20, stride=8)
    assert set(benchmark.rmse) == {
        "Direct-VAR", "Recursive-VAR", "Wiener", "RBF-KELM", "ZOH", "Zero-Mean", "Damped-Hold",
    }
    assert benchmark.selected_parameters["training"] == "r1"
    assert benchmark.selected_parameters["selection"] == "r2"
    assert benchmark.selected_parameters["evaluation"] == "r3"
    normalized = {name: np.linalg.norm(curve / benchmark.sigma_y, axis=1)
                  for name, curve in benchmark.rmse.items()}
    for baseline in ("Direct-VAR", "Recursive-VAR", "ZOH", "Zero-Mean"):
        assert np.all(normalized["Wiener"] <= 1.03 * normalized[baseline] + 0.003)
    assert benchmark.H_d > 0.
    assert benchmark.theoretical_wiener_rmse.shape == (20, 3)


def test_cross_sea_state_and_external_observations():
    mismatch = evaluate_cross_sea_state_mismatch(max_horizon=16, stride=80)
    assert set(mismatch) == {5, 6}
    for result in mismatch.values():
        assert result.origins[0] == 479
        static = result.rmse["Direct-VAR"] / result.sigma_y
        adaptive = result.rmse["OnlineAdaptiveRidgeVAR"] / result.sigma_y
        assert np.mean(adaptive**2) < np.mean(static**2)
    records = evaluate_external_ship_observations()
    assert len(records) == 3
    for report in records.values():
        assert report.channels == ("heave_m", "roll_rad", "pitch_rad")
        np.testing.assert_array_equal(report.leads_s, np.arange(1, 17))
        assert report.origins[0] == report.selected_parameters["train_samples"] - 1 == 359
        assert 0.001 < report.sigma_y[1] < 0.005
        assert set(report.rmse) == {"Direct-VAR", "ZOH", "Damped-Hold", "Zero-Mean"}
        assert np.all(report.rmse["Direct-VAR"][-1] > report.rmse["Direct-VAR"][0])
        assert 0 < report.H_d < 16


def test_conditional_distribution_and_rank_deficient_sigma_point_moments():
    mean = np.array([1., -2., 0.4])
    axis = np.array([2., -1., 0.])
    covariance = 1e-11 * np.outer(axis, axis)
    points, weights = sigma_points_gaussian(mean, covariance)
    np.testing.assert_allclose(weights @ points, mean, atol=1e-14)
    np.testing.assert_allclose((points - mean).T @ ((points - mean) * weights[:, None]), covariance, atol=1e-20)
    np.testing.assert_allclose(points[1:4] + points[4:], np.tile(2 * mean, (3, 1)), atol=1e-14)
    wave = directional_wave(4, "r2", 45)
    history = motion_history(wave, 8.0)
    model = DirectVARPredictor(12, 0.01, 20).fit(history[:350])
    distribution = ConditionalDeckDistribution(history, model, H_d=5.)
    means, covs = distribution.moments([0, 0.25, 5., 7.5, 10., 30.])
    np.testing.assert_array_equal(means[0], history[-1])
    np.testing.assert_array_equal(covs[0], 0.)
    np.testing.assert_array_equal(means[1], model.predict(history)[0])
    np.testing.assert_allclose(covs[1], model.residual_covariance_[0], atol=0)
    np.testing.assert_array_equal(means[-1], distribution.env_mean)
    np.testing.assert_array_equal(covs[-1], distribution.env_cov)
    midpoint = 0.5 * (covs[2] + covs[4]) + 0.25 * np.outer(means[2] - means[4], means[2] - means[4])
    np.testing.assert_allclose(covs[3], midpoint, atol=1e-16)


def test_q90_limits_monte_carlo_and_spatial_cache():
    config = plant()
    frame = SurfaceFrame((164., 40., -20.))
    rng = np.random.default_rng(88)
    history = rng.normal(0.026, 0.002, size=(480, 1)) * np.eye(9)[2]
    forecast = DirectVARPredictor(3, 0.02, 8).fit(history)
    p1 = AdhesionRiskEvaluator(config, frame, "P1", history, forecast, 2.)
    env = AdhesionRiskEvaluator(config, frame, "P_env", history)
    q, qd, qdd = generalized_reference([165., 39., 0.16, 0.], 0.7, 0., 0.16, 0., config.geometry)
    zero_lead = p1.evaluate(0., q, qd, qdd, 0.)
    exact = evaluate_inverse_dynamics_batch(q, qd, qdd, 0., config, deck=history[-1], frame=frame)
    np.testing.assert_array_equal(zero_lead.rho_tilde, exact.rho_wheel.max())
    np.testing.assert_array_equal(zero_lead.min_wheel_load, exact.loads.wheels.min())
    envelope = env.evaluate(5., q, qd, qdd, 0.)
    np.testing.assert_array_equal(p1.evaluate(5., q, qd, qdd, 0.).rho_tilde, envelope.rho_tilde)
    mc = env.evaluate_mc_quantile(5., q, qd, qdd, 0., n_samples=10000, seed=15)
    np.testing.assert_allclose(envelope.rho_tilde, mc, rtol=0.015)
    near_limit = p1.evaluate(4. - 1e-6, q, qd, qdd, 0.).rho_tilde
    np.testing.assert_allclose(near_limit, envelope.rho_tilde, rtol=1e-10)
    wave = directional_wave(4, "r2", 45)
    spatial = AdhesionRiskEvaluator(config, frame, "P_env", motion_history(wave, 0.))
    headings = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    cache = spatial.build_spatial_cache([132., 134., 136.], [44., 46., 48.], headings)
    np.testing.assert_allclose(cache.query_cache(136., 46., headings[5]).rho_tilde, cache.rho_tilde[2, 1, 5])
    psi = np.array([0.05, np.pi + 0.09])
    poses = np.column_stack(([133., 135.], [47., 45.], psi, [0., 0.]))
    q, qd, qdd = generalized_reference(poses, 0., 0., 0., 0., config.geometry)
    interpolated = spatial.query_cache(*poses[:, :3].T)
    direct = spatial.evaluate(0., q, qd, qdd, 0.)
    np.testing.assert_allclose(interpolated.rho_tilde, direct.rho_tilde, rtol=0.035)
    np.testing.assert_allclose(interpolated.min_wheel_load, direct.min_wheel_load, rtol=0.035)
    np.testing.assert_allclose(spatial.query_cache(*poses[:, :2].T, psi + 2 * np.pi).rho_tilde,
                               interpolated.rho_tilde, atol=1e-14)
    with pytest.raises(ValueError, match="inside"):
        cache.query_cache(100., 46., 0.)
    offloaded = np.zeros((2, 9))
    offloaded[:, 6] = -1.2 * config.gravity
    invalid = AdhesionRiskEvaluator(config, frame, "P_env", offloaded).evaluate(0., q, qd, qdd, 0.)
    assert np.all(invalid.min_wheel_load <= 0)
    assert np.isinf(invalid.rho_tilde).all()


@pytest.fixture(scope="module")
def single_corridor():
    config = plant(0.19)
    solids = union_all([box(5, 6.5, 7, 13.5), box(7, 6.5, 15, 7.5), box(7, 12.5, 15, 13.5),
                        box(17, 0, 28, 7.5), box(17, 12.5, 28, 20)])
    scene = Scene(box(0, 0, 39, 20), solids)
    path = build_smooth_corridor_path([16., 10., 0., 0.], [(0., 0.), (9., 0.)], [(0., 0.), (15., 0.)],
                                      config, corridor_id="single")
    planner = HomotopySTDPPlanner(scene, config, footprints(), PlannerConfig(corridor_step_m=5.))
    frame = SurfaceFrame((25., 10., -20.))
    coefficients = np.zeros((12, 4), dtype=complex)
    coefficients[-1, 3] = 0.027
    motion = DeckMotionTrajectory(120., coefficients)
    predictor = DirectVARPredictor(12, 1e-5, 24).fit(motion_history(motion, 0.))
    return planner, path, frame, motion, predictor


def test_hybrid_a_star_reverse_capture_and_lattice_in_multi_obstacle_bay(single_corridor):
    planner, _, _, _, _ = single_corridor
    hybrid = TimeExpandedHybridAStar(planner.scene, planner.plant, planner.footprints,
                                     PlannerConfig(max_expansions=12), sdf=planner.sdf)
    capture = hybrid.plan([16., 10., 0., 0.], [10., 10., 0., 0.])
    assert capture.success
    assert capture.solve_time_s < 5.
    np.testing.assert_allclose(capture.trajectory.pose[-1], [10., 10., 0., 0.], atol=0.35)
    assert capture.trajectory.v.min() < 0
    assert capture.trajectory.v[-1] == 0
    assert capture.min_solid_clearance_m >= hybrid.config.d_safe
    assert capture.min_deck_edge_margin_m >= hybrid.config.d_edge
    assert capture.swept_area_m2 > planner.footprints.trailer_polygon.area
    assert capture.peak_rho_tilde <= hybrid.config.rho_plan_max
    assert np.all(capture.trajectory.min_wheel_load > 0.)
    assert hybrid.plan([16., 10., 0., 0.], [18., 7., 0., 0.]).failure_reason == "START_OR_GOAL_COLLISION"
    # Nonzero articulation prevents the straight capture connector. The
    # lattice must still brake a reverse primitive to the target tolerance.
    start = [12., 10., 0.01, 0.04]
    primitive = MotionPrimitive(start, planner.plant.geometry, 2., speed_start=-0.25, speed_end=0.,
                                steer_start=0.03, steer_end=0.)
    goal = primitive.pose(2.)
    lattice = hybrid.plan(start, goal, start_speed=-0.25, start_steer=0.03)
    assert lattice.success and lattice.trajectory.t[-1] > 0
    assert lattice.trajectory.v[-1] == 0.
    assert np.max(np.abs(lattice.trajectory.delta)) <= 0.85 * delta_limit(planner.plant.geometry)


def test_off_axle_corridor_turnaround_preserves_kinematics_and_stops():
    config = plant()
    config = config.with_overrides(geometry=config.geometry.with_overrides(c_h=-1.7))
    scene = Scene(box(0, 0, 84, 54), union_all([
        box(3, 7, 13, 13), box(54, 8, 68, 16), box(45, 26, 60, 35), box(8, 38, 24, 47),
    ]))
    path = build_smooth_corridor_path(
        [32., 17., 0., 0.], [(0., 0.), (4., 0.38), (21., 0.38), (25., 0.), (38., 0.)],
        [(0., 0.), (4., 0.)], config, corridor_id="turnaround",
    )
    s, eps = 10., 1e-4
    pose, steer, steer_arc = path.sample(s)
    left_pose, left_steer, _ = path.sample(s - eps)
    right_pose, right_steer, _ = path.sample(s + eps)
    rhs = kinematic_rhs(pose, 1., steer, config.geometry)
    np.testing.assert_allclose((right_pose - left_pose) / (2 * eps), rhs / np.linalg.norm(rhs[:2]), atol=2e-8)
    assert steer_arc == pytest.approx((right_steer - left_steer) / (2 * eps), abs=1e-8)
    assert abs(path.sample(path.switch_s)[0][2]) > np.pi / 2
    planner = HomotopySTDPPlanner(scene, config, footprints())
    result = planner.plan(path)
    assert result.success, result.failure_reason
    tr = result.trajectory
    np.testing.assert_allclose(tr.pose[-1], path.goal, atol=1e-10)
    assert result.num_reversals == 1
    switch = np.flatnonzero(np.diff(tr.v < 0))[0]
    assert tr.v[switch] == 0.
    np.testing.assert_allclose(tr.qd[switch], 0., atol=1e-10)
    np.testing.assert_allclose(tr.qdd[switch], 0., atol=1e-10)
    assert np.all(np.abs(np.diff(tr.v) / np.diff(tr.t)) <= planner.config.accel_max + 1e-10)
    assert np.all(np.abs(np.diff(tr.delta) / np.diff(tr.t)) <= planner.config.delta_rate_max + 1e-10)


def test_checkpoint_three_wait_reduces_predicted_and_realized_peaks(single_corridor):
    planner, path, frame, motion, predictor = single_corridor
    oracle = AdhesionRiskEvaluator(planner.plant, frame, "P_oracle", trajectory=motion)
    outcomes = {}
    for mode in ("P_env", "P1"):
        replanner = ThreeCheckpointReplanner(planner, frame, mode, predictor, H_d=6.)
        result = replanner.plan(path, motion, x_gate=20., t0=3.)
        assert result.success, result.failure_reason
        assert result.solve_time_s < 1.
        logs = result.checkpoint_logs
        assert [log.event for log in logs] == [
            "ckpt1_departure", "ckpt2_turn_gate", "ckpt3_zero_speed_gear_switch",
        ]
        assert {log.corridor_id for log in logs} == {"single"}
        assert [log.history_sample_count for log in logs] == [480] * 3
        trajectory = result.trajectory
        checkpoint = np.flatnonzero(trajectory.t == logs[2].t_c)[0]
        assert trajectory.v[checkpoint] == 0.
        assert trajectory.x_M[np.flatnonzero(trajectory.t == logs[1].t_c)[0]] == pytest.approx(20.)
        window = (trajectory.t >= logs[2].t_c) & (trajectory.t <= logs[2].t_c + 6.)
        realized = oracle.evaluate(trajectory.t[window], trajectory.q[window], trajectory.qd[window],
                                   trajectory.qdd[window], trajectory.delta[window])
        assert result.num_reversals == 1
        assert result.arc_length_m == pytest.approx(24.)
        assert np.all(np.diff(trajectory.t) > 0)
        assert result.cost.risk == pytest.approx(trapezoid(trajectory.rho_tilde**2, trajectory.t) / 100.)
        assert result.peak_rho_crit_window == pytest.approx(trajectory.rho_tilde[window].max())
        outcomes[mode] = result, realized.rho_tilde.max()
    env, realized_env = outcomes["P_env"]
    p1, realized_p1 = outcomes["P1"]
    assert env.wait_time_switch_s == 0.
    assert 0 < p1.wait_time_switch_s <= 6.
    assert p1.peak_rho_crit_window < env.peak_rho_crit_window
    assert realized_p1 < realized_env
    assert p1.total_time_s - env.total_time_s == pytest.approx(p1.wait_time_switch_s)


def test_checkpoint_future_mutation_is_bit_identical_for_every_causal_mode(single_corridor):
    planner, path, frame, motion, predictor = single_corridor
    # Use a less slippery test surface so all four causal modes can complete.
    planner = HomotopySTDPPlanner(planner.scene, planner.plant.with_overrides(mu=0.3),
                                 planner.footprints, planner.config, sdf=planner.sdf)

    class MutatedSuffix:
        def __init__(self, checkpoints):
            self.checkpoints = iter(checkpoints)
            self.calls = 0

        def sample_at(self, times):
            t_c = next(self.checkpoints)
            self.calls += 1
            assert len(times) == 480 and times[-1] == t_c
            values = motion.sample_at(times)
            return np.where(times[:, None] <= t_c, values, values + 100.)

    for mode in (RiskMode.P_flat, RiskMode.P0, RiskMode.P_env, RiskMode.P1):
        replanner = ThreeCheckpointReplanner(planner, frame, mode, predictor, H_d=6.)
        baseline = replanner.plan(path, motion, x_gate=20., t0=3.)
        assert baseline.success, (mode, baseline.failure_reason)
        guarded = MutatedSuffix([log.t_c for log in baseline.checkpoint_logs])
        after = replanner.plan(path, guarded, x_gate=20., t0=3.)
        assert after.success and after.checkpoint_logs == baseline.checkpoint_logs
        assert guarded.calls == (0 if mode is RiskMode.P_flat else 3)
        for item in fields(baseline.trajectory):
            assert getattr(after.trajectory, item.name).tobytes() == getattr(baseline.trajectory, item.name).tobytes()


def test_peak_cost_telescopes_and_preserves_crest_avoidance_wait(single_corridor):
    original, path, frame, motion, predictor = single_corridor
    assert PlannerConfig().w_peak == PlannerConfig().w_crit_peak == 0.
    config = replace(original.config, w_peak=1., w_crit_peak=1.2)

    def plan(cfg):
        planner = HomotopySTDPPlanner(original.scene, original.plant, original.footprints, cfg, sdf=original.sdf)
        result = ThreeCheckpointReplanner(planner, frame, RiskMode.P1, predictor, H_d=6.).plan(
            path, motion, x_gate=20., t0=3.,
        )
        assert result.success, result.failure_reason
        return result

    baseline = plan(original.config)
    weighted = plan(config)
    assert weighted.wait_time_switch_s > baseline.wait_time_switch_s
    assert weighted.peak_rho_crit_window < baseline.peak_rho_crit_window
    trajectory = weighted.trajectory
    switch = weighted.checkpoint_logs[-1].t_c
    window = (trajectory.t >= switch - 1e-9) & (trajectory.t <= switch + 6. + 1e-9)
    running_peak_sq = np.maximum.accumulate(trajectory.rho_tilde)**2
    running_critical_sq = np.maximum.accumulate(np.where(window, trajectory.rho_tilde, 0.))**2
    deltas = np.diff(config.w_peak * running_peak_sq + config.w_crit_peak * running_critical_sq, prepend=0.)
    integrated_risk = config.w_D * trapezoid(trajectory.rho_tilde**2, trajectory.t) / config.T0
    assert weighted.cost.risk == pytest.approx(integrated_risk + deltas.sum())
    assert deltas.sum() == pytest.approx(config.w_peak * weighted.peak_rho_tilde**2
                                        + config.w_crit_peak * weighted.peak_rho_crit_window**2)


def test_stationary_frontier_keeps_wait_with_lower_base_cost(single_corridor):
    original, path, _, _, _ = single_corridor
    cfg = replace(original.config, w_peak=1., w_crit_peak=1.2)
    planner = HomotopySTDPPlanner(original.scene, original.plant, original.footprints, cfg, sdf=original.sdf)
    risk = AdhesionRiskEvaluator(planner.plant, H_d=6.)
    # Both windows have closed. The later label has a higher cost so far,
    # but can overtake the earlier label if a common future edge sets a new peak.
    earlier = _ScheduleLabel(20., 1., .35, switch_t=10., peak_rho=.3, crit_peak_rho=.4)
    waiting = _ScheduleLabel(21., 1., .45, wait=1., switch_t=10., peak_rho=.6, crit_peak_rho=.2)
    frontier = planner._advance(path.reverse, [earlier, waiting], 0., 5., None, risk, 100., True)
    assert [label.wait for label in frontier] == [0., 1.]
    assert frontier[1].crit_peak_rho < frontier[0].crit_peak_rho


def test_risk_guided_corridor_uses_only_checkpoint_history(single_corridor):
    original, _, frame, motion, predictor = single_corridor
    plant_config = original.plant.with_overrides(mu=.6)
    scene = Scene(box(0, 0, 100, 60), Polygon())
    planner = HomotopySTDPPlanner(scene, plant_config, original.footprints, original.config)
    path = build_smooth_corridor_path([16., 30., 0., 0.], [(0., 0.), (54., 0.)],
                                      [(0., 0.), (24., 0.)], plant_config)
    replanner = ThreeCheckpointReplanner(planner, frame, RiskMode.P1, predictor, H_d=6.,
                                         augment_risk_corridor=True)
    baseline = replanner.plan(path, motion, x_gate=35., t0=3.)
    assert baseline.success and baseline.corridor_id == "risk_guided"
    checkpoints = iter(log.t_c for log in baseline.checkpoint_logs)

    def mutated_future(times):
        cutoff = next(checkpoints)
        assert times[-1] == cutoff and np.all(times <= cutoff)
        return np.where(times[:, None] <= cutoff, motion.sample_at(times), 100.)

    after = replanner.plan(path, mutated_future, x_gate=35., t0=3.)
    assert after.success and after.checkpoint_logs == baseline.checkpoint_logs
    assert after.corridor_id == baseline.corridor_id
    for item in fields(baseline.trajectory):
        assert getattr(after.trajectory, item.name).tobytes() == getattr(baseline.trajectory, item.name).tobytes()
    assert next(checkpoints, None) is None


def two_corridor_lane(config, lateral, name, enter, exit_width):
    """Convert a smooth trailer centreline into steering for the coaxial hitch fixture."""
    model = config.geometry
    x0, x1, return_end = 69., 211., 194.
    x = np.linspace(x0, x1, 569)
    fade = Polynomial([0, 0, 0, 0, 35, -84, 70, -20])
    first, second = (x - x0) / enter, (return_end - x) / exit_width

    def slope(n):
        derivative = fade.deriv(n)
        return lateral * (np.where((first > 0) & (first < 1), derivative(first) / enter**n, 0.)
                          + np.where((second > 0) & (second < 1), derivative(second) * (-1 / exit_width)**n, 0.))

    dy, ddy, dddy = (slope(i) for i in (1, 2, 3))
    metric = np.hypot(1., dy)
    curvature = ddy / metric**3
    gradient = dddy / metric**3 - 3 * dy * ddy**2 / metric**5
    beta = np.arctan(model.l_a * curvature)
    beta_arc = model.l_a * gradient / ((1 + (model.l_a * curvature)**2) * metric)
    steer = np.arctan(model.l_t * (curvature + beta_arc) * np.cos(beta))
    u = cumulative_trapezoid(metric / np.cos(beta), x, initial=0.)

    def build(controls):
        return build_smooth_corridor_path((x0, 40., 0., 0.), np.column_stack((u, controls)),
                                          [(0., 0.), (40., 0.)], model, corridor_id=name)

    # Correct the small interpolation residue before the unstable straight reverse leg.
    bump = np.maximum(0., 1 - ((u - u[-1] + 4.) / 3.)**2)**3
    beta_at_switch = build(steer).forward.evaluate(u[-1])[0][3]
    sensitivity = trapezoid(bump * np.exp((u - u[-1]) / model.l_a), u) / model.l_t
    return build(steer - beta_at_switch * bump / sensitivity)


def test_directional_wave_reverses_selected_corridor_using_only_departure_history():
    config = plant(0.23)
    scene = Scene(box(0, 0, 220, 80), union_all([
        box(113, 32, 147, 48), box(153, 34, 155, 46), box(155, 34, 175, 35), box(155, 45, 175, 46),
    ]))
    frame = SurfaceFrame((60., 40., -20.))
    planner = HomotopySTDPPlanner(scene, config, footprints(),
                                 PlannerConfig(accel_max=0.18, corridor_step_m=15., sample_dt=0.75))
    port = two_corridor_lane(config, 18., "port", 42., 37.)
    starboard = two_corridor_lane(config, -26., "starboard", 39., 36.)
    paths = (port, starboard)
    assert 1.04 < starboard.arc_length_m / port.arc_length_m < 1.07
    np.testing.assert_allclose(port.goal, starboard.goal, atol=0.025)
    flat = [planner.plan(path, x_gate=114.) for path in paths]
    assert all(result.success for result in flat)
    for angle, expected in ((45, "starboard"), (-45, "port")):
        # Amplify the generic directional realization to exercise the risk constraint.
        motion = directional_wave(5, "r1", angle, height_factor=1.045)
        history = motion_history(motion, 0.)
        predictor = DirectVARPredictor(12, 0.001, 24).fit(history)
        env = AdhesionRiskEvaluator(config, frame, "P_env", history)
        risks = [env.evaluate(0., tr.q, tr.qd, tr.qdd, tr.delta).rho_tilde.max()
                 for tr in (flat[0].trajectory, flat[1].trajectory)]
        safe_index = ("port", "starboard").index(expected)
        assert risks[safe_index] < risks[1 - safe_index]
        for mode in ("P_flat", "P_env", "P1"):
            risk = AdhesionRiskEvaluator(config, frame, mode, history, predictor, 6.)
            result = planner.plan(paths, risk, x_gate=114.)
            assert result.success and result.corridor_id == ("port" if mode == "P_flat" else expected)
            assert result.solve_time_s < 1.
            assert result.peak_rho_tilde <= planner.config.rho_plan_max
