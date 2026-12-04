from dataclasses import astuple

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from cts_sim import Articulation, Body, PlantConfig, SeaState
from cts_sim.dynamics.inverse_dynamics import (
    evaluate_inverse_dynamics, evaluate_inverse_dynamics_batch, solve_static_hold,
)
from cts_sim.dynamics.kinematics import (
    MotionPrimitive, delta_limit, generalized_reference, generalized_to_independent, heading,
    independent_to_generalized, kinematic_rhs, left, reconstruct_pose,
)
from cts_sim.dynamics.plant import (
    Plant, PlantState, _articulation_events, detect_lateral_sway, dynamics_terms, generalized_tire_force,
    hitch_constraints, mass_diagonal, project_manifold, solve_kkt, wheel_contacts,
)
from cts_sim.dynamics.tire_load import (
    distribute_wheel_forces, minimax_longitudinal, relaxed_slip_step, slip_angle, static_normal_loads,
)
from cts_sim.environment import DeckState, M_dir
from cts_sim.environment.frames import SurfaceFrame


@pytest.fixture
def config():
    # Synthetic industrial tug and single-axle trailer.
    return PlantConfig(Articulation(1.0, 1.4, -1.7, 2.4, 0.7, (0.8, 0.2)),
                       Body(1900, 0.75, (500, 800, 1200), 1.6),
                       Body(2800, 1.0, (750, 2000, 2500), 1.9), 0.60)


@pytest.mark.parametrize(
    ("extrema_deg", "expected_sway"),
    [
        ((0.04, -0.05, 0.06), False),
        ((5.0, -5.2, 5.4), False),
        ((4.0, -5.0, 6.0), True),
        ((0.05, -0.1, 13.0), False),
    ],
    ids=["micro-ripples", "insufficient-growth", "diverging-sway", "ripples-before-turn"],
)
def test_lateral_sway_requires_amplitude_and_growth(config, extrema_deg, expected_sway):
    a, b, c = np.deg2rad(extrema_deg)
    q, qd = np.zeros(6), np.zeros(6)
    q[2], qd[2] = c, 0.1
    state = PlantState(q, qd, beta_extrema=(a, b))

    extrema, flags = _articulation_events(state, q, -qd, config)

    assert extrema == pytest.approx((a, b, c))
    assert ("LATERAL_SWAY" in flags) == expected_sway


@pytest.mark.parametrize(("series_deg", "expected"), [
    ([0, 3, -4, 5.5, 0], True),
    ([0, 3, 3, 1, 1, -4, -4, 5.5, 5.5, 1], True),
    ([0, 0.4, -0.6, 0.8, 0], False),
    ([0, 3, -3.4, 5.5, 0], False),
    ([0, 3, -4, 4.9, 0], False),
    ([0, 3, -4, 5.5, 5.5], False),
    ([0, 0, 0], False),
    ([], False),
])
def test_detect_lateral_sway_from_sampled_turning_points(series_deg, expected):
    assert detect_lateral_sway(np.deg2rad(series_deg)) is expected


def test_coaxial_straight_and_signed_steady_circle(config):
    model = config.geometry.with_overrides(c_h=-config.geometry.b)
    psi, beta = 0.27, -0.21
    steer = np.arctan(model.l_t / model.l_a * np.sin(beta))
    for speed in (1.0, 0.0, -1.0):
        x = (0, 0, psi, beta)
        rate = kinematic_rhs(x, speed, steer, model)
        expected = np.r_[speed * np.cos(beta) * heading(psi), speed * np.sin(beta) / model.l_a, 0.0]
        np.testing.assert_allclose(rate, expected, atol=1e-14)
    assert delta_limit(model) == pytest.approx(np.arctan(model.l_t / model.l_a))
    pose = reconstruct_pose(x, model)
    np.testing.assert_allclose(pose.p_H, pose.p_G_T - model.b * heading(pose.psi_T), atol=1e-14)
    np.testing.assert_allclose(pose.p_E, pose.p_M + 0.8 * heading(psi) + 0.2 * left(heading(psi)), atol=1e-14)


def test_off_axle_vehicle_has_compatible_hitch_and_zero_wheel_side_slip(config):
    model = config.geometry
    x, speed, steer = (3, 2, -0.2, 0.4), -1.1, 0.32
    assert model.m1 == pytest.approx(0.3)
    q, qd, qdd = generalized_reference(x, speed, steer, 0.15, -0.08, model)
    terms = dynamics_terms(q, qd, steer, DeckState(), SurfaceFrame(), config)
    np.testing.assert_allclose(terms.w, 0, atol=1e-14)
    assert terms.u[1] == pytest.approx(speed)
    g, jac, rhs = hitch_constraints(q, qd, model)
    np.testing.assert_allclose(g, 0, atol=1e-14)
    np.testing.assert_allclose(jac @ qd, 0, atol=1e-14)
    np.testing.assert_allclose(jac @ qdd, rhs, atol=1e-14)


def test_independent_state_bijection_and_projection(config):
    x = np.array(((4, -3, -2.0, 0.4, -1.1, 0.3, -0.14, 0.2),
                  (9, 2, 4.0, -0.6, 2.1, -0.2, 0.34, -0.51)))
    q, qd = independent_to_generalized(x, config.geometry)
    np.testing.assert_allclose(generalized_to_independent(q, qd, config.geometry), x, atol=1e-14)
    g, jac, _ = hitch_constraints(q, qd, config.geometry)
    np.testing.assert_allclose(g, 0, atol=1e-14)
    np.testing.assert_allclose(np.einsum("...ij,...j->...i", jac, qd), 0, atol=1e-14)
    moved = q[0] + np.array((0.06, -0.07, 0.05, -0.02, 0.1, 0.0))
    projected, velocity = project_manifold(moved, qd[0] + 0.3, config.geometry)
    g, j, _ = hitch_constraints(projected, velocity, config.geometry)
    tangent = np.eye(6) - j.T @ np.linalg.solve(j @ j.T, j)
    np.testing.assert_allclose(tangent @ (projected - moved), 0, atol=2e-12)
    np.testing.assert_allclose(np.r_[g, j @ velocity], 0, atol=2e-12)


def test_motion_primitives_join_smoothly_with_analytic_derivatives(config):
    start = (0, 0, 0.1, 0.12)
    first = MotionPrimitive(start, config.geometry, 4, speed_start=0.8, speed_end=0,
                            steer_start=0.12, steer_end=-0.18)
    second = MotionPrimitive(first.pose(4), config.geometry, 4, speed_start=0, speed_end=-0.8,
                             steer_start=-0.18, steer_end=0.15)
    for a, b in zip(first.evaluate(4), second.evaluate(0)):
        np.testing.assert_allclose(a, b, rtol=0, atol=2e-14)
    for leg in (first, second):
        t = np.linspace(0.001, 3.999, 41)
        _, rate = leg.controls(t)
        assert np.max(np.abs(rate[:, 0])) <= 0.35
        assert np.max(np.abs(rate[:, 1])) <= np.deg2rad(20)
        q, qd, qdd = leg.evaluate(t)
        hm, hp = leg.evaluate(t - 1e-4), leg.evaluate(t + 1e-4)
        np.testing.assert_allclose((hp[0] - hm[0]) / 2e-4, qd, rtol=0, atol=1e-8)
        np.testing.assert_allclose((hp[1] - hm[1]) / 2e-4, qdd, rtol=0, atol=1e-8)
        assert q.shape == (len(t), 6)
    with pytest.raises(ValueError, match="acceleration limit"):
        MotionPrimitive(start, config.geometry, 1, speed_start=0, speed_end=1, steer_start=0, steer_end=0)


def test_static_loads_and_weight_conservation(config):
    a, t, geom = config.trailer, config.tractor, config.geometry
    expected_hitch = a.mass * config.gravity * geom.b_a / geom.l_a
    expected_front = (geom.c_h * expected_hitch + geom.b * (t.mass * config.gravity + expected_hitch)) / geom.l_t
    static = static_normal_loads(config)
    assert static.hitch == pytest.approx(expected_hitch)
    assert static.axles[0] == pytest.approx(expected_front)
    assert static.axles[:2].sum() / static.axles.sum() == pytest.approx((t.mass + a.mass * geom.b_a / geom.l_a) / (t.mass + a.mass))
    np.testing.assert_allclose(static.wheels[:, 0], static.axles / 2)
    np.testing.assert_allclose(static.wheels.sum(), (a.mass + t.mass) * config.gravity)
    q, qd = independent_to_generalized(np.zeros(8), geom)
    contacts, hitch = wheel_contacts(q, config)
    np.testing.assert_allclose(contacts[:, 0, 1] - contacts[:, 1, 1], [t.track, t.track, a.track])
    np.testing.assert_allclose(hitch, (geom.l_a, 0))
    equilibrium = solve_static_hold(q, config)
    np.testing.assert_allclose(equilibrium.loads.axles, static.axles)
    np.testing.assert_array_equal(equilibrium.balance_residual, 0)


def test_downhill_pitch_roll_and_roll_acceleration_transfer(config):
    q, _ = independent_to_generalized(np.zeros(8), config.geometry)
    tilt = 0.07
    pitch = solve_static_hold(q, config, deck=DeckState(theta=tilt))
    flat = static_normal_loads(config)
    assert pitch.wheels.actual[:2, :, 0].sum() < 0
    assert pitch.loads.hitch > flat.hitch * np.cos(tilt)
    assert pitch.loads.axles[0] > flat.axles[0] * np.cos(tilt)
    roll = solve_static_hold(q, config, deck=DeckState(phi=tilt))
    assert roll.wheels.actual[..., 1].sum() > 0
    assert np.all(roll.loads.wheels[:, 1] > roll.loads.wheels[:, 0])
    accelerating = solve_static_hold(q, config, deck=DeckState(ddphi=0.2))
    assert np.all(accelerating.loads.wheels[:, 0] > accelerating.loads.wheels[:, 1])
    for case in (pitch, roll, accelerating):
        assert case.feasible
        np.testing.assert_allclose(case.balance_residual, 0, atol=1e-9)


def test_left_turn_loads_the_outer_wheels(config):
    model = config.geometry.with_overrides(c_h=-config.geometry.b)
    config = config.with_overrides(geometry=model)
    angle, speed = 0.23, 3.0
    steering = np.arctan(model.l_t / model.l_a * np.sin(angle))
    q, qd, qdd = generalized_reference((0, 0, 0, angle), speed, steering, 0, 0, model)
    result = evaluate_inverse_dynamics(q, qd, qdd, steering, config)
    assert np.all(result.lateral > 0)
    assert np.all(result.loads.wheels[:, 1] > result.loads.wheels[:, 0])


def test_friction_circle_differential_yaw_and_relaxation(config):
    loads = np.array([[70, 110], [80, 95], [0, 150.]])
    wheel = distribute_wheel_forces([90, 35, 0], [35, 40, -55], loads, 0.5)
    assert np.linalg.norm(wheel.actual, axis=-1)[loads > 0].max() <= 75
    assert np.all(wheel.rho_actual[loads > 0] <= 1 + 1e-14)
    assert wheel.rho_demand[0, 0] > 1
    np.testing.assert_array_equal(wheel.actual[2, 0], [0, 0])
    q, qd = independent_to_generalized(np.zeros(8), config.geometry)
    terms = dynamics_terms(q, qd, 0, DeckState(), SurfaceFrame(), config)
    front = wheel.actual[0]
    rear = wheel.actual[1]
    expected = config.geometry.a * front[:, 1].sum() - config.geometry.b * rear[:, 1].sum()
    expected += config.tractor.track / 2 * ((front[1, 0] - front[0, 0]) + (rear[1, 0] - rear[0, 0]))
    assert generalized_tire_force(terms, wheel.actual, config)[2] == pytest.approx(expected)
    assert slip_angle(-0.4, 0.03, 0.05) == slip_angle(0.4, 0.03, 0.05) > 0
    np.testing.assert_allclose(relaxed_slip_step(0.0, [0, 0.5], np.array([0.1, 0.1]), 0.5, 0.2),
                               [-0.04, -0.2 * (1 - np.exp(-0.2))])


def test_yaw_inertia_from_an_analytic_moving_frame_case(config):
    q, qd = independent_to_generalized((0, 0, 0, 0, 1, 0, 0.15, 0.12), config.geometry)
    d = DeckState(phi=0.1, dphi=0.3, dtheta=-0.2, ddtheta=0.06)
    terms = dynamics_terms(q, qd, 0, d, SurfaceFrame(), config)
    for body_index, body in enumerate((config.tractor, config.trailer)):
        ix, iy, iz = body.inertia
        deck_z_accel = -np.sin(d.phi) * d.ddtheta - np.cos(d.phi) * d.dphi * d.dtheta
        expected = iz * deck_z_accel + (iy - ix) * d.dphi * np.cos(d.phi) * d.dtheta
        assert terms.body_moment[body_index, 2] == pytest.approx(expected)


def test_rosenbrock_braking_through_zero_and_step_halving(config):
    plant = Plant(config)
    def run(dt):
        q, qd = independent_to_generalized((0, 0, 0, 0, 0.10, 4e-5, 0, 0), config.geometry)
        state = PlantState(q, qd)
        slip, longitudinal = [], []
        for _ in range(round(0.25 / dt)):
            state, detail = plant.step(state, -0.55 * (config.tractor.mass + config.trailer.mass), 0, dt=dt)
            assert not detail.flags
            assert max(detail.constraints_after) < 1e-10
            np.testing.assert_allclose(detail.damping, detail.damping.T, atol=1e-9)
            assert np.linalg.eigvalsh(detail.damping).min() > -1e-8
            terms = dynamics_terms(state.q, state.qd, 0, DeckState(), plant.frame, config)
            slip.append(np.max(np.abs(terms.w)))
            longitudinal.append(terms.u[1])
        assert min(longitudinal) < 0 < max(longitudinal)
        near_stop = np.abs(longitudinal) < 0.02
        assert np.max(np.asarray(slip)[near_stop]) < 1e-5
        return state

    coarse, fine = run(0.01), run(0.005)
    np.testing.assert_allclose(coarse.q, fine.q, atol=1e-6)
    np.testing.assert_allclose(coarse.qd, fine.qd, atol=1e-5)


def test_static_minimax_and_hysteresis(config):
    total, front_y, rear_y, cap_f, cap_r = -901, 248, 124, 1210, 875
    shift, slope = 110, 0.11
    best = minimax_longitudinal(total, front_y, rear_y, cap_f, cap_r, lateral_shift=shift, lateral_slope=slope)
    def utilization(front):
        transfer = shift + slope * front
        return max(np.hypot(front, front_y - transfer) / cap_f,
                   np.hypot(total - front, rear_y + transfer) / cap_r)
    numerical = minimize_scalar(utilization, method="bounded", bounds=(-2000, 1000))
    assert utilization(best) == pytest.approx(numerical.fun, abs=1e-8)

    plant = Plant(config)
    def creep(speed, held=False):
        q, qd = independent_to_generalized((0, 0, 0.1, 0.2, speed, 0, 0, 0), config.geometry)
        return PlantState(q, qd, hold=held)

    moderate = DeckState(phi=0.1, theta=0.1, ddphi=0.04, dtheta=0.02)
    held, detail = plant.step(creep(0.019), 0, 0.24, moderate, hold=True)
    assert held.hold and not detail.flags
    np.testing.assert_array_equal(held.qd, 0)
    assert not plant.step(creep(0.03), 0, 0, hold=True)[0].hold
    assert plant.step(creep(0.03, True), 0, 0, hold=True)[0].hold
    assert not plant.step(creep(0.045, True), 0, 0, hold=True)[0].hold
    assert not plant.step(held, 0, 0, moderate, hold=False)[0].hold
    slipped, detail = plant.step(held, 0, 0, DeckState(theta=0.57), hold=True)
    assert not slipped.hold and "STATIC_HOLD_INFEASIBLE" in detail.flags
    assert np.linalg.norm(slipped.qd) > 0


def test_hysteresis_threshold_boundary(config):
    plant = Plant(config)
    def state_at(speed, held):
        q, qd = independent_to_generalized((0, 0, 0, 0, speed, 0, 0, 0), config.geometry)
        return PlantState(q, qd, hold=held)

    assert not plant.step(state_at(config.hold_enter, False), 0, 0, hold=True)[0].hold
    assert plant.step(state_at(config.hold_exit, True), 0, 0, hold=True)[0].hold


def test_inverse_batch_matches_scalar_and_forward_kkt(config):
    config = config.with_overrides(front_brake_share=0.63, rolling_resistance=(0.01, 0.01, 0.02))
    frame = SurfaceFrame((5, 5, -3))
    wave = M_dir(SeaState(1.5, 4.7), 1128, 0.71)
    phase = np.linspace(0, 4, 21)
    primitive = MotionPrimitive((4, 8, 0.31, 0.1), config.geometry, 4,
                                 speed_start=0, speed_end=-0.7, steer_start=0.02, steer_end=0.11)
    q, qd, qdd = primitive.evaluate(phase)
    steer = primitive.controls(phase)[0][:, 1]
    deck = wave.sample_at(phase + 71)
    batch = evaluate_inverse_dynamics_batch(q, qd, qdd, steer, config, deck=deck, frame=frame)
    assert batch.rho_wheel.shape == (len(phase), 3, 2)
    assert batch.static[0] and not batch.static[1:].any()
    assert np.all(batch.feasible)
    np.testing.assert_allclose(batch.balance_residual, 0, atol=1e-9)
    for i in range(1, len(phase)):
        scalar = evaluate_inverse_dynamics(q[i], qd[i], qdd[i], steer[i], config, deck=deck[i], frame=frame)
        np.testing.assert_allclose(scalar.rho_wheel, batch.rho_wheel[i], atol=1e-13)
        np.testing.assert_allclose(scalar.loads.wheels, batch.loads.wheels[i], atol=1e-10)
        terms = dynamics_terms(q[i], qd[i], steer[i], deck[i], frame, config)
        forces = generalized_tire_force(terms, scalar.wheels.demanded, config)
        acceleration, hitch = solve_kkt(config, terms, forces)
        np.testing.assert_allclose(acceleration, qdd[i], atol=1e-12)
        np.testing.assert_allclose(hitch, scalar.hitch, atol=1e-9)
        np.testing.assert_allclose(forces + terms.hitch_jacobian.T @ hitch + terms.q_b,
                                   mass_diagonal(config) * qdd[i], atol=1e-9)


def test_plant_coupling_is_one_way_and_noise_only_affects_observation(config):
    wave = M_dir(SeaState(1.5, 5), 345, -0.8, active_channels=("roll",))
    pre = wave.evaluate(13)
    q, qd = independent_to_generalized((0, 0, 0, 0, 0.4, 0, 0, 0), config.geometry)
    original = PlantState(q.copy(), qd.copy())
    plant = Plant(config)
    moving, _ = plant.step(original, 100, 0.1, pre)
    flat, _ = plant.step(original, 100, 0.1)
    assert np.linalg.norm(moving.qd - flat.qd) > 1e-6
    np.testing.assert_array_equal(astuple(wave.evaluate(13)), astuple(pre))
    np.testing.assert_array_equal(np.array(astuple(pre))[[0, 2, 3, 5, 6, 8]], 0)
    assert np.any(plant.observe(original, noise_std=0.1, rng=np.random.default_rng(3)) != np.r_[q, qd])
    np.testing.assert_array_equal(plant.observe(original), np.r_[q, qd])
