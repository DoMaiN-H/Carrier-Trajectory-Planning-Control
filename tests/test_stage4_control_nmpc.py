from dataclasses import replace
from time import perf_counter

import casadi as ca
import numpy as np
import pytest
from shapely.geometry import Point, box

from cts_sim.config import Articulation, Body, PlantConfig, SeaState
from cts_sim.control import (
    ControllerMode, DeckPreviewProvider, ImplicitRadauNMPC, NMPCConfig, SymbolicVehicleModel,
    body_projected_error_8d, compile_or_wrap, compute_backward_riccati_weights, run_closed_loop_tracking,
)
from cts_sim.control.symbolic_model import _RadauTranscription
from cts_sim.dynamics.kinematics import (
    generalized_reference, generalized_to_independent, independent_to_generalized,
)
from cts_sim.dynamics.plant import Plant, PlantState, wheel_contacts
from cts_sim.environment.frames import SurfaceFrame
from cts_sim.environment.geometry import Scene, polygon_disc_cover
from cts_sim.environment.wave_deck import DeckState, M_dir
from cts_sim.planning import PlanTrajectory, Stage2CorridorNLP, VehicleFootprints, compute_corridor_safe_boxes
from cts_sim.planning.stage2_nlp import _mapped_state_error
from cts_sim.prediction import DirectVARPredictor


@pytest.fixture(scope="module")
def vehicle():
    return PlantConfig(Articulation(1., 1.4, -1.7, 2.4, 0.7, (0.8, 0.2)),
                       Body(1900, 0.75, (500, 800, 1200), 1.6),
                       Body(2800, 1., (750, 2000, 2500), 1.9), 0.6)


def test_symbolic_load_transfer_and_continuous_acceleration(vehicle):
    cfg = replace(vehicle, front_brake_share=0.55, rolling_resistance=(0.004, 0.006, 0.005))
    frame = SurfaceFrame((1.5, -3., -2.))
    plant, model = Plant(cfg, frame), SymbolicVehicleModel(cfg, frame)
    cases = (
        ([4., -2., .27, .018, 1.3, .002, .007, .003], [600, .031],
         DeckState(phi=.067, theta=-.034)),
        ([7., 8., -.58, -.017, -1.6, -.005, .009, -.005], [1200, -.021],
         DeckState(.01, -.051, .026, .11, .009, .016, -.166, .007, -.009)),
        ([-2., 1., .13, .014, -1.2, .007, -.004, .002], [-800, -.024],
         DeckState(-.16, .041, -.039, .05, -.013, .015, .224, -.011, .013)),
    )
    load_error = acc_error = 0.
    for x, command, deck in cases:
        q, qd = independent_to_generalized(x, cfg.geometry)
        # Plant adds dt*damping to its mass matrix. Its continuous unsaturated
        # limit is the acceleration modeled by the collocation transcription.
        _, numerical = plant.step(PlantState(q, qd), *command, deck, dt=1e-10)
        assert not numerical.flags
        h = 1e-6
        a = numerical.acceleration
        expected = (generalized_to_independent(q + h * qd, qd + h * a, cfg.geometry)
                    - generalized_to_independent(q - h * qd, qd - h * a, cfg.geometry)) / (2*h)
        dx, loads, hitch, forces = model.rhs_fn(x, command, list(vars(deck).values()))
        expected_load = numerical.loads.wheels.ravel()
        load_error = max(load_error, np.max(np.abs(np.asarray(loads).ravel() / expected_load - 1)))
        assert float(hitch) == pytest.approx(numerical.loads.hitch, rel=1e-3)
        acc_error = max(acc_error, np.max(np.abs(np.asarray(dx).ravel() - expected)))
        sigma = np.linspace(0, 100, 6)
        g = model.friction_circle_residuals(x, command, list(vars(deck).values()), sigma)
        np.testing.assert_allclose(np.asarray(g).ravel(), np.sum(np.asarray(forces)**2, axis=1)
                                   - (cfg.mu * np.asarray(loads).ravel() + sigma)**2, rtol=1e-13)
    print(f"maximum symbolic wheel-load error {load_error:.6%}, derivative error {acc_error:.3g}")
    assert load_error < 0.001
    assert acc_error < 1e-4


def test_radau_low_speed_and_exact_discrete_jacobians(vehicle):
    model = SymbolicVehicleModel(vehicle)
    x = np.array((1., 2., .1, .001, .01, .002, -.001, .004))
    u = np.array((49., .013))
    d1, d2 = np.zeros(9), np.zeros(9)
    d2[[1, 2]] = (.001, -.001)
    dt = .1
    end, a, b = model.radau2_step_and_jacobians(x, u, d1, d2, dt)
    perturbations = np.r_[np.full(8, 1e-6), 1e-3, 1e-6]
    numeric = np.empty((8, 10))
    for i, h in enumerate(perturbations):
        point = np.r_[x, u]
        point[i] += h
        plus = model._solve_stages(point[:8], point[8:], d1, d2, dt)[8:]
        point[i] -= 2*h
        minus = model._solve_stages(point[:8], point[8:], d1, d2, dt)[8:]
        numeric[:, i] = (plus - minus) / (2*h)
    assert np.max(np.abs(np.column_stack((a, b)) - numeric)) < 1e-6
    stages = model._solve_stages(x, u, d1, d2, dt).reshape(2, 8)
    r = model.radau2_residuals(x, *stages, u, d1, d2, dt)
    assert np.max(np.abs(np.asarray(r))) < 1e-10
    assert np.isfinite(end).all()

    # Compare local amplification of the fast, stable tire mode near rest.
    xs = ca.SX.sym("state", 8)
    rhs = model.rhs_fn(xs, np.zeros(2), d1)[0]
    tangent = ca.Function("rhs_tangent", [xs], [ca.jacobian(rhs, xs)])
    rest = np.array((0., 0., 0., 0., .01, 0., 0., 0.))
    z = dt * np.linalg.eigvals(np.asarray(tangent(rest))).real.min()
    amplification_rk4 = abs(1 + z + z**2/2 + z**3/6 + z**4/24)
    amplification_radau = abs((1 + z/3) / (1 - 2*z/3 + z**2/6))
    assert amplification_rk4 > 100
    assert amplification_radau < 0.1


def test_projected_error_uses_reference_axes_and_wraps_both_angles(monkeypatch):
    ref = np.array((3., 2., np.pi - .01, -np.pi + .02, 1., .4, .2, .3))
    actual = np.array((2., 4., -np.pi + .03, np.pi - .04, 1.2, .5, .25, .27))
    c, s = np.cos(ref[2]), np.sin(ref[2])
    rotation = np.array(((c, s), (-s, c)))
    ca_yaw, sa_yaw = np.cos(actual[2]), np.sin(actual[2])
    velocity = np.array(((ca_yaw, -sa_yaw), (sa_yaw, ca_yaw))) @ actual[4:6]
    expected = np.r_[rotation @ [-1., 2.], .04, -.06, rotation @ velocity - ref[4:6], .05, -.03]
    scales = np.arange(1, 9)
    np.testing.assert_allclose(body_projected_error_8d(actual, ref, scales), expected / scales, atol=1e-15)
    x, r = ca.SX.sym("x", 8), ca.SX.sym("ref", 8)
    error = ca.Function("projected", [x, r], [body_projected_error_8d(x, r, scales)])
    monkeypatch.setattr("cts_sim.control.symbolic_model.shutil.which", lambda _: None)
    assert compile_or_wrap(error, "projected", enable_codegen=True) is error
    np.testing.assert_allclose(np.asarray(error(actual, ref)).ravel(), expected / scales, atol=1e-15)


def _out_and_back(vehicle, wait):
    # Straight out-and-back path with room to resolve sway and a nearby obstacle.
    hold_end = [3. + wait] if wait else []
    t = np.r_[np.linspace(0, 3., 13), hold_end, wait + np.linspace(3.25, 6., 12)]
    qtime = np.clip((t - (3. + wait)) / 3, 0, 1)
    ptime = np.minimum(t / 3, 1)
    forward, reverse = 0.65, 0.48
    v = forward * np.sin(np.pi * ptime)**2 - reverse * np.sin(np.pi * qtime)**2
    a = (forward * np.pi/3 * np.sin(2*np.pi * ptime)
         - reverse * np.pi/3 * np.sin(2*np.pi * qtime))
    x = 9 + 1.5 * (forward * (ptime - np.sin(2*np.pi*ptime)/(2*np.pi))
                   - reverse * (qtime - np.sin(2*np.pi*qtime)/(2*np.pi)))
    start = 500.
    y, yaw, beta = np.full(len(t), 6.), np.zeros(len(t)), np.zeros(len(t))
    q, qd, qdd = generalized_reference(np.column_stack((x,y,yaw,beta)), v, 0., a, 0., vehicle.geometry)
    plan = PlanTrajectory(start+t, x, y, yaw, beta, v, yaw, q, qd, qdd, yaw, np.ones(len(t)))
    scene = Scene(box(0, 0, 30, 16), box(10.6, 9.5, 14., 11.))
    footprints = VehicleFootprints(box(-2., -1.05, 2.4, 1.05), box(-0.3, -0.9, 3., 0.9))
    frame = SurfaceFrame((8., 7., -3.))
    stage = Stage2CorridorNLP(scene, vehicle, footprints, frame=frame)
    return stage, plan


@pytest.mark.parametrize("n", [1, 20])
@pytest.mark.parametrize("parametric", [False, True])
def test_mapped_radau_matches_scalar_constraint_layout(vehicle, n, parametric):
    stage, _ = _out_and_back(vehicle, wait=0.)
    cfg = stage.config
    node = stage.model._node_function(stage.footprints, cfg.F_d_max)
    coordinates = node.size1_out(2)
    rng = np.random.default_rng(9)
    decisions = rng.uniform(-0.1, 0.1, (24, n))
    decisions[[4, 12]] += 0.6
    decisions[18:] += 0.1
    x0 = rng.uniform(-0.05, 0.05, 8)
    x0[4] = 0.5
    steer = 0.025
    deck = rng.uniform(-0.02, 0.02, (9, 2*n))
    dt = np.linspace(0.07, 0.1, n)
    low = rng.uniform(-0.3, 0.3, (coordinates, 2*n))
    high = low + rng.uniform(0.2, 2., low.shape)
    high[0, 0] = low[0, 0]  # Exercise the normalization floor.

    inputs = [ca.DM(x0), steer, ca.DM(deck), dt, ca.DM(low), ca.DM(high)]
    values = [ca.vec(ca.DM(value)) for value in inputs]
    if parametric:
        p = ca.MX.sym("parameters", sum(value.numel() for value in values))
        cuts = np.cumsum([0, *(value.numel() for value in values)]).tolist()
        x, previous, d, step, lower, upper = ca.vertsplit(p, cuts)
        inputs = [x, previous, ca.reshape(d, 9, 2*n), step,
                  ca.reshape(lower, coordinates, 2*n), ca.reshape(upper, coordinates, 2*n)]
    layout = _RadauTranscription(stage.model, stage.footprints, cfg, n, *inputs[:4], box_bounds=inputs[4:])
    graph = layout.problem(0.)
    args = [graph["x"], p] if parametric else [graph["x"]]
    evaluation = ca.Function("evaluate_layout", args, [
        graph["g"], ca.horzcat(*layout.states), ca.horzcat(*layout.commands), ca.horzcat(*layout.slacks),
    ])
    point = ca.vec(ca.DM(decisions))
    result = evaluation(point, ca.vertcat(*values)) if parametric else evaluation(point)

    commands = decisions[16:18] * np.array([[cfg.F_d_max], [cfg.delta_max]])
    slacks = decisions[18:] / np.sqrt(cfg.w_sigma)
    np.testing.assert_allclose(np.asarray(result[1]), np.column_stack((x0, decisions[8:16])), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(result[2]), commands, rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(result[3]), slacks, rtol=0, atol=1e-13)
    expected = []
    x = x0
    previous = steer
    for i, (a, b, u, slack) in enumerate(zip(decisions[:8].T, decisions[8:16].T, commands.T, slacks.T)):
        fa, ga, ca_xy = node(a, u, deck[:, 2*i], slack)
        fb, gb, cb_xy = node(b, u, deck[:, 2*i+1], slack)
        bounds = slice(2*i, 2*i+2)
        midpoint = (low[:, bounds] + high[:, bounds]) / 2
        halfwidth = np.maximum((high[:, bounds] - low[:, bounds]) / 2, 1e-6)
        ca_xy, cb_xy = ca.horzsplit((ca.horzcat(ca_xy, cb_xy) - midpoint) / halfwidth)
        expected.append(ca.vertcat(a - x - dt[i] * (5*fa - fb) / 12,
                                   b - x - dt[i] * (3*fa + fb) / 4,
                                   ga, ca_xy, gb, cb_xy, u[1] - previous))
        x, previous = b, u[1]
    np.testing.assert_allclose(np.asarray(result[0]), np.asarray(ca.vertcat(*expected)), rtol=0, atol=1e-13)


@pytest.mark.parametrize("n", [1, 20])
def test_mapped_state_error_matches_scalar(n):
    rng = np.random.default_rng(19)
    states, refs = rng.uniform(-2., 2., (2, 8, n))
    states[2:4, 0], refs[2:4, 0] = (-np.pi + 0.03, np.pi - 0.04), (np.pi - 0.01, -np.pi + 0.02)
    scales = (0.5, 0.5, 0.08, 0.15, 0.5, 0.2, 0.1, 0.1)
    x = ca.MX.sym("states", 8, n)
    r = ca.DM(refs)
    mapped = _mapped_state_error(x, r, scales)
    scalar = ca.horzcat(*(body_projected_error_8d(x[:, i], r[:, i], scales) for i in range(n)))
    evaluate = ca.Function("compare_state_errors", [x], [mapped, scalar])
    actual, expected = evaluate(states)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=0, atol=1e-14)


def test_stage2_mapped_large_horizon(vehicle, monkeypatch):
    stage, _ = _out_and_back(vehicle, wait=0.)
    n = 200
    dt = np.full(n, stage.config.Ts)
    seed = np.zeros((n+1, 8))
    seed[:, 0] = 9. + 0.5 * np.r_[0., np.cumsum(dt)]
    seed[:, 1], seed[:, 4] = 6., 0.5
    node_seed = seed[1:].repeat(2, axis=0)
    node_seed[::2, 0] -= (2/3) * dt * seed[:-1, 4]
    deck = np.zeros((2*n, 9))
    inputs = np.zeros((n, 2))
    node = stage.model._node_function(stage.footprints, stage.config.F_d_max)
    low = np.full((2*n, node.size1_out(2)), -30.)
    high = -low

    nlpsol = ca.nlpsol

    def check_graph(name, plugin, nlp, options):
        graph = ca.Function("stage2_graph", [nlp["x"]], [nlp["f"], nlp["g"]])
        # Bound the outer MX graph rather than imposing a wall-clock limit on CI hardware.
        assert graph.n_nodes() < n
        return nlpsol(name, plugin, nlp, options)

    monkeypatch.setattr(ca, "nlpsol", check_graph)
    started = perf_counter()
    states, commands, _, residual = stage._solve_segment(
        seed, node_seed, inputs, deck, dt, 0., 1, low, high, capture=False,
    )
    print(f"Stage-2 {n}-step build and solve {perf_counter() - started:.3f} s, Radau residual {residual:.3g}")
    assert residual < 1e-10
    assert states.shape == (2*n, 8)
    assert commands.shape == (n, 2)


@pytest.fixture(scope="module")
def corridor(vehicle):
    stage, plan = _out_and_back(vehicle, wait=0.5)
    snapshot = stage.solve(plan)
    assert snapshot.success, snapshot.failure_reason
    motion = M_dir(SeaState(1.2, 7.5), 1729, np.deg2rad(45))
    # All training samples precede the decision at t=500 s.
    predictor = DirectVARPredictor(p=16, alpha=1e-7, max_horizon=16)
    predictor.fit(motion.sample_at(np.arange(0., 495., 0.25)))
    return stage, plan, snapshot, motion, predictor


@pytest.mark.parametrize(("two_layer", "coordinates"), [(False, 28), (True, 42)])
def test_arbitrary_disc_count_14disc_stage2_and_nmpc(corridor, two_layer, coordinates):
    stage, plan, _, _, _ = corridor
    trailer = stage.footprints.trailer_polygon
    cuts = np.linspace(trailer.bounds[0], trailer.bounds[2], 13)[1:-1]
    footprints = replace(
        stage.footprints, trailer_discs=polygon_disc_cover(trailer, cuts),
        use_two_layer_deck_boundary=two_layer,
    )
    assert (len(footprints.trailer_discs), len(footprints.tractor_discs)) == (12, 2)
    stage = Stage2CorridorNLP(
        stage.scene, stage.plant, footprints, stage.config, sdf=stage.sdf, symbolic_model=stage.model,
    )
    coarse_states = np.column_stack((plan.x_M, plan.y_M, plan.psi_A, plan.beta))
    safe_boxes = compute_corridor_safe_boxes(stage.sdf, coarse_states, footprints, stage.plant, stage.config)
    assert safe_boxes.x_min.shape == (len(plan.t), 14)

    snapshot = stage.solve(plan, source_mode="P_flat")
    assert snapshot.success, snapshot.failure_reason
    assert snapshot.collocation_residual_max < 1e-6
    assert snapshot.safe_boxes.x_min.shape == (len(snapshot.t), 14)

    controller = ImplicitRadauNMPC(stage.model, snapshot, footprints, NMPCConfig(N_steps=4))
    horizon = controller.horizon(0)
    assert horizon > 0
    lower, upper = controller._box_bounds(0, horizon)
    assert lower.shape == upper.shape == (2 * horizon, coordinates // 2, 2)
    step = controller.command(snapshot.x8[0], 0, snapshot.u[0], np.zeros((2 * horizon, 9)))
    assert not step.solver_failed and not step.used_fallback
    assert np.isfinite(step.u).all()


def test_stage2_zero_wait_reversal_on_tilted_deck(vehicle):
    stage, plan = _out_and_back(vehicle, wait=0.)
    deck = np.array(list(vars(DeckState(phi=-0.003, theta=0.002)).values()))
    history = np.tile(deck, (64, 1))
    predictor = DirectVARPredictor(p=2, max_horizon=24).fit(history)
    snapshot = stage.solve(plan, source_mode="P1", history_samples=history, predictor=predictor)

    assert snapshot.success, snapshot.failure_reason
    assert [segment.phase for segment in snapshot.segments] == ["forward", "reverse"]
    np.testing.assert_allclose(snapshot.deck_nominal, np.broadcast_to(deck, snapshot.deck_nominal.shape))
    assert np.max(np.abs(snapshot.u[:, 0])) < 15000.

    cusp = snapshot.segments[0].stop
    assert not snapshot.static_reset[cusp]
    np.testing.assert_array_equal(snapshot.x8[cusp], snapshot.radau_x8[2*cusp - 1])
    assert snapshot.x8[cusp, 4] == pytest.approx(0., abs=1e-9)
    assert abs(snapshot.x8[cusp, 5]) > 1e-8


class _MutatedFuture:
    def __init__(self, motion, cutoff):
        self.motion, self.cutoff = motion, cutoff

    def sample_at(self, times):
        times = np.asarray(times)
        returned = self.motion.sample_at(times)
        # Perturb just one acceleration to keep the replay physically integrable.
        returned[..., 6] += np.where(times > self.cutoff, .3, 0.)
        return returned


def test_stage2_conservative_boxes_radau_residual_and_frozen_causality(corridor):
    stage, plan, snapshot, motion, predictor = corridor
    assert [s.phase for s in snapshot.segments] == ["forward", "hold", "reverse"]
    assert snapshot.t[-1] == plan.t[-1]
    assert snapshot.safe_boxes.x_min.shape == (len(snapshot.t), 8)
    assert snapshot.min_solid_clearance_m >= stage.config.d_safe
    assert snapshot.min_deck_edge_margin_m >= stage.config.d_edge
    assert snapshot.terminal_eval_error_m <= 0.5
    assert snapshot.terminal_heading_error_deg <= 1.
    assert np.count_nonzero(snapshot.deck_nominal) == 0
    with pytest.raises(ValueError):
        snapshot.x8.setflags(write=True)

    residual = 0.
    for i, x in enumerate(snapshot.x8):
        discs = np.asarray(stage.model.disc_centers_symbolic(x, stage.footprints))
        assert ((discs >= snapshot.safe_boxes.lower[i] - 1e-7)
                & (discs <= snapshot.safe_boxes.upper[i] + 1e-7)).all()
    for i, x in enumerate(snapshot.radau_x8):
        discs = np.asarray(stage.model.disc_centers_symbolic(x, stage.footprints))
        q, _ = independent_to_generalized(x, stage.plant.geometry)
        wheels, hitch = wheel_contacts(q, stage.plant)
        contacts = np.vstack((wheels.reshape(6, 2), hitch))
        np.testing.assert_allclose(np.asarray(stage.model.contact_centers_symbolic(x)), contacts, atol=1e-12)
        for centers, boxes in ((discs, snapshot.radau_boxes), (contacts, snapshot.contact_boxes)):
            assert ((centers >= boxes.lower[i] - 1e-7) & (centers <= boxes.upper[i] + 1e-7)).all()
    one_layer = replace(stage.footprints, use_two_layer_deck_boundary=False)
    edge_boxes = compute_corridor_safe_boxes(stage.sdf, snapshot.x8, one_layer, stage.plant)
    radii = np.array([d.radius for d in (*one_layer.trailer_discs, *one_layer.tractor_discs)])
    for low, high, radius in zip(edge_boxes.lower[0], edge_boxes.upper[0], radii):
        corners = [(x, y) for x in (low[0], high[0]) for y in (low[1], high[1])]
        d = np.min([stage.scene.deck.boundary.distance(Point(xy)) for xy in corners])
        assert d >= radius + stage.config.d_edge
    for segment in snapshot.segments:
        for k in range(segment.start, segment.stop):
            a, b = snapshot.radau_x8[2*k:2*k+2]
            if segment.phase == "hold":
                np.testing.assert_array_equal(snapshot.x8[k], b)
                np.testing.assert_array_equal(b[4:], 0.)
                continue
            assert np.array_equal(b, snapshot.x8[k+1])
            sign = 1 if segment.phase == "forward" else -1
            assert min(sign * a[4], sign * b[4]) >= -1e-9
            assert sign * (9*a[4] - 4*snapshot.x8[k, 4] - b[4]) / 4 >= -1e-8
            d1, d2 = snapshot.deck_nominal[2*k:2*k+2]
            r = stage.model.radau2_residuals(snapshot.x8[k], a, b, snapshot.u[k], d1, d2,
                                            snapshot.t[k+1] - snapshot.t[k])
            residual = max(residual, np.max(np.abs(np.asarray(r))))
    print(f"Stage-2 collocation residual {residual:.3g}; terminal errors "
          f"{snapshot.terminal_eval_error_m:.3g} m, {snapshot.terminal_heading_error_deg:.3g} deg")
    assert residual < 1e-6
    assert snapshot.collocation_residual_max < 1e-6

    class UnreadableDeck:
        def sample_at(self, times):
            pytest.fail("P_flat read deck data")

    assert stage.solve(plan, deck_motion=UnreadableDeck()).snapshot_id == snapshot.snapshot_id
    settings = dict(source_mode="P1", predictor=predictor, H_d=3.)
    nominal = stage.solve(plan, deck_motion=motion, **settings)
    mutated = stage.solve(plan, deck_motion=_MutatedFuture(motion, plan.t[0]), **settings)
    assert nominal.failure_reason is None
    assert mutated.failure_reason is None
    assert nominal.success and mutated.success
    assert np.any(nominal.deck_nominal != 0.)
    assert nominal.snapshot_id == mutated.snapshot_id
    assert np.any(nominal.static_reset)
    for k in np.flatnonzero(nominal.static_reset):
        pre_capture = nominal.radau_x8[2*k-1]
        speeds = np.sqrt(np.asarray(stage.model.axle_speeds_squared_symbolic(pre_capture)).ravel())
        assert speeds.max() < stage.plant.hold_enter
        np.testing.assert_array_equal(nominal.x8[k, 4:], 0.)


def test_riccati_eigenvalues_decrease_margin_and_tail(corridor, monkeypatch):
    stage, _, snapshot, _, _ = corridor
    cfg = NMPCConfig()
    import cts_sim.control.nmpc as nmpc
    real_dare = nmpc.solve_discrete_are
    calls, seen = [], []
    step = stage.model.radau2_step_and_jacobians

    def record_dare(*args, **kwargs):
        calls.append(seen[-1])
        return real_dare(*args, **kwargs)

    def record_step(x, *args):
        seen.append(x[4])
        return step(x, *args)

    monkeypatch.setattr(nmpc, "solve_discrete_are", record_dare)
    monkeypatch.setattr(stage.model, "radau2_step_and_jacobians", record_step)
    certificate = compute_backward_riccati_weights(stage.model, snapshot, cfg)
    assert len(calls) == len(certificate.intervals) == 2
    assert np.min(np.abs(seen)) >= cfg.v_ctrl_min
    controller = ImplicitRadauNMPC(stage.model, snapshot, stage.footprints, cfg, certificate=certificate)
    min_eigen, min_margin = np.inf, np.inf
    for first, last in certificate.intervals:
        for k in range(first, last+1):
            p = certificate.P[k]
            following = certificate.P[min(k+1, last)]
            ac = certificate.A_c[k]
            margin = p - ac.T @ following @ ac - certificate.D[k]
            min_eigen = min(min_eigen, np.linalg.eigvalsh(p).min())
            min_margin = min(min_margin, np.linalg.eigvalsh(margin).min())
    print(f"Riccati minimum eigenvalue {min_eigen:.6g}, minimum decrease margin {min_margin:.6g}")
    assert min_eigen > 0.
    assert min_margin >= cfg.epsilon_decay_margin - 1e-7
    for segment in snapshot.segments:
        if segment.phase == "hold":
            assert controller.horizon(segment.start) == 0
        else:
            assert controller.horizon(segment.stop-1) == 1
            assert certificate.tail_mask[segment.stop-1]
    assert (np.abs(snapshot.x8[certificate.tail_mask, 4]) < cfg.v_ctrl_min).all()


def test_hold_brake_uses_causal_deck_feedforward(corridor):
    stage, _, snapshot, motion, predictor = corridor
    config = NMPCConfig()
    controller = ImplicitRadauNMPC(stage.model, snapshot, stage.footprints, config)
    k = next(segment.start for segment in snapshot.segments if segment.phase == "hold")
    assert controller.horizon(k) == 0
    x = snapshot.x8[k].copy()
    x[4] = .025
    previous_u = snapshot.u[k-1]
    damping = -config.hold_brake_gain * x[4]
    t_k = snapshot.t[k]
    dt = snapshot.t[k+1] - t_k
    deck = np.array([list(vars(DeckState(theta=.08)).values())])
    step = controller.command(x, k, previous_u, deck)
    drift = float(stage.model.rhs_fn(x, [0., step.u[1]], deck[0])[0][4])
    mass = stage.plant.tractor.mass + stage.plant.trailer.mass
    assert drift > 0.
    brake_gain = max(config.hold_brake_gain, mass / max(2.0 * dt, 1e-3))
    assert brake_gain > config.hold_brake_gain
    expected_drive = np.clip(-brake_gain * x[4] - mass * drift, -config.F_d_max, config.F_d_max)
    assert step.u[0] == pytest.approx(expected_drive)
    assert float(stage.model.rhs_fn(x, step.u, deck[0])[0][4]) < 0.
    assert step.hold and not step.used_fallback and not step.solver_failed
    assert step.V_star == step.slack_max == 0.
    for missing in (np.empty((0, 9)), None):
        legacy = controller.command(x, k, previous_u, missing)
        assert legacy.u[0] == pytest.approx(damping)
        assert float(stage.model.rhs_fn(x, legacy.u, deck[0])[0][4]) > 0.

    commands = []
    for source in (motion, _MutatedFuture(motion, t_k)):
        provider = DeckPreviewProvider(ControllerMode.C1, source, predictor=predictor, H_d=3.)
        preview = provider.preview(t_k, 1, durations=(dt,))
        commands.append(controller.command(x, k, previous_u, preview).u)
    np.testing.assert_array_equal(*commands)


def test_causal_preview_nodes_and_forecast_transition(corridor):
    _, _, snapshot, motion, predictor = corridor
    time = snapshot.t[3]
    history = motion.sample_at(time - 0.25*np.arange(479, -1, -1))
    for mode in (ControllerMode.C0_zoh, ControllerMode.C0_mean, ControllerMode.C1, ControllerMode.C_oracle):
        options = dict(predictor=predictor, H_d=1., transition_s=1.)
        clean = DeckPreviewProvider(mode, motion, **options).preview(time, 30)
        after = DeckPreviewProvider(mode, _MutatedFuture(motion, time), **options).preview(time, 30)
        assert clean.shape == (60, 9)
        if mode == ControllerMode.C_oracle:
            offsets = (0.1 * (np.arange(30)[:, None] + [1/3, 1.])).ravel()
            np.testing.assert_allclose(clean, motion.sample_at(time + offsets), atol=1e-14)
            assert not np.array_equal(clean, after)
        else:
            assert clean.tobytes() == after.tobytes()
        if mode == ControllerMode.C0_zoh:
            np.testing.assert_array_equal(clean, np.broadcast_to(history[-1], clean.shape))
        elif mode == ControllerMode.C0_mean:
            offset = 0.1/3
            np.testing.assert_allclose(clean[0], history.mean(axis=0)
                                       + np.exp(-offset)*(history[-1]-history.mean(axis=0)), atol=1e-14)
        elif mode == ControllerMode.C1:
            np.testing.assert_allclose(clean[-1], history.mean(axis=0), atol=1e-14)


def test_shifted_fallback_is_checked_under_current_constraints(corridor, monkeypatch):
    stage, _, snapshot, _, _ = corridor
    config = NMPCConfig(N_steps=4)
    controller = ImplicitRadauNMPC(stage.model, snapshot, stage.footprints, config)
    k = controller.certificate.intervals[0][0]
    assert controller.certificate.cruise_mask[k+4]
    np.testing.assert_array_equal(controller._terminal_weight(k+4), controller.certificate.P[k+4])
    preview = np.zeros((8, 9))
    first = controller.command(snapshot.x8[k], k, snapshot.u[k-1], preview)
    assert not first.solver_failed and not first.used_fallback
    assert len(controller._solvers) == 1

    def timeout(**kwargs):
        raise RuntimeError("Simulated optimizer timeout")

    monkeypatch.setattr(controller._solvers[4], "solve", timeout)
    fallback = controller.command(snapshot.x8[k+1], k+1, first.u, preview)
    assert fallback.used_fallback and not fallback.solver_failed
    assert np.isfinite(fallback.V_star) and np.isfinite(fallback.predicted_next_z).all()
    displaced = snapshot.x8[k+2].copy()
    displaced[1] += 50.
    failed = controller.command(displaced, k+2, fallback.u, preview)
    assert failed.solver_failed and not failed.used_fallback
    assert abs(failed.u[1] - fallback.u[1]) <= config.delta_rate_max * config.Ts + 1e-12


def test_tracking_ladder_on_one_snapshot_and_future_mutation(corridor):
    stage, _, snapshot, motion, predictor = corridor
    plant = Plant(stage.plant, stage.model.frame)
    config = NMPCConfig()
    certificate = compute_backward_riccati_weights(stage.model, snapshot, config)
    common = dict(config=config, predictor=predictor, H_d=3., symbolic_model=stage.model,
                  certificate=certificate)
    results = {}
    cutoff_index = 5
    cutoff = snapshot.t[cutoff_index]

    class PrefixComplete(Exception):
        pass

    class RecordingPlant(Plant):
        def __init__(self):
            super().__init__(plant.config, plant.frame)
            self.commands = []

        def step(self, state, drive, steer, *args, **kwargs):
            if (len(self.commands) <= cutoff_index
                    and abs(state.t - snapshot.t[len(self.commands)]) < 1e-9):
                self.commands.append((drive, steer))
                if len(self.commands) == cutoff_index + 1:
                    raise PrefixComplete
            return super().step(state, drive, steer, *args, **kwargs)

    for mode in ControllerMode:
        result = run_closed_loop_tracking(plant, stage.scene, stage.footprints, snapshot, motion, mode, **common)
        assert result.snapshot_id == snapshot.snapshot_id
        assert result.x8_ref is snapshot.x8
        assert result.x8_actual.shape == snapshot.x8.shape
        assert result.t[-1] == snapshot.t[-1]
        assert not result.collided and not result.deck_violated and not result.offload_events
        assert np.any(result.hold_engaged & (result.phase == "hold")), mode
        assert not result.hold_failed, mode
        first_reverse = next(segment.start for segment in snapshot.segments if segment.phase == "reverse")
        assert result.eta_norm[first_reverse] == 0.
        for field in ("xi_norm", "eta_norm", "V_star", "delta_V_star", "rho_wheel_max",
                      "wheel_loads_6", "terminal_e_p_m", "terminal_e_psi_deg"):
            assert np.isfinite(getattr(result, field)).all(), (mode, field)
        assert result.terminal_passed == (result.terminal_e_p_m <= 0.5 and result.terminal_e_psi_deg <= 1.)
        assert result.solver_failures == 0, (mode, np.flatnonzero(result.solver_failed))
        results[mode] = result
        moving = result.phase[:-1] != "hold"
        print(f"{mode.value}: RMS normalized error {np.sqrt(np.mean(result.error_norm**2)):.5f}, "
              f"terminal {result.terminal_e_p_m:.5f} m / {result.terminal_e_psi_deg:.5f} deg, "
              f"median step {1000*np.median(result.solve_time_s[:-1][moving]):.2f} ms, "
              f"hold {not result.hold_failed}")
        if mode != ControllerMode.C_oracle:
            recorder = RecordingPlant()
            with pytest.raises(PrefixComplete):
                run_closed_loop_tracking(recorder, stage.scene, stage.footprints, snapshot,
                                         _MutatedFuture(motion, cutoff), mode, **common)
            assert result.u_cmd[:cutoff_index+1].tobytes() == np.asarray(recorder.commands).tobytes()
    for predictive in (ControllerMode.C1, ControllerMode.C_oracle):
        for baseline in (ControllerMode.C_kin, ControllerMode.C0_zoh, ControllerMode.C0_mean):
            assert np.mean(results[predictive].error_norm**2) < 0.99*np.mean(results[baseline].error_norm**2)
