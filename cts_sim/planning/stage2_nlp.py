"""Causal dynamic refinement of a coarse time-parameterized corridor."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import casadi as ca
import numpy as np
from scipy.interpolate import PchipInterpolator

from ..dynamics.symbolic import IPOPT_QUIET, RADAU_NODES, SymbolicVehicleModel, _RadauTranscription
from ..dynamics.symbolic import body_projected_error_8d
from ..dynamics.inverse_dynamics import solve_static_hold
from ..dynamics.kinematics import generalized_to_independent, independent_to_generalized, reconstruct_pose, terminal_errors
from ..dynamics.plant import wheel_contacts
from ..environment.frames import SurfaceFrame
from ..environment.wave_deck import DeckState
from ..prediction.predictors import ConditionalDeckDistribution


def _frozen_array(values):
    values = np.ascontiguousarray(values)
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


@dataclass(frozen=True)
class Stage2Config:
    Ts: float = 0.10
    w_sigma: float = 10000.0
    F_d_max: float = 40000.0
    delta_max: float = np.deg2rad(35)
    delta_rate_max: float = np.deg2rad(20)
    beta_max: float = np.deg2rad(65)
    d_safe: float = 0.80
    d_edge: float = 0.80
    box_expand_step: float = 0.25
    max_box_half_width: float = 6.0
    ipopt_max_iter: int = 200
    ipopt_tol: float = 1e-6
    default_sdf_resolution: float = 0.25
    state_scales: tuple[float, ...] = (0.5, 0.5, 0.08, 0.15, 0.5, 0.2, 0.1, 0.1)
    w_u_dev: float = 0.05
    w_du: float = 0.1
    w_terminal: float = 20.0
    position_tol_m: float = 0.5
    heading_tol_deg: float = 1.0
    capture_speed_margin: float = 0.95
    ipopt_bound_relax_factor: float = 1e-08
    ipopt_constr_viol_tol: float = 1e-07
    ipopt_acceptable_tol: float = 0.0001
    ipopt_acceptable_constr_viol_tol: float = 1e-06
    ipopt_acceptable_iter: int = 5
    collocation_residual_tol: float = 1e-06
    constraint_check_tol: float = 1e-07

    def __post_init__(self):
        positive = (self.Ts, self.w_sigma, self.F_d_max, self.delta_max, self.delta_rate_max,
                    self.beta_max, self.box_expand_step, self.max_box_half_width, self.ipopt_tol,
                    self.default_sdf_resolution, self.position_tol_m, self.heading_tol_deg,
                    self.capture_speed_margin, self.ipopt_constr_viol_tol, self.ipopt_acceptable_tol,
                    self.ipopt_acceptable_constr_viol_tol, self.collocation_residual_tol,
                    self.constraint_check_tol, *self.state_scales)
        nonnegative = (self.d_safe, self.d_edge, self.w_u_dev, self.w_du, self.w_terminal,
                       self.ipopt_bound_relax_factor)
        if (not np.isfinite((*positive, *nonnegative)).all() or min(positive) <= 0 or min(nonnegative) < 0
                or self.delta_max >= np.pi/2 or self.capture_speed_margin > 1
                or len(self.state_scales) != 8 or self.ipopt_max_iter < 1 or self.ipopt_acceptable_iter < 0):
            raise ValueError("Invalid corridor discretization, bounds, or solver settings")


@dataclass(frozen=True, eq=False)
class CorridorSafeBoxes:
    x_min: np.ndarray
    x_max: np.ndarray
    y_min: np.ndarray
    y_max: np.ndarray

    def __post_init__(self):
        for name in ("x_min", "x_max", "y_min", "y_max"):
            object.__setattr__(self, name, _frozen_array(getattr(self, name)))
        arrays = (self.x_min, self.x_max, self.y_min, self.y_max)
        if (self.x_min.ndim != 2 or any(value.shape != self.x_min.shape for value in arrays)
                or any(not np.isfinite(value).all() for value in arrays)
                or np.any(self.x_min > self.x_max) or np.any(self.y_min > self.y_max)):
            raise ValueError("Boxes require finite ordered (time, point) bounds")

    @property
    def lower(self):
        return np.stack((self.x_min, self.y_min), axis=-1)

    @property
    def upper(self):
        return np.stack((self.x_max, self.y_max), axis=-1)

    def contains(self, centers, *, atol=0.):
        return np.all((centers >= self.lower - atol) & (centers <= self.upper + atol), axis=-1)


def _expand_boxes(sdf, centers, radius, layer, config):
    """Certify each complete rectangle by a distance lower bound at its midpoint."""
    if not np.isfinite(centers).all():
        raise ValueError("Coarse corridor centers must be finite")
    if layer == "solid" and np.isposinf(sdf.solid[0, 0]):
        width = config.max_box_half_width
        return centers - width, centers + width
    if not np.all(sdf.lookup(centers, layer=layer, conservative=True) >= radius):
        raise ValueError(f"Coarse corridor has insufficient conservative {layer} clearance")
    lower, upper = centers.copy(), centers.copy()
    extents = np.zeros((*centers.shape[:-1], 4))
    for _ in range(int(np.ceil(config.max_box_half_width / config.box_expand_step))):
        changed = False
        for side in range(4):
            axis = side % 2
            trial_lower, trial_upper = lower.copy(), upper.copy()
            increment = np.minimum(config.box_expand_step, config.max_box_half_width - extents[..., side])
            if side < 2:
                trial_lower[..., axis] -= increment
            else:
                trial_upper[..., axis] += increment
            midpoint = (trial_lower + trial_upper) / 2
            half_diagonal = np.linalg.norm(trial_upper - midpoint, axis=-1)
            feasible = sdf.lookup(midpoint, layer=layer, conservative=True) >= radius + half_diagonal
            extents[..., side] += np.where(feasible, increment, 0.)
            lower = np.where(feasible[..., None], trial_lower, lower)
            upper = np.where(feasible[..., None], trial_upper, upper)
            changed |= bool(np.any(feasible & (increment > 0)))
        if not changed:
            break
    return lower, upper


def _disc_centers(states, footprints, plant):
    pose = reconstruct_pose(states, plant.geometry)
    return np.concatenate((
        footprints.disc_coords(footprints.trailer_discs, pose.p_M, states[:, 2]),
        footprints.disc_coords(footprints.tractor_discs, pose.p_H, pose.psi_T),
    ), axis=1)


def compute_corridor_safe_boxes(sdf, states, footprints, plant=None, config=Stage2Config()):
    """Return certified convex center boxes per supplied coarse state."""
    plant = footprints.plant if plant is None else plant
    if plant is None or not footprints.trailer_discs or not footprints.tractor_discs:
        raise ValueError("Supply a PlantConfig and nonempty trailer and tractor disc covers")
    states = np.atleast_2d(states.pose if hasattr(states, "pose") else states)
    centers = _disc_centers(states, footprints, plant)
    radii = np.array([d.radius for d in (*footprints.trailer_discs, *footprints.tractor_discs)])
    low, high = _expand_boxes(sdf, centers, radii + config.d_safe, "solid", config)
    if not footprints.use_two_layer_deck_boundary:
        edge_low, edge_high = _expand_boxes(sdf, centers, radii + config.d_edge, "edge", config)
        low, high = np.maximum(low, edge_low), np.minimum(high, edge_high)
    return CorridorSafeBoxes(low[..., 0], high[..., 0], low[..., 1], high[..., 1])


def _contact_boxes(sdf, states, plant, config):
    q, _ = independent_to_generalized(states, plant.geometry)
    wheels, hitch = wheel_contacts(q, plant)
    centers = np.concatenate((wheels.reshape(-1, 6, 2), hitch[:, None]), axis=1)
    return _expand_boxes(sdf, centers, config.d_edge, "edge", config)


@dataclass(frozen=True)
class _Segment:
    start: int
    stop: int
    phase: str


# Preserve the original serialized type name in existing trace archives.
ReferenceSegment = _Segment


@dataclass(frozen=True, eq=False)
class ReferenceSnapshot:
    """Sample-indexed immutable reference. Inputs and phases belong to outgoing intervals.

    The last input/phase row repeats the final interval for plotting. Nominal deck
    rows and Radau states are ordered first stage, then stiffly accurate endpoint.
    """

    snapshot_id: str
    source_mode: str
    Ts: float
    t: np.ndarray
    x8: np.ndarray
    u: np.ndarray
    phase: np.ndarray
    segments: tuple
    deck_nominal: np.ndarray
    safe_boxes: CorridorSafeBoxes | None
    collocation_residual_max: float
    terminal_eval_error_m: float
    terminal_heading_error_deg: float
    min_solid_clearance_m: float
    min_deck_edge_margin_m: float
    solve_time_s: float
    success: bool
    failure_reason: str | None
    radau_x8: np.ndarray | None = None
    radau_boxes: CorridorSafeBoxes | None = None
    contact_boxes: CorridorSafeBoxes | None = None
    terminal_target: np.ndarray | None = None
    sigma: np.ndarray | None = None
    d_safe: float = 0.8
    d_edge: float = 0.8
    static_reset: np.ndarray | None = None

    def __post_init__(self):
        for name in ("t", "x8", "u", "phase", "deck_nominal", "radau_x8", "terminal_target", "sigma",
                     "static_reset"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _frozen_array(value))
        object.__setattr__(self, "segments", tuple(self.segments))


def _phase_grid(plan, Ts):
    coarse_t = np.asarray(plan.t)
    v = np.asarray(plan.v)
    if (len(v) < 2 or not np.isfinite(coarse_t).all() or not np.isfinite(v).all()
            or np.any(np.diff(coarse_t) <= 0)):
        raise ValueError("A coarse plan requires at least two strictly increasing finite times")
    v = np.where(np.abs(v) < 1e-9, 0., v)
    flips = np.flatnonzero(v[:-1] * v[1:] < 0)
    roots = coarse_t[flips] - v[flips] * (coarse_t[flips + 1] - coarse_t[flips]) / (v[flips + 1] - v[flips])
    nodes = np.sort(np.r_[coarse_t, roots])
    speed = np.interp((nodes[:-1] + nodes[1:]) / 2, coarse_t, v)
    phases = np.where(speed > 1e-9, "forward", np.where(speed < -1e-9, "reverse", "hold"))
    boundaries = np.r_[0, np.flatnonzero(phases[:-1] != phases[1:]) + 1, len(phases)]
    time = [nodes[0]]
    segments = []
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        start = len(time) - 1
        duration = nodes[last] - nodes[first]
        steps = max(1, int(np.ceil(duration / Ts - 1e-10)))
        time.extend(nodes[first] + Ts * np.arange(1, steps))
        time.append(nodes[last])
        segments.append(_Segment(start, len(time) - 1, str(phases[first])))
    return np.asarray(time), tuple(segments), roots


_terminal_errors = terminal_errors


def _mapped_state_error(states, references, scales):
    state, reference = ca.SX.sym("state", 8), ca.SX.sym("reference", 8)
    error = ca.Function("err8", [state, reference], [body_projected_error_8d(state, reference, scales)])
    return error.map(states.size2())(states, references)


class Stage2CorridorNLP:
    """Refine each signed-speed segment with the shared implicit dynamics."""

    def __init__(self, scene, plant, footprints, config=Stage2Config(), *, sdf=None,
                 frame=SurfaceFrame(), symbolic_model=None):
        self.scene, self.plant, self.footprints, self.config = scene, plant, footprints, config
        self.sdf = scene.sdf(config.default_sdf_resolution) if sdf is None else sdf
        self.model = SymbolicVehicleModel(plant, frame) if symbolic_model is None else symbolic_model
        if self.model.config != plant:
            raise ValueError("Stage-2 and symbolic dynamics must use the same PlantConfig")

    def _solve_segment(self, seed, node_seed, u0, dk, dt, previous_steer, direction, low, high, capture):
        cfg, n = self.config, len(dt)
        problem = _RadauTranscription(self.model, self.footprints, cfg, n, ca.DM(seed[0]),
                                      previous_steer, ca.DM(dk.T), dt)
        state_scale = cfg.state_scales
        error = _mapped_state_error(problem.B, ca.DM(seed[1:].T), state_scale)
        input_scale = ca.DM(problem.input_scale)
        du = (problem.U - ca.DM(u0.T)) / ca.repmat(input_scale, 1, n)
        cost = ca.sumsqr(error) + cfg.w_u_dev * ca.sumsqr(du) + cfg.w_sigma * ca.sumsqr(problem.S)
        if n > 1:
            increment = (problem.U[:, 1:] - problem.U[:, :-1]) / ca.repmat(input_scale, 1, n-1)
            cost += cfg.w_du * ca.sumsqr(increment)
        lb, ub = problem.decision_bounds(direction)
        # At a tilted-deck reversal, allow lateral slip and yaw rates while
        # enforcing the longitudinal target. The corridor bounds allow pose adjustment.
        if not capture:
            flat_stop = np.linalg.norm(seed[-1, 4:]) < 1e-8 and np.all(dk[-1] == 0.)
            last = slice(12, 16 if flat_stop else 13)
            lb[-1, last] = ub[-1, last] = seed[-1, 4:last.stop - 8]
        g_low, g_high = problem.constraint_bounds(low, high, dt)
        # Nonnegative Bernstein coefficients keep the quadratic speed
        # interpolant in the selected gear between the collocation nodes.
        middle = (9 * problem.A[4, :] - 4 * problem.X_prev[4, :] - problem.B[4, :]) / 4
        problem.constraints.append(ca.vec(direction * middle))
        g_low, g_high = np.r_[g_low, np.zeros(n)], np.r_[g_high, np.full(n, np.inf)]
        end = problem.states[-1]
        target = seed[-1]
        terminal_error = body_projected_error_8d(end, target, state_scale)
        offset_x, offset_y = self.plant.geometry.evaluation_offset
        rotation_x = ca.cos(end[2]) - np.cos(target[2])
        rotation_y = ca.sin(end[2]) - np.sin(target[2])
        displacement = (end[:2] - ca.DM(target[:2])
                        + ca.vertcat(offset_x*rotation_x - offset_y*rotation_y,
                                     offset_x*rotation_y + offset_y*rotation_x))
        terminal_heading = state_scale[2] * terminal_error[2]
        problem.constraints.append(ca.vertcat(ca.sumsqr(displacement), terminal_heading))
        g_low, g_high = np.r_[g_low, 0., -np.pi/180], np.r_[g_high, 0.5**2, np.pi/180]
        extra_constraints = n + 2
        if capture:
            problem.constraints.append(self.model.axle_speeds_squared_symbolic(end))
            g_low = np.r_[g_low, np.full(3, -np.inf)]
            g_high = np.r_[g_high, np.full(3, (cfg.capture_speed_margin * self.plant.hold_enter)**2)]
            extra_constraints += 3
        cost += cfg.w_terminal * ca.sumsqr(terminal_error)
        initial = np.column_stack((node_seed.reshape(n, 16), u0 / problem.input_scale, np.zeros((n, 6))))
        solver = ca.nlpsol("stage2_segment", "ipopt", problem.problem(cost), {
            **IPOPT_QUIET, "ipopt.max_iter": cfg.ipopt_max_iter,
            "ipopt.tol": cfg.ipopt_tol, "ipopt.bound_relax_factor": cfg.ipopt_bound_relax_factor,
            "ipopt.constr_viol_tol": cfg.ipopt_constr_viol_tol, "ipopt.acceptable_tol": cfg.ipopt_acceptable_tol,
            "ipopt.acceptable_constr_viol_tol": cfg.ipopt_acceptable_constr_viol_tol, "ipopt.acceptable_iter": cfg.ipopt_acceptable_iter,
            "ipopt.mu_strategy": "adaptive",
        })
        result = solver(x0=np.clip(initial, lb, ub).ravel(), lbx=lb.ravel(), ubx=ub.ravel(),
                        lbg=g_low, ubg=g_high)
        status = solver.stats()
        values = np.asarray(result["g"]).ravel()
        residual = np.max(np.abs(values[:-extra_constraints].reshape(n, -1)[:, :16]))
        if (not status["success"] or not np.isfinite(values).all() or residual >= cfg.collocation_residual_tol
                or np.any(values < g_low - cfg.constraint_check_tol) or np.any(values > g_high + cfg.constraint_check_tol)):
            raise RuntimeError(f"Stage-2 {status['return_status']} (residual {residual:.3g})")
        solution = np.asarray(result["x"]).reshape(n, -1)
        return (solution[:, :16].reshape(2*n, 8), solution[:, 16:18] * problem.input_scale,
                solution[:, 18:] * problem.slack_scale, float(residual))

    def solve(self, plan, *, source_mode="P_flat", deck_motion=None, history_samples=None,
              predictor=None, H_d=None, history_dt=0.25, history_window_s=120.):
        """Use a frozen departure forecast for P1. P_flat never queries deck motion."""
        started = perf_counter()
        cfg = self.config
        t, segments, roots = _phase_grid(plan, cfg.Ts)
        dt = np.diff(t)
        node_times = (t[:-1, None] + dt[:, None] * RADAU_NODES).ravel()
        node_times[1::2] = t[1:]
        coarse = generalized_to_independent(plan.q, plan.qd, self.plant.geometry)
        coarse[:, 2:4] = np.unwrap(coarse[:, 2:4], axis=0)
        manual_roots = np.isin(t, roots)
        interp = PchipInterpolator(plan.t, coarse, axis=0)
        seed, node_seed = interp(t), interp(node_times)
        seed[manual_roots, 4:] = 0.
        deck = np.zeros((len(node_times), 9))
        if source_mode == "P1":
            if predictor is None:
                raise ValueError("P1 requires a fitted DirectVARPredictor")
            if history_samples is None:
                if deck_motion is None or history_dt <= 0:
                    raise ValueError("Supply causal history or a deck sampler with positive sample interval")
                count = max(predictor.p, int(np.ceil(history_window_s / history_dt)))
                history_samples = deck_motion.sample_at(t[0] - history_dt * np.arange(count-1, -1, -1))
            horizon = predictor.max_horizon * history_dt if H_d is None else H_d
            forecast = ConditionalDeckDistribution(history_samples, predictor, horizon, history_dt)
            deck, _ = forecast.moments(node_times - t[0])
            if deck.shape != (len(node_times), 9):
                raise ValueError("The nominal forecast must have nine motion channels")
        elif source_mode != "P_flat":
            raise ValueError("Causal Stage-2 sources are P_flat and P1")

        phase = np.empty(len(t), dtype="U7")
        for segment in segments:
            phase[segment.start:segment.stop] = segment.phase
            if segment.phase == "hold":
                seed[segment.start:segment.stop+1, 4:] = 0.
                node_seed[2*segment.start:2*segment.stop] = seed[segment.start]
        phase[-1] = phase[-2]
        x, stages = seed.copy(), node_seed.copy()
        static_reset = np.zeros(len(t), dtype=bool)
        mass = self.plant.tractor.mass + self.plant.trailer.mass
        u0 = np.column_stack((mass * np.diff(seed[:, 4]) / dt,
                              np.interp(t[:-1] + dt/2, plan.t, plan.delta)))
        if source_mode == "P1":
            for i, (state, d) in enumerate(zip(node_seed[::2], deck[::2])):
                drift = float(self.model.rhs_fn(state, np.array((0., u0[i, 1])), d)[0][4])
                u0[i, 0] -= mass * drift
        commands, slacks = u0.copy(), np.zeros((len(dt), 6))
        residual = 0.
        safe = nodes = contacts = None
        reason = None
        try:
            safe = compute_corridor_safe_boxes(self.sdf, seed, self.footprints, self.plant, cfg)
            nodes = compute_corridor_safe_boxes(self.sdf, node_seed, self.footprints, self.plant, cfg)
            low, high = nodes.lower, nodes.upper
            if self.footprints.use_two_layer_deck_boundary:
                lc, hc = _contact_boxes(self.sdf, node_seed, self.plant, cfg)
                contacts = CorridorSafeBoxes(lc[..., 0], hc[..., 0], lc[..., 1], hc[..., 1])
                low, high = np.concatenate((low, lc), axis=1), np.concatenate((high, hc), axis=1)
            previous_steer = float(plan.delta[0])
            for index, segment in enumerate(segments):
                a, b = segment.start, segment.stop
                j, m = slice(a, b), slice(2*a, 2*b)
                if segment.phase == "hold":
                    x[a+1:b+1] = x[a]
                    stages[m] = x[a]
                    q, _ = independent_to_generalized(x[a], self.plant.geometry)
                    for i in range(a, b):
                        rate = cfg.delta_rate_max * dt[i]
                        steer = np.clip(u0[i, 1], max(-cfg.delta_max, previous_steer - rate),
                                        min(cfg.delta_max, previous_steer + rate))
                        commands[i] = (0., steer)
                        previous_steer = steer
                    for d in deck[m]:
                        if not solve_static_hold(q, self.plant, deck=DeckState(*d), frame=self.model.frame).feasible:
                            raise RuntimeError("Nominal static hold is infeasible")
                    continue
                ref = seed[a:b+1].copy()
                ref[0] = x[a]
                direction = 1 if segment.phase == "forward" else -1
                stationary_transition = (
                    (index + 1 < len(segments) and segments[index+1].phase == "hold")
                    or (b == len(t) - 1 and np.linalg.norm(ref[-1, 4:]) < 1e-8)
                )
                capture = (stationary_transition and self.plant.hold_enter > 0
                           and np.any(deck[2*b-1] != 0.))
                try:
                    stages[m], commands[j], slacks[j], error = self._solve_segment(
                        ref, node_seed[m], u0[j], deck[m], dt[j], previous_steer, direction, low[m], high[m],
                        capture,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(f"{segment.phase} phase at t={t[a]:g}: {exc}") from exc
                previous_steer = commands[b-1, 1]
                x[a+1:b+1] = stages[m][1::2]
                if capture:
                    q, _ = independent_to_generalized(x[b], self.plant.geometry)
                    held = solve_static_hold(q, self.plant, deck=DeckState(*deck[2*b-1]), frame=self.model.frame)
                    if not held.feasible:
                        raise RuntimeError(f"Nominal static capture is infeasible at t={t[b]:g}")
                    # A hysteresis transition resets velocity after the Radau
                    # endpoint. Preserve the pre-reset endpoint in radau_x8.
                    x[b, 4:] = 0.
                    static_reset[b] = True
                residual = max(residual, error)
            if (not safe.contains(_disc_centers(x, self.footprints, self.plant), atol=cfg.constraint_check_tol).all()
                    or not nodes.contains(_disc_centers(stages, self.footprints, self.plant), atol=cfg.constraint_check_tol).all()):
                raise RuntimeError("Refined knots or hold states left their safe boxes")
        except (ValueError, RuntimeError) as exc:
            reason = str(exc)
            residual = np.inf

        states_for_audit = np.vstack((x[:1, :4], stages[:, :4]))
        audit = self.footprints.check_path(self.scene, self.sdf, states_for_audit,
                                           config=cfg, plant=self.plant, exact=True)
        distance, angle = terminal_errors(x[-1], coarse[-1], self.plant.geometry)
        if reason is None and not audit.feasible:
            reason = "Refined path fails the continuous clearance audit"
        if reason is None and (distance > cfg.position_tol_m or angle > np.deg2rad(cfg.heading_tol_deg)):
            reason = "Refined endpoint is outside the terminal pose tolerance"
        commands = np.vstack((commands, commands[-1]))
        digest = sha256(str(source_mode).encode())
        for values in (t, x, commands, phase, deck, stages, coarse[-1], static_reset):
            digest.update(values.tobytes())
        for boxes in (safe, nodes, contacts):
            if boxes is not None:
                digest.update(boxes.lower.tobytes())
                digest.update(boxes.upper.tobytes())
        return ReferenceSnapshot(
            digest.hexdigest(), source_mode, cfg.Ts, t, x, commands, phase, segments, deck, safe, residual,
            distance, np.rad2deg(angle), audit.solid_clearance, audit.deck_clearance, perf_counter() - started,
            reason is None, reason, stages, nodes, contacts, coarse[-1], slacks, cfg.d_safe, cfg.d_edge,
            static_reset,
        )
