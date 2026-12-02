"""Constrained two-body plant with a linearly implicit tyre step."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..config import PlantConfig
from ..environment.frames import SurfaceFrame, angular_motion, effective_acceleration, rotation_z
from ..environment.wave_deck import DeckState
from .kinematics import cross, dot, heading, left, wrap_angle
from .tire_load import (
    NormalLoads, WheelForces, distribute_wheel_forces, relaxed_slip_step, slip_angle,
    slip_gradient, solve_normal_loads, static_normal_loads,
)


def mass_diagonal(config):
    t, a = config.tractor, config.trailer
    return np.array((t.mass, t.mass, t.inertia[2], a.mass, a.mass, a.inertia[2]))


def hitch_constraints(q, qd, model):
    """Return g, J, and the acceleration constraint right hand side."""
    q, qd = np.asarray(q), np.asarray(qd)
    d_t = model.c_h * heading(q[..., 2])
    d_a = model.a_a * heading(q[..., 5])
    j = np.empty((*q.shape[:-1], 2, 6))
    j[..., :, :2], j[..., :, 3:5] = np.eye(2), -np.eye(2)
    j[..., :, 2], j[..., :, 5] = left(d_t), -left(d_a)
    return (q[..., :2] - q[..., 3:5] + d_t - d_a, j,
            qd[..., 2:3]**2 * d_t - qd[..., 5:6]**2 * d_a)


def _norm_inf(values):
    return np.max(np.abs(values), initial=0.0)


def project_manifold(q, qd, model):
    """Project position by a nearest-point Newton solve and velocity by a normal correction."""
    q = np.asarray(q, dtype=float)
    corrected = q.copy()
    multiplier = np.zeros(2)
    for _ in range(12):
        g, j, _ = hitch_constraints(corrected, qd, model)
        residual = np.r_[corrected - q + j.T @ multiplier, g]
        if _norm_inf(residual) <= 2e-12:
            break
        hessian = np.eye(6)
        hessian[2, 2] -= model.c_h * dot(multiplier, heading(corrected[2]))
        hessian[5, 5] += model.a_a * dot(multiplier, heading(corrected[5]))
        update = np.linalg.solve(np.block([[hessian, j.T], [j, np.zeros((2, 2))]]), -residual)
        corrected += update[:6]
        multiplier += update[6:]
    else:
        raise RuntimeError("Hitch position projection did not converge")
    projected_velocity = qd - j.T @ np.linalg.solve(j @ j.T, j @ qd)
    return corrected, projected_velocity


@dataclass(frozen=True)
class DynamicsTerms:
    q_b: np.ndarray
    weights: np.ndarray
    body_moment: np.ndarray
    body_forward: np.ndarray
    axle_forward: np.ndarray
    longitudinal_jacobian: np.ndarray
    lateral_jacobian: np.ndarray
    u: np.ndarray
    w: np.ndarray
    hitch_jacobian: np.ndarray
    hitch_acceleration: np.ndarray


def dynamics_terms(q, qd, steer, deck, frame, config, external=0.0):
    q, qd = np.asarray(q), np.asarray(qd)
    model = config.geometry
    yaw = q[..., [2, 5]]
    yaw_rate = qd[..., [2, 5]]
    body_forward = heading(yaw)
    xy = np.stack((q[..., :2], q[..., 3:5]), axis=-2)
    velocity = np.stack((qd[..., :2], qd[..., 3:5]), axis=-2)
    velocity = np.concatenate((velocity, np.zeros_like(velocity[..., :1])), axis=-1)
    r = frame.lever_arm(xy, (config.tractor.height, config.trailer.height))
    if not isinstance(deck, DeckState):
        deck = np.asarray(deck)[..., None, :]
    omega, domega = angular_motion(deck)
    gravity_terms = effective_acceleration(r, velocity, deck, config.gravity)
    masses = np.array((config.tractor.mass, config.trailer.mass))
    weights = -masses * gravity_terms[..., 2]

    rotation = rotation_z(yaw)
    inertia = np.array((config.tractor.inertia, config.trailer.inertia))
    yaw_vector = yaw_rate[..., None] * np.array((0, 0, 1))
    abs_rotation = omega + yaw_vector
    abs_angular_accel = domega + np.cross(omega, yaw_vector)
    omega_body = np.einsum("...ji,...j->...i", rotation, abs_rotation)
    accel_body = np.einsum("...ji,...j->...i", rotation, abs_angular_accel)
    body_moment = inertia * accel_body + np.cross(omega_body, inertia * omega_body)
    q_b = np.concatenate((masses[:, None] * gravity_terms[..., :2], -body_moment[..., 2:3]),
                         axis=-1).reshape(q.shape) + external

    axle_yaw = np.stack((yaw[..., 0] + steer, yaw[..., 0], yaw[..., 1]), axis=-1)
    axle_forward = heading(axle_yaw)
    arms = body_forward[..., [0, 0, 1], :] * np.array((model.a, -model.b, -model.b_a))[:, None]
    gx = _wheel_jacobian(axle_forward, arms)
    gw = _wheel_jacobian(left(axle_forward), arms)
    _, j, j_acc = hitch_constraints(q, qd, model)
    return DynamicsTerms(q_b, weights, body_moment, body_forward, axle_forward, gx, gw,
                         np.einsum("...ij,...j->...i", gx, qd),
                         np.einsum("...ij,...j->...i", gw, qd), j, j_acc)


def _wheel_jacobian(directions, arms):
    blocks = np.concatenate((directions, cross(arms, directions)[..., None]), axis=-1)
    jacobian = np.zeros((*blocks.shape[:-1], 6))
    jacobian[..., :2, :3] = blocks[..., :2, :]
    jacobian[..., 2, 3:] = blocks[..., 2, :]
    return jacobian


def wheel_contacts(q, config):
    """Deck positions of the front, rear and trailer axle wheels and of the hitch."""
    q = np.asarray(q)
    model = config.geometry
    et, ea = heading(q[..., 2]), heading(q[..., 5])
    front = q[..., :2] + model.a * et
    rear = q[..., :2] - model.b * et
    main = q[..., 3:5] - model.b_a * ea
    centers = np.stack((front, rear, main), axis=-2)
    laterals = 0.5 * np.stack((left(et), left(et), left(ea)), axis=-2)
    laterals = laterals * np.array((config.tractor.track, config.tractor.track, config.trailer.track))[:, None]
    wheels = centers[..., :, None, :] + laterals[..., :, None, :] * np.array((1, -1))[:, None]
    hitch = q[..., :2] + model.c_h * et
    return wheels, hitch


def axle_loads(config, terms, axle_forces, hitch):
    vector = (axle_forces[..., :1] * terms.axle_forward
              + axle_forces[..., 1:] * left(terms.axle_forward))
    body_tires = np.stack((vector[..., 0, :] + vector[..., 1, :], vector[..., 2, :]), axis=-2)
    body_hitch = hitch[..., None, :] * np.array([1, -1])[:, None]
    e = terms.body_forward
    n = left(e)
    body_tires = np.stack((dot(body_tires, e), dot(body_tires, n)), axis=-1)
    body_hitch = np.stack((dot(body_hitch, e), dot(body_hitch, n)), axis=-1)
    return solve_normal_loads(config, terms.weights, body_tires, body_hitch, terms.body_moment)


def generalized_tire_force(terms, wheel_forces, config):
    forces = wheel_forces.sum(axis=-2)
    q_tire = (np.einsum("...ij,...i->...j", terms.longitudinal_jacobian, forces[..., 0])
              + np.einsum("...ij,...i->...j", terms.lateral_jacobian, forces[..., 1]))
    width = np.array((config.tractor.track, config.tractor.track, config.trailer.track))
    moment = 0.5 * width * (wheel_forces[..., 1, 0] - wheel_forces[..., 0, 0])
    q_tire[..., 2] += moment[..., 0] + moment[..., 1]
    q_tire[..., 5] += moment[..., 2]
    return q_tire


def rolling_resistance(config, u, loads):
    return -np.asarray(config.rolling_resistance) * np.maximum(0, loads.axles) * np.tanh(u / config.velocity_eps)


def braking_share(config, drive, speed):
    return np.where(drive * speed < 0, config.front_brake_share, config.front_drive_share)


def solve_kkt(config, terms, q_force, damping=None, dt=0.0):
    mass = np.diag(mass_diagonal(config))
    if damping is not None:
        mass = mass + dt * damping
    j = terms.hitch_jacobian
    lhs = np.block([[mass, -j.T], [j, np.zeros((2, 2))]])
    solution = np.linalg.solve(lhs, np.r_[q_force + terms.q_b, terms.hitch_acceleration])
    return solution[:6], solution[6:]


@dataclass(frozen=True)
class PlantState:
    q: np.ndarray
    qd: np.ndarray
    t: float = 0.0
    hold: bool = False
    steer: float = 0.0
    relaxed_alpha: tuple[float, float, float] = (0.0, 0.0, 0.0)
    beta_extrema: tuple[float, ...] = ()


@dataclass(frozen=True)
class StepDiagnostics:
    loads: NormalLoads
    wheels: WheelForces
    hitch: np.ndarray
    acceleration: np.ndarray
    slip_angles: np.ndarray
    damping: np.ndarray
    load_iterations: int
    load_residual: float
    constraints_before: tuple[float, float]
    constraints_after: tuple[float, float]
    flags: tuple[str, ...]


def _constraint_residual(q, qd, config):
    g, jac, _ = hitch_constraints(q, qd, config.geometry)
    return _norm_inf(g), _norm_inf(jac @ qd)


def _articulation_events(state, q, qd, config):
    beta = wrap_angle(q[2] - q[5])
    prev_beta = wrap_angle(state.q[2] - state.q[5])
    rate = qd[2] - qd[5]
    prev_rate = state.qd[2] - state.qd[5]
    extrema = state.beta_extrema
    if prev_rate * rate < 0:
        fraction = prev_rate / (prev_rate - rate)
        extrema = (*extrema[-2:], prev_beta + fraction * wrap_angle(beta - prev_beta))
    flags = []
    if abs(beta) >= config.beta_limit:
        flags.append("JACKKNIFE" if beta * rate > 0 else "ARTICULATION_LIMIT")
    if len(extrema) == 3:
        a, b, c = extrema
        if (
            a * b < 0 and b * c < 0
            and abs(a) >= np.deg2rad(2.0)
            and abs(b) >= 1.15 * abs(a)
            and abs(c) >= 1.15 * abs(b)
            and abs(c) >= np.deg2rad(5.0)
        ):
            flags.append("LATERAL_SWAY")
    return extrema, flags


class Plant:
    def __init__(self, config: PlantConfig, frame=SurfaceFrame(), *, wind: Callable | None = None):
        self.config, self.frame, self.wind = config, frame, wind
        self.nominal_loads = static_normal_loads(config)
        if self.nominal_loads.offload:
            raise ValueError("Vehicle geometry must admit positive nominal contact loads")
        self.stiffness = (config.cornering_per_load * self.nominal_loads.axles if config.cornering_stiffness is None
                          else np.asarray(config.cornering_stiffness))

    def observe(self, state, *, noise_std=0.0, rng=None):
        observation = np.r_[state.q, state.qd]
        noise_std = np.broadcast_to(np.asarray(noise_std), observation.shape)
        if np.any(~np.isfinite(noise_std) | (noise_std < 0)):
            raise ValueError("Noise standard deviations must be finite and nonnegative")
        if np.any(noise_std):
            rng = np.random.default_rng() if rng is None else rng
            observation += rng.normal(scale=noise_std)
        return observation

    def step(self, state, drive, steer, deck=DeckState(), *, hold=False, dt=None):
        config = self.config
        dt = config.dt if dt is None else dt
        if not np.isfinite((dt, drive, steer)).all() or dt <= 0 or abs(steer) >= np.pi / 2:
            raise ValueError("Invalid integration step, drive force or steering angle")
        steer = (steer if config.steering_lag == 0 else state.steer
                 + (steer - state.steer) * (-np.expm1(-dt / config.steering_lag)))
        q, qd = np.asarray(state.q), np.asarray(state.qd)
        external = 0.0 if self.wind is None else self.wind(state.t, q.copy(), qd.copy())
        terms = dynamics_terms(q, qd, steer, deck, self.frame, config, external)
        flags = []
        speed = np.max(np.hypot(terms.u, terms.w))
        within_hold_speed = speed <= config.hold_exit if state.hold else speed < config.hold_enter
        if hold and within_hold_speed:
            from .inverse_dynamics import solve_static_hold

            result = solve_static_hold(q, config, deck=deck, frame=self.frame, external=external)
            if result.feasible:
                zero = np.zeros(6)
                projected, zero = project_manifold(q, zero, config.geometry)
                residuals = _constraint_residual(q, zero, config), _constraint_residual(projected, zero, config)
                return (PlantState(projected, zero, state.t + dt, True, steer),
                        StepDiagnostics(result.loads, result.wheels, result.hitch, zero, np.zeros(3),
                                        np.zeros((6, 6)), result.load_iterations, result.load_residual,
                                        *residuals, ()))
            flags.append("STATIC_HOLD_INFEASIBLE")

        alpha = slip_angle(terms.u, terms.w, config.velocity_eps)
        lateral = -self.stiffness * alpha
        gradient = self.stiffness * slip_gradient(terms.u, terms.w, config.velocity_eps)
        relaxed = state.relaxed_alpha
        if config.relaxation_length:
            relaxed = tuple(relaxed_slip_step(relaxed, terms.u, terms.w, config.relaxation_length, dt))
            lateral = self.stiffness * relaxed
            gradient = np.zeros(3)
        share = braking_share(config, drive, terms.u[1])
        fx = drive * np.array((share, 1 - share, 0.0))
        loads = axle_loads(config, terms, np.zeros((3, 2)), np.zeros(2))
        for iteration in range(1, config.max_load_iterations + 1):
            wheels = distribute_wheel_forces(fx + rolling_resistance(config, terms.u, loads),
                                             lateral, loads.wheels, config.mu)
            effective_gradient = gradient * wheels.unsaturated_share
            gw = terms.lateral_jacobian
            damping = gw.T @ (effective_gradient[:, None] * gw)
            q_tire = generalized_tire_force(terms, wheels.actual, config)
            acc, hitch = solve_kkt(config, terms, q_tire, damping, dt)
            updated = axle_loads(config, terms, wheels.actual.sum(axis=-2), hitch)
            difference = max(_norm_inf(updated.wheels - loads.wheels), abs(updated.hitch - loads.hitch))
            if difference < config.load_tolerance:
                break
            loads = updated
        else:
            flags.append("LOAD_ITERATION_LIMIT")
        if updated.offload:
            flags.append("WHEEL_OR_HITCH_OFFLOAD")
        if np.max(wheels.rho_demand) > 1.0 + 1e-12:
            flags.append("FRICTION_SATURATION")

        next_qd = qd + dt * acc
        next_q = q + 0.5 * dt * (qd + next_qd)
        before = _constraint_residual(next_q, next_qd, config)
        next_q, next_qd = project_manifold(next_q, next_qd, config.geometry)
        after = _constraint_residual(next_q, next_qd, config)
        extrema, articulation_flags = _articulation_events(state, next_q, next_qd, config)
        flags.extend(articulation_flags)
        return (PlantState(next_q, next_qd, state.t + dt, False, steer, relaxed, extrema),
                StepDiagnostics(updated, wheels, hitch, acc, alpha, damping, iteration, float(difference),
                                before, after, tuple(flags)))
