"""Constrained two-body plant with a linearly implicit tyre step."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from ..config import PlantConfig
from ..environment.frames import SurfaceFrame
from ..environment.wave_deck import DeckState
from ._terms import (
    DynamicsTerms, _wheel_jacobian, axle_loads, braking_share, dynamics_terms,
    generalized_tire_force, hitch_constraints, mass_diagonal, rolling_resistance, wheel_contacts,
)
from .inverse_dynamics import solve_static_hold
from .kinematics import dot, heading, wrap_angle
from .tire_load import (
    NormalLoads, WheelForces, distribute_wheel_forces, relaxed_slip_step, slip_angle,
    slip_gradient, static_normal_loads,
)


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


def _diverging_sway(a: float, b: float, c: float, *, min_first_rad: float = np.deg2rad(2.0),
                    growth_ratio: float = 1.15, min_third_rad: float = np.deg2rad(5.0)) -> bool:
    return bool(
        a * b < 0 and b * c < 0
        and abs(a) >= min_first_rad
        and abs(b) >= growth_ratio * abs(a)
        and abs(c) >= growth_ratio * abs(b)
        and abs(c) >= min_third_rad
    )


def detect_lateral_sway(angles_rad: ArrayLike, *, min_first_rad: float = np.deg2rad(2.0),
                        growth_ratio: float = 1.15, min_third_rad: float = np.deg2rad(5.0)) -> bool:
    """Check consecutive interior turning points for alternating amplitude growth."""
    angles = np.asarray(angles_rad, dtype=float)
    slopes = np.diff(angles)
    moving = np.flatnonzero(slopes)
    # Compare the slopes on either side of a plateau. Its samples share one angle.
    slope_signs = np.sign(slopes[moving])
    extrema = angles[moving[1:][slope_signs[:-1] * slope_signs[1:] < 0]]
    return any(_diverging_sway(a, b, c, min_first_rad=min_first_rad, growth_ratio=growth_ratio,
                               min_third_rad=min_third_rad)
               for a, b, c in zip(extrema, extrema[1:], extrema[2:]))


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
    if len(extrema) == 3 and _diverging_sway(*extrema):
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
