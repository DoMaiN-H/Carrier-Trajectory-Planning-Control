"""Closed-form force and adhesion requirements for prescribed planar motion."""

from dataclasses import dataclass

import numpy as np

from ..environment.frames import SurfaceFrame
from ..environment.wave_deck import DeckState
from .kinematics import cross, dot, left
from ._terms import axle_loads, braking_share, dynamics_terms, generalized_tire_force, mass_diagonal, rolling_resistance
from .tire_load import NormalLoads, WheelForces, distribute_wheel_forces, friction_ratio, minimax_longitudinal, wheel_fractions


@dataclass(frozen=True)
class InverseResult:
    drive: np.ndarray
    lateral: np.ndarray
    hitch: np.ndarray
    loads: NormalLoads
    wheels: WheelForces
    load_iterations: int
    load_residual: np.ndarray
    balance_residual: np.ndarray
    static: np.ndarray
    feasible: np.ndarray

    @property
    def rho_wheel(self):
        return self.wheels.rho_demand


def _allocate_moving(terms, target, rolling, steer, config):
    """Solve six balance equations by eliminating the hitch and passive axle forces."""
    model = config.geometry
    residual = target - np.einsum("...ij,...i->...j", terms.longitudinal_jacobian, rolling)
    et, ea = terms.body_forward[..., 0, :], terms.body_forward[..., 1, :]
    nt, na = left(et), left(ea)
    demand_a = residual[..., 3:5]
    force_ya = dot(demand_a, na)
    fym = (model.a_a * force_ya - residual[..., 5]) / model.l_a
    hitch = -dot(demand_a, ea)[..., None] * ea + (fym - force_ya)[..., None] * na

    demand_t = residual[..., :2] - hitch
    moment_t = residual[..., 2] - cross(model.c_h * et, hitch)
    along_t, side_t = dot(demand_t, et), dot(demand_t, nt)
    side_front = (moment_t + model.b * side_t) / model.l_t
    c, s = np.cos(steer), np.sin(steer)
    numerator = c * along_t + s * side_front
    front_share = braking_share(config, numerator, terms.u[..., 1])
    rear_share = 1 - front_share
    determinant = front_share + rear_share * c
    if np.any(determinant <= np.finfo(float).eps):
        raise ValueError("Steering and longitudinal-force split give a singular inverse")
    drive = numerator / determinant
    x_front = along_t - rear_share * drive
    fyf, fyr = c * side_front - s * x_front, side_t - side_front
    fx = np.stack((front_share * drive, rear_share * drive, np.zeros_like(drive)), axis=-1) + rolling
    fy = np.stack((fyf, fyr, fym), axis=-1)
    return drive, hitch, np.stack((fx, fy), axis=-1)


def _finish_static(axle, loads, config):
    total = axle[..., :2, 0].sum(axis=-1)
    mu = config.mu
    cap = mu * np.maximum(loads.axles[..., :2], np.finfo(float).eps)
    fractions = wheel_fractions(loads.wheels)
    # Unequal left/right longitudinal forces contribute a yaw couple. Transfer
    # lateral force between the tractor axles to cancel that couple exactly.
    moment_per_force = 0.5 * config.tractor.track * (fractions[..., :2, 1] - fractions[..., :2, 0])
    shift = moment_per_force[..., 1] * total / config.geometry.l_t
    slope = (moment_per_force[..., 0] - moment_per_force[..., 1]) / config.geometry.l_t
    # A noncontacting axle is already infeasible. Use a finite positive scale
    # for the allocation arithmetic, then report offload and infinite demand.
    front = minimax_longitudinal(total, axle[..., 0, 1], axle[..., 1, 1], cap[..., 0], cap[..., 1],
                                 lateral_shift=shift, lateral_slope=slope)
    correction = shift + slope * front
    static_axle = axle.copy()
    static_axle[..., 0, 0], static_axle[..., 1, 0] = front, total - front
    static_axle[..., 0, 1] -= correction
    static_axle[..., 1, 1] += correction
    force = fractions[..., None] * static_axle[..., None, :]
    ratio = friction_ratio(force, loads.wheels, mu)
    return WheelForces(force, force, np.ones_like(loads.axles), ratio, ratio)


def evaluate_inverse_dynamics_batch(q, qd, qdd, steer, config, *, deck=DeckState(), frame=SurfaceFrame(), external=0.0):
    """Evaluate broadcastable poses, velocities, accelerations and SI deck states.

    The six generalized coordinates occupy the last axis. Deck arrays have
    the nine fields of DeckState on the last axis. Rho and normal load use
    (..., front/rear/main, left/right) order. Demand is left unclipped.
    """
    q, qd, qdd, steer = (np.asarray(a, dtype=float) for a in (q, qd, qdd, steer))
    if any(arr.ndim == 0 or arr.shape[-1] != 6 or not np.isfinite(arr).all() for arr in (q, qd, qdd)):
        raise ValueError("Each generalized-state array must end with six finite coordinates")
    if np.any(~np.isfinite(steer) | (np.abs(steer) >= np.pi / 2)):
        raise ValueError("Steering angles must lie strictly between -pi/2 and pi/2")
    deck_shape = () if isinstance(deck, DeckState) else np.shape(deck)[:-1]
    if not isinstance(deck, DeckState) and (np.ndim(deck) == 0 or np.shape(deck)[-1] != 9):
        raise ValueError("Deck arrays must end with nine SI-valued fields")
    shape = np.broadcast_shapes(q.shape[:-1], qd.shape[:-1], qdd.shape[:-1], steer.shape, deck_shape)
    q, qd, qdd = (np.broadcast_to(arr, (*shape, 6)) for arr in (q, qd, qdd))
    static = (np.max(np.abs(qd), axis=-1) < 1e-12) & (np.max(np.abs(qdd), axis=-1) < 1e-12)
    steer = np.where(static, 0.0, steer)
    terms = dynamics_terms(q, qd, steer, deck, frame, config, external)
    target = mass_diagonal(config) * qdd - terms.q_b
    loads = axle_loads(config, terms, np.zeros((*shape, 3, 2)), np.zeros((*shape, 2)))
    for iteration in range(1, config.max_load_iterations + 1):
        rolling = rolling_resistance(config, terms.u, loads)
        drive, hitch, axle = _allocate_moving(terms, target, rolling, steer, config)
        updated = axle_loads(config, terms, axle, hitch)
        difference = np.maximum(np.max(np.abs(updated.wheels - loads.wheels), axis=(-2, -1)),
                                np.abs(updated.hitch - loads.hitch))
        loads = updated
        if np.all(difference < config.load_tolerance):
            break

    wheels = distribute_wheel_forces(axle[..., 0], axle[..., 1], loads.wheels, config.mu, clip=False)
    if np.any(static):
        stationary = _finish_static(axle, loads, config)
        mask = static[..., None, None, None]
        force = np.where(mask, stationary.demanded, wheels.demanded)
        ratio = np.where(mask[..., 0], stationary.rho_demand, wheels.rho_demand)
        wheels = WheelForces(force, force, wheels.unsaturated_share, ratio, ratio)
    q_tire = generalized_tire_force(terms, wheels.demanded, config)
    q_hitch = np.einsum("...ij,...i->...j", terms.hitch_jacobian, hitch)
    balance = q_tire + q_hitch - target
    feasible = ((np.max(wheels.rho_demand, axis=(-2, -1)) <= 1)
                & ~loads.offload & (difference < config.load_tolerance))
    return InverseResult(drive, wheels.demanded[..., 1].sum(axis=-1), hitch, loads, wheels, iteration, difference,
                         balance, static, feasible)


def evaluate_inverse_dynamics(q, qd, qdd, steer, config, *, deck=DeckState(), frame=SurfaceFrame(), external=0.0):
    if any(np.shape(state) != (6,) for state in (q, qd, qdd)) or np.ndim(steer) != 0:
        raise ValueError("Use the batch API for arrays of states or steering angles")
    if not isinstance(deck, DeckState) and np.shape(deck) != (9,):
        raise ValueError("Use the batch API for an array of deck states")
    return evaluate_inverse_dynamics_batch(q, qd, qdd, steer, config, deck=deck, frame=frame, external=external)


def solve_static_hold(q, config, *, deck=DeckState(), frame=SurfaceFrame(), external=0.0):
    zero = np.zeros(6)
    return evaluate_inverse_dynamics(q, zero, zero, 0.0, config, deck=deck, frame=frame, external=external)
