"""Normal loads, wheel friction and stationary force allocation."""

from dataclasses import dataclass

import numpy as np

from ..config import PlantConfig


@dataclass(frozen=True)
class NormalLoads:
    hitch: np.ndarray
    axles: np.ndarray
    wheels: np.ndarray

    @property
    def offload(self):
        return (self.hitch < 0) | np.any(self.wheels <= 0, axis=(-2, -1))


def solve_normal_loads(config: PlantConfig, vertical, body_tires, body_hitch, body_moment):
    """Body order is tractor, trailer. Axles are front, rear, main; wheels left, right.

    The body-frame forces are planar sums and the moments are the roll/pitch
    components of the absolute angular momentum derivative.
    """
    model = config.geometry
    height = np.array((config.tractor.height, config.trailer.height))
    pitch_roll = (-height[:, None] * body_tires
                  + (config.hitch_height - height)[:, None] * body_hitch)
    pitch = pitch_roll[..., 0] - body_moment[..., 1]
    roll = -pitch_roll[..., 1] - body_moment[..., 0]
    w_t, w_a = np.moveaxis(vertical, -1, 0)
    h_z = (pitch[..., 1] + model.b_a * w_a) / model.l_a
    n_f = (pitch[..., 0] + model.c_h * h_z + model.b * (w_t + h_z)) / model.l_t
    axles = np.stack((n_f, w_t + h_z - n_f, w_a - h_z), axis=-1)
    transfer = np.stack((roll[..., 0] * config.roll_front_share / config.tractor.track,
                         roll[..., 0] * (1 - config.roll_front_share) / config.tractor.track,
                         roll[..., 1] / config.trailer.track), axis=-1)
    wheels = 0.5 * axles[..., None] + transfer[..., None] * np.array((-1, 1))
    return NormalLoads(h_z, axles, wheels)


def static_normal_loads(config):
    return solve_normal_loads(config, config.gravity * np.array((config.tractor.mass, config.trailer.mass)),
                              np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 3)))


def slip_angle(u, w, velocity_eps):
    return np.arctan2(w, np.hypot(u, velocity_eps))


def slip_gradient(u, w, velocity_eps):
    width = np.hypot(u, velocity_eps)
    return width / (width**2 + w**2)


def relaxed_slip_step(alpha, u, w, length, dt):
    """Exact update with piecewise-constant contact velocity.

    Alpha here uses the relaxation ODE convention, opposite to slip_angle.
    """
    speed = np.abs(u)
    x = dt * speed / length
    integral = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
    return alpha * np.exp(-x) - w * (dt / length) * integral


def wheel_fractions(loads):
    positive = np.maximum(loads, 0)
    denominator = positive.sum(axis=-1, keepdims=True)
    return np.divide(positive, denominator, out=np.full_like(positive, 0.5), where=denominator > 0)


def friction_ratio(forces, loads, mu):
    demand = np.linalg.norm(forces, axis=-1)
    return np.divide(demand, mu * loads, out=np.full_like(demand, np.inf), where=loads > 0)


@dataclass(frozen=True)
class WheelForces:
    demanded: np.ndarray
    actual: np.ndarray
    unsaturated_share: np.ndarray
    rho_demand: np.ndarray
    rho_actual: np.ndarray


def distribute_wheel_forces(longitudinal, lateral, loads, mu, *, clip=True):
    """Equal longitudinal split, load-proportional lateral split, then per-wheel clipping."""
    fractions = wheel_fractions(loads)
    fx = 0.5 * np.broadcast_to(np.asarray(longitudinal)[..., None], loads.shape)
    fy = np.asarray(lateral)[..., None] * fractions
    demand = np.stack((fx, fy), axis=-1)
    cap = mu * np.maximum(loads, 0)
    if clip:
        bounded_x = np.clip(fx, -cap, cap)
        available_y = np.sqrt(np.maximum(0, (cap - bounded_x) * (cap + bounded_x)))
        actual = np.stack((bounded_x, np.clip(fy, -available_y, available_y)), axis=-1)
        unsaturated = (np.abs(fy) < available_y) & (loads > 0)
    else:
        actual = demand
        unsaturated = loads > 0
    return WheelForces(demand, actual, np.sum(fractions * unsaturated, axis=-1),
                       friction_ratio(demand, loads, mu), friction_ratio(actual, loads, mu))


def minimax_longitudinal(total, lateral_front, lateral_rear, capacity_front, capacity_rear,
                         *, lateral_shift=0.0, lateral_slope=0.0):
    """Closed-form minimizer of the larger squared front/rear friction ratio.

    The front axle takes longitudinal force x and the rear takes total - x.
    The correction lateral_shift + lateral_slope * x is transferred from
    front to rear. The minimizer is a quadratic vertex or an intersection.
    """
    total, lateral_front, lateral_rear, cap_f, cap_r, shift, slope = np.broadcast_arrays(
        total, lateral_front, lateral_rear, capacity_front, capacity_rear, lateral_shift, lateral_slope
    )
    if np.any((cap_f <= 0) | (cap_r <= 0)):
        raise ValueError("Positive axle capacities are required")
    front_base, rear_base = lateral_front - shift, lateral_rear + shift
    af = (1 + slope**2) / cap_f**2
    ar = (1 + slope**2) / cap_r**2
    bf = -2 * slope * front_base / cap_f**2
    br = 2 * (slope * rear_base - total) / cap_r**2
    cf = (front_base / cap_f)**2
    cr = (total / cap_r)**2 + (rear_base / cap_r)**2
    a, b, c = af - ar, bf - br, cf - cr
    disc = b**2 - 4 * a * c
    stable = -0.5 * (b + np.copysign(np.sqrt(np.maximum(0, disc)), b))
    primary = np.divide(stable, a, out=np.zeros_like(a), where=(a != 0) & (disc >= 0))
    secondary = np.divide(c, stable, out=np.zeros_like(c), where=(stable != 0) & (disc >= 0))
    candidates = np.stack((-bf / (2 * af), -br / (2 * ar), primary, secondary), axis=-1)
    y_transfer = slope[..., None] * candidates
    front = np.hypot(candidates, front_base[..., None] - y_transfer) / cap_f[..., None]
    rear = np.hypot(total[..., None] - candidates, rear_base[..., None] + y_transfer) / cap_r[..., None]
    best = np.argmin(np.maximum(front, rear), axis=-1)
    return np.take_along_axis(candidates, best[..., None], axis=-1)[..., 0]
