"""Signed-speed non-slip kinematics and coordinates on the hitch manifold."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from ..config import Articulation


def heading(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def left(vector):
    return np.stack((-vector[..., 1], vector[..., 0]), axis=-1)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Pose:
    p_M: np.ndarray
    p_E: np.ndarray
    p_H: np.ndarray
    p_G_A: np.ndarray
    p_G_T: np.ndarray
    p_F: np.ndarray
    psi_T: np.ndarray


def reconstruct_pose(x, model: Articulation):
    x = np.asarray(x, dtype=float)
    p_m, psi_a, beta = x[..., :2], x[..., 2], x[..., 3]
    psi_t = psi_a + beta
    ea, et = heading(psi_a), heading(psi_t)
    ex, ey = model.evaluation_offset
    p_h = p_m + model.l_a * ea
    p_t = p_h - model.c_h * et
    return Pose(p_m, p_m + ex * ea + ey * left(ea), p_h, p_m + model.b_a * ea,
                p_t, p_t + model.a * et, psi_t)


def terminal_errors(state, target, geometry) -> tuple[float, float]:
    pose = reconstruct_pose(np.stack((state, target)), geometry)
    angle = state[2] - target[2]
    return float(np.linalg.norm(pose.p_E[0] - pose.p_E[1])), float(abs(np.arctan2(np.sin(angle), np.cos(angle))))


_terminal_errors = terminal_errors


def pose_E_to_pose_M(x_E, y_E, psi_A_rad, beta_rad, geometry: Articulation) -> np.ndarray:
    ex, ey = geometry.evaluation_offset
    direction = heading(psi_A_rad)
    x_M, y_M = np.array([x_E, y_E]) - ex * direction - ey * left(direction)
    return np.array([x_M, y_M, float(psi_A_rad), float(beta_rad)], dtype=float)


def delta_limit(model: Articulation):
    """Coaxial equilibrium steering bound for reverse travel."""
    return np.arctan(model.l_t / model.l_a)


def _rates(beta, speed, steer, model):
    beta, speed, steer = np.broadcast_arrays(beta, speed, steer)
    s_t = speed * np.tan(steer) / model.l_t
    v_a = speed * np.cos(beta) + model.m1 * s_t * np.sin(beta)
    s_a = (speed * np.sin(beta) - model.m1 * s_t * np.cos(beta)) / model.l_a
    return v_a, s_a, s_t


def kinematic_rhs(x, speed, steer, model: Articulation):
    x = np.asarray(x)
    v_a, s_a, s_t = _rates(x[..., 3], speed, steer, model)
    return np.concatenate((v_a[..., None] * heading(x[..., 2]), s_a[..., None],
                           (s_t - s_a)[..., None]), axis=-1)


def independent_to_generalized(x8, model: Articulation):
    """Map [Mx, My, psi_A, beta, u_M, w_M, psi_A_dot, beta_dot] to (q, qd)."""
    x = np.asarray(x8, dtype=float)
    pose = reconstruct_pose(x, model)
    ea, et = heading(x[..., 2]), heading(pose.psi_T)
    sa, st = x[..., 6], x[..., 6] + x[..., 7]
    vm = x[..., 4:5] * ea + x[..., 5:6] * left(ea)
    va = vm + model.b_a * sa[..., None] * left(ea)
    vt = vm + model.l_a * sa[..., None] * left(ea) - model.c_h * st[..., None] * left(et)
    return (np.concatenate((pose.p_G_T, pose.psi_T[..., None], pose.p_G_A, x[..., 2:3]), axis=-1),
            np.concatenate((vt, st[..., None], va, sa[..., None]), axis=-1))


def generalized_to_independent(q, qd, model: Articulation):
    """Recover independent coordinates on g(q)=0 and J(q) qd=0."""
    q, qd = np.asarray(q), np.asarray(qd)
    ea = heading(q[..., 5])
    vm = qd[..., 3:5] - model.b_a * qd[..., 5:6] * left(ea)
    return np.concatenate((q[..., 3:5] - model.b_a * ea, q[..., 5:6], q[..., 2:3] - q[..., 5:6],
                           np.stack((dot(vm, ea), dot(vm, left(ea))), axis=-1),
                           qd[..., 5:6], qd[..., 2:3] - qd[..., 5:6]), axis=-1)


def generalized_reference(x, speed, steer, accel, steer_rate, model: Articulation):
    """Evaluate pose, velocity and analytic acceleration of a kinematic motion."""
    x = np.asarray(x, dtype=float)
    beta, speed, steer, accel, steer_rate = np.broadcast_arrays(x[..., 3], speed, steer, accel, steer_rate)
    x = np.broadcast_to(x, (*beta.shape, 4))
    c, s = np.cos(beta), np.sin(beta)
    va, sa, st = _rates(beta, speed, steer, model)
    beta_rate = st - sa
    dt_st = (accel * np.tan(steer) + speed * steer_rate / np.cos(steer)**2) / model.l_t
    dt_va = accel * c - speed * s * beta_rate + model.m1 * (dt_st * s + st * c * beta_rate)
    dt_sa = (accel * s + speed * c * beta_rate
             - model.m1 * (dt_st * c - st * s * beta_rate)) / model.l_a
    ea, et = heading(x[..., 2]), heading(x[..., 2] + beta)
    zero = np.zeros_like(va)
    x8 = np.concatenate((x, np.stack((va, zero, sa, beta_rate), axis=-1)), axis=-1)
    q, qd = independent_to_generalized(x8, model)
    am = dt_va[..., None] * ea + (va * sa)[..., None] * left(ea)
    angular_a = dt_sa[..., None] * left(ea) - sa[..., None]**2 * ea
    angular_t = dt_st[..., None] * left(et) - st[..., None]**2 * et
    acc_t = am + model.l_a * angular_a - model.c_h * angular_t
    acc_a = am + model.b_a * angular_a
    qdd = np.concatenate((acc_t, dt_st[..., None], acc_a, dt_sa[..., None]), axis=-1)
    return q, qd, qdd


class MotionPrimitive:
    """Join speed and steering endpoints with zero endpoint rates.

    Integrate the four kinematic coordinates with a dense numerical solution.
    Compute the reference velocity and acceleration from that pose analytically.
    """

    def __init__(self, start, model, duration, *, speed_start, speed_end,
                 steer_start, steer_end, max_accel=0.35, max_steer_rate=np.deg2rad(20)):
        start = np.asarray(start, dtype=float)
        if start.shape != (4,) or not np.isfinite(start).all():
            raise ValueError("Start must contain four finite coordinates")
        limits = (duration, max_accel, max_steer_rate)
        endpoints = (speed_start, speed_end, steer_start, steer_end)
        if not np.isfinite((*limits, *endpoints)).all() or min(limits) <= 0:
            raise ValueError("Duration and rate limits must be finite and positive")
        if max(abs(steer_start), abs(steer_end)) >= np.pi / 2:
            raise ValueError("Steering angles must lie strictly between -pi/2 and pi/2")
        if 1.5 * abs(speed_end - speed_start) > duration * max_accel + 1e-14:
            raise ValueError("Requested speed change exceeds the acceleration limit")
        if 1.5 * abs(steer_end - steer_start) > duration * max_steer_rate + 1e-14:
            raise ValueError("Requested steering change exceeds the steering rate limit")
        self.duration = duration
        self.model = model
        self._initial = np.array((speed_start, steer_start))
        self._change = np.array((speed_end - speed_start, steer_end - steer_start))

        def rhs(t, x):
            values, _ = self.controls(t)
            return kinematic_rhs(x, *values, model)

        solution = solve_ivp(rhs, (0.0, duration), start, method="DOP853",
                             dense_output=True, rtol=2e-12, atol=2e-13)
        if not solution.success:
            raise RuntimeError(solution.message)
        self._solution = solution.sol

    def controls(self, t):
        u = np.asarray(t, dtype=float)[..., None] / self.duration
        if np.any(~np.isfinite(u) | (u < 0) | (u > 1)):
            raise ValueError("Primitive time lies outside its duration")
        return (self._initial + self._change * u**2 * (3 - 2*u),
                self._change * (6 * u * (1 - u) / self.duration))

    def pose(self, t):
        self.controls(t)
        t = np.asarray(t, dtype=float)
        values = self._solution(t.ravel()).T if t.ndim else self._solution(t)
        return values.reshape(*t.shape, 4)

    def evaluate(self, t):
        control, rate = self.controls(t)
        speed, steer = np.moveaxis(control, -1, 0)
        a, steer_rate = np.moveaxis(rate, -1, 0)
        return generalized_reference(self.pose(t), speed, steer, a, steer_rate, self.model)
