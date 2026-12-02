"""Kinematic steering and longitudinal PI baseline for the tracking ladder."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from ..dynamics.kinematics import heading, left, reconstruct_pose
from ..dynamics.symbolic import body_projected_error_8d


@dataclass(frozen=True)
class CKinConfig:
    forward_lookahead_m: float = 6.0
    reverse_lq_Q_beta: float = 10.0
    reverse_lq_R_delta: float = 1.0
    speed_kp: float = 8000.0
    speed_ki: float = 2000.0
    F_d_max: float = 40000.0
    delta_max: float = np.deg2rad(35)
    delta_rate_max: float = np.deg2rad(20)
    reverse_lq_Q_y: float = 1.0
    reverse_lq_Q_psi: float = 2.0


class KinematicBaselineController:
    """Track tractor geometry in forward gear and stabilize articulation in reverse."""

    def __init__(self, plant_config, snapshot, config=CKinConfig()):
        self.geometry = plant_config.geometry
        self.mass = plant_config.tractor.mass + plant_config.trailer.mass
        self.snapshot, self.config = snapshot, config
        pose = reconstruct_pose(snapshot.x8, self.geometry)
        self.rear = pose.p_G_T - self.geometry.b * heading(pose.psi_T)
        self.distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.rear, axis=0), axis=1))]
        self.integral = 0.
        self._reverse_gains = {}

    def _forward(self, x, k, stop):
        pose = reconstruct_pose(x, self.geometry)
        direction = heading(pose.psi_T)
        rear = pose.p_G_T - self.geometry.b * direction
        # Look ahead from the closest point on the remaining forward leg.
        nearest = k + np.argmin(np.linalg.norm(self.rear[k:stop+1] - rear, axis=1))
        along = self.distance[nearest:stop+1]
        target = min(along[0] + self.config.forward_lookahead_m, along[-1])
        point = np.array([np.interp(target, along, self.rear[nearest:stop+1, i]) for i in range(2)])
        chord = point - rear
        length_sq = chord @ chord
        if length_sq < 1e-8 or chord @ direction <= 0.:
            return float(self.snapshot.u[k, 1])
        return np.arctan2(2 * self.geometry.l_t * (chord @ left(direction)), length_sq)

    def _reverse_gain(self, k, dt):
        if k in self._reverse_gains:
            return self._reverse_gains[k]
        m, cfg = self.geometry, self.config
        xr, delta = self.snapshot.x8[k], self.snapshot.u[k, 1]
        c, s = np.cos(xr[3]), np.sin(xr[3])
        tan = np.tan(delta)
        ratio = c + m.m1 * tan / m.l_t * s
        if abs(ratio) < 1e-5 or xr[4] >= -1e-5:
            return np.zeros(3)
        tractor_speed = xr[4] / ratio
        yaw_beta = (tractor_speed * c + m.m1 * tractor_speed * tan / m.l_t * s) / m.l_a
        tractor_steer = tractor_speed / (m.l_t * np.cos(delta)**2)
        yaw_steer = -m.m1 * tractor_steer * c / m.l_a
        # Local errors [lateral, trailer heading, articulation]; the longitudinal
        # error couples through the turning reference frame as a measured disturbance.
        a = np.array(((0., xr[4], 0.), (0., 0., yaw_beta), (0., 0., -yaw_beta)))
        b = np.array((0., yaw_steer, tractor_steer - yaw_steer))
        generator = np.zeros((4, 4))
        generator[:3, :3], generator[:3, 3] = a, b
        discrete = expm(dt * generator)
        ad, bd = discrete[:3, :3], discrete[:3, 3:]
        q, r = np.diag((cfg.reverse_lq_Q_y, cfg.reverse_lq_Q_psi, cfg.reverse_lq_Q_beta)), np.array([[cfg.reverse_lq_R_delta]])
        try:
            p = solve_discrete_are(ad, bd, q, r)
            gain = np.linalg.solve(r + bd.T @ p @ bd, bd.T @ p @ ad).ravel()
        except np.linalg.LinAlgError:
            # Degenerate no-slip geometry can lose lateral controllability.
            # Stabilize the controllable articulation coordinate in that case.
            ad_beta, bd_beta = ad[2:3, 2:3], bd[2:3]
            if abs(bd_beta.item()) < 1e-12:
                gain = np.zeros(3)
            else:
                p = solve_discrete_are(ad_beta, bd_beta, q[2:3, 2:3], r)
                gain = np.array((0., 0., (bd_beta.T @ p @ ad_beta / (r + bd_beta.T @ p @ bd_beta)).item()))
        self._reverse_gains[k] = gain
        return gain

    def command(self, x8, k, previous_u):
        """Return a rate-limited [drive force, steering angle] and a static-hold request."""
        cfg, ref = self.config, self.snapshot
        dt = ref.t[k+1] - ref.t[k]
        phase = ref.phase[k]
        speed_error = (body_projected_error_8d(x8, ref.x8[k])[4] if phase != "hold" else x8[4])
        proportional = -cfg.speed_kp * speed_error
        if phase == "hold":
            self.integral = 0.
            steer = ref.u[k, 1]
        elif phase == "forward":
            stop = next(s.stop for s in ref.segments if s.start <= k < s.stop)
            steer = self._forward(x8, k, stop)
        else:
            error = body_projected_error_8d(x8, ref.x8[k])
            steer = ref.u[k, 1] - self._reverse_gain(k, dt) @ error[[1, 2, 3]]
        # Feed forward the reference's kinematic acceleration with the total mass.
        feedforward = self.mass * (ref.x8[k+1, 4] - ref.x8[k, 4]) / dt if phase != "hold" else 0.
        proposed = self.integral - cfg.speed_ki * dt * speed_error if phase != "hold" else 0.
        unsaturated = feedforward + proportional + proposed
        if abs(unsaturated) <= cfg.F_d_max or unsaturated * speed_error > 0.:
            self.integral = proposed
        drive = np.clip(feedforward + proportional + self.integral, -cfg.F_d_max, cfg.F_d_max)
        rate = cfg.delta_rate_max * dt
        steer = np.clip(steer, max(-cfg.delta_max, previous_u[1] - rate),
                        min(cfg.delta_max, previous_u[1] + rate))
        return np.array((drive, steer)), phase == "hold"
