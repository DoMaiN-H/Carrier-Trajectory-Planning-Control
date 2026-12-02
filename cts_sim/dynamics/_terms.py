"""Shared numerical terms for forward and inverse dynamics."""

from dataclasses import dataclass

import numpy as np

from ..environment.frames import angular_motion, effective_acceleration, rotation_z
from ..environment.wave_deck import DeckState
from .kinematics import cross, dot, heading, left
from .tire_load import solve_normal_loads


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
