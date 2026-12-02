"""Rigid transforms and effective acceleration in a rotating surface frame."""

from dataclasses import dataclass

import numpy as np

from .wave_deck import DeckState


def rotation_z(psi):
    c, s = np.cos(psi), np.sin(psi)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack((np.stack((c, -s, z), axis=-1), np.stack((s, c, z), axis=-1),
                     np.stack((z, z, o), axis=-1)), axis=-2)


def rotation_id(phi, theta):
    cphi, sphi = np.cos(phi), np.sin(phi)
    ctheta, stheta = np.cos(theta), np.sin(theta)
    return np.array(((ctheta, stheta * sphi, stheta * cphi), (0, cphi, -sphi),
                     (-stheta, ctheta * sphi, ctheta * cphi)))


@dataclass(frozen=True)
class SurfaceFrame:
    """Oscillation origin in map coordinates and its undisplaced inertial position."""

    map_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertial_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        for name in ("map_origin", "inertial_origin"):
            origin = tuple(getattr(self, name))
            if len(origin) != 3 or not np.isfinite(origin).all():
                raise ValueError("Origins must be finite three-dimensional points")
            object.__setattr__(self, name, origin)

    def lever_arm(self, xy, height=0.0):
        xy = np.asarray(xy, dtype=float)
        if xy.ndim < 1 or xy.shape[-1] != 2:
            raise ValueError("Map coordinates must end in (x, y)")
        height = np.broadcast_to(height, xy.shape[:-1])
        return np.concatenate((xy, height[..., None]), axis=-1) - self.map_origin

    def deck_to_inertial(self, r, state: DeckState):
        origin = np.asarray(self.inertial_origin) + (0, 0, state.z)
        return np.asarray(r) @ rotation_id(state.phi, state.theta).T + origin

    def inertial_to_deck(self, p, state: DeckState):
        origin = np.asarray(self.inertial_origin) + (0, 0, state.z)
        return (np.asarray(p) - origin) @ rotation_id(state.phi, state.theta)


def body_to_deck(point, origin, yaw):
    return np.einsum("...ij,...j->...i", rotation_z(yaw), point) + origin


def deck_to_body(point, origin, yaw):
    return np.einsum("...ji,...j->...i", rotation_z(yaw), np.asarray(point) - origin)


def right_aft_to_body(points, cg_from_nose):
    """Convert generic raw (right, aft) points to (forward, left) at the CG."""
    points = np.asarray(points, dtype=float)
    return np.stack((cg_from_nose - points[..., 1], -points[..., 0]), axis=-1)


def angular_motion(state):
    """Return deck-frame angular velocity and acceleration, scalar or batched."""
    fields = (state.phi, state.dphi, state.dtheta, state.ddphi, state.ddtheta) if isinstance(
        state, DeckState
    ) else np.moveaxis(np.asarray(state)[..., [1, 4, 5, 7, 8]], -1, 0)
    phi, dphi, dtheta, ddphi, ddtheta = fields
    c, s = np.cos(phi), np.sin(phi)
    omega = np.stack((dphi, c * dtheta, -s * dtheta), axis=-1)
    domega = np.stack((ddphi, c * ddtheta - s * dphi * dtheta,
                      -s * ddtheta - c * dphi * dtheta), axis=-1)
    return omega, domega


def effective_acceleration(r, v, state, gravity=9.81):
    if isinstance(state, DeckState):
        phi, theta, ddz = state.phi, state.theta, state.ddz
    else:
        phi, theta, ddz = np.moveaxis(np.asarray(state)[..., [1, 2, 6]], -1, 0)
    omega, domega = angular_motion(state)
    inertial_vertical = np.stack((np.sin(theta), -np.cos(theta) * np.sin(phi),
                                  -np.cos(theta) * np.cos(phi)), axis=-1)
    return np.asarray(gravity + ddz)[..., None] * inertial_vertical - (
        np.cross(domega, r) + np.cross(omega, np.cross(omega, r)) + 2 * np.cross(omega, v)
    )
