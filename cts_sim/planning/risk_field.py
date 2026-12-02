"""Adhesion demand under causal deck-motion uncertainty."""

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.special import ndtri

from ..dynamics.inverse_dynamics import evaluate_inverse_dynamics_batch
from ..dynamics.kinematics import generalized_reference
from ..environment.frames import SurfaceFrame
from ..prediction import ConditionalDeckDistribution, sigma_points_gaussian
from ..prediction.predictors import normalize_samples


class RiskMode(str, Enum):
    P_flat = "P_flat"
    P0 = "P0"
    P_env = "P_env"
    P1 = "P1"
    P_oracle = "P_oracle"


@dataclass(frozen=True)
class AdhesionRisk:
    rho_tilde: np.ndarray
    min_wheel_load: np.ndarray


@dataclass(frozen=True)
class SpatialRiskCache:
    """Trilinear interpolation on a rectangular grid with cyclic heading."""

    x: np.ndarray
    y: np.ndarray
    psi_A: np.ndarray
    rho_tilde: np.ndarray
    min_wheel_load: np.ndarray

    def query_cache(self, x, y, psi_A):
        x, y, psi = np.broadcast_arrays(x, y, psi_A)
        if (not np.isfinite([x, y, psi]).all() or np.any((x < self.x[0]) | (x > self.x[-1]))
                or np.any((y < self.y[0]) | (y > self.y[-1]))):
            raise ValueError("Cache query must lie inside the spatial grid")
        psi = (psi - self.psi_A[0]) % (2 * np.pi) + self.psi_A[0]
        axes = (self.x, self.y, np.r_[self.psi_A, self.psi_A[0] + 2 * np.pi])
        indices, fractions = [], []
        for coordinate, axis in zip((x, y, psi), axes):
            i = np.clip(np.searchsorted(axis, coordinate, side="right") - 1, 0, len(axis) - 2)
            indices.append(i)
            fractions.append((coordinate - axis[i]) / (axis[i + 1] - axis[i]))
        ix, iy, ip = indices
        rho, load = np.zeros(x.shape), np.zeros(x.shape)
        for dx in (0, 1):
            for dy in (0, 1):
                for dp in (0, 1):
                    weight = np.prod([f if side else 1 - f for f, side in zip(fractions, (dx, dy, dp))], axis=0)
                    index = ix + dx, iy + dy, (ip + dp) % len(self.psi_A)
                    rho += weight * np.where(weight > 0, self.rho_tilde[index], 0)
                    load += weight * np.where(weight > 0, self.min_wheel_load[index], 0)
        return AdhesionRisk(rho, load)


class AdhesionRiskEvaluator:
    """Propagate nine SI deck-state channels through the inverse dynamics.

    The sigma-point estimate uses the mean and standard deviation of peak
    wheel demand. Monte Carlo can measure the approximation error from the
    nonlinear wheel maximum and load transfer.
    """

    def __init__(self, config, frame=SurfaceFrame(), mode=RiskMode.P_flat, history_samples=None,
                 predictor=None, H_d=0., *, dt=0.25, t_c=0., trajectory=None, kappa=2.0, transition_s=None, quantile=0.90):
        if not np.isfinite(quantile) or not 0 < quantile < 1:
            raise ValueError("Risk quantile must lie strictly between zero and one")
        self.quantile = quantile
        self.config, self.frame, self.mode = config, frame, RiskMode(mode)
        if not np.isfinite([dt, t_c, H_d, kappa]).all() or dt <= 0 or min(H_d, kappa) < 0:
            raise ValueError("Invalid sampling interval, checkpoint, horizon or sigma-point weight")
        self.t_c, self.H_d, self.dt, self.kappa = t_c, H_d, dt, kappa
        self.distribution = None
        self.cache = None
        self.trajectory = None
        self.plateau_s = 0.
        if self.mode is RiskMode.P_oracle:
            if trajectory is None:
                raise ValueError("Oracle risk requires a deck trajectory")
            self.trajectory = trajectory
            self.plateau_s = np.inf
        if self.mode in (RiskMode.P0, RiskMode.P_env, RiskMode.P1):
            history = normalize_samples(history_samples)
            if history.shape[1] != 9:
                raise ValueError("Inverse dynamics requires history in the nine DeckState channels")
            self.last = history[-1].copy()
            if self.mode is RiskMode.P0:
                self.plateau_s = H_d + dt
            else:
                if self.mode is RiskMode.P1 and H_d > 0 and predictor is None:
                    raise ValueError("P1 requires a fitted predictor for a positive valid horizon")
                active = predictor if self.mode is RiskMode.P1 else None
                self.distribution = ConditionalDeckDistribution(history, active, H_d, dt, transition_s)
                self.env_points = self._reduce_points(*sigma_points_gaussian(
                    self.distribution.env_mean, self.distribution.env_cov, kappa
                ))
                if self.mode is RiskMode.P1:
                    self.plateau_s = self.distribution.plateau_s

    def moments(self, tau):
        tau = np.asarray(tau, dtype=float)
        if np.any(~np.isfinite(tau) | (tau < 0)):
            raise ValueError("Risk must be queried at a finite lead at or after the checkpoint")
        zero_cov = np.broadcast_to(0., (*tau.shape, 9, 9))
        if self.mode is RiskMode.P1:
            return self.distribution.moments(tau)
        if self.mode is RiskMode.P_env:
            return (np.broadcast_to(self.distribution.env_mean, (*tau.shape, 9)),
                    np.broadcast_to(self.distribution.env_cov, (*tau.shape, 9, 9)))
        if self.mode is RiskMode.P_oracle:
            return self.trajectory.sample_at(self.t_c + tau), zero_cov
        if self.mode is RiskMode.P0:
            blend = np.clip((tau - self.H_d) / self.dt, 0, 1)
            return (1 - blend**2 * (3 - 2 * blend))[..., None] * self.last, zero_cov
        return np.broadcast_to(0., (*tau.shape, 9)), zero_cov

    @staticmethod
    def _reduce_points(points, weights):
        # Recombine directions with identically zero spread into the centre weight.
        varying = np.any(points != points[..., :1, :], axis=-1).reshape(-1, len(weights)).any(axis=0)
        varying[0] = True
        reduced = weights[varying].copy()
        reduced[0] += weights[~varying].sum()
        return points[..., varying, :], reduced

    def _inverse(self, q, qd, qdd, delta, points):
        result = evaluate_inverse_dynamics_batch(
            np.asarray(q)[..., None, :], np.asarray(qd)[..., None, :], np.asarray(qdd)[..., None, :],
            np.asarray(delta)[..., None], self.config, deck=points, frame=self.frame,
        )
        rho = np.max(result.rho_wheel, axis=(-2, -1))
        load = np.min(result.loads.wheels, axis=(-3, -2, -1))
        return rho, load

    def _quantile(self, q, qd, qdd, delta, points, weights):
        rho, load = self._inverse(q, qd, qdd, delta, points)
        if len(weights) == 1:
            return AdhesionRisk(rho[..., 0], load)
        bad = np.any(~np.isfinite(rho), axis=-1)
        # Center on the first point to preserve the exact deterministic limit.
        finite = np.where(bad[..., None], 0., rho)
        offsets = finite - finite[..., :1]
        mean_offset = offsets @ weights
        variance = (offsets - mean_offset[..., None])**2 @ weights
        q90 = finite[..., 0] + mean_offset + ndtri(self.quantile) * np.sqrt(variance)
        return AdhesionRisk(np.where(bad, np.inf, q90), load)

    def evaluate(self, tau, q, qd, qdd, delta):
        """Evaluate any broadcastable set of poses and leads in one inverse batch."""
        tau = np.asarray(tau, dtype=float)
        if np.any(~np.isfinite(tau) | (tau < 0)):
            raise ValueError("Supply finite, nonnegative leads")
        if self.mode is RiskMode.P_env or (self.mode is RiskMode.P1 and np.all(tau >= self.plateau_s)):
            result = self._quantile(q, qd, qdd, delta, *self.env_points)
            shape = np.broadcast_shapes(tau.shape, result.rho_tilde.shape)
            return AdhesionRisk(np.broadcast_to(result.rho_tilde, shape), np.broadcast_to(result.min_wheel_load, shape))
        mean, cov = self.moments(tau)
        if not np.any(cov):
            return self._quantile(q, qd, qdd, delta, mean[..., None, :], np.ones(1))
        points, weights = self._reduce_points(*sigma_points_gaussian(mean, cov, self.kappa))
        return self._quantile(q, qd, qdd, delta, points, weights)

    def evaluate_mc_quantile(self, tau, q, qd, qdd, delta, *, n_samples=8192, seed=0, quantile=None):
        quantile = self.quantile if quantile is None else quantile
        if not np.isfinite(quantile) or not 0 < quantile < 1:
            raise ValueError("Risk quantile must lie strictly between zero and one")
        """Sample the actual adhesion-demand quantile under the same Gaussian moments."""
        if n_samples < 1:
            raise ValueError("Monte Carlo requires at least one sample")
        mean, cov = self.moments(tau)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))[..., None, :]
        normal = np.random.default_rng(seed).standard_normal((*mean.shape[:-1], n_samples, 9))
        points = mean[..., None, :] + normal @ factor.swapaxes(-1, -2)
        rho, _ = self._inverse(q, qd, qdd, delta, points)
        return np.quantile(rho, quantile, axis=-1, method="inverted_cdf")

    def build_spatial_cache(self, x, y, psi_A, *, beta=0., tau=None, batch_size=512):
        """Build a checkpoint static-hold grid in vectorized batches.

        P1 defaults to its far-field envelope. Oracle grids require an explicit lead.
        """
        x, y, psi_A = (np.array(axis, dtype=float, copy=True) for axis in (x, y, psi_A))
        if any(axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
               or np.any(np.diff(axis) <= 0) for axis in (x, y, psi_A)):
            raise ValueError("Cache axes must contain at least two increasing finite coordinates")
        if psi_A[-1] - psi_A[0] >= 2 * np.pi or batch_size < 1:
            raise ValueError("Exclude the duplicate periodic endpoint and use positive batch size")
        lead = self.plateau_s if tau is None else tau
        shape = len(x), len(y), len(psi_A)
        grid = np.stack(np.meshgrid(x, y, psi_A, indexing="ij"), axis=-1).reshape(-1, 3)
        poses = np.column_stack((grid, np.full(len(grid), beta)))
        rho, loads = np.empty(len(grid)), np.empty(len(grid))
        for start in range(0, len(grid), batch_size):
            section = slice(start, start + batch_size)
            q, qd, qdd = generalized_reference(poses[section], 0, 0, 0, 0, self.config.geometry)
            values = self.evaluate(lead, q, qd, qdd, 0)
            rho[section], loads[section] = values.rho_tilde, values.min_wheel_load
        self.cache = SpatialRiskCache(x, y, psi_A, rho.reshape(shape), loads.reshape(shape))
        return self.cache

    def query_cache(self, x, y, psi_A):
        if self.cache is None:
            raise ValueError("Build the spatial cache before querying it")
        return self.cache.query_cache(x, y, psi_A)
