"""Periodic wave synthesis and one-way kinematic surface excitation."""

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..config import SeaState


CHANNELS = frozenset(("heave", "roll", "pitch"))
FINE_DT = 0.01


@dataclass(frozen=True)
class DeckState:
    z: float = 0.0
    phi: float = 0.0
    theta: float = 0.0
    dz: float = 0.0
    dphi: float = 0.0
    dtheta: float = 0.0
    ddz: float = 0.0
    ddphi: float = 0.0
    ddtheta: float = 0.0


def ittc_spectrum(omega, sea: SeaState):
    omega = np.asarray(omega, dtype=float)
    if np.any(~np.isfinite(omega) | (omega < 0)):
        raise ValueError("Use finite nonnegative angular frequencies")
    # Evaluate in log space to avoid an inf * 0 product near zero frequency.
    positive = omega > 0
    log_w = np.log(np.where(positive, omega, 1.0))
    log_period = np.log(sea.period)
    with np.errstate(over="ignore", under="ignore"):
        shape = np.exp(-4 * log_period - 5 * log_w - 691 * np.exp(-4 * (log_period + log_w)))
    return np.where(positive, 173 * sea.height**2 * shape, 0.0)


def _immutable(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class DeckMotionTrajectory:
    period: float
    _coefficients: np.ndarray = field(repr=False)
    active_channels: frozenset[str] = CHANNELS
    _omega: np.ndarray = field(init=False, repr=False)
    _derivatives: np.ndarray = field(init=False, repr=False)
    _table: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        mask = frozenset(self.active_channels)
        if not mask <= CHANNELS:
            raise ValueError(f"Unknown motion channels {mask - CHANNELS}")
        count = _grid_size(self.period, FINE_DT)
        coeff = np.asarray(self._coefficients, dtype=complex).copy()
        if coeff.ndim != 2 or coeff.shape[1] != 4 or not 0 < len(coeff) < count / 2:
            raise ValueError("Supply one spectral coefficient per harmonic and channel (eta, z, phi, theta)")
        for i, channel in enumerate(("heave", "roll", "pitch"), 1):
            if channel not in mask:
                coeff[:, i] = 0
        omega = (2 * np.pi / self.period) * np.arange(1, len(coeff) + 1)
        derivatives = coeff[:, None, :] * (1j * omega[:, None, None]) ** np.arange(5)[None, :, None]
        object.__setattr__(self, "active_channels", mask)
        object.__setattr__(self, "_coefficients", _immutable(coeff))
        object.__setattr__(self, "_omega", _immutable(omega))
        object.__setattr__(self, "_derivatives", _immutable(derivatives))
        object.__setattr__(self, "_table", _immutable(self._fft_grid(count, derivatives)))

    @staticmethod
    def _fft_grid(count, derivatives):
        spectrum = np.zeros((count // 2 + 1, *derivatives.shape[1:]), dtype=complex)
        spectrum[1:len(derivatives) + 1] = 0.5 * count * derivatives
        return np.fft.irfft(spectrum, n=count, axis=0)

    def _exact(self, times):
        times = np.asarray(times, dtype=float)
        if not np.all(np.isfinite(times)):
            raise ValueError("Evaluation times must be finite")
        phase = np.exp(1j * np.remainder(times, self.period)[..., None] * self._omega)
        return (phase @ self._derivatives[:, :3].reshape(len(self._omega), 12)).real.reshape(
            *times.shape, 3, 4
        )

    def _interpolate(self, times):
        times = np.asarray(times, dtype=float)
        if not np.all(np.isfinite(times)):
            raise ValueError("Evaluation times must be finite")
        grid_position = np.remainder(times, self.period) / FINE_DT
        index = np.floor(grid_position).astype(int)
        u = (grid_position - index)[..., None, None]
        left = self._table[index % len(self._table)]
        right = self._table[(index + 1) % len(self._table)]
        # Quintic Hermite interpolation for each analytic derivative, using
        # derivatives through fourth order at the endpoints.
        complement = 1 - u
        y0, y1 = left[..., :3, :], right[..., :3, :]
        v0, v1 = FINE_DT * left[..., 1:4, :], FINE_DT * right[..., 1:4, :]
        a0, a1 = FINE_DT**2 * left[..., 2:5, :], FINE_DT**2 * right[..., 2:5, :]
        blend = u**3 * (10 - 15 * u + 6 * u**2)
        return (y0 + blend * (y1 - y0)
                + u * complement**3 * (1 + 3 * u) * v0
                - u**3 * complement * (1 + 3 * complement) * v1
                + 0.5 * u**2 * complement**3 * a0
                + 0.5 * u**3 * complement**2 * a1)

    def evaluate_exact(self, t: float) -> DeckState:
        return DeckState(*self._exact(float(t))[:, 1:].ravel().tolist())

    def evaluate(self, t: float) -> DeckState:
        return DeckState(*self._interpolate(float(t))[:, 1:].ravel().tolist())

    def sample_at(self, times):
        """Vectorized SI deck states with the nine fields of DeckState on the last axis."""
        values = self._interpolate(times)[..., 1:]
        return values.reshape(*values.shape[:-2], 9)

    def sample_grid(self, dt: float = 0.25):
        """Return (time, ten columns of eta and DeckState) over one period in SI."""
        count = _grid_size(self.period, dt)
        times = dt * np.arange(count)
        values = (self._fft_grid(count, self._derivatives[:, :3])
                  if 2 * len(self._omega) < count else self._interpolate(times))
        return times, np.column_stack((values[:, 0, 0], values[:, :, 1:].reshape(count, 9)))


def _grid_size(period, step):
    if not np.isfinite(period) or not np.isfinite(step) or min(period, step) <= 0:
        raise ValueError("Period and step must be positive and finite")
    count = round(period / step)
    if count < 1 or not np.isclose(count * step, period, rtol=0, atol=1e-9):
        raise ValueError("The sampling step must divide the period")
    return count


def _synthesis(sea, seed, period):
    n = _grid_size(period, 0.25) // 2 - 1
    dw = 2 * np.pi / period
    omega = dw * np.arange(1, n + 1)
    rng = np.random.Generator(np.random.PCG64(seed))
    phase = rng.uniform(0.0, 2 * np.pi, n)
    amplitude_squared = 2 * ittc_spectrum(omega, sea) * dw
    return rng, omega, amplitude_squared, np.exp(1j * phase)


def M_uni(sea: SeaState, seed: int, *, active_channels: Iterable[str] = CHANNELS):
    period = 600.0
    _, omega, power, phase = _synthesis(sea, seed, period)
    eta = np.sqrt(power) * phase
    s = 1j * omega
    return DeckMotionTrajectory(period, np.column_stack((
        eta,
        eta * 0.75 / (1 + 0.9 * s)**2,
        eta * np.deg2rad(3.0) * (1.4 * s) / (1 + 1.4 * s)**3,
        eta * np.deg2rad(1.5) * s / (1 + s)**3,
    )), frozenset(active_channels))


def M_dir(sea: SeaState, seed: int, chi: float, *, active_channels: Iterable[str] = CHANNELS):
    """Synthesize directional motion with encounter angle chi in radians."""
    if not np.isfinite(chi):
        raise ValueError("Encounter angle must be finite")
    period = 900.0
    rng, omega, power, phase = _synthesis(sea, seed, period)
    eta = np.sqrt(power * rng.exponential(1.0, len(omega))) * phase
    direction = chi + rng.normal(0.0, np.deg2rad(22), len(omega))
    s = 1j * omega
    ratio = omega / 0.55
    return DeckMotionTrajectory(period, np.column_stack((
        eta,
        eta * 0.75 / (1 + 0.95 * s)**2,
        eta * (-1j * np.sin(direction)) * np.deg2rad(1.65) * ratio
        / ((1 - ratio**2 + 0.36j * ratio) * (1 + 0.8 * s)),
        eta * (-s * np.cos(direction)) * np.deg2rad(1.95) * 1.05 / (1 + 1.05 * s)**3,
    )), frozenset(active_channels))
