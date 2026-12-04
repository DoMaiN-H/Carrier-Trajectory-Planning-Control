"""Periodic wave synthesis and one-way kinematic surface excitation."""

from dataclasses import dataclass, field
from math import sqrt
from typing import Iterable

import numpy as np

from ..config import DirTransferConfig, SeaState, UniTransferConfig, load_wave_protocol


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

    @property
    def omega(self):
        return self._omega

    @property
    def derivatives(self):
        return self._derivatives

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


def _synthesis_grid(seed, period, dt_s):
    n = _grid_size(period, dt_s) // 2 - 1
    dw = 2 * np.pi / period
    omega = dw * np.arange(1, n + 1)
    rng = np.random.Generator(np.random.PCG64(seed))
    phase = rng.uniform(0.0, 2 * np.pi, n)
    return rng, omega, dw, np.exp(1j * phase)


def _synthesis(sea, seed, period, dt_s):
    rng, omega, dw, phase = _synthesis_grid(seed, period, dt_s)
    return rng, omega, 2 * ittc_spectrum(omega, sea) * dw, phase


def M_uni(sea: SeaState, seed: int, *, active_channels: Iterable[str] = CHANNELS,
          protocol: UniTransferConfig | None = None):
    protocol = load_wave_protocol().uni if protocol is None else protocol
    period = protocol.period_s
    _, omega, power, phase = _synthesis(sea, seed, period, protocol.dt_s)
    eta = np.sqrt(power) * phase
    s = 1j * omega
    return DeckMotionTrajectory(period, np.column_stack((
        eta,
        eta * protocol.heave_K / (1 + protocol.heave_tau_s * s)**2,
        eta * np.deg2rad(protocol.roll_K_deg_per_m) * (protocol.roll_tau_s * s) / (1 + protocol.roll_tau_s * s)**3,
        eta * np.deg2rad(protocol.pitch_K_deg_per_m) * (protocol.pitch_tau_s * s) / (1 + protocol.pitch_tau_s * s)**3,
    )), frozenset(active_channels))


def carrier_rao_natural_frequencies(protocol: DirTransferConfig) -> tuple[float, float, float]:
    """Return the roll, pitch and heave natural frequencies in rad/s."""
    hull, roll, pitch, heave = protocol.vessel_hull, protocol.roll, protocol.pitch, protocol.heave
    g = protocol.gravity_m_s2
    scale = sqrt(hull.waterplane_coeff_Cw)
    beam, length = scale * hull.beam_ref_m, scale * hull.length_ref_m
    displacement_kg = 1000 * hull.displacement_t
    return (
        sqrt(g * roll.GM_T_m / ((1 + roll.added_inertia_ratio_phi) * (roll.c_phi * beam)**2)),
        sqrt(g * pitch.GM_L_m / ((1 + pitch.added_inertia_ratio_theta) * (pitch.c_theta * length)**2)),
        sqrt(protocol.seawater_density_kg_m3 * g * (length * beam)
             / ((1 + heave.added_mass_ratio_z) * displacement_kg)),
    )


def _intrinsic_frequencies(omega_e: np.ndarray, alpha_e: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(alpha_e) <= 1e-12:
        return omega_e, np.ones_like(omega_e)
    discriminant = 1 + 4 * alpha_e * omega_e
    # Following seas use the primary branch and omit bins near or beyond its fold.
    valid = discriminant > 1e-6
    root = np.sqrt(np.where(valid, discriminant, 1.0))
    return np.where(valid, 2 * omega_e / (1 + root), 0.0), np.where(valid, 1 / root, 0.0)


def _carrier_rao(s: np.ndarray, k: np.ndarray, omega_n: float, damping: float,
                 smith_length: float, tau: float, gain: float) -> np.ndarray:
    return (gain * np.exp(-k * smith_length) * omega_n**2
            / ((s**2 + 2 * damping * omega_n * s + omega_n**2) * (1 + tau * s)))


def _legacy_directional_motion(eta: np.ndarray, omega: np.ndarray, direction: np.ndarray,
                               protocol: DirTransferConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = 1j * omega
    ratio = omega / protocol.roll_omega_r_rad_s
    return (
        eta * protocol.heave_K / (1 + protocol.heave_tau_z_s * s)**2,
        eta * (-1j * np.sin(direction)) * np.deg2rad(protocol.roll_K_phi_deg) * ratio
        / ((1 - ratio**2 + (2j * protocol.roll_zeta_r) * ratio) * (1 + protocol.roll_tau_roll_lp_s * s)),
        eta * (-s * np.cos(direction)) * np.deg2rad(protocol.pitch_K_theta_deg) * protocol.pitch_tau_theta_s
        / (1 + protocol.pitch_tau_theta_s * s)**3,
    )


def M_dir(sea: SeaState, seed: int, chi: float, *, active_channels: Iterable[str] = CHANNELS,
          protocol: DirTransferConfig | None = None) -> DeckMotionTrajectory:
    """Synthesize directional motion with encounter angle chi in radians."""
    if not np.isfinite(chi):
        raise ValueError("Encounter angle must be finite")
    protocol = load_wave_protocol().dir if protocol is None else protocol
    period = protocol.period_s
    rng, omega_e, dw_e, phase = _synthesis_grid(seed, period, protocol.dt_s)
    carrier_rao = protocol.model_type == "carrier_rao"
    if carrier_rao:
        alpha_e = protocol.ship_speed_m_s * np.cos(chi) / protocol.gravity_m_s2
        omega, jacobian = _intrinsic_frequencies(omega_e, alpha_e)
        power = 2 * (ittc_spectrum(omega, sea) * jacobian) * dw_e
    else:
        power = 2 * ittc_spectrum(omega_e, sea) * dw_e
    eta = np.sqrt(power * rng.exponential(1.0, len(omega_e))) * phase
    direction = chi + rng.normal(0.0, np.deg2rad(protocol.directional_spread_std_deg), len(omega_e))
    if carrier_rao:
        w_phi, w_theta, w_z = carrier_rao_natural_frequencies(protocol)
        heave, roll, pitch = protocol.heave, protocol.roll, protocol.pitch
        k, s = omega**2 / protocol.gravity_m_s2, 1j * omega_e
        z = eta * _carrier_rao(s, k, w_z, heave.xi_z, heave.smith_depth_z_m, heave.tau_lp_z_s, heave.gain_z)
        phi = eta * (-1j * k * np.sin(direction)) * _carrier_rao(
            s, k, w_phi, roll.xi_phi, roll.smith_depth_phi_m, roll.tau_lp_phi_s, roll.gain_phi,
        )
        theta = eta * (-1j * k * np.cos(direction)) * _carrier_rao(
            s, k, w_theta, pitch.xi_theta, pitch.smith_length_theta_m, pitch.tau_lp_theta_s, pitch.gain_theta,
        )
    else:
        z, phi, theta = _legacy_directional_motion(eta, omega_e, direction, protocol)
    return DeckMotionTrajectory(period, np.column_stack((eta, z, phi, theta)), frozenset(active_channels))
