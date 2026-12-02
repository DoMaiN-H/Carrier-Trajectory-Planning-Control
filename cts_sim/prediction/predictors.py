"""Causal forecasts from uniformly sampled, SI-valued motion histories."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lstsq
from scipy.spatial.distance import cdist


def normalize_samples(values):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("Supply a nonempty (samples, channels) array of finite values")
    return values


_samples = normalize_samples


def lag_rows(values, p):
    return np.lib.stride_tricks.sliding_window_view(values, p, axis=0).transpose(0, 2, 1)[:, ::-1]


_lag_rows = lag_rows


def _training_rows(history, targets, p, horizon):
    inputs = normalize_samples(history)
    outputs = inputs if targets is None else normalize_samples(targets)
    if len(outputs) != len(inputs) or len(inputs) < p + horizon + 1:
        raise ValueError("Training needs aligned inputs and outputs and at least two complete windows")
    lagged = lag_rows(inputs, p)[:-horizon].reshape(len(inputs) - p - horizon + 1, -1)
    future = np.lib.stride_tricks.sliding_window_view(outputs[p:], horizon, axis=0)
    return lagged, future.transpose(0, 2, 1)


def _covariance(residual):
    centered = residual - residual.mean(axis=0)
    return np.einsum("nhd,nhe->hde", centered, centered) / (len(centered) - 1)


def _shape_parameters(p, horizon):
    if int(p) != p or int(horizon) != horizon or min(p, horizon) < 1:
        raise ValueError("Lag order and forecast length must be positive integers")
    return int(p), int(horizon)


def _lead_count(horizon, maximum):
    value = maximum if horizon is None else horizon
    if int(value) != value or not 1 <= value <= maximum:
        raise ValueError("Forecast horizon exceeds configured range or is not an integer")
    return int(value)


class DirectVARPredictor:
    """Jointly fit one ridge regression per lead on aligned, newest-first lag rows."""

    def __init__(self, p=12, alpha=1e-3, max_horizon=32):
        self.p, self.max_horizon = _shape_parameters(p, max_horizon)
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Ridge penalty must be finite and nonnegative")
        self.alpha = alpha

    def fit(self, history_samples, targets=None):
        x, y = _training_rows(history_samples, targets, self.p, self.max_horizon)
        self.input_mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        self.input_scale_ = np.where(scale > 0, scale, 1)
        self.output_mean_ = y.mean(axis=0)
        features = (x - self.input_mean_) / self.input_scale_
        response = (y - self.output_mean_).reshape(len(x), -1)
        if self.alpha:
            gram = features.T @ features + self.alpha * np.eye(x.shape[1])
            weights = cho_solve(cho_factor(gram), features.T @ response)
        else:
            weights = lstsq(features, response)[0]
        self.residual_covariance_ = _covariance((response - features @ weights).reshape(y.shape))
        self.weights_ = (weights / self.input_scale_[:, None]).T.reshape(
            self.max_horizon, y.shape[-1], self.p, x.shape[-1] // self.p
        )
        self.intercept_ = self.output_mean_ - self.weights_.reshape(*y.shape[1:], -1) @ self.input_mean_
        return self

    def predict_lagged(self, lagged, horizon=None):
        horizon = _lead_count(horizon, self.max_horizon)
        lagged = np.asarray(lagged, dtype=float)[..., :self.p, :]
        if lagged.shape[-2:] != self.weights_.shape[-2:]:
            raise ValueError("Lag matrix does not match the predictor input dimensions")
        return np.einsum("...pd,hopd->...ho", lagged, self.weights_[:horizon]) + self.intercept_[:horizon]

    def predict(self, history_samples, horizon=None):
        history = normalize_samples(history_samples)
        if len(history) < self.p:
            raise ValueError("Causal history is shorter than the lag order")
        return self.predict_lagged(history[::-1], horizon)


class RecursiveVARPredictor(DirectVARPredictor):
    """Fit a one-step autoregression and feed each prediction back into the lag window."""

    def fit(self, history_samples):
        self.one_step_ = DirectVARPredictor(self.p, self.alpha, 1).fit(history_samples)
        return self

    def predict_lagged(self, lagged, horizon=None):
        horizon = _lead_count(horizon, self.max_horizon)
        window = np.asarray(lagged)[..., :self.p, :]
        predictions = []
        for _ in range(horizon):
            next_value = self.one_step_.predict_lagged(window)
            predictions.append(next_value[..., 0, :])
            window = np.concatenate((next_value, window[..., :-1, :]), axis=-2)
        return np.stack(predictions, axis=-2)


class ZOHPredictor:
    def predict(self, history_samples, horizon):
        last = normalize_samples(history_samples)[-1]
        return np.broadcast_to(last, (horizon, len(last))).copy()


class ZeroMeanPredictor:
    def predict(self, history_samples, horizon):
        return np.zeros((horizon, normalize_samples(history_samples).shape[1]))


class DampedHoldPredictor:
    """Exponential relaxation to the causal mean from clipped lag-one autocorrelation."""

    def predict(self, history_samples, horizon):
        history = normalize_samples(history_samples)
        mean = history.mean(axis=0)
        centered = history - mean
        energy = np.sum(centered**2, axis=0)
        lag_one = np.sum(centered[:-1] * centered[1:], axis=0)
        decay = np.clip(np.divide(lag_one, energy, out=np.zeros_like(energy), where=energy > 0), 0, 1)
        return mean + decay ** np.arange(1, horizon + 1)[:, None] * centered[-1]


class WienerSpectralPredictor(DirectVARPredictor):
    """Population-optimal linear filter for the supplied harmonic spectrum."""

    def __init__(self, trajectory, p=12, max_horizon=32, dt=0.25, channels=9, rcond=1e-13):
        self.p, self.max_horizon = _shape_parameters(p, max_horizon)
        if channels not in (3, 9) or not np.isfinite(dt) or dt <= 0 or not 0 <= rcond < 1:
            raise ValueError("Use 3 or 9 channels, a positive sample interval and 0 <= rcond < 1")
        # DeckMotionTrajectory stores positive-frequency complex amplitudes in
        # eta/deck order. Derivatives use the same SI ordering as sample_at.
        self.omega_ = trajectory.omega
        self.amplitudes_ = trajectory.derivatives[:, :channels // 3, 1:].reshape(-1, channels)
        order = np.arange(self.p)
        lags = np.arange(-self.p + 1, self.max_horizon + self.p)
        correlations = self.autocovariance(lags * dt)
        past = correlations[order[None, :] - order[:, None] + self.p - 1]
        past = past.transpose(0, 2, 1, 3).reshape(self.p * channels, -1)
        future = correlations[np.arange(1, self.max_horizon + 1)[:, None] + order + self.p - 1]
        future = future.transpose(0, 2, 1, 3).reshape(self.max_horizon, channels, -1)
        # Solve the Wiener-Hopf equations in unit-variance coordinates. A
        # spectral pseudoinverse also handles inactive and linearly dependent channels.
        scale = np.sqrt(np.maximum(np.diag(past), 0))
        scale = np.where(scale > 0, scale, 1)
        normalized = past / scale[:, None] / scale
        inverse = np.linalg.pinv(normalized, rcond=rcond, hermitian=True) / scale[:, None] / scale
        weights = future @ inverse
        self.weights_ = weights.reshape(self.max_horizon, channels, self.p, channels)
        self.intercept_ = np.zeros((self.max_horizon, channels))
        # The Schur complement is theoretically PSD, but subtracting nearly
        # identical covariances loses precision for well-predicted channels.
        # Evaluate the same residual covariance from the harmonic errors.
        history_phase = np.exp(-1j * dt * order[:, None] * self.omega_)
        past_amplitude = (history_phase[:, None, :] * self.amplitudes_.T).reshape(self.p * channels, -1)
        forecast_phase = np.exp(1j * dt * np.arange(1, self.max_horizon + 1)[:, None] * self.omega_)
        actual_amplitude = forecast_phase[:, None, :] * self.amplitudes_.T
        error = actual_amplitude - (weights.reshape(-1, self.p * channels) @ past_amplitude).reshape(
            actual_amplitude.shape
        )
        self.residual_covariance_ = 0.5 * (error @ error.conj().swapaxes(-1, -2)).real
        self.theoretical_rmse_ = np.sqrt(np.maximum(0, np.diagonal(self.residual_covariance_, axis1=-2, axis2=-1)))

    def autocovariance(self, lag):
        phase = np.exp(1j * np.asarray(lag)[..., None] * self.omega_)
        amplitude = self.amplitudes_
        cross = (amplitude[:, :, None] * amplitude[:, None, :].conj()).reshape(len(amplitude), -1)
        return 0.5 * (phase @ cross).real.reshape(*phase.shape[:-1], amplitude.shape[1], amplitude.shape[1])

    def fit(self, history_samples, targets=None):
        raise TypeError("The Wiener filter is calculated from the supplied spectrum at construction")


class RBFKELMPredictor(DirectVARPredictor):
    """Regularized RBF kernel regression with deterministic training subsampling."""

    def __init__(self, p=12, C=10.0, gamma=0.05, max_horizon=32, stride=1, max_samples=384):
        super().__init__(p, 1.0, max_horizon)
        if (not np.isfinite([C, gamma, stride, max_samples]).all() or min(C, gamma) <= 0
                or int(stride) != stride or int(max_samples) != max_samples or stride < 1 or max_samples < 2):
            raise ValueError("Use positive kernel parameters and at least two training rows")
        self.C, self.gamma, self.stride, self.max_samples = C, gamma, int(stride), int(max_samples)

    def fit(self, history_samples, targets=None):
        x, y = _training_rows(history_samples, targets, self.p, self.max_horizon)
        indices = np.arange(0, len(x), self.stride)
        if len(indices) > self.max_samples:
            indices = indices[np.linspace(0, len(indices) - 1, self.max_samples, dtype=int)]
        self.input_mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        self.input_scale_ = np.where(scale > 0, scale, 1)
        self.centers_ = (x[indices] - self.input_mean_) / self.input_scale_
        self.output_dim_ = y.shape[-1]
        kernel = np.exp(-self.gamma * cdist(self.centers_, self.centers_, "sqeuclidean"))
        regularized = kernel + np.eye(len(kernel)) / self.C
        self.dual_weights_ = cho_solve(cho_factor(regularized), y[indices].reshape(len(indices), -1))
        fitted = self.predict_lagged(x.reshape(len(x), self.p, -1))
        self.residual_covariance_ = _covariance(y - fitted)
        return self

    def predict_lagged(self, lagged, horizon=None):
        horizon = _lead_count(horizon, self.max_horizon)
        lagged = np.asarray(lagged)[..., :self.p, :]
        flat = lagged.reshape(-1, self.centers_.shape[1])
        normalized = (flat - self.input_mean_) / self.input_scale_
        kernel = np.exp(-self.gamma * cdist(normalized, self.centers_, "sqeuclidean"))
        fitted = (kernel @ self.dual_weights_).reshape(*lagged.shape[:-2], self.max_horizon, self.output_dim_)
        return fitted[..., :horizon, :]

    @classmethod
    def select(cls, train, validation, *, C_values=(10., 100.), gamma_values=(0.01, 0.05), **kwargs):
        """Select the unit-variance validation MSE minimum on a later or independent series."""
        validation = normalize_samples(validation)
        scale = normalize_samples(train).std(axis=0)
        scale = np.where(scale > 0, scale, 1)
        best, best_score = None, np.inf
        for C in C_values:
            for gamma in gamma_values:
                model = cls(C=C, gamma=gamma, **kwargs).fit(train)
                x, y = _training_rows(validation, None, model.p, model.max_horizon)
                error = model.predict_lagged(x.reshape(len(x), model.p, -1)) - y
                score = np.mean((error / scale)**2)
                if score < best_score:
                    best, best_score = model, score
        if best is None:
            raise ValueError("Supply nonempty kernel parameter grids")
        return best


class OnlineAdaptiveRidgeVAR(DirectVARPredictor):
    """Refit at each forecast origin using only its trailing causal sample window."""

    def __init__(self, p=12, alpha=1e-3, max_horizon=32, dt=0.25, window_s=120.0):
        super().__init__(p, alpha, max_horizon)
        if not np.isfinite([dt, window_s]).all() or min(dt, window_s) <= 0:
            raise ValueError("Window and sampling interval must be positive")
        self.window_samples = round(window_s / dt)
        if self.window_samples < self.p + self.max_horizon + 1:
            raise ValueError("Window is too short for the requested lag order and horizon")

    def fit(self, history_samples, targets=None):
        history = normalize_samples(history_samples)[-self.window_samples:]
        outputs = None if targets is None else normalize_samples(targets)[-self.window_samples:]
        return super().fit(history, outputs)

    def predict(self, history_samples, horizon=None):
        self.fit(history_samples)
        return super().predict(history_samples, horizon)


@dataclass(frozen=True)
class HorizonCalibration:
    combined_steps: int
    per_channel_steps: np.ndarray
    dt: float

    @property
    def H_d(self):
        return self.dt * self.combined_steps

    @property
    def per_channel_s(self):
        return self.dt * self.per_channel_steps


def calibrate_valid_horizon(rmse_var, rmse_zoh, sigma_y, rmse_damp, dt=0.25, *, skill_ratio=0.95):
    if not np.isfinite(skill_ratio) or not 0 < skill_ratio <= 1:
        raise ValueError("Skill ratio must lie in (0, 1]")
    """Count only the uninterrupted prefix satisfying all three baseline comparisons."""
    var, zoh, damp = map(normalize_samples, (rmse_var, rmse_zoh, rmse_damp))
    sigma = np.broadcast_to(np.asarray(sigma_y, dtype=float), var.shape[1:])
    if (var.shape != zoh.shape or var.shape != damp.shape or not np.isfinite(sigma).all()
            or np.any(sigma < 0) or min(var.min(), zoh.min(), damp.min()) < 0 or not np.isfinite(dt) or dt <= 0):
        raise ValueError("Provide aligned nonnegative RMSE curves, signal deviations and a positive dt")
    per_channel = np.sum(np.logical_and.accumulate(var <= skill_ratio * np.minimum(np.minimum(zoh, damp), sigma)), axis=0)
    active = sigma > 0
    if np.any(active):
        combined = [np.linalg.norm(curve[:, active] / sigma[active], axis=1) for curve in (var, zoh, damp)]
        valid = combined[0] <= skill_ratio * np.minimum(np.minimum(combined[1], combined[2]), np.sqrt(active.sum()))
        steps = np.logical_and.accumulate(valid).sum()
    else:
        steps = 0
    return HorizonCalibration(int(steps), per_channel, dt)


class ConditionalDeckDistribution:
    """Moment-match a smooth blend of the conditional forecast and causal envelope."""

    def __init__(self, history_samples, predictor=None, H_d=0., dt=0.25, transition_s=None):
        history = normalize_samples(history_samples)
        if not np.isfinite([H_d, dt]).all() or H_d < 0 or dt <= 0:
            raise ValueError("Use a nonnegative valid horizon and positive sample interval")
        self.env_mean = history.mean(axis=0)
        centered = history - self.env_mean
        self.env_cov = centered.T @ centered / max(1, len(history) - 1)
        self.dt = dt
        self.H_d = H_d if predictor is not None else 0.
        self.transition_s = max(self.H_d, dt) if transition_s is None else transition_s
        if not np.isfinite(self.transition_s) or self.transition_s <= 0:
            raise ValueError("The transition duration must be positive")
        self.plateau_s = self.H_d + self.transition_s
        mean = history[-1:]
        cov = np.zeros((1, history.shape[1], history.shape[1]))
        if predictor is not None and self.H_d > 0:
            leads = int(np.ceil(self.H_d / dt - 1e-12))
            forecast = predictor.predict(history, leads)
            if forecast.shape != (leads, history.shape[1]):
                raise ValueError("Predictor outputs must match the history channels")
            mean = np.concatenate((mean, forecast))
            cov = np.concatenate((cov, predictor.residual_covariance_[:leads]))
        self.near_mean, self.near_cov = mean, cov

    def moments(self, tau):
        tau = np.asarray(tau, dtype=float)
        if np.any(~np.isfinite(tau) | (tau < 0)):
            raise ValueError("Forecast lead must be finite and nonnegative")
        blend = np.clip((tau - self.H_d) / self.transition_s, 0, 1)
        blend = blend**2 * (3 - 2 * blend)
        u = np.minimum(np.minimum(tau, self.H_d) / self.dt, len(self.near_mean) - 1)
        lo = np.floor(u).astype(int)
        hi = np.minimum(lo + 1, len(self.near_mean) - 1)
        fraction = u - lo
        difference = self.near_mean[hi] - self.near_mean[lo]
        near_mean = self.near_mean[lo] + fraction[..., None] * difference
        near_cov = ((1 - fraction[..., None, None]) * self.near_cov[lo]
                    + fraction[..., None, None] * self.near_cov[hi])
        delta = near_mean - self.env_mean
        weight = blend[..., None, None]
        return ((1 - blend[..., None]) * near_mean + blend[..., None] * self.env_mean,
                (1 - weight) * near_cov + weight * self.env_cov
                + weight * (1 - weight) * delta[..., :, None] * delta[..., None, :])


def sigma_points_gaussian(mean, cov, kappa=2.0):
    """Return symmetric points and nonnegative weights, allowing batched singular covariances."""
    mean, cov = np.asarray(mean, dtype=float), np.asarray(cov, dtype=float)
    if (mean.ndim < 1 or mean.shape[-1] == 0 or cov.shape[-2:] != (mean.shape[-1],) * 2
            or not np.isfinite(kappa) or kappa < 0 or not np.isfinite(mean).all() or not np.isfinite(cov).all()):
        raise ValueError("Supply matching Gaussian moments and a nonnegative kappa")
    size = mean.shape[-1]
    shape = np.broadcast_shapes(mean.shape[:-1], cov.shape[:-2])
    mean = np.broadcast_to(mean, (*shape, size))
    cov = np.broadcast_to(cov, (*shape, size, size))
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (cov + cov.swapaxes(-1, -2)))
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(eigenvalues), axis=-1, keepdims=True)
    if np.any(eigenvalues < -tolerance):
        raise ValueError("Covariance must be positive semidefinite")
    offsets = np.sqrt((size + kappa) * np.maximum(eigenvalues, 0))[..., :, None] * eigenvectors.swapaxes(-1, -2)
    center = mean[..., None, :]
    weights = np.full(2 * size + 1, 0.5 / (size + kappa))
    weights[0] = kappa / (size + kappa)
    return np.concatenate((center, center + offsets, center - offsets), axis=-2), weights
