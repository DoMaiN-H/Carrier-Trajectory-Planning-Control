"""Reproducible predictor comparisons with causal forecast origins."""

from dataclasses import dataclass

import numpy as np

from ..config import ROOT, PredictorConfig, load_wave_protocol, load_civil_motion_observations, load_sea_states, load_wave_test_seeds, motion_samples_si
from ..environment.wave_deck import M_dir, M_uni
from .predictors import (
    DampedHoldPredictor, DirectVARPredictor, HorizonCalibration, OnlineAdaptiveRidgeVAR,
    RBFKELMPredictor, RecursiveVARPredictor, WienerSpectralPredictor, lag_rows,
    calibrate_valid_horizon,
)


@dataclass(frozen=True)
class PredictionBenchmark:
    leads_s: np.ndarray
    rmse: dict[str, np.ndarray]
    sigma_y: np.ndarray
    calibration: HorizonCalibration
    selected_parameters: dict
    origins: np.ndarray
    theoretical_wiener_rmse: np.ndarray | None = None
    channels: tuple[str, ...] = ()

    @property
    def H_d(self):
        return self.calibration.H_d


def _origins(data, p, horizon, start, stride):
    if int(stride) != stride or stride < 1:
        raise ValueError("Origin stride must be a positive integer")
    indices = np.arange(max(start, p - 1), len(data) - horizon, stride)
    if not len(indices):
        raise ValueError("No complete evaluation forecasts in series")
    return indices


def _windows(data, origins, p, horizon):
    past = lag_rows(data, p)[origins - p + 1]
    future = data[origins[:, None] + np.arange(1, horizon + 1)]
    return past, future


def _rmse(prediction, actual):
    return np.sqrt(np.mean((prediction - actual)**2, axis=0))


def _select_var(train, validation, horizon, p_values, alpha_values, stride, start=0):
    scale = train.std(axis=0)
    scale = np.where(scale > 0, scale, 1)
    best, best_score = None, np.inf
    origins = _origins(validation, max(p_values), horizon, start, stride)
    for p in p_values:
        lagged, actual = _windows(validation, origins, p, horizon)
        for alpha in alpha_values:
            model = DirectVARPredictor(p, alpha, horizon).fit(train)
            error = _rmse(model.predict_lagged(lagged), actual)
            score = np.mean((error / scale)**2)
            if score < best_score:
                best, best_score = model, score
    if best is None:
        raise ValueError("Supply nonempty VAR parameter grids")
    return best


def _benchmark(data, origins, models, horizon, dt, window_s, params, theory=None, channels=(), *, skill_ratio=0.95):
    _, actual = _windows(data, origins, 1, horizon)
    window = max(1, round(window_s / dt))
    hold = DampedHoldPredictor()
    damp = np.stack([hold.predict(data[max(0, k - window + 1):k + 1], horizon) for k in origins])
    rmse = {
        "ZOH": _rmse(data[origins, None, :], actual),
        "Zero-Mean": _rmse(0, actual),
        "Damped-Hold": _rmse(damp, actual),
    }
    for name, model in models.items():
        if isinstance(model, OnlineAdaptiveRidgeVAR):
            forecasts = np.stack([model.predict(data[max(0, k - window + 1):k + 1]) for k in origins])
        else:
            lagged, _ = _windows(data, origins, model.p, horizon)
            forecasts = model.predict_lagged(lagged)
        rmse[name] = _rmse(forecasts, actual)
    sigma = data[origins[0] + 1:origins[-1] + horizon + 1].std(axis=0)
    calibration = calibrate_valid_horizon(rmse["Direct-VAR"], rmse["ZOH"], sigma, rmse["Damped-Hold"], dt,
                                          skill_ratio=skill_ratio)
    return PredictionBenchmark(dt * np.arange(1, horizon + 1), rmse, sigma, calibration,
                               params, origins, theory, channels)


def load_wave_trajectory(level, replicate, chi, root=ROOT):
    sea = load_sea_states(root)[level]
    seed = load_wave_test_seeds(root)["sea_states"][str(level)][replicate]
    protocol = load_wave_protocol(root)
    return M_uni(sea, seed, protocol=protocol.uni) if chi is None else M_dir(
        sea, seed, chi, protocol=protocol.dir,
    )


def extract_wave_channels(trajectory, dt, channels):
    if channels not in (3, 9):
        raise ValueError("Use either 3 pose channels or all 9 DeckState channels")
    return trajectory.sample_grid(dt)[1][:, 1:1 + channels]


_wave = load_wave_trajectory
_wave_samples = extract_wave_channels


def _setting(value, config, field, legacy):
    if value is not None:
        return value
    return legacy if config is None else getattr(config, field)


def benchmark_sea_state_predictors(
    sea_state=4, *, chi=np.pi / 4, dt=None, channels=3, max_horizon=None,
    p_values=None, alpha_values=None, C_values=None, gamma_values=None, stride=None,
    kelm_max_samples=None, evaluation_replicate=None, root=ROOT, config: PredictorConfig | None = None,
    window_s: float | None = None, train_replicate: str | None = None,
    val_replicate: str | None = None, skill_ratio: float | None = None, fast=False,
):
    """Train on r1 and tune on r2. Optionally report a separate evaluation replicate.

    Wiener uses the evaluation realization's harmonic covariance as a spectral
    reference. Its actual inputs at each origin still end at that origin.
    """
    dt = _setting(dt, config, "dt_sample_s", 0.25)
    max_horizon = _setting(max_horizon, config, "max_horizon_steps", 32)
    window_s = _setting(window_s, config, "history_window_s", 120.0)
    train_replicate = _setting(train_replicate, config, "train_replicate", "r1")
    val_replicate = _setting(val_replicate, config, "val_replicate", "r2")
    skill_ratio = _setting(skill_ratio, config, "hd_skill_ratio", 0.95)
    prefix = "fast_" if fast else ""
    p_values = _setting(p_values, config, prefix + "var_lag_candidates", (8, 16))
    alpha_values = _setting(alpha_values, config, prefix + "ridge_alpha_candidates", (1e-3, 0.1))
    C_values = _setting(C_values, config, prefix + "kelm_C_candidates", (10., 100.))
    gamma_values = _setting(gamma_values, config, prefix + "kelm_gamma_candidates", (0.01, 0.05))
    stride = _setting(stride, config, prefix + "validation_stride", 4)
    kelm_max_samples = _setting(kelm_max_samples, config, prefix + "kelm_max_samples", 256)
    evaluation_replicate = val_replicate if evaluation_replicate is None else evaluation_replicate
    if train_replicate in (val_replicate, evaluation_replicate):
        raise ValueError("The training replicate cannot be used for selection or evaluation")
    train = extract_wave_channels(load_wave_trajectory(sea_state, train_replicate, chi, root), dt, channels)
    validation_wave = load_wave_trajectory(sea_state, val_replicate, chi, root)
    validation = extract_wave_channels(validation_wave, dt, channels)
    direct = _select_var(train, validation, max_horizon, p_values, alpha_values, stride)
    recursive = RecursiveVARPredictor(direct.p, direct.alpha, max_horizon).fit(train)
    kelm = RBFKELMPredictor.select(train, validation, p=direct.p, max_horizon=max_horizon,
                                  C_values=C_values, gamma_values=gamma_values, max_samples=kelm_max_samples)
    evaluation_wave = validation_wave if evaluation_replicate == val_replicate else load_wave_trajectory(
        sea_state, evaluation_replicate, chi, root
    )
    data = validation if evaluation_wave is validation_wave else extract_wave_channels(evaluation_wave, dt, channels)
    wiener = WienerSpectralPredictor(evaluation_wave, direct.p, max_horizon, dt, channels)
    models = {"Direct-VAR": direct, "Recursive-VAR": recursive, "Wiener": wiener, "RBF-KELM": kelm}
    params = {"p": direct.p, "alpha": direct.alpha, "C": kelm.C, "gamma": kelm.gamma,
              "training": train_replicate, "selection": val_replicate, "evaluation": evaluation_replicate}
    origins = _origins(data, direct.p, max_horizon, round(window_s / dt) - 1, stride)
    return _benchmark(data, origins, models, max_horizon, dt, window_s, params,
                      wiener.theoretical_rmse_, skill_ratio=skill_ratio)


def evaluate_cross_sea_state_mismatch(
    train_sea_state=4, test_sea_states=(5, 6), *, chi=np.pi / 4, dt=None, channels=3,
    p=None, alpha=None, max_horizon=None, stride=None, root=ROOT, config: PredictorConfig | None = None,
    window_s: float | None = None, train_replicate: str | None = None,
    val_replicate: str | None = None, skill_ratio: float | None = None,
    evaluation_replicate: str | None = None,
):
    dt = _setting(dt, config, "dt_sample_s", 0.25)
    max_horizon = _setting(max_horizon, config, "max_horizon_steps", 32)
    stride = _setting(stride, config, "validation_stride", 16)
    window_s = _setting(window_s, config, "history_window_s", 120.0)
    train_replicate = _setting(train_replicate, config, "train_replicate", "r1")
    val_replicate = _setting(val_replicate, config, "val_replicate", "r2")
    skill_ratio = _setting(skill_ratio, config, "hd_skill_ratio", 0.95)
    p = _setting(None, config, "var_lag_candidates", (12,))[0] if p is None else p
    alpha = _setting(None, config, "ridge_alpha_candidates", (1e-3,))[0] if alpha is None else alpha
    evaluation_replicate = val_replicate if evaluation_replicate is None else evaluation_replicate
    train = extract_wave_channels(load_wave_trajectory(train_sea_state, train_replicate, chi, root), dt, channels)
    direct = DirectVARPredictor(p, alpha, max_horizon).fit(train)
    online = OnlineAdaptiveRidgeVAR(p, alpha, max_horizon, dt, window_s)
    models = {"Direct-VAR": direct, "OnlineAdaptiveRidgeVAR": online}
    results = {}
    for level in test_sea_states:
        data = extract_wave_channels(load_wave_trajectory(level, evaluation_replicate, chi, root), dt, channels)
        origins = _origins(data, p, max_horizon, online.window_samples - 1, stride)
        params = {"p": p, "alpha": alpha, "training_sea_state": train_sea_state, "window_s": window_s}
        results[level] = _benchmark(data, origins, models, max_horizon, dt, window_s, params,
                                    skill_ratio=skill_ratio)
    return results


def evaluate_external_ship_observations(
    *, train_fraction=0.6, p=None, alpha=None, max_horizon=None, stride=None, root=ROOT,
    config: PredictorConfig | None = None, window_s: float | None = None,
    train_replicate: str | None = None, val_replicate: str | None = None,
    skill_ratio: float | None = None,
):
    """Score each archived record independently on a chronological suffix in SI units."""
    if not 0 < train_fraction < 1:
        raise ValueError("The training fraction must lie strictly between zero and one")
    # External records use chronological splits and their native sample interval.
    p = _setting(None, config, "var_lag_candidates", (8,))[0] if p is None else p
    alpha = _setting(None, config, "ridge_alpha_candidates", (0.1,))[0] if alpha is None else alpha
    max_horizon = _setting(max_horizon, config, "max_horizon_steps", 16)
    stride = _setting(stride, config, "validation_stride", 1)
    window_s = _setting(window_s, config, "history_window_s", 120.0)
    skill_ratio = _setting(skill_ratio, config, "hd_skill_ratio", 0.95)
    observations = load_civil_motion_observations(
        root, path=None if config is None else config.external_ship_validation,
    )
    columns = observations["column_names"]
    order = [columns.index(name) for name in ("heave_m", "roll_deg", "pitch_deg")]
    results = {}
    for record in observations["records"]:
        data = motion_samples_si(record["samples"], columns)[:, order]
        split = int(train_fraction * len(data))
        dt = record["sample_interval_s"]
        direct = DirectVARPredictor(p, alpha, max_horizon).fit(data[:split])
        origins = _origins(data, p, max_horizon, split - 1, stride)
        params = {"p": p, "alpha": alpha, "train_samples": split}
        results[record["start_utc"]] = _benchmark(
            data, origins, {"Direct-VAR": direct}, max_horizon, dt, window_s, params,
            channels=("heave_m", "roll_rad", "pitch_rad"), skill_ratio=skill_ratio,
        )
    return results
