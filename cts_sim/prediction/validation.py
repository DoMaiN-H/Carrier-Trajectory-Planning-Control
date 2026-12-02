"""Reproducible predictor comparisons with causal forecast origins."""

from dataclasses import dataclass

import numpy as np

from ..config import ROOT, load_civil_motion_observations, load_sea_states, load_wave_test_seeds, motion_samples_si
from ..environment.wave_deck import M_dir, M_uni
from .predictors import (
    DampedHoldPredictor, DirectVARPredictor, HorizonCalibration, OnlineAdaptiveRidgeVAR,
    RBFKELMPredictor, RecursiveVARPredictor, WienerSpectralPredictor, _lag_rows,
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
    past = _lag_rows(data, p)[origins - p + 1]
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


def _benchmark(data, origins, models, horizon, dt, window_s, params, theory=None, channels=()):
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
    calibration = calibrate_valid_horizon(rmse["Direct-VAR"], rmse["ZOH"], sigma, rmse["Damped-Hold"], dt)
    return PredictionBenchmark(dt * np.arange(1, horizon + 1), rmse, sigma, calibration,
                               params, origins, theory, channels)


def _wave(level, replicate, chi, root):
    sea = load_sea_states(root)[level]
    seed = load_wave_test_seeds(root)["sea_states"][str(level)][replicate]
    return M_uni(sea, seed) if chi is None else M_dir(sea, seed, chi)


def _wave_samples(trajectory, dt, channels):
    if channels not in (3, 9):
        raise ValueError("Use either 3 pose channels or all 9 DeckState channels")
    return trajectory.sample_grid(dt)[1][:, 1:1 + channels]


def benchmark_sea_state_predictors(
    sea_state=4, *, chi=np.pi / 4, dt=0.25, channels=3, max_horizon=32,
    p_values=(8, 16), alpha_values=(1e-3, 0.1), C_values=(10., 100.),
    gamma_values=(0.01, 0.05), stride=4, kelm_max_samples=256, evaluation_replicate="r2", root=ROOT,
):
    """Train on r1 and tune on r2. Optionally report a separate evaluation replicate.

    Wiener uses the evaluation realization's harmonic covariance as a spectral
    reference. Its actual inputs at each origin still end at that origin.
    """
    if evaluation_replicate == "r1":
        raise ValueError("The training replicate cannot be used for evaluation")
    train = _wave_samples(_wave(sea_state, "r1", chi, root), dt, channels)
    validation_wave = _wave(sea_state, "r2", chi, root)
    validation = _wave_samples(validation_wave, dt, channels)
    direct = _select_var(train, validation, max_horizon, p_values, alpha_values, stride)
    recursive = RecursiveVARPredictor(direct.p, direct.alpha, max_horizon).fit(train)
    kelm = RBFKELMPredictor.select(train, validation, p=direct.p, max_horizon=max_horizon,
                                  C_values=C_values, gamma_values=gamma_values, max_samples=kelm_max_samples)
    evaluation_wave = validation_wave if evaluation_replicate == "r2" else _wave(
        sea_state, evaluation_replicate, chi, root
    )
    data = validation if evaluation_wave is validation_wave else _wave_samples(evaluation_wave, dt, channels)
    wiener = WienerSpectralPredictor(evaluation_wave, direct.p, max_horizon, dt, channels)
    models = {"Direct-VAR": direct, "Recursive-VAR": recursive, "Wiener": wiener, "RBF-KELM": kelm}
    params = {"p": direct.p, "alpha": direct.alpha, "C": kelm.C, "gamma": kelm.gamma,
              "training": "r1", "selection": "r2", "evaluation": evaluation_replicate}
    origins = _origins(data, direct.p, max_horizon, round(120 / dt) - 1, stride)
    return _benchmark(data, origins, models, max_horizon, dt, 120., params, wiener.theoretical_rmse_)


def evaluate_cross_sea_state_mismatch(
    train_sea_state=4, test_sea_states=(5, 6), *, chi=np.pi / 4, dt=0.25, channels=3,
    p=12, alpha=1e-3, max_horizon=32, stride=16, window_s=120., root=ROOT,
):
    train = _wave_samples(_wave(train_sea_state, "r1", chi, root), dt, channels)
    direct = DirectVARPredictor(p, alpha, max_horizon).fit(train)
    online = OnlineAdaptiveRidgeVAR(p, alpha, max_horizon, dt, window_s)
    models = {"Direct-VAR": direct, "OnlineAdaptiveRidgeVAR": online}
    results = {}
    for level in test_sea_states:
        data = _wave_samples(_wave(level, "r2", chi, root), dt, channels)
        origins = _origins(data, p, max_horizon, online.window_samples - 1, stride)
        params = {"p": p, "alpha": alpha, "training_sea_state": train_sea_state, "window_s": window_s}
        results[level] = _benchmark(data, origins, models, max_horizon, dt, window_s, params)
    return results


def evaluate_external_ship_observations(
    *, train_fraction=0.6, p=8, alpha=0.1, max_horizon=16, stride=1, root=ROOT,
):
    """Score each archived record independently on a chronological suffix in SI units."""
    if not 0 < train_fraction < 1:
        raise ValueError("The training fraction must lie strictly between zero and one")
    observations = load_civil_motion_observations(root)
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
            data, origins, {"Direct-VAR": direct}, max_horizon, dt, 120., params,
            channels=("heave_m", "roll_rad", "pitch_rad"),
        )
    return results
