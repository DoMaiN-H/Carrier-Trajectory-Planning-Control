"""Paired inference and full-denominator reporting for simulation trials."""

from dataclasses import dataclass
from operator import index

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


@dataclass(frozen=True)
class ContinuousPairSummary:
    n_total: int
    n_valid: int
    median_a: float
    iqr_a: tuple[float, float]
    median_b: float
    iqr_b: tuple[float, float]
    hodges_lehmann: float
    median_diff: float
    bootstrap_ci: tuple[float, float]
    p_value: float


@dataclass(frozen=True)
class McNemarSummary:
    n_total: int
    rate_a: float
    rate_b: float
    rate_diff: float
    n_a_only: int
    n_b_only: int
    p_value: float


@dataclass(frozen=True)
class HolmResult:
    p_raw: tuple[float, ...]
    p_adjusted: tuple[float, ...]
    significant: tuple[bool, ...]
    alpha: float


def _paired_vectors(a, b, *, dtype=None):
    a, b = np.asarray(a, dtype=dtype), np.asarray(b, dtype=dtype)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Paired data must be one-dimensional and have equal lengths")
    return a, b


def _walsh_buffer(d):
    n = len(d)
    averages = np.empty(n * (n + 1) // 2)
    start = 0
    half = d / 2
    for i in range(n):
        stop = start + n - i
        averages[start:stop] = half[i] + half[i:]
        start = stop
    return averages


def paired_continuous_summary(a, b, *, n_bootstrap=2000, seed=0):
    """Use finite complete pairs and bootstrap the paired Hodges–Lehmann estimate."""
    n_bootstrap = index(n_bootstrap)
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    a, b = _paired_vectors(a, b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    total = len(a)
    a, b = a[valid], b[valid]
    d = a - b
    n = len(d)
    missing = (np.nan, np.nan)
    if not n:
        return ContinuousPairSummary(total, 0, np.nan, missing, np.nan, missing,
                                     np.nan, np.nan, missing, np.nan)
    hl = float(np.median(_walsh_buffer(d), overwrite_input=True))
    if np.all(d == d[0]):
        ci = (hl, hl)
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        boot = np.empty(n_bootstrap)
        # Reuse each resample's ordering to vectorize triangular Walsh generation.
        rows, cols = np.triu_indices(n)
        for i in range(n_bootstrap):
            sample = d[rng.integers(n, size=n)] / 2
            boot[i] = np.median(sample[rows] + sample[cols], overwrite_input=True)
        ci = tuple(map(float, np.quantile(boot, [0.025, 0.975])))
    p = 1. if not np.any(d) else float(wilcoxon(d, alternative="two-sided").pvalue)
    return ContinuousPairSummary(
        total, n, float(np.median(a)), tuple(map(float, np.quantile(a, [.25, .75]))),
        float(np.median(b)), tuple(map(float, np.quantile(b, [.25, .75]))),
        hl, float(np.median(d)), ci, p,
    )


def exact_mcnemar_test(pass_a, pass_b):
    """Compare two paired pass indicators using only discordant pairs in the test."""
    a, b = _paired_vectors(pass_a, pass_b)
    if not np.isin(a, [True, False]).all() or not np.isin(b, [True, False]).all():
        raise ValueError("McNemar inputs must be boolean pass indicators")
    a, b = a.astype(bool), b.astype(bool)
    a_only, b_only = int((a & ~b).sum()), int((b & ~a).sum())
    discordant = a_only + b_only
    rate_a, rate_b = (float(a.mean()), float(b.mean())) if len(a) else (np.nan, np.nan)
    return McNemarSummary(len(a), rate_a, rate_b, rate_a - rate_b, a_only, b_only,
                          float(binomtest(a_only, discordant, .5).pvalue) if discordant else 1.)


def holm_bonferroni_adjust(p_values, alpha=0.05):
    """Return the step-down adjusted p-values in their original order."""
    p = np.asarray(tuple(p_values), dtype=float)
    if (p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not 0 < alpha < 1):
        raise ValueError("Use finite p-values in [0, 1] and alpha in (0, 1)")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return HolmResult(tuple(map(float, p)), tuple(map(float, adjusted)),
                      tuple(map(bool, adjusted <= alpha)), float(alpha))


PAIR_KEYS = ("scene_id", "sea_state", "replicate_id", "chi_deg", "mu", "t0_s")
SUMMARY_KEYS = ("track", "scene_id", "sea_state", "group")
SUMMARY_METRICS = (
    "n_total", "plan_fail_rate", "offload_rate", "instability_rate", "collision_rate",
    "deck_violation_rate", "hold_fail_rate", "solver_fail_rate", "terminal_pass_rate",
    "plan_time_median_s", "control_step_median_ms",
)


def _paired_rows(df, a, b, metrics, *, common_snapshot=False):
    if df is None or not set((*PAIR_KEYS, "group")).issubset(df):
        return pd.DataFrame()
    keys = list(PAIR_KEYS)
    if common_snapshot and "snapshot_source" in df:
        keys.append("snapshot_source")
    metrics = [name for name in metrics if name in df]
    identity = [name for name in ("seed", "snapshot_id")
                if name in df and (name == "seed" or common_snapshot)]
    columns = keys + metrics + identity
    left = df.loc[df["group"].eq(a), columns].dropna(subset=keys)
    right = df.loc[df["group"].eq(b), columns].dropna(subset=keys)
    if left.empty or right.empty:
        return pd.DataFrame()
    pairs = left.merge(right, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    for name in identity:
        first, second = pairs[name + "_a"], pairs[name + "_b"]
        unequal = first.notna() & second.notna() & first.ne(second)
        if unequal.any():
            raise ValueError(f"Paired rows must share the same {name}")
    return pairs


def _binary_flags(values):
    # Also accept an exported CSV whose boolean column was read as text.
    return values.astype("string").str.lower().isin(("true", "1", "1.0"))


def _corridor_reversal(df, group):
    if df is None or not set((*PAIR_KEYS, "group", "corridor_id")).issubset(df):
        return None
    columns = list(PAIR_KEYS) + ["corridor_id"] + (["plan_success"] if "plan_success" in df else [])
    rows = df.loc[df["group"].eq(group), columns].dropna(subset=list(PAIR_KEYS))
    if "plan_success" in rows:
        rows["corridor_id"] = rows["corridor_id"].where(_binary_flags(rows.pop("plan_success")))
    keys = [name for name in PAIR_KEYS if name != "chi_deg"] + ["abs_chi_deg"]
    positive = rows.loc[rows["chi_deg"] > 0].assign(abs_chi_deg=lambda rows: rows["chi_deg"])
    negative = rows.loc[rows["chi_deg"] < 0].assign(abs_chi_deg=lambda rows: -rows["chi_deg"])
    if positive.empty or negative.empty:
        return None
    matches = positive.merge(negative, on=keys, validate="one_to_one")
    if matches.empty:
        return None
    valid = matches["corridor_id_x"].notna() & matches["corridor_id_y"].notna()
    n_valid = int(valid.sum())
    n_switched = int(matches.loc[valid, "corridor_id_x"].ne(matches.loc[valid, "corridor_id_y"]).sum())
    return {"n_total": len(matches), "n_valid": n_valid, "n_switched": n_switched,
            "rate": n_switched / n_valid if n_valid else np.nan}


def evaluate_preregistered_endpoints(df_track_a, df_track_b, *, alpha=0.05, n_bootstrap=2000, seed=0):
    """Return summaries by question and one Holm family over available primary tests.

    Q3 contributes separate continuous and binary p-values. Secondary p-values
    are descriptive and are outside this family. Supply Track A rows restricted
    to the intended study scenes when the input contains multiple study designs.
    """
    results, primary = {}, {}

    def compare(df, a, b, metrics, *, track_b=False):
        pairs = _paired_rows(df, a, b, metrics, common_snapshot=track_b)
        summaries = {}
        for metric in metrics:
            if pairs.empty or metric + "_a" not in pairs:
                continue
            first, second = pairs[metric + "_a"], pairs[metric + "_b"]
            if metric == "terminal_passed":
                summary = exact_mcnemar_test(_binary_flags(first), _binary_flags(second))
            else:
                summary = paired_continuous_summary(
                    first.to_numpy(dtype=float, na_value=np.nan), second.to_numpy(dtype=float, na_value=np.nan),
                    n_bootstrap=n_bootstrap, seed=seed,
                )
            summaries[metric] = summary
        return summaries

    routing = compare(df_track_a, "P_env+C0_mean", "P_flat+C0_mean", ("peak_rho_wheel",))
    for group in ("P_env+C0_mean", "P_flat+C0_mean"):
        reversal = _corridor_reversal(df_track_a, group)
        if reversal is not None:
            routing.setdefault("corridor_reversal", {})[group] = reversal
    waiting = compare(df_track_a, "P1+C0_mean", "P_env+C0_mean",
                      ("peak_rho_crit_window", "total_time_s", "peak_rho_reverse_leg"))
    tracking_metrics = ("terminal_e_p_m", "terminal_passed")
    tracking = compare(df_track_b, "C1", "C0_mean", tracking_metrics, track_b=True)
    for a, b in (("C0_zoh", "C1"), ("C_kin", "C0_mean"), ("C1", "C_oracle")):
        comparison = compare(df_track_b, a, b, tracking_metrics, track_b=True)
        if comparison:
            tracking.setdefault("supplementary", {})[f"{a} vs {b}"] = comparison
    for question, summaries, endpoints in (
        ("Q1_routing", routing, ("peak_rho_wheel",)),
        ("Q2_waiting", waiting, ("peak_rho_crit_window",)),
        ("Q3_tracking", tracking, tracking_metrics),
    ):
        if summaries:
            results[question] = summaries
        for metric in endpoints:
            if metric in summaries and np.isfinite(summaries[metric].p_value):
                primary[f"{question}.{metric}"] = summaries[metric].p_value
    results["primary_tests"] = tuple(primary)
    results["holm"] = holm_bonferroni_adjust(primary.values(), alpha)
    return results


def evaluate_endpoints_by_scene(df_track_a, df_track_b, *, alpha=0.05, n_bootstrap=2000, seed=0):
    """Evaluate the pooled data and each scene in Track A then Track B order."""
    options = dict(alpha=alpha, n_bootstrap=n_bootstrap, seed=seed)
    overall = evaluate_preregistered_endpoints(df_track_a, df_track_b, **options)
    tracks = (df_track_a, df_track_b)
    scene_ids = dict.fromkeys(
        scene_id
        for df in tracks if df is not None and "scene_id" in df
        for scene_id in df["scene_id"].dropna().unique()
    )
    by_scene = {}
    for scene_id in scene_ids:
        subsets = [
            df.loc[df["scene_id"].eq(scene_id)] if df is not None and "scene_id" in df else None
            for df in tracks
        ]
        by_scene[scene_id] = evaluate_preregistered_endpoints(*subsets, **options)
    return {"overall": overall, "by_scene": by_scene}


def build_failure_and_timing_table(df_trials):
    """Summarize measured times and count every row in each rate denominator."""
    records = []
    if df_trials.empty:
        return pd.DataFrame(columns=(*SUMMARY_KEYS, *SUMMARY_METRICS))
    for key, group in df_trials.groupby(list(SUMMARY_KEYS), dropna=False, observed=True):
        def flags(name):
            return _binary_flags(group[name]) if name in group else np.zeros(len(group), dtype=bool)

        def numbers(name):
            if name not in group:
                return pd.Series(np.nan, index=group.index)
            return pd.to_numeric(group[name], errors="coerce").replace([np.inf, -np.inf], np.nan)

        def median(name):
            observed = numbers(name).dropna()
            return float(observed.median()) if len(observed) else np.nan

        records.append((*key, len(group), float((~flags("plan_success")).mean()),
                        float((numbers("offload_events") > 0).mean()), float(flags("instability_flag").mean()),
                        float(flags("collided").mean()), float(flags("deck_violated").mean()),
                        float(flags("hold_failed").mean()), float((numbers("solver_failures") > 0).mean()),
                        float(flags("terminal_passed").mean()), median("plan_solve_time_s"),
                        median("control_step_median_ms")))
    return pd.DataFrame(records, columns=(*SUMMARY_KEYS, *SUMMARY_METRICS))
