"""CLI entrypoint for wave/deck predictor calibration, ablation, and external validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from cts_sim.config import ROOT, load_wave_protocol, load_wave_test_seeds
from cts_sim.scenario_binding import build_predictor_config
from cts_sim.experiments.plotting import plot_predictor_horizon_benchmark
from cts_sim.prediction.validation import (
    benchmark_sea_state_predictors,
    evaluate_cross_sea_state_mismatch,
    evaluate_external_ship_observations,
)


def _serialize_benchmark(report) -> dict:
    return {
        "leads_s": report.leads_s.tolist(),
        "H_d_s": float(report.H_d),
        "per_channel_H_d_s": report.calibration.per_channel_s.tolist(),
        "sigma_y": report.sigma_y.tolist(),
        "channels": list(report.channels),
        "selected_parameters": dict(report.selected_parameters),
        "rmse": {name: arr.tolist() for name, arr in report.rmse.items()},
        "theoretical_wiener_rmse": (
            None if report.theoretical_wiener_rmse is None else report.theoretical_wiener_rmse.tolist()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sea-state, cross-sea-state, and external vessel predictor benchmarks.")
    parser.add_argument("--sea-states", type=int, nargs="+", default=list(map(int, load_wave_test_seeds(ROOT)["sea_states"])))
    parser.add_argument("--channels", type=int, choices=[3, 9], default=3)
    parser.add_argument("--chi-deg", type=float, default=load_wave_protocol(ROOT).dir.chi_primary_deg)
    parser.add_argument("--fast", action="store_true", help="Use compact validation grids for rapid smoke testing.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "predictor_benchmark")
    parser.add_argument("--langs", nargs="+", default=["zh", "en"], choices=["zh", "en"])
    args = parser.parse_args()

    pred_cfg = build_predictor_config(ROOT)
    chi_rad = float(np.deg2rad(args.chi_deg))

    sea_reports = {}
    for ss in args.sea_states:
        rep = benchmark_sea_state_predictors(
            sea_state=ss,
            chi=chi_rad,
            channels=args.channels,
            config=pred_cfg,
            fast=args.fast,
        )
        sea_reports[f"SS{ss}"] = rep
        print(
            f"[SS{ss}] Direct-VAR p={rep.selected_parameters['p']}, alpha={rep.selected_parameters['alpha']} | "
            f"strict H_d = {rep.H_d:.2f} s | per-ch = {np.round(rep.calibration.per_channel_s, 2).tolist()}"
        )

    mismatch_reports = evaluate_cross_sea_state_mismatch(
        train_sea_state=4,
        test_sea_states=(5, 6),
        chi=chi_rad,
        channels=args.channels,
        config=pred_cfg,
        p=min(pred_cfg.fast_var_lag_candidates if args.fast else pred_cfg.var_lag_candidates),
        stride=pred_cfg.fast_validation_stride if args.fast else pred_cfg.validation_stride,
    )
    mismatch_labeled = {f"SS4->SS{k}": v for k, v in mismatch_reports.items()}
    for label, rep in mismatch_labeled.items():
        print(f"[Mismatch {label}] Direct-VAR H_d = {rep.H_d:.2f} s")

    external_reports = evaluate_external_ship_observations(config=pred_cfg)
    for date_id, rep in external_reports.items():
        print(f"[External CCGS Amundsen {date_id}] strict H_d = {rep.H_d:.2f} s")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "channels": args.channels,
        "chi_deg": args.chi_deg,
        "sea_states": {k: _serialize_benchmark(v) for k, v in sea_reports.items()},
        "cross_sea_state_mismatch": {k: _serialize_benchmark(v) for k, v in mismatch_labeled.items()},
        "external_ccgs_amundsen": {k: _serialize_benchmark(v) for k, v in external_reports.items()},
    }
    report_path = args.output_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved predictor benchmark JSON: {report_path}")

    for lang in args.langs:
        stem = args.output_dir / f"fig_support_predictor_horizon_{lang}"
        plot_predictor_horizon_benchmark(
            sea_reports,
            external_reports=external_reports,
            mismatch_reports=mismatch_labeled,
            lang=lang,
            output_stem=stem,
        )
        print(f"Saved predictor benchmark figure ({lang}): {stem}.pdf / .png")


if __name__ == "__main__":
    main()
