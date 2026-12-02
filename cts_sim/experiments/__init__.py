"""Batch simulation, paired inference, and publication figures."""

from .plotting import (
    COLUMN_DOUBLE_MM, COLUMN_SINGLE_MM, LABELS, MM_TO_INCH, StationOverlay, format_method_label,
    format_support_summary_table,
    plot_control_response_and_pareto, plot_path_planning_results, plot_predictor_horizon_benchmark,
    plot_tracking_error_comparison, plot_wave_and_deck_motion, save_publication_figure,
    finalize_figures, plot_tracking_control_response, plot_trajectory_tracking_schematic,
)
from .pilot_step0 import PilotConfig, build_pilot_config
from .runner import (
    TRACK_A_GROUPS, TRACK_B_LADDER, ScenarioBundle, TrialRecord, TrialSpec, TrialTrace,
    fit_deck_predictor_9d, load_trace_npz, run_experiment_batch, run_single_trial, run_track_a_trial, run_track_b_ladder_for_waveform, save_trace_npz,
    plan_only_trial, run_multi_controller_trial,
)
from .stats import (
    ContinuousPairSummary, HolmResult, McNemarSummary, build_failure_and_timing_table,
    evaluate_endpoints_by_scene, evaluate_preregistered_endpoints, exact_mcnemar_test,
    holm_bonferroni_adjust, paired_continuous_summary,
)

__all__ = [
    "COLUMN_DOUBLE_MM", "COLUMN_SINGLE_MM", "LABELS", "MM_TO_INCH", "TRACK_A_GROUPS", "TRACK_B_LADDER",
    "ContinuousPairSummary", "HolmResult", "McNemarSummary", "ScenarioBundle", "StationOverlay", "TrialRecord",
    "TrialSpec", "TrialTrace", "build_failure_and_timing_table", "evaluate_endpoints_by_scene",
    "evaluate_preregistered_endpoints",
    "exact_mcnemar_test", "format_method_label", "format_support_summary_table", "holm_bonferroni_adjust", "load_trace_npz",
    "paired_continuous_summary", "plot_control_response_and_pareto", "plot_path_planning_results",
    "plot_predictor_horizon_benchmark", "plot_tracking_error_comparison", "plot_wave_and_deck_motion",
    "PilotConfig", "build_pilot_config", "fit_deck_predictor_9d", "run_experiment_batch", "run_single_trial",
    "run_track_a_trial", "run_track_b_ladder_for_waveform", "save_publication_figure", "save_trace_npz",
    "finalize_figures", "plot_tracking_control_response", "plot_trajectory_tracking_schematic",
    "plan_only_trial", "run_multi_controller_trial",
]
