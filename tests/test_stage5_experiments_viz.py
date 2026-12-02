"""Stage 5 integration tests on a compact, generic moving-deck fixture."""

from dataclasses import fields, replace
from itertools import combinations_with_replacement
import json

from matplotlib.figure import Figure
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy.stats import binomtest, wilcoxon
from shapely.geometry import box

from cts_sim.config import Articulation, Body, PlantConfig, SeaState
from cts_sim.control import CKinConfig, NMPCConfig
from cts_sim.dynamics.kinematics import reconstruct_pose
from cts_sim.environment.frames import SurfaceFrame
from cts_sim.environment.geometry import Scene
from cts_sim.environment.wave_deck import M_dir
from cts_sim.experiments import (
    COLUMN_DOUBLE_MM, COLUMN_SINGLE_MM, LABELS, TRACK_B_LADDER, ScenarioBundle, StationOverlay, TrialSpec,
    build_failure_and_timing_table, evaluate_endpoints_by_scene, evaluate_preregistered_endpoints, exact_mcnemar_test,
    format_method_label, format_support_summary_table, holm_bonferroni_adjust, load_trace_npz, paired_continuous_summary,
    plot_control_response_and_pareto, plot_path_planning_results, plot_predictor_horizon_benchmark,
    plot_tracking_error_comparison, plot_wave_and_deck_motion, run_experiment_batch, run_track_a_trial,
    run_track_b_ladder_for_waveform,
    save_publication_figure, save_trace_npz,
)
from cts_sim.experiments.plotting import _draw_station
from cts_sim.experiments.runner import _DepartureForecastMotion
from cts_sim.planning import PlannerConfig, Stage2Config, VehicleFootprints, build_smooth_corridor_path
from cts_sim.planning.planner import CheckpointLog, PlanResult, PlanTrajectory
from cts_sim.planning.risk_field import RiskMode
from cts_sim.prediction import DirectVARPredictor
from cts_sim.prediction.predictors import HorizonCalibration
from cts_sim.prediction.validation import PredictionBenchmark
from cts_sim.scenario_binding import format_scene_title


def _walsh_median(d):
    return np.median([(a+b)/2 for a, b in combinations_with_replacement(d, 2)])


def test_paired_statistics_match_independent_calculations():
    a, b = np.array([3., 7., 9., 6., np.nan, 8., np.inf]), np.array([2., 3., 2., 8., 4., 1., 0.])
    kwargs = dict(n_bootstrap=113, seed=815)
    summary = paired_continuous_summary(a, b, **kwargs)
    assert summary == paired_continuous_summary(a, b, **kwargs)
    d = (a - b)[np.isfinite(a)]
    rng = np.random.Generator(np.random.PCG64(kwargs["seed"]))
    bootstrapped = [_walsh_median(d[rng.integers(len(d), size=len(d))]) for _ in range(kwargs["n_bootstrap"])]
    assert (summary.n_total, summary.n_valid) == (7, 5)
    assert summary.median_a == 7
    assert summary.iqr_a == (6., 8.)
    assert summary.median_b == 2
    assert summary.iqr_b == (2., 3.)
    assert summary.hodges_lehmann == _walsh_median(d)
    assert summary.median_diff == np.median(d)
    assert summary.bootstrap_ci == tuple(np.quantile(bootstrapped, [.025, .975]))
    assert summary.p_value == wilcoxon(d, alternative="two-sided").pvalue
    asymmetric = paired_continuous_summary([0., 1., 9.], [0., 0., 0.], n_bootstrap=5)
    assert asymmetric.hodges_lehmann == 2.75 and asymmetric.median_diff == 1.
    zeros = paired_continuous_summary([1, 7], [1, 7])
    assert zeros.p_value == 1. and zeros.hodges_lehmann == 0. and zeros.bootstrap_ci == (0., 0.)
    invalid = paired_continuous_summary([np.nan], [1.])
    assert invalid.n_total == 1 and invalid.n_valid == 0 and np.isnan(invalid.p_value)
    with pytest.raises(ValueError, match="equal lengths"):
        paired_continuous_summary([7, 1], [1])


def test_exact_mcnemar_and_holm_step_down():
    a = [True]*7 + [False]*3 + [True, False]
    b = [False]*7 + [True]*3 + [True, False]
    summary = exact_mcnemar_test(a, b)
    assert (summary.n_total, summary.n_a_only, summary.n_b_only) == (12, 7, 3)
    assert summary.rate_a == 8/12 and summary.rate_b == 4/12
    assert summary.rate_diff == pytest.approx(4/12)
    assert summary.p_value == binomtest(7, 10, .5).pvalue
    assert exact_mcnemar_test(a, a).p_value == 1.
    with pytest.raises(ValueError, match="boolean"):
        exact_mcnemar_test([np.nan], [True])

    p = [.019, .5, .002, .017, .900]
    holm = holm_bonferroni_adjust(p)
    assert holm.p_raw == tuple(p)
    assert holm.p_adjusted == pytest.approx((.068, 1., .01, .068, 1.))
    assert holm.significant == (False, False, True, False, False)
    assert np.all(np.diff(np.asarray(holm.p_adjusted)[np.argsort(p)]) >= 0)
    assert holm_bonferroni_adjust([]).p_adjusted == ()


def _endpoint_data():
    common = dict(scene_id="compact", sea_state=4, mu=.6, t0_s=120., track="Track_A", plan_success=True)
    track_a, track_b = [], []
    for rep in range(4):
        for chi in (-45., 45.):
            for i, group in enumerate(("P_flat+C0_mean", "P_env+C0_mean", "P1+C0_mean")):
                row = {**common, "replicate_id": rep, "chi_deg": chi, "group": group}
                row.update(peak_rho_wheel=.6-i*.05, peak_rho_crit_window=.5-i*.05,
                           peak_rho_reverse_leg=.55-i*.01, total_time_s=15.+i,
                           corridor_id="a" if chi > 0 or i == 0 else "b")
                if rep == 3 and chi == 45. and i == 1:
                    row.update(plan_success=False, peak_rho_wheel=np.nan)
                track_a.append(row)
        for i, group in enumerate(TRACK_B_LADDER):
            track_b.append({**common, "track": "Track_B", "replicate_id": rep, "chi_deg": 45.,
                            "group": group, "snapshot_id": f"ref-{rep}", "snapshot_source": "P_flat",
                            "terminal_passed": i >= 2 if rep == 0 else i >= 3,
                            "terminal_e_p_m": .6-i*.1 if rep != 3 else np.nan})
    return pd.DataFrame(track_a), pd.DataFrame(track_b)


def test_preregistered_primary_and_secondary_endpoints():
    a, b = _endpoint_data()
    results = evaluate_preregistered_endpoints(a, b.iloc[::-1], n_bootstrap=40)
    q1, q2, q3 = (results[key] for key in ("Q1_routing", "Q2_waiting", "Q3_tracking"))
    assert (q1["peak_rho_wheel"].n_total, q1["peak_rho_wheel"].n_valid) == (8, 7)
    reversal = q1["corridor_reversal"]
    assert reversal["P_env+C0_mean"] == dict(n_total=4, n_valid=3, n_switched=3, rate=1.)
    assert reversal["P_flat+C0_mean"]["rate"] == 0.
    assert q2["total_time_s"].median_diff == 1.
    assert q2["peak_rho_reverse_leg"].median_diff == pytest.approx(-.01)
    assert q2["peak_rho_crit_window"].median_diff == pytest.approx(-.05)
    assert q3["terminal_e_p_m"].n_valid == 3
    assert q3["terminal_passed"].n_total == 4
    assert q3["terminal_passed"].n_a_only == 3
    assert set(q3["supplementary"]) == {"C0_zoh vs C1", "C_kin vs C0_mean", "C1 vs C_oracle"}
    assert results["primary_tests"] == (
        "Q1_routing.peak_rho_wheel", "Q2_waiting.peak_rho_crit_window",
        "Q3_tracking.terminal_e_p_m", "Q3_tracking.terminal_passed",
    )
    primary = (q1["peak_rho_wheel"], q2["peak_rho_crit_window"], q3["terminal_e_p_m"], q3["terminal_passed"])
    assert results["holm"] == holm_bonferroni_adjust(effect.p_value for effect in primary)
    partial = evaluate_preregistered_endpoints(pd.DataFrame(), b.drop(columns="terminal_e_p_m"))
    assert set(partial) == {"Q3_tracking", "primary_tests", "holm"}
    assert partial["holm"].p_adjusted == (q3["terminal_passed"].p_value,)
    b.loc[b["group"].eq("C1"), "snapshot_id"] = "other"
    with pytest.raises(ValueError, match="snapshot_id"):
        evaluate_preregistered_endpoints(None, b)


def test_endpoints_by_scene_preserve_pairing_and_insertion_order():
    a, b = _endpoint_data()
    a = pd.concat([a.assign(scene_id="M2"), a.assign(scene_id="M1")], ignore_index=True)
    b = pd.concat([b.assign(scene_id="M1"), b.assign(scene_id="M3")], ignore_index=True)
    options = dict(alpha=.10, n_bootstrap=25, seed=77)
    reports = evaluate_endpoints_by_scene(a, b, **options)
    assert reports["overall"] == evaluate_preregistered_endpoints(a, b, **options)
    assert list(reports["by_scene"]) == ["M2", "M1", "M3"]
    for sid, report in reports["by_scene"].items():
        assert report == evaluate_preregistered_endpoints(a[a.scene_id == sid], b[b.scene_id == sid], **options)
    assert "Q3_tracking" not in reports["by_scene"]["M2"]
    assert "Q1_routing" not in reports["by_scene"]["M3"]
    assert evaluate_endpoints_by_scene(None, pd.DataFrame())["by_scene"] == {}


def test_full_denominators_include_every_failure():
    common = dict(track="Track_A", scene_id="compact", sea_state=4, group="P1+C1")
    rows = [
        dict(plan_success=False, plan_solve_time_s=.1),
        dict(plan_success=True, plan_solve_time_s=.3),
        dict(plan_success=True, offload_events=3, instability_flag=True, collided=True, deck_violated=True,
             hold_failed=True, solver_failures=4, plan_solve_time_s=.4, control_step_median_ms=7.),
        dict(plan_success=True, terminal_passed=True, plan_solve_time_s=.6, control_step_median_ms=3.),
    ]
    table = build_failure_and_timing_table(pd.DataFrame([{**common, **row} for row in rows]))
    summary = table.iloc[0]
    assert summary.n_total == 4
    assert summary[table.columns.str.endswith("_rate")].to_list() == [.25] * 8
    assert summary.plan_time_median_s == pytest.approx(.35)
    assert summary.control_step_median_ms == 5.


@pytest.fixture(scope="module")
def experiment():
    plant = PlantConfig(Articulation(1., 1.4, -1.7, 2.4, .7, (.8, .2)),
                        Body(1900, .75, (500, 800, 1200), 1.6),
                        Body(2800, 1., (750, 2000, 2500), 1.9), .6)
    scene = Scene(box(-4., -5., 10., 5.), box(1., 2.5, 3., 3.5))
    footprints = VehicleFootprints(box(-1.2, -.7, 1.2, .7), box(-.3, -.6, 2.3, .6))
    corridor = build_smooth_corridor_path((0, 0, 0, 0), ((0, 0), (1.2, 0)), ((0, 0), (1.8, 0)),
                                          plant, corridor_id="straight")
    bundle = ScenarioBundle("compact", scene, scene.sdf(.2), footprints, plant, SurfaceFrame((2, 0, -2)),
                            (corridor,), .6, (-45., 45.), corridor.goal, .2)
    sea = SeaState(.02, 7.)
    training_wave = M_dir(sea, 291, np.pi/4)
    predictor = DirectVARPredictor(p=4, max_horizon=4).fit(training_wave.sample_at(np.arange(0., 90., .25)))
    a = TrialSpec("a-00", "Track_A", "compact", "P_flat+C0_mean", "P_flat", "C0_mean",
                  4, "r3", 295, 45., 120., .6, .5)
    b = replace(a, trial_id="b-00", track="Track_B", group="", controller_mode="")
    failure = replace(a, trial_id="a-fail", scene_id="blocked")
    broken = replace(bundle, scene_id="blocked", x_gate=999.)
    options = dict(planner_config=PlannerConfig(corridor_step_m=3., speed_primitives=(-.75, 0., .75),
                                               accel_max=1.5, max_wait_at_switch=0., T_max=10.),
                   stage2_config=Stage2Config(Ts=.25, d_safe=.4, d_edge=.4, max_box_half_width=1.),
                   nmpc_config=NMPCConfig(Ts=.25, N_steps=2), ckin_config=CKinConfig(),
                   predictor=predictor, H_d=.5, sea_states={4: sea})
    return bundle, broken, (a, b, failure), options


@pytest.fixture(scope="module")
def serial_batch(experiment, tmp_path_factory):
    bundle, broken, jobs, options = experiment
    output = tmp_path_factory.mktemp("stage5-serial")
    frame = run_experiment_batch([bundle, broken], jobs, n_workers=1, output_dir=output,
                                 save_traces=True, **options)
    return frame, output


def test_serial_and_windows_spawn_batch(experiment, serial_batch, tmp_path):
    bundle, broken, jobs, options = experiment
    serial, serial_path = serial_batch
    parallel = run_experiment_batch([bundle, broken], jobs, n_workers=2, output_dir=tmp_path, **options)
    excluded = {"plan_solve_time_s", "stage2_solve_time_s", "control_step_median_ms", "wall_time_s"}
    columns = [c for c in serial if c not in excluded]
    pd.testing.assert_frame_equal(serial[columns], parallel[columns])
    assert parallel["trial_id"].is_unique
    assert list(parallel["group"].iloc[1:-1]) == list(TRACK_B_LADDER)
    assert parallel["plan_success"].tolist() == [True]*6 + [False]
    assert parallel["stage2_success"].tolist() == [True]*6 + [False]
    assert parallel["tracking_success"].iloc[:6].all(), parallel["failure_reason"].tolist()
    assert parallel.iloc[-1].failure_category == "PLAN_FAILED"
    assert not parallel.iloc[-1].terminal_passed
    b_rows = parallel[parallel.track.eq("Track_B")]
    assert b_rows.snapshot_id.notna().all() and b_rows.snapshot_id.nunique() == 1
    assert np.isfinite(b_rows.peak_rho_reverse_leg).all()
    assert (b_rows.peak_rho_wheel >= b_rows.peak_rho_crit_window).all()
    for folder, workers in ((serial_path, 1), (tmp_path, 2)):
        csv = pd.read_csv(folder / "trials_summary.csv")
        assert csv.trial_id.to_list() == parallel.trial_id.to_list()
        assert csv.plan_success.tolist() == [True]*6 + [False]
        meta = json.loads((folder / "environment_metadata.json").read_text(encoding="utf-8"))
        assert {"python", "numpy", "scipy", "casadi", "shapely", "pandas", "matplotlib",
                "cpu_count", "wall_time_s"}.issubset(meta)
        assert meta["n_workers"] == workers and meta["wall_time_s"] > 0

    traces = [load_trace_npz(path) for path in sorted((serial_path / "traces").glob("*b-00*.npz"))]
    assert len(traces) == len(TRACK_B_LADDER)
    for plan, snapshot, result in traces:
        assert plan.success and snapshot.success
        assert len(plan.checkpoint_logs) == 3
        assert snapshot.snapshot_id == result.snapshot_id == b_rows.snapshot_id.iloc[0]
        assert not snapshot.x8.flags.writeable and snapshot.safe_boxes is not None
        np.testing.assert_array_equal(snapshot.x8, traces[0].snapshot.x8)
        np.testing.assert_array_equal(snapshot.t, traces[0].snapshot.t)
        np.testing.assert_array_equal(result.x8_ref, traces[0].snapshot.x8)
    trace = traces[0]
    copy_path = tmp_path / "round-trip.npz"
    save_trace_npz(copy_path, *trace)
    copy = load_trace_npz(copy_path)
    for original, readback in zip(trace, copy):
        for item in fields(original):
            value = getattr(original, item.name)
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, getattr(readback, item.name))
    np.testing.assert_array_equal(copy.snapshot.safe_boxes.lower, trace.snapshot.safe_boxes.lower)
    assert copy.tracking_result.plant_flags == trace.tracking_result.plant_flags
    failed = load_trace_npz(next((serial_path / "traces").glob("*a-fail*.npz")))
    assert not failed.plan_result.success and failed.snapshot is None and failed.tracking_result is None


def test_stage2_and_tracking_exceptions_keep_their_trial_rows(experiment):
    bundle, _, (a, _, _), options = experiment
    stage_failure = run_track_a_trial(bundle, replace(a, planner_mode="P1"), **{**options, "predictor": None, "H_d": 0.})
    assert stage_failure.plan_success and not stage_failure.stage2_success
    assert stage_failure.failure_category == "STAGE2_ERROR" and "fitted" in stage_failure.failure_reason
    track_failure = run_track_a_trial(bundle, a, **{**options, "nmpc_config": NMPCConfig(Ts=.1, N_steps=2)})
    assert track_failure.plan_success and track_failure.stage2_success and not track_failure.terminal_passed
    assert track_failure.failure_category == "TRACKING_ERROR" and "same control period" in track_failure.failure_reason


def test_track_a_stage2_nominal_inputs(experiment, tmp_path):
    bundle, _, (a, _, _), options = experiment
    motion = M_dir(options["sea_states"][4], a.seed, np.deg2rad(a.chi_deg))
    history = motion.sample_at(a.t0_s - .25 * np.arange(479, -1, -1))
    cases = (
        ("P0", "C_kin", "P0", history[-1]),
        ("P_env", "C_kin", "P_env", history.mean(axis=0)),
        ("P_ora", "C_ora", "P_flat", np.zeros(9)),
    )
    for planner, controller, source, nominal in cases:
        trace_path = tmp_path / f"{planner}.npz"
        record = run_track_a_trial(bundle, replace(a, planner_mode=planner, controller_mode=controller),
                                   save_trace_path=trace_path, **options)
        assert record.tracking_success, record.failure_reason or record.failure_category
        trace = load_trace_npz(trace_path)
        assert trace.snapshot.source_mode == source
        np.testing.assert_allclose(trace.snapshot.deck_nominal,
                                   np.broadcast_to(nominal, trace.snapshot.deck_nominal.shape), atol=1e-15)


def test_frozen_p1_reference_cannot_read_future_measurements(experiment, monkeypatch, tmp_path):
    bundle, _, (_, b, _), options = experiment
    motion = M_dir(options["sea_states"][4], b.seed, np.deg2rad(b.chi_deg))
    from cts_sim.experiments import runner

    class FutureMutation:
        def sample_at(self, times):
            samples = motion.sample_at(times)
            samples[np.asarray(times) > b.t0_s, 2] += .003
            return samples

    test_times = np.array([b.t0_s - .1, b.t0_s, b.t0_s + .1, b.t0_s + 2.])
    clean = _DepartureForecastMotion(motion, b.t0_s, options["predictor"], options["H_d"])
    changed = _DepartureForecastMotion(FutureMutation(), b.t0_s, options["predictor"], options["H_d"])
    np.testing.assert_array_equal(clean.sample_at(test_times), changed.sample_at(test_times))
    traces = []
    for i, waveform in enumerate((motion, FutureMutation())):
        monkeypatch.setattr(runner, "_motion", lambda *args: waveform)
        output = tmp_path / str(i)
        records = run_track_b_ladder_for_waveform(bundle, b, controllers=("C_kin", "C0_mean"),
                                                  snapshot_source="P1", save_trace_dir=output, **options)
        assert all(record.stage2_success for record in records), [record.failure_reason for record in records]
        assert all(record.tracking_success for record in records), [record.failure_reason for record in records]
        trace = load_trace_npz(next(output.glob("*C_kin.npz")))
        traces.append(trace)
        assert len({record.snapshot_id for record in records}) == 1
    clean, changed = traces
    assert clean.snapshot.snapshot_id == changed.snapshot.snapshot_id
    np.testing.assert_array_equal(clean.snapshot.deck_nominal, changed.snapshot.deck_nominal)
    assert not np.array_equal(clean.tracking_result.rho_wheel_6, changed.tracking_result.rho_wheel_6)


@pytest.mark.parametrize("lang", ("zh", "en"))
@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_publication_figures_and_table_in_both_languages(experiment, serial_batch, tmp_path, lang):
    bundle, _, _, _ = experiment
    serial, folder = serial_batch
    plan = load_trace_npz(next((folder / "traces").glob("*a-00*.npz"))).plan_result
    traces = [load_trace_npz(path) for path in sorted((folder / "traces").glob("*b-00*.npz"))]
    tracking = {trace.tracking_result.mode.value: trace.tracking_result for trace in traces}
    a, b = _endpoint_data()
    annotations = evaluate_preregistered_endpoints(a, b, n_bootstrap=40)
    pareto = pd.DataFrame(dict(total_time_s=[10, 11, 12, 13], peak_rho_crit_window=[.8, .6, .7, .5]))
    threshold = pd.DataFrame(dict(sea_state=[3, 3, 4, 4], mu=[.3, .6, .3, .6], activated=[1, 0, 1, 1]))
    leads = np.linspace(.25, 2., 8)
    methods = ("Direct-VAR", "Recursive-VAR", "Wiener", "RBF-KELM", "ZOH", "Zero-Mean", "Damped-Hold")
    rmse = {name: np.column_stack((leads*.03+i*.01, leads*.01)) for i, name in enumerate(methods)}
    report = PredictionBenchmark(leads, rmse, np.array([.09, .02]),
                                 HorizonCalibration(4, np.array([4, 5]), .25), {}, np.arange(10))
    methods_by_panel = {"P_flat": plan}
    if lang == "en":
        methods_by_panel = {45.: methods_by_panel, -45.: {"P1": plan, "P_oracle": plan}}
    mission = format_scene_title("M1_T03_P07", lang=lang)
    suffix = mission if lang == "zh" else f"({mission})"
    separator = " — " if lang == "zh" else " "
    figs = {
        "path": plot_path_planning_results(bundle.scene, bundle.footprints, bundle.plant_config,
                                          methods_by_panel, lang=lang, bay=box(-1.2, -1.2, -.6, 1.2),
                                          title_suffix=suffix),
        "tracking": plot_tracking_error_comparison(tracking, stats_annotations=annotations,
                                                    lang=lang, output_stem=tmp_path / "tracking",
                                                    snapshot=traces[0].snapshot, plant_config=bundle.plant_config,
                                                    title_suffix=suffix),
        "control": plot_control_response_and_pareto(tracking, pareto_df=pareto, threshold_df=threshold,
                                                     lang=lang, output_stem=tmp_path / "control", title_suffix=suffix),
        "predictor": plot_predictor_horizon_benchmark({4: report}, mismatch_reports={5: report},
                                                      external_reports={"ext": report}, lang=lang,
                                                      output_stem=tmp_path / "predictor"),
    }
    for key, title in (("path", "path_title"), ("tracking", "tracking_title"), ("control", "response_title")):
        assert figs[key]._suptitle.get_text() == LABELS[lang][title] + separator + suffix
    assert len(figs["tracking"].axes[5].patches) == 1
    assert len(figs["control"].axes[3].lines) == 6 * len(TRACK_B_LADDER)
    assert len(figs["predictor"].axes[1].lines) == len(methods) + 2
    controller_labels = [format_method_label(mode, lang=lang) for mode in TRACK_B_LADDER]
    for kind in ("tracking", "control"):
        legend = figs[kind].axes[0].get_legend()
        assert [text.get_text() for text in legend.get_texts()] == controller_labels
    assert [text.get_text() for text in figs["tracking"].axes[6].get_xticklabels()] == controller_labels
    save_publication_figure(figs["path"], tmp_path / "path")
    for name, fig in figs.items():
        assert isinstance(fig, Figure)
        width_mm = COLUMN_SINGLE_MM if name == "path" and lang == "zh" else COLUMN_DOUBLE_MM
        assert fig.get_figwidth() * 25.4 == pytest.approx(width_mm)
        pdf, png = tmp_path / f"{name}.pdf", tmp_path / f"{name}.png"
        assert pdf.stat().st_size > 1000 and pdf.read_bytes().startswith(b"%PDF-")
        assert b"/Subtype /Image" not in pdf.read_bytes()
        with Image.open(png) as exported:
            assert exported.format == "PNG"
            assert exported.info["dpi"] == pytest.approx((600., 600.), abs=.1)
            width = width_mm / 25.4 * 600
            assert exported.width == pytest.approx(width, abs=1)
            exported.verify()
        fig.clear()
    table = build_failure_and_timing_table(serial)
    original = table.copy(deep=True)
    markdown = format_support_summary_table(table, lang=lang, output_csv=tmp_path / "support.csv",
                                             output_md=tmp_path / "support.md")
    assert LABELS[lang]["plan_fail_rate"] in markdown
    assert markdown.count("\n") == len(table) + 2 and "100.0%" in markdown
    assert (tmp_path / "support.md").read_text(encoding="utf-8") == markdown
    assert LABELS[lang]["n_total"] in pd.read_csv(tmp_path / "support.csv")
    expected_groups = table["group"].map(lambda group: format_method_label(group, lang=lang))
    assert all(f"| {group} |" in markdown for group in expected_groups)
    assert pd.read_csv(tmp_path / "support.csv")[LABELS[lang]["group"]].tolist() == expected_groups.tolist()
    pd.testing.assert_frame_equal(table, original)


@pytest.mark.parametrize(("key", "zh", "en"), [
    ("P_flat", "平甲板几何规划", "Flat-Deck Geometric"),
    ("P0", "零阶瞬时风险规划", "Frozen-Deck Risk"),
    ("P_env", "空间统计包络规划", "Stationary-Envelope Risk"),
    ("P1", "VAR预报同伦STDP", "VAR-Forecast STDP"),
    ("P_oracle", "真值波场STDP上界", "Oracle-Wave STDP"),
    ("P_ora", "真值波场STDP上界", "Oracle-Wave STDP"),
    ("C_kin", "纯追踪-倒车LQ控制", "Pure Pursuit + Rev. LQ"),
    ("C0_zoh", "零阶保持甲板NMPC", "ZOH-Deck NMPC"),
    ("C0_mean", "平甲板均值NMPC", "Zero-Mean NMPC"),
    ("C1", "VAR前馈预测NMPC", "VAR-Preview NMPC"),
    ("C_oracle", "真值前馈NMPC上界", "Oracle-Preview NMPC"),
    ("C_ora", "真值前馈NMPC上界", "Oracle-Preview NMPC"),
    (RiskMode.P1, "VAR预报同伦STDP", "VAR-Forecast STDP"),
    ("P1+C1", "VAR预报同伦STDP + VAR前馈预测NMPC", "VAR-Forecast STDP + VAR-Preview NMPC"),
    ("P_flat+C0_mean", "平甲板几何规划 + 平甲板均值NMPC", "Flat-Deck Geometric + Zero-Mean NMPC"),
    ("P_ora + C_ora", "真值波场STDP上界 + 真值前馈NMPC上界", "Oracle-Wave STDP + Oracle-Preview NMPC"),
    ("custom", "custom", "custom"),
])
def test_format_method_label(key, zh, en):
    assert format_method_label(key) == zh
    assert format_method_label(key, lang="en") == en


def _assert_vector_exports(stem):
    pdf = stem.with_suffix(".pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and b"/Subtype /Image" not in pdf
    with Image.open(stem.with_suffix(".png")) as png:
        assert png.format == "PNG"
        assert png.info["dpi"] == pytest.approx((600., 600.), abs=.1)
        assert png.width == pytest.approx(COLUMN_DOUBLE_MM / 25.4 * 600, abs=1)
        png.verify()


@pytest.mark.parametrize("lang", ("zh", "en"))
@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_structured_station_overlays_and_key_silhouettes(experiment, tmp_path, lang):
    bundle, *_ = experiment
    t = np.arange(5.)
    zeros = np.zeros_like(t)
    trajectory = PlanTrajectory(t, np.array([-3., -2.6, 0., 3., 7.]), zeros, zeros,
                                np.array([0., .05, .1, .4, .02]), zeros, zeros,
                                *(np.empty((len(t), 0)) for _ in range(3)), zeros, zeros)
    plan = PlanResult(True, trajectory, checkpoint_logs=(CheckpointLog("first", 1.1, "test", 0),
                                                         CheckpointLog("next", 1.9, "test", 0)))
    alternative = replace(plan, trajectory=replace(trajectory, y_M=np.full_like(t, -1.)))
    stations = (
        StationOverlay("B01", "bay", box(6.2, -.9, 8, .9), (7.1, 0.)),
        StationOverlay("S01", "support", box(3.5, 2.5, 5.5, 4.5), (4.5, 3.5)),
        StationOverlay("T01", "takeoff", box(-3.5, -1., -1.5, 1.), (-2.5, 0.), role="start"),
        StationOverlay("P01", "parking_empty", box(6.6, -.5, 7.9, .5), (7.25, 0.), role="goal"),
        StationOverlay("P02", "parking_empty", box(6.6, 2.5, 7.9, 3.5), (7.25, 3.)),
        StationOverlay("I01", "island", bundle.scene.solids, (2., 3.)),
        StationOverlay("P03", "parking_occupied", box(4., 3., 5., 4.), (4.5, 3.5), label="Parked"),
    )
    stem = tmp_path / "stations"
    fig = plot_path_planning_results(bundle.scene, bundle.footprints, bundle.plant_config,
                                     {RiskMode.P1: plan, "P_env": alternative}, station_overlays=stations,
                                     show_key_silhouettes=True, start_label="Unused start", goal_label="Unused goal",
                                     output_stem=stem, lang=lang)
    assert fig.get_figwidth() * 25.4 == pytest.approx(COLUMN_DOUBLE_MM)
    _assert_vector_exports(stem)
    legend, deck, summary = fig.axes
    labels = {text.get_text() for text in legend.get_legend().get_texts()}
    keys = {f"station_{item.category}" for item in stations} | {"key_tractor", "key_trailer"}
    assert {LABELS[lang][key] for key in keys} <= labels
    assert LABELS[lang]["obstacles"] not in labels
    assert {format_method_label(name, lang=lang) for name in ("P1", "P_env")} <= labels
    assert {text.get_text() for text in deck.texts} == {station.label or station.station_id for station in stations}
    assert summary.tables[0][1, 0].get_text().get_text() == format_method_label("P1", lang=lang)
    patches = {patch.get_zorder(): patch for patch in deck.patches}
    assert patches[1.2].get_facecolor() == to_rgba("#f9ecd2", .88)
    assert patches[1.3].get_facecolor() == to_rgba("#fde0cc", .92)
    assert any(patch.get_facecolor() == to_rgba("#d2f0e4", .85) for patch in deck.patches)
    assert patches[1.8].get_facecolor() == to_rgba("#9aa5b0", .94)
    hitch = np.concatenate([collection.get_offsets() for collection in deck.collections
                            if collection.get_zorder() == 5.6])
    expected_poses = reconstruct_pose(trajectory.pose[[0, 2, 3, 4]], bundle.plant_config.geometry)
    np.testing.assert_allclose(hitch, expected_poses.p_H)
    for zorder in (4.5, 5.2):
        assert sum(patch.get_zorder() == zorder for patch in deck.patches) == len(hitch)
    fig.clear()

    callouts = plot_path_planning_results(bundle.scene, bundle.footprints, bundle.plant_config, {"P1": plan},
                                          width_mm=105, show_key_silhouettes=False,
                                          start_label="Tow start", goal_label="Tow goal", lang=lang)
    assert callouts.get_figwidth() * 25.4 == pytest.approx(105.)
    assert {text.get_text() for text in callouts.axes[1].texts} == {"Tow start", "Tow goal"}
    assert all(patch.get_zorder() not in (4.5, 5.2) for patch in callouts.axes[1].patches)
    callouts.clear()


@pytest.mark.parametrize(("category", "alpha"), (("takeoff", .92), ("support", .88), ("parking_empty", .85)))
@pytest.mark.parametrize(("role", "face", "edge", "width"), (
    ("start", "#fde0cc", "#d55e00", 1.2), ("goal", "#d2f0e4", "#008a60", 1.15),
))
def test_endpoint_station_highlights(category, alpha, role, face, edge, width):
    ax = Figure().subplots()
    _draw_station(ax, StationOverlay("station", category, box(0, 0, 1, 1), (.5, .5), role=role))
    patch, = ax.patches
    assert patch.get_facecolor() == to_rgba(face, alpha)
    assert patch.get_edgecolor() == to_rgba(edge, alpha)
    assert patch.get_linestyle() == "-"
    assert patch.get_linewidth() == width


@pytest.mark.parametrize("lang", ("zh", "en"))
@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_synchronized_wave_and_deck_motion(tmp_path, lang):
    sea = SeaState(3.25, 9.7)
    motion = M_dir(sea, 20261623, np.deg2rad(45.0))
    stem = tmp_path / "wave-deck"
    fig = plot_wave_and_deck_motion(motion, sea_state=sea, title_suffix="45°", lang=lang, output_stem=stem)
    assert fig.get_size_inches() * 25.4 == pytest.approx((COLUMN_DOUBLE_MM, 106.))
    _assert_vector_exports(stem)
    wave, deck, heave = fig.axes
    assert all(wave.get_shared_x_axes().joined(wave, axis) for axis in (deck, heave))
    assert wave.get_xlim() == deck.get_xlim() == heave.get_xlim() == (120., 240.)
    time, values = motion.sample_grid(.1)
    mask = (time >= 120.) & (time <= 240.)
    for line, expected in zip((wave.lines[0], heave.lines[0], *deck.lines),
                              (values[:, 0], values[:, 1], *np.rad2deg(values[:, 2:4]).T)):
        np.testing.assert_array_equal(line.get_xdata(), time[mask])
        np.testing.assert_allclose(line.get_ydata(), expected[mask])
    assert [line.get_ydata()[0] for line in wave.lines[1:]] == [sea.height / 2, -sea.height / 2]
    assert "45°" in wave.get_title(loc="left")
    assert len(deck.get_legend().get_texts()) == 3
    fig.clear()

    default_window = plot_wave_and_deck_motion(motion, dt=.17, t_window=None, lang=lang)
    wave, deck, heave = default_window.axes
    assert wave.get_xlim() == (0., 120.)
    assert len(wave.lines) == 1
    assert len(wave.lines[0].get_xdata()) > 500
    np.testing.assert_array_equal(wave.lines[0].get_xdata(), heave.lines[0].get_xdata())
    default_window.clear()
