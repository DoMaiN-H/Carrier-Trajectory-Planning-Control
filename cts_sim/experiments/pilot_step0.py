"""Section 9.1 Step 0 Pilot gate, V1/V2/M0 benchmark verification, and w_D scan."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from ..config import ROOT, load_predictor_config, load_sea_states, load_wave_protocol, load_wave_test_seeds
from ..dynamics.inverse_dynamics import evaluate_inverse_dynamics_batch
from ..dynamics.kinematics import delta_limit, generalized_reference, independent_to_generalized, kinematic_rhs
from ..dynamics.plant import Plant, PlantState
from ..dynamics.tire_load import static_normal_loads
from ..environment.frames import SurfaceFrame
from ..environment.wave_deck import DeckState, M_dir
from ..planning.planner import HomotopySTDPPlanner, PlannerConfig
from ..planning.risk_field import AdhesionRiskEvaluator, RiskMode
from ..scenario_binding import (
    build_m0_plant_config,
    build_planner_config,
    build_scenario_bundle,
    build_v1_articulation,
    build_v2_plant_config,
    load_deck_stations,
    load_frozen_params,
    load_frozen_scenes,
)


@dataclass(frozen=True)
class PilotConfig:
    v2_frame: SurfaceFrame
    v2_sea_states: tuple[int, ...]
    v2_replicate: str
    v2_chi_deg: float
    v2_t0_s: float
    v2_steps: int
    v2_dt: float
    v2_speed: float
    audit_scene_ids: tuple[str, str, str]
    sdf_resolution: float
    s1_symmetric_poses: tuple[tuple[float, ...], ...]
    sea_states: tuple[int, ...]
    mu_values: tuple[float, ...]
    headings_deg: tuple[float, ...]
    replicates: tuple[str, ...]
    t0_s: float
    history_dt: float
    history_window_s: float
    risk_quantile: float
    scan_sea_state: int
    scan_replicate: str
    scan_corridor_step_m: float
    scan_weights: tuple[float, ...]
    figsize: tuple[float, float]
    dpi: int
    rho_plan_max: float


def build_pilot_config(root: Path = ROOT) -> PilotConfig:
    params = load_frozen_params(root)
    scenes = load_frozen_scenes(root)
    seeds = load_wave_test_seeds(root)
    protocol = load_wave_protocol(root)
    pred = load_predictor_config(root)
    pilot = params["pilot_step0"]
    audit = scenes["pilot_step0"]
    v2, scan, figure = pilot["v2"], pilot["scan"], pilot["figure"]
    contact = params["vehicle_sets"]["M0"]["tire_and_contact"]
    planner = params["planner_hybrid_astar"]
    t0 = float(seeds["split_policy"]["departure_t0_statistical_r3_r22_s"])
    return PilotConfig(
        v2_frame=SurfaceFrame(map_origin=tuple(v2["frame_origin_m"])),
        v2_sea_states=tuple(v2["sea_states"]),
        v2_replicate=pred.train_replicate,
        v2_chi_deg=protocol.dir.chi_primary_deg,
        v2_t0_s=t0,
        v2_steps=int(v2["steps"]),
        v2_dt=float(params["dynamics_simulator"]["dt_sim_s"]),
        v2_speed=float(v2["speed_m_s"]),
        audit_scene_ids=tuple(audit["audit_scene_ids"]),
        sdf_resolution=float(audit["sdf_resolution_m"]),
        s1_symmetric_poses=tuple((x, y, np.deg2rad(psi), np.deg2rad(beta))
                                 for x, y, psi, beta in audit["s1_symmetric_poses_m_deg"]),
        sea_states=tuple(map(int, seeds["sea_states"])),
        mu_values=(float(contact["mu_nominal"]), float(contact["mu_wet_sensitivity"][0])),
        headings_deg=tuple(scenes["scenes"]["S1"]["wave_heading_pair_deg"]),
        replicates=(pred.train_replicate, pred.val_replicate),
        t0_s=t0,
        history_dt=pred.dt_sample_s,
        history_window_s=pred.history_window_s,
        risk_quantile=pred.causal_envelope_quantile,
        scan_sea_state=int(scan["sea_state"]),
        scan_replicate=pred.val_replicate,
        scan_corridor_step_m=float(scan["corridor_step_m"]),
        scan_weights=tuple(planner["cost"]["w_D_candidates"]),
        figsize=tuple(figure["figsize_in"]),
        dpi=int(figure["dpi"]),
        rho_plan_max=float(planner["tight_planning_limits"]["rho_plan_max"]),
    )


def verify_v1_kinematics(root: Path = ROOT) -> dict:
    """Verify V1 coaxial flat-deck kinematics and reverse equilibrium steering limit."""
    v1 = build_v1_articulation(root)
    expected_delta_lim = float(load_frozen_params(root)["vehicle_sets"]["V1"]["limits"]["delta_lim_reverse_rad"])
    computed_delta_lim = float(delta_limit(v1))
    # Verify steady-state reverse circle equilibrium: beta_dot = 0 when tan(delta) = (L_T/L_A) sin(beta)
    beta_eq = np.deg2rad(20.0)
    delta_eq = float(np.arctan((v1.l_t / v1.l_a) * np.sin(beta_eq)))
    rhs = kinematic_rhs(np.array([0.0, 0.0, 0.0, beta_eq]), -1.0, delta_eq, v1)
    # Verify forward & reverse hitch compatibility
    q, qd, _ = generalized_reference(np.array([10.0, 5.0, 0.3, 0.2]), 1.2, 0.15, 0.1, 0.05, v1)
    hitch_t = q[:2] + v1.c_h * np.array([np.cos(q[2]), np.sin(q[2])])
    hitch_a = q[3:5] + v1.a_a * np.array([np.cos(q[5]), np.sin(q[5])])
    hitch_err = float(np.linalg.norm(hitch_t - hitch_a))
    passed = (
        abs(computed_delta_lim - expected_delta_lim) < 1e-12
        and abs(float(rhs[3])) < 1e-14
        and hitch_err < 1e-12
    )
    return {
        "passed": bool(passed),
        "L_T_m": v1.l_t,
        "L_A_m": v1.l_a,
        "delta_lim_rad": computed_delta_lim,
        "delta_lim_deg": float(np.rad2deg(computed_delta_lim)),
        "reverse_equilibrium_beta_dot": float(rhs[3]),
        "hitch_compatibility_err_m": hitch_err,
    }


def verify_v2_yaw_dynamics(root: Path = ROOT, *, config: PilotConfig | None = None) -> dict:
    """Verify V2 yaw-dynamics benchmark across Sea States 4-6 (Qi et al. 2020/2024)."""
    cfg = build_pilot_config(root) if config is None else config
    v2_cfg = build_v2_plant_config(root)
    plant = Plant(v2_cfg, cfg.v2_frame)
    protocol = load_wave_protocol(root).dir
    sea_states = load_sea_states(root)
    seeds = load_wave_test_seeds(root)["sea_states"]

    max_beta_deg = {}
    max_lat_drift_m = {}
    for ss in cfg.v2_sea_states:
        wave = M_dir(sea_states[ss], int(seeds[str(ss)][cfg.v2_replicate]),
                     np.deg2rad(cfg.v2_chi_deg), protocol=protocol)
        q0, qd0 = independent_to_generalized(np.array([0.0, 0.0, 0.0, 0.0, cfg.v2_speed, 0.0, 0.0, 0.0]), v2_cfg.geometry)
        state = PlantState(q0, qd0, t=cfg.v2_t0_s, steer=0.0)
        betas = []
        ys = []
        for _ in range(cfg.v2_steps):
            d = wave.evaluate(state.t)
            state, _ = plant.step(state, 0.0, 0.0, d, hold=False, dt=cfg.v2_dt)
            betas.append(abs(float(np.rad2deg(state.q[2] - state.q[5]))))
            ys.append(abs(float(state.q[4])))
        max_beta_deg[f"SS{ss}"] = round(max(betas), 4)
        max_lat_drift_m[f"SS{ss}"] = round(max(ys), 4)

    # Verify monotonicity: stronger sea state induces stronger lateral yaw/drift excitation
    levels = sorted(cfg.v2_sea_states)
    monotone = max_lat_drift_m[f"SS{levels[-1]}"] > max_lat_drift_m[f"SS{levels[0]}"] > 0.0
    return {
        "passed": bool(monotone),
        "cornering_stiffness_N_per_rad": [round(float(v), 2) for v in v2_cfg.cornering_stiffness],
        "max_abs_beta_deg_by_ss": max_beta_deg,
        "max_abs_lat_drift_m_by_ss": max_lat_drift_m,
    }


def verify_m0_static_loads(root: Path = ROOT) -> dict:
    """Verify M0 static vertical load shares (tractor 32.4%, rear axle 19.0%, aircraft main 67.6%)."""
    cfg = build_m0_plant_config(root)
    nom = static_normal_loads(cfg)
    total_w = (cfg.tractor.mass + cfg.trailer.mass) * cfg.gravity
    axle_sum = float(np.sum(nom.axles))
    tractor_share = float((nom.axles[0] + nom.axles[1]) / total_w * 100.0)
    rear_share = float(nom.axles[1] / total_w * 100.0)
    main_share = float(nom.axles[2] / total_w * 100.0)
    hitch_share = float(nom.hitch / (cfg.trailer.mass * cfg.gravity) * 100.0)
    return {
        "passed": bool(abs(axle_sum - total_w) < 1e-6 and abs(tractor_share - 32.37) < 0.2 and abs(rear_share - 19.0) < 0.2),
        "total_weight_N": round(total_w, 3),
        "axle_sum_N": round(axle_sum, 3),
        "N_f_N": round(float(nom.axles[0]), 3),
        "N_r_N": round(float(nom.axles[1]), 3),
        "N_m_N": round(float(nom.axles[2]), 3),
        "H_z_N": round(float(nom.hitch), 3),
        "tractor_share_pct": round(tractor_share, 3),
        "tractor_rear_share_pct": round(rear_share, 3),
        "aircraft_main_share_pct": round(main_share, 3),
        "aircraft_nose_hitch_ratio_pct": round(hitch_share, 3),
    }


def _evaluate_corridor_nominal_rho(corridor, plant_cfg, frame, wave, t0=120.0, v_cruise=1.0):
    """Evaluate single-wheel rho along a smooth corridor at constant nominal cruise speed."""
    u_f = np.linspace(0.0, corridor.forward.length, 220)
    poses_f, steer_f, rate_f, _ = corridor.forward.evaluate(u_f)
    t_f = t0 + u_f / v_cruise
    q_f, qd_f, qdd_f = generalized_reference(
        poses_f,
        np.full_like(u_f, v_cruise),
        steer_f,
        np.zeros_like(u_f),
        rate_f * v_cruise,
        plant_cfg.geometry,
    )
    deck_f = wave.sample_at(t_f)
    res_f = evaluate_inverse_dynamics_batch(q_f, qd_f, qdd_f, steer_f, plant_cfg, deck=deck_f, frame=frame)
    rho_f = np.max(res_f.rho_wheel, axis=(-2, -1))
    min_load_f = float(np.min(res_f.loads.wheels))
    return {
        "peak_rho": float(np.max(rho_f)),
        "q90_rho": float(np.quantile(rho_f, 0.90)),
        "mean_rho_sq": float(np.mean(rho_f**2)),
        "min_wheel_load_N": min_load_f,
        "x_M": poses_f[:, 0],
        "y_M": poses_f[:, 1],
        "rho_profile": rho_f,
    }


def run_step0_pilot(output_dir: Path | None = None, *, lang: str = "zh", root: Path = ROOT,
                    config: PilotConfig | None = None) -> dict:
    """Run Section 9.1 Step 0 Pilot gate across S1/S2/S3, SS3-SS6 x mu x chi, and w_D scan."""
    cfg = build_pilot_config(root) if config is None else config
    v1_rep = verify_v1_kinematics(root)
    v2_rep = verify_v2_yaw_dynamics(root, config=cfg)
    m0_rep = verify_m0_static_loads(root)

    s1, s2, s3 = (
        build_scenario_bundle(scene_id, root, sdf_resolution=cfg.sdf_resolution, build_sdf=(i == 0))
        for i, scene_id in enumerate(cfg.audit_scene_ids)
    )
    p_cfg = build_planner_config(root)

    # Audit S1, S2, S3 geometry
    def _audit_corridor(bundle, corridor):
        poses = np.vstack([
            corridor.forward.evaluate(np.linspace(0.0, corridor.forward.length, 240))[0],
            corridor.reverse.evaluate(np.linspace(0.0, corridor.reverse.length, 80))[0],
        ])
        chk = bundle.footprints.check_path(bundle.scene, None, poses, config=p_cfg, exact=True)
        return chk

    chk_port = _audit_corridor(s1, s1.corridors[0])
    chk_stbd = _audit_corridor(s1, s1.corridors[1])
    chk_s2 = _audit_corridor(s2, s2.corridors[0])
    chk_s3 = _audit_corridor(s3, s3.corridors[0])

    port_fwd = float(s1.corridors[0].forward.arc_length)
    stbd_fwd = float(s1.corridors[1].forward.arc_length)
    arc_diff_pct = (stbd_fwd - port_fwd) / port_fwd * 100.0

    # Verify all 28 stations coordinate metadata
    stations = load_deck_stations(root)["站位"]

    # SS3-SS6 x mu in {0.60, 0.40} x chi in {+45, -45} on r1/r2
    sea_states = load_sea_states(root)
    seeds_cfg = load_wave_test_seeds(root)["sea_states"]
    protocol = load_wave_protocol(root).dir
    nominal_mu = cfg.mu_values[0]
    grid_rows = []
    spatial_field_rows = []
    profiles_ss5 = {}
    spatial_flip_checks = []
    q_port_sym, qd_port_sym, qdd_port_sym = generalized_reference(
        np.array(cfg.s1_symmetric_poses[0]), 1.0, 0.0, 0.0, 0.0, s1.plant_config.geometry
    )
    q_stbd_sym, qd_stbd_sym, qdd_stbd_sym = generalized_reference(
        np.array(cfg.s1_symmetric_poses[1]), 1.0, 0.0, 0.0, 0.0, s1.plant_config.geometry
    )

    for ss in cfg.sea_states:
        for mu in cfg.mu_values:
            cfg_mu = build_m0_plant_config(root, mu=mu)
            for chi_deg in cfg.headings_deg:
                port_peaks, stbd_peaks = [], []
                port_q90s, stbd_q90s = [], []
                sym_port_rhos, sym_stbd_rhos = [], []
                sym_port_min_n, sym_stbd_min_n = [], []
                for rep in cfg.replicates:
                    wave = M_dir(sea_states[ss], int(seeds_cfg[str(ss)][rep]), np.deg2rad(chi_deg), protocol=protocol)
                    ev_p = _evaluate_corridor_nominal_rho(s1.corridors[0], cfg_mu, s1.frame, wave, t0=cfg.t0_s)
                    ev_s = _evaluate_corridor_nominal_rho(s1.corridors[1], cfg_mu, s1.frame, wave, t0=cfg.t0_s)
                    port_peaks.append(ev_p["peak_rho"])
                    stbd_peaks.append(ev_s["peak_rho"])
                    port_q90s.append(ev_p["q90_rho"])
                    stbd_q90s.append(ev_s["q90_rho"])
                    if ss == cfg.scan_sea_state and mu == nominal_mu and rep == cfg.scan_replicate:
                        profiles_ss5[chi_deg] = (ev_p, ev_s)
                    # Pure stationary spatial field evaluation at exact symmetric stations (64,64) vs (64,16)
                    deck_all = wave.sample_grid(cfg.history_dt)[1][:, 1:]
                    risk_env = AdhesionRiskEvaluator(cfg_mu, s1.frame, RiskMode.P_env, deck_all, dt=cfg.history_dt,
                                                     t_c=cfg.t0_s, quantile=cfg.risk_quantile)
                    rp = risk_env.evaluate(0.0, q_port_sym, qd_port_sym, qdd_port_sym, 0.0)
                    rs = risk_env.evaluate(0.0, q_stbd_sym, qd_stbd_sym, qdd_stbd_sym, 0.0)
                    sym_port_rhos.append(float(rp.rho_tilde))
                    sym_stbd_rhos.append(float(rs.rho_tilde))
                    sym_port_min_n.append(float(rp.min_wheel_load))
                    sym_stbd_min_n.append(float(rs.min_wheel_load))

                p_med = float(np.mean(port_peaks))
                s_med = float(np.mean(stbd_peaks))
                grid_rows.append({
                    "sea_state": ss,
                    "mu": mu,
                    "chi_deg": chi_deg,
                    "port_peak_rho": round(p_med, 4),
                    "starboard_peak_rho": round(s_med, 4),
                    "port_q90_rho": round(float(np.mean(port_q90s)), 4),
                    "starboard_q90_rho": round(float(np.mean(stbd_q90s)), 4),
                    "lower_risk_corridor": "starboard_corridor" if p_med > s_med else "port_corridor",
                })
                sp_rho = float(np.mean(sym_port_rhos))
                ss_rho = float(np.mean(sym_stbd_rhos))
                sp_n = float(np.mean(sym_port_min_n))
                ss_n = float(np.mean(sym_stbd_min_n))
                spatial_higher = "port_corridor" if sp_rho > ss_rho else "starboard_corridor"
                spatial_field_rows.append({
                    "sea_state": ss,
                    "mu": mu,
                    "chi_deg": chi_deg,
                    "port_station_rho_env": round(sp_rho, 4),
                    "starboard_station_rho_env": round(ss_rho, 4),
                    "port_station_min_N": round(sp_n, 1),
                    "starboard_station_min_N": round(ss_n, 1),
                    "higher_risk_side": spatial_higher,
                })
                if ss in cfg.v2_sea_states and mu == nominal_mu:
                    expected_high = "port_corridor" if chi_deg > 0 else "starboard_corridor"
                    spatial_flip_checks.append(spatial_higher == expected_high)

    # w_D scan on SS5 r2 chi=+45 / -45 using P_env HomotopySTDPPlanner
    wd_scan = []
    scan_seed = int(seeds_cfg[str(cfg.scan_sea_state)][cfg.scan_replicate])
    scan_sea = sea_states[cfg.scan_sea_state]
    count = max(1, round(cfg.history_window_s / cfg.history_dt))
    hist_t = cfg.t0_s - cfg.history_dt * np.arange(count - 1, -1, -1)
    risk_pos, risk_neg = (
        AdhesionRiskEvaluator(
            s1.plant_config, s1.frame, RiskMode.P_env,
            M_dir(scan_sea, scan_seed, np.deg2rad(chi), protocol=protocol).sample_at(hist_t),
            dt=cfg.history_dt, t_c=cfg.t0_s, quantile=cfg.risk_quantile,
        )
        for chi in s1.wave_headings_deg
    )
    for w_d in cfg.scan_weights:
        scan_planner_cfg = build_planner_config(root, w_D=w_d, corridor_step_m=cfg.scan_corridor_step_m)
        planner_wd = HomotopySTDPPlanner(
            s1.scene, s1.plant_config, s1.footprints, scan_planner_cfg, sdf=s1.sdf,
        )
        res_pos = planner_wd.plan(s1.corridors, risk_pos, t0=cfg.t0_s)
        res_neg = planner_wd.plan(s1.corridors, risk_neg, t0=cfg.t0_s)
        wd_scan.append({
            "w_D": float(w_d),
            "chi_pos45_corridor": res_pos.corridor_id,
            "chi_neg45_corridor": res_neg.corridor_id,
            "chi_pos45_peak_rho_tilde": round(float(res_pos.peak_rho_tilde), 4) if res_pos.success else None,
            "chi_neg45_peak_rho_tilde": round(float(res_neg.peak_rho_tilde), 4) if res_neg.success else None,
            "flipped": bool(res_pos.success and res_neg.success and res_pos.corridor_id != res_neg.corridor_id),
        })

    report = {
        "v1_kinematics": v1_rep,
        "v2_yaw_dynamics": v2_rep,
        "m0_static_loads": m0_rep,
        "deck_stations_count": len(stations),
        "s1_geometry": {
            "port_feasible": bool(chk_port.feasible),
            "starboard_feasible": bool(chk_stbd.feasible),
            "port_fwd_arc_m": round(port_fwd, 3),
            "port_total_arc_m": round(float(s1.corridors[0].arc_length_m), 3),
            "starboard_fwd_arc_m": round(stbd_fwd, 3),
            "starboard_total_arc_m": round(float(s1.corridors[1].arc_length_m), 3),
            "forward_arc_diff_pct": round(arc_diff_pct, 3),
            "min_solid_clearance_m": round(float(min(chk_port.solid_clearance, chk_stbd.solid_clearance)), 3),
            "min_deck_edge_margin_m": round(float(min(chk_port.deck_clearance, chk_stbd.deck_clearance)), 3),
        },
        "s2_geometry": {
            "feasible": bool(chk_s2.feasible),
            "min_solid_clearance_m": round(float(chk_s2.solid_clearance), 3),
            "min_deck_edge_margin_m": round(float(chk_s2.deck_clearance), 3),
        },
        "s3_geometry": {
            "feasible": bool(chk_s3.feasible),
            "fwd_arc_m": round(float(s3.corridors[0].forward.arc_length), 3),
            "total_arc_m": round(float(s3.corridors[0].arc_length_m), 3),
            "min_solid_clearance_m": round(float(chk_s3.solid_clearance), 3),
            "min_deck_edge_margin_m": round(float(chk_s3.deck_clearance), 3),
        },
        "corridor_flip_verified": bool(all(spatial_flip_checks) and len(spatial_flip_checks) > 0),
        "spatial_field_flip_grid": spatial_field_rows,
        "pilot_grid": grid_rows,
        "w_D_scan_r2_ss5": wd_scan,
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "pilot_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _save_pilot_figure(out_dir / "pilot_rho_maps.png", grid_rows, profiles_ss5, lang=lang, config=cfg)

    return report


def _save_pilot_figure(path: Path, grid_rows: list[dict], profiles_ss5: dict, *, lang: str = "zh",
                       config: PilotConfig | None = None) -> None:
    cfg = build_pilot_config() if config is None else config
    fonts = ["Microsoft YaHei", "SimHei", "DejaVu Sans"] if lang == "zh" else ["DejaVu Sans"]
    with mpl.rc_context({"axes.unicode_minus": False, "font.sans-serif": fonts}):
        fig = Figure(figsize=cfg.figsize, dpi=cfg.dpi)
        FigureCanvasAgg(fig)
        columns = max(len(cfg.mu_values), len(cfg.headings_deg))
        axes = fig.subplots(2, columns, squeeze=False)

        sea_levels = cfg.sea_states
        for col_idx, mu in enumerate(cfg.mu_values):
            ax = axes[0, col_idx]
            styles = (("o-", "#D62728", "s--", "#1F77B4"), ("^:", "#FF7F0E", "v-.", "#2CA02C"))
            for i, heading in enumerate(cfg.headings_deg):
                rows = {row["sea_state"]: row for row in grid_rows
                        if row["mu"] == mu and row["chi_deg"] == heading}
                port_style, port_color, stbd_style, stbd_color = styles[i % len(styles)]
                for side, style, color, label in (
                    ("port", port_style, port_color, "Port" if lang == "en" else "左舷通道"),
                    ("starboard", stbd_style, stbd_color, "Stbd" if lang == "en" else "右舷通道"),
                ):
                    values = [rows[ss][f"{side}_peak_rho"] if ss in rows else np.nan for ss in sea_levels]
                    ax.plot(sea_levels, values, style, color=color, label=f"{label} (χ={heading:+g}°)")
            ax.axhline(cfg.rho_plan_max, color="gray", ls="--", lw=0.9)
            ax.axhline(1.0, color="black", ls=":", lw=0.9)
            ax.set_xticks(sea_levels)
            ax.set_title(f"μ = {mu:.2f}")
            ax.set_xlabel("Sea State" if lang == "en" else "海况等级")
            ax.set_ylabel("Peak single-wheel ρ" if lang == "en" else "峰值单轮附着利用率 ρ")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6.5, frameon=False)

        for col_idx, chi_deg in enumerate(cfg.headings_deg):
            ax = axes[1, col_idx]
            if chi_deg in profiles_ss5:
                ev_p, ev_s = profiles_ss5[chi_deg]
                sc1 = ax.scatter(ev_p["x_M"], ev_p["y_M"], c=ev_p["rho_profile"], s=10, cmap="inferno", vmin=0.0, vmax=cfg.rho_plan_max)
                ax.scatter(ev_s["x_M"], ev_s["y_M"], c=ev_s["rho_profile"], s=10, cmap="inferno", vmin=0.0, vmax=cfg.rho_plan_max)
                fig.colorbar(sc1, ax=ax, shrink=0.85, label="ρ")
            ax.set_title(f"SS{cfg.scan_sea_state}, μ={cfg.mu_values[0]:.2f}, χ={chi_deg:+.0f}°")
            ax.set_xlabel("Deck x (m)" if lang == "en" else "甲板 x (m)")
            ax.set_ylabel("Deck y (m)" if lang == "en" else "甲板 y (m)")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.25)

        for row, size in zip(axes, (len(cfg.mu_values), len(cfg.headings_deg))):
            for ax in row[size:]:
                ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(path, dpi=cfg.dpi)
