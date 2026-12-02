"""Section 9.1 Step 0 Pilot gate, V1/V2/M0 benchmark verification, and w_D scan."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

if mpl.rcParams._get_backend_or_none() is None:
    mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from ..config import ROOT, load_sea_states, load_wave_test_seeds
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


def verify_v2_yaw_dynamics(root: Path = ROOT) -> dict:
    """Verify V2 yaw-dynamics benchmark across Sea States 4-6 (Qi et al. 2020/2024)."""
    v2_cfg = build_v2_plant_config(root)
    frame = SurfaceFrame(map_origin=(0.0, 0.0, -20.0))
    plant = Plant(v2_cfg, frame)
    sea_states = load_sea_states(root)
    seeds = load_wave_test_seeds(root)["sea_states"]

    max_beta_deg = {}
    max_lat_drift_m = {}
    for ss in (4, 5, 6):
        wave = M_dir(sea_states[ss], int(seeds[str(ss)]["r1"]), np.deg2rad(45.0))
        q0, qd0 = independent_to_generalized(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), v2_cfg.geometry)
        state = PlantState(q0, qd0, t=120.0, steer=0.0)
        betas = []
        ys = []
        for step in range(400):  # 4.0 s moving-deck response check
            d = wave.evaluate(state.t)
            state, _ = plant.step(state, 0.0, 0.0, d, hold=False, dt=0.01)
            betas.append(abs(float(np.rad2deg(state.q[2] - state.q[5]))))
            ys.append(abs(float(state.q[4])))
        max_beta_deg[f"SS{ss}"] = round(max(betas), 4)
        max_lat_drift_m[f"SS{ss}"] = round(max(ys), 4)

    # Verify monotonicity: stronger sea state induces stronger lateral yaw/drift excitation
    monotone = max_lat_drift_m["SS6"] > max_lat_drift_m["SS4"] > 0.0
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


def run_step0_pilot(output_dir: Path | None = None, *, lang: str = "zh", root: Path = ROOT) -> dict:
    """Run Section 9.1 Step 0 Pilot gate across S1/S2/S3, SS3-SS6 x mu x chi, and w_D scan."""
    v1_rep = verify_v1_kinematics(root)
    v2_rep = verify_v2_yaw_dynamics(root)
    m0_rep = verify_m0_static_loads(root)

    s1 = build_scenario_bundle("S1", root, sdf_resolution=0.5, build_sdf=True)
    s2 = build_scenario_bundle("S2", root, sdf_resolution=0.5, build_sdf=False)
    s3 = build_scenario_bundle("S3", root, sdf_resolution=0.5, build_sdf=False)
    p_cfg = build_planner_config(root)

    # Audit S1, S2, S3 geometry
    def _audit_corridor(bundle, corridor):
        poses = np.vstack([
            corridor.forward.evaluate(np.linspace(0.0, corridor.forward.length, 240))[0],
            corridor.reverse.evaluate(np.linspace(0.0, corridor.reverse.length, 80))[0],
        ])
        chk, _ = bundle.footprints._check_path(bundle.scene, None, poses, p_cfg, bundle.plant_config, exact=True)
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
    grid_rows = []
    spatial_field_rows = []
    profiles_ss5 = {}
    spatial_flip_checks = []
    q_port_sym, qd_port_sym, qdd_port_sym = generalized_reference(
        np.array([64.0, 64.0, np.pi, 0.0]), 1.0, 0.0, 0.0, 0.0, s1.plant_config.geometry
    )
    q_stbd_sym, qd_stbd_sym, qdd_stbd_sym = generalized_reference(
        np.array([64.0, 16.0, np.pi, 0.0]), 1.0, 0.0, 0.0, 0.0, s1.plant_config.geometry
    )

    for ss in (3, 4, 5, 6):
        for mu in (0.60, 0.40):
            cfg_mu = build_m0_plant_config(root, mu=mu)
            for chi_deg in (45.0, -45.0):
                port_peaks, stbd_peaks = [], []
                port_q90s, stbd_q90s = [], []
                sym_port_rhos, sym_stbd_rhos = [], []
                sym_port_min_n, sym_stbd_min_n = [], []
                for rep in ("r1", "r2"):
                    wave = M_dir(sea_states[ss], int(seeds_cfg[str(ss)][rep]), np.deg2rad(chi_deg))
                    ev_p = _evaluate_corridor_nominal_rho(s1.corridors[0], cfg_mu, s1.frame, wave, t0=120.0)
                    ev_s = _evaluate_corridor_nominal_rho(s1.corridors[1], cfg_mu, s1.frame, wave, t0=120.0)
                    port_peaks.append(ev_p["peak_rho"])
                    stbd_peaks.append(ev_s["peak_rho"])
                    port_q90s.append(ev_p["q90_rho"])
                    stbd_q90s.append(ev_s["q90_rho"])
                    if ss == 5 and mu == 0.60 and rep == "r2":
                        profiles_ss5[chi_deg] = (ev_p, ev_s)
                    # Pure stationary spatial field evaluation at exact symmetric stations (64,64) vs (64,16)
                    deck_all = wave.sample_grid(0.25)[1][:, 1:]
                    risk_env = AdhesionRiskEvaluator(cfg_mu, s1.frame, RiskMode.P_env, deck_all, t_c=120.0)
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
                if ss >= 4 and mu == 0.60:
                    expected_high = "port_corridor" if chi_deg > 0 else "starboard_corridor"
                    spatial_flip_checks.append(spatial_higher == expected_high)

    # w_D scan on SS5 r2 chi=+45 / -45 using P_env HomotopySTDPPlanner
    wd_scan = []
    wave_r2_pos = M_dir(sea_states[5], int(seeds_cfg["5"]["r2"]), np.deg2rad(45.0))
    wave_r2_neg = M_dir(sea_states[5], int(seeds_cfg["5"]["r2"]), np.deg2rad(-45.0))
    hist_t = 120.0 - 0.25 * np.arange(480)[::-1]
    hist_pos = wave_r2_pos.sample_at(hist_t)
    hist_neg = wave_r2_neg.sample_at(hist_t)
    risk_pos = AdhesionRiskEvaluator(s1.plant_config, s1.frame, RiskMode.P_env, hist_pos, H_d=0.0, t_c=120.0)
    risk_neg = AdhesionRiskEvaluator(s1.plant_config, s1.frame, RiskMode.P_env, hist_neg, H_d=0.0, t_c=120.0)
    for w_d in load_frozen_params(root)["planner_hybrid_astar"]["cost"]["w_D_candidates"]:
        planner_wd = HomotopySTDPPlanner(
            s1.scene, s1.plant_config, s1.footprints, build_planner_config(root, w_D=float(w_d), corridor_step_m=12.0), sdf=s1.sdf
        )
        res_pos = planner_wd.plan(s1.corridors, risk_pos, t0=120.0)
        res_neg = planner_wd.plan(s1.corridors, risk_neg, t0=120.0)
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
        _save_pilot_figure(out_dir / "pilot_rho_maps.png", grid_rows, profiles_ss5, lang=lang)

    return report


def _save_pilot_figure(path: Path, grid_rows: list[dict], profiles_ss5: dict, *, lang: str = "zh") -> None:
    mpl.rcParams["axes.unicode_minus"] = False
    if lang == "zh":
        mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        mpl.rcParams["font.sans-serif"] = ["DejaVu Sans"]

    fig = Figure(figsize=(7.09, 5.2), dpi=300)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    sea_levels = [3, 4, 5, 6]
    for col_idx, mu in enumerate((0.60, 0.40)):
        ax = axes[0, col_idx]
        p_pos = [r["port_peak_rho"] for r in grid_rows if r["mu"] == mu and r["chi_deg"] == 45.0]
        s_pos = [r["starboard_peak_rho"] for r in grid_rows if r["mu"] == mu and r["chi_deg"] == 45.0]
        p_neg = [r["port_peak_rho"] for r in grid_rows if r["mu"] == mu and r["chi_deg"] == -45.0]
        s_neg = [r["starboard_peak_rho"] for r in grid_rows if r["mu"] == mu and r["chi_deg"] == -45.0]
        ax.plot(sea_levels, p_pos, "o-", color="#D62728", label="Port (χ=+45°)" if lang == "en" else "左舷通道 (χ=+45°)")
        ax.plot(sea_levels, s_pos, "s--", color="#1F77B4", label="Stbd (χ=+45°)" if lang == "en" else "右舷通道 (χ=+45°)")
        ax.plot(sea_levels, p_neg, "^:", color="#FF7F0E", label="Port (χ=-45°)" if lang == "en" else "左舷通道 (χ=-45°)")
        ax.plot(sea_levels, s_neg, "v-.", color="#2CA02C", label="Stbd (χ=-45°)" if lang == "en" else "右舷通道 (χ=-45°)")
        ax.axhline(0.85, color="gray", ls="--", lw=0.9)
        ax.axhline(1.0, color="black", ls=":", lw=0.9)
        ax.set_xticks(sea_levels)
        ax.set_title(f"μ = {mu:.2f}")
        ax.set_xlabel("Sea State" if lang == "en" else "海况等级")
        ax.set_ylabel("Peak single-wheel ρ" if lang == "en" else "峰值单轮附着利用率 ρ")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6.5, frameon=False)

    for col_idx, chi_deg in enumerate((45.0, -45.0)):
        ax = axes[1, col_idx]
        if chi_deg in profiles_ss5:
            ev_p, ev_s = profiles_ss5[chi_deg]
            sc1 = ax.scatter(ev_p["x_M"], ev_p["y_M"], c=ev_p["rho_profile"], s=10, cmap="inferno", vmin=0.0, vmax=0.85)
            ax.scatter(ev_s["x_M"], ev_s["y_M"], c=ev_s["rho_profile"], s=10, cmap="inferno", vmin=0.0, vmax=0.85)
            fig.colorbar(sc1, ax=ax, shrink=0.85, label="ρ")
        ax.set_title(f"SS5, μ=0.60, χ={chi_deg:+.0f}°")
        ax.set_xlabel("Deck x (m)" if lang == "en" else "甲板 x (m)")
        ax.set_ylabel("Deck y (m)" if lang == "en" else "甲板 y (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=300)
