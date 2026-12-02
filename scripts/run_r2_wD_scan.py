"""Calibration-set (r2) w_D threshold scan for S1 dual-corridor and S2 ckpt3 waiting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from cts_sim.config import ROOT, load_sea_states, load_wave_test_seeds
from cts_sim.environment.wave_deck import M_dir
from cts_sim.planning.planner import HomotopySTDPPlanner, ThreeCheckpointReplanner
from cts_sim.planning.risk_field import AdhesionRiskEvaluator, RiskMode
from cts_sim.prediction.predictors import DirectVARPredictor
from cts_sim.scenario_binding import (
    build_m0_plant_config,
    build_planner_config,
    build_scenario_bundle,
)


def _fmt(v: float | None, spec: str = ".4f") -> str:
    return "FAIL" if v is None else format(v, spec)


def main() -> None:
    sea_states = load_sea_states(ROOT)
    seeds = load_wave_test_seeds(ROOT)["sea_states"]
    out_dir = ROOT / "results" / "r2_wD_scan"
    out_dir.mkdir(parents=True, exist_ok=True)

    w_grid = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
    s1_rows = []
    s2_rows = []

    for ss in (4, 5, 6):
        sea = sea_states[ss]
        seed_r1 = int(seeds[str(ss)]["r1"])
        seed_r2 = int(seeds[str(ss)]["r2"])
        t_train = np.arange(0.0, 900.0, 0.25)
        pred_pos = DirectVARPredictor(p=24, alpha=0.01, max_horizon=32).fit(
            M_dir(sea, seed_r1, np.deg2rad(45.0)).sample_at(t_train)
        )
        pred_neg = DirectVARPredictor(p=24, alpha=0.01, max_horizon=32).fit(
            M_dir(sea, seed_r1, np.deg2rad(-45.0)).sample_at(t_train)
        )

        for mu in (0.60, 0.40):
            plant = build_m0_plant_config(ROOT, mu=mu)
            b_s1 = build_scenario_bundle("S1", ROOT, sdf_resolution=0.25, build_sdf=True, plant_config=plant)
            b_s2 = build_scenario_bundle("S2", ROOT, sdf_resolution=0.25, build_sdf=True, plant_config=plant)
            port_c, stbd_c = b_s1.corridors
            p_cfg_base = build_planner_config(ROOT, w_D=1.0)

            # Part 1: S1 decomposed cost + corridor selection
            for mode_name in ("P_env", "P1"):
                per_chi = {}
                for chi_deg, pred in ((45.0, pred_pos), (-45.0, pred_neg)):
                    motion = M_dir(sea, seed_r2, np.deg2rad(chi_deg))
                    hist = motion.sample_at(120.0 - 0.25 * np.arange(479, -1, -1))
                    risk = AdhesionRiskEvaluator(
                        plant, b_s1.frame, RiskMode(mode_name), hist,
                        pred if mode_name == "P1" else None, 7.75,
                    )
                    planner = HomotopySTDPPlanner(b_s1.scene, plant, b_s1.footprints, p_cfg_base, sdf=b_s1.sdf)
                    rp = planner.plan((port_c,), risk, t0=120.0, x_gate=b_s1.x_gate)
                    rs = planner.plan((stbd_c,), risk, t0=120.0, x_gate=b_s1.x_gate)

                    def decomp(r):
                        if not r.success or r.cost is None:
                            return None, None, None
                        base = p_cfg_base.w_L * r.cost.length + p_cfg_base.w_T * r.cost.time + p_cfg_base.w_G * r.cost.gear
                        return float(base), float(r.cost.risk), float(r.peak_rho_tilde)

                    bp, rp_risk, pp_rho = decomp(rp)
                    bs, rs_risk, ps_rho = decomp(rs)
                    per_chi[chi_deg] = {
                        "port_ok": rp.success, "stbd_ok": rs.success,
                        "port_fail": rp.failure_reason, "stbd_fail": rs.failure_reason,
                        "port_base": bp, "port_risk": rp_risk, "port_peak_rho": pp_rho,
                        "stbd_base": bs, "stbd_risk": rs_risk, "stbd_peak_rho": ps_rho,
                    }

                p45, m45 = per_chi[45.0], per_chi[-45.0]
                w_star = None
                if p45["port_ok"] and p45["stbd_ok"]:
                    dr = p45["port_risk"] - p45["stbd_risk"]
                    db = p45["stbd_base"] - p45["port_base"]
                    if dr > 1e-12:
                        w_star = db / dr

                s1_rows.append({"ss": ss, "mu": mu, "mode": mode_name, "chi_pos45": p45, "chi_neg45": m45, "w_star": w_star})
                print(
                    f"[S1] SS{ss} mu={mu:.2f} {mode_name:5s} | "
                    f"+45 risk(P/S)={_fmt(p45['port_risk'], '.5f')}/{_fmt(p45['stbd_risk'], '.5f')} "
                    f"peak(P/S)={_fmt(p45['port_peak_rho'])}/{_fmt(p45['stbd_peak_rho'])} | "
                    f"-45 risk(P/S)={_fmt(m45['port_risk'], '.5f')}/{_fmt(m45['stbd_risk'], '.5f')} "
                    f"peak(P/S)={_fmt(m45['port_peak_rho'])}/{_fmt(m45['stbd_peak_rho'])} | w*={w_star}",
                    flush=True,
                )

            # Part 2: S2 ckpt3 waiting & speed modulation across w_D grid (P1 vs P_env)
            motion_s2 = M_dir(sea, seed_r2, np.deg2rad(45.0))
            for wd in w_grid:
                cfg = build_planner_config(ROOT, w_D=wd)
                planner = HomotopySTDPPlanner(b_s2.scene, plant, b_s2.footprints, cfg, sdf=b_s2.sdf)
                res_env = ThreeCheckpointReplanner(planner, b_s2.frame, RiskMode.P_env, None, 7.75).plan(
                    b_s2.corridors, motion_s2, x_gate=b_s2.x_gate, t0=120.0
                )
                res_p1 = ThreeCheckpointReplanner(planner, b_s2.frame, RiskMode.P1, pred_pos, 7.75).plan(
                    b_s2.corridors, motion_s2, x_gate=b_s2.x_gate, t0=120.0
                )
                s2_rows.append({
                    "ss": ss, "mu": mu, "w_D": wd,
                    "P_env_ok": res_env.success, "P_env_wait_s": res_env.wait_time_switch_s,
                    "P_env_time_s": res_env.total_time_s, "P_env_crit_rho": res_env.peak_rho_crit_window,
                    "P1_ok": res_p1.success, "P1_wait_s": res_p1.wait_time_switch_s,
                    "P1_time_s": res_p1.total_time_s, "P1_crit_rho": res_p1.peak_rho_crit_window,
                    "P1_peak_rho": res_p1.peak_rho_tilde,
                })
                if res_p1.wait_time_switch_s > 0 or wd in (1.0, 5.0, 10.0, 20.0, 50.0):
                    print(
                        f"[S2] SS{ss} mu={mu:.2f} w_D={wd:4.1f} | "
                        f"P_env: ok={res_env.success} wait={res_env.wait_time_switch_s:.1f}s T={res_env.total_time_s:.1f}s crit={res_env.peak_rho_crit_window:.4f} | "
                        f"P1: ok={res_p1.success} wait={res_p1.wait_time_switch_s:.1f}s T={res_p1.total_time_s:.1f}s crit={res_p1.peak_rho_crit_window:.4f}",
                        flush=True,
                    )

    out_path = out_dir / "r2_wD_scan.json"
    out_path.write_text(json.dumps({"S1": s1_rows, "S2": s2_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
