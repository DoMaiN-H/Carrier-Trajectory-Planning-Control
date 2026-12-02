"""Calibration-set (r2) w_D threshold scan for S1 dual-corridor and S2 ckpt3 waiting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from cts_sim.config import ROOT, load_sea_states, load_wave_protocol, load_wave_test_seeds
from cts_sim.environment.wave_deck import M_dir
from cts_sim.planning.planner import HomotopySTDPPlanner, ThreeCheckpointReplanner
from cts_sim.planning.risk_field import AdhesionRiskEvaluator, RiskMode
from cts_sim.experiments import fit_deck_predictor_9d
from cts_sim.scenario_binding import (
    build_m0_plant_config,
    build_planner_config,
    build_scenario_bundle,
    build_predictor_config,
    load_frozen_params,
    load_frozen_scenes,
)


def _fmt(v: float | None, spec: str = ".4f") -> str:
    return "FAIL" if v is None else format(v, spec)


def main() -> None:
    params = load_frozen_params(ROOT)
    contact = params["vehicle_sets"]["M0"]["tire_and_contact"]
    defaults = params["experiment_presets"]["r2_scan"]
    seeds_doc = load_wave_test_seeds(ROOT)
    scenes = load_frozen_scenes(ROOT)["scenes"]
    protocol = load_wave_protocol(ROOT).dir
    pred_cfg = build_predictor_config(ROOT)
    default_headings = scenes["S1"]["wave_heading_pair_deg"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "r2_wD_scan")
    parser.add_argument("--sea-states", type=int, nargs="+", default=defaults["sea_states"])
    parser.add_argument("--mu-values", type=float, nargs="+",
                        default=(contact["mu_nominal"], contact["mu_wet_sensitivity"][0]))
    parser.add_argument("--w-d-grid", type=float, nargs="+", default=defaults["w_D_grid"])
    parser.add_argument("--t0", type=float, default=seeds_doc["split_policy"]["departure_t0_statistical_r3_r22_s"])
    parser.add_argument("--sdf-resolution", type=float, default=params["stage2_nlp"]["default_sdf_resolution_m"])
    parser.add_argument("--fast", action="store_true", help="Use compact predictor calibration grids.")
    parser.add_argument("--headings", type=float, nargs="+", help="Encounter angles in degrees for both scenes.")
    args = parser.parse_args()

    sea_states = load_sea_states(ROOT)
    seeds = seeds_doc["sea_states"]
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_rows, s2_rows = [], []
    s1_headings = default_headings if args.headings is None else args.headings
    s2_headings = (scenes["S2"].get("wave_heading_deg", protocol.chi_primary_deg),) if args.headings is None else args.headings
    headings = tuple(dict.fromkeys((*s1_headings, *s2_headings)))
    history_count = max(1, round(pred_cfg.history_window_s / pred_cfg.dt_sample_s))
    history_times = args.t0 - pred_cfg.dt_sample_s * np.arange(history_count - 1, -1, -1)
    risk_options = dict(dt=pred_cfg.dt_sample_s, quantile=pred_cfg.causal_envelope_quantile)
    replan_options = dict(window_s=pred_cfg.history_window_s, **risk_options)
    p_cfg_base = build_planner_config(ROOT)

    for ss in args.sea_states:
        sea = sea_states[ss]
        seed = int(seeds[str(ss)][pred_cfg.val_replicate])
        predictors = {chi: fit_deck_predictor_9d(ss, chi, fast=args.fast, root=ROOT) for chi in headings}
        motions = {chi: M_dir(sea, seed, np.deg2rad(chi), protocol=protocol) for chi in headings}
        histories = {chi: motions[chi].sample_at(history_times) for chi in s1_headings}
        for mu in args.mu_values:
            plant = build_m0_plant_config(ROOT, mu=mu)
            b_s1 = build_scenario_bundle("S1", ROOT, sdf_resolution=args.sdf_resolution, build_sdf=True, plant_config=plant)
            b_s2 = build_scenario_bundle("S2", ROOT, sdf_resolution=args.sdf_resolution, build_sdf=True, plant_config=plant)
            port_c, stbd_c = b_s1.corridors

            # Part 1: S1 decomposed cost + corridor selection
            for mode_name in ("P_env", "P1"):
                per_chi = {}
                for chi_deg in s1_headings:
                    pred, horizon = predictors[chi_deg]
                    risk = AdhesionRiskEvaluator(
                        plant, b_s1.frame, RiskMode(mode_name), histories[chi_deg],
                        pred if mode_name == "P1" else None, horizon, t_c=args.t0, **risk_options,
                    )
                    planner = HomotopySTDPPlanner(b_s1.scene, plant, b_s1.footprints, p_cfg_base, sdf=b_s1.sdf)
                    rp = planner.plan((port_c,), risk, t0=args.t0, x_gate=b_s1.x_gate)
                    rs = planner.plan((stbd_c,), risk, t0=args.t0, x_gate=b_s1.x_gate)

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

                primary, reversal = default_headings
                pos = per_chi.get(primary)
                w_star = None
                if pos and pos["port_ok"] and pos["stbd_ok"]:
                    dr = pos["port_risk"] - pos["stbd_risk"]
                    db = pos["stbd_base"] - pos["port_base"]
                    if dr > 1e-12:
                        w_star = db / dr
                row = {"ss": ss, "mu": mu, "mode": mode_name, "w_star": w_star,
                       "chi_pos45": pos, "chi_neg45": per_chi.get(reversal)}
                if args.headings is not None:
                    row["by_heading"] = per_chi
                s1_rows.append(row)
                for chi, result in per_chi.items():
                    print(f"[S1] SS{ss} mu={mu:.2f} {mode_name:5s} chi={chi:+g} | "
                          f"risk(P/S)={_fmt(result['port_risk'], '.5f')}/{_fmt(result['stbd_risk'], '.5f')} | "
                          f"w*={w_star}", flush=True)

            for wd in args.w_d_grid:
                cfg = build_planner_config(ROOT, w_D=wd)
                planner = HomotopySTDPPlanner(b_s2.scene, plant, b_s2.footprints, cfg, sdf=b_s2.sdf)
                for chi in s2_headings:
                    pred, horizon = predictors[chi]
                    motion = motions[chi]
                    results = {}
                    for mode, model in ((RiskMode.P_env, None), (RiskMode.P1, pred)):
                        results[mode] = ThreeCheckpointReplanner(
                            planner, b_s2.frame, mode, model, horizon, **replan_options,
                        ).plan(b_s2.corridors, motion, x_gate=b_s2.x_gate, t0=args.t0)
                    res_env, res_p1 = results[RiskMode.P_env], results[RiskMode.P1]
                    row = {
                        "ss": ss, "mu": mu, "w_D": wd,
                        "P_env_ok": res_env.success, "P_env_wait_s": res_env.wait_time_switch_s,
                        "P_env_time_s": res_env.total_time_s, "P_env_crit_rho": res_env.peak_rho_crit_window,
                        "P1_ok": res_p1.success, "P1_wait_s": res_p1.wait_time_switch_s,
                        "P1_time_s": res_p1.total_time_s, "P1_crit_rho": res_p1.peak_rho_crit_window,
                        "P1_peak_rho": res_p1.peak_rho_tilde,
                    }
                    if args.headings is not None:
                        row["chi_deg"] = chi
                    s2_rows.append(row)
                    print(f"[S2] SS{ss} mu={mu:.2f} w_D={wd:4.1f} chi={chi:+g} | "
                          f"P_env wait={_fmt(res_env.wait_time_switch_s, '.1f')} s | "
                          f"P1 wait={_fmt(res_p1.wait_time_switch_s, '.1f')} s", flush=True)

    out_path = out_dir / "r2_wD_scan.json"
    out_path.write_text(json.dumps({"S1": s1_rows, "S2": s2_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
