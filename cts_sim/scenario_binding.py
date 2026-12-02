"""Frozen vehicle parameters and benchmark and full-deck scenario bindings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from .config import ROOT, Articulation, Body, PlantConfig, load_json
from .control.baselines import CKinConfig
from .control.nmpc import NMPCConfig
from .dynamics.tire_load import static_normal_loads
from .environment.frames import SurfaceFrame
from .environment.geometry import Disc, Scene, place_polygon
from .experiments.plotting import StationOverlay
from .experiments.runner import ScenarioBundle
from .planning.planner import CorridorPath, PlannerConfig, VehicleFootprints, build_smooth_corridor_path
from .planning.stage2_nlp import Stage2Config


PRIMARY_REAL_DECK_SCENES = ("M1_T03_P07", "M2_P07_T04", "M3_P05_S03", "M4_P15_P13")
BENCHMARK_SCENES = ("S1", "S2")

_SCENE_TITLES = {
    "S1": ("双通道浪向反转基准", "Dual-Corridor Heading-Reversal Benchmark"),
    "S2": ("定线调速与等待基准", "Fixed-Route Speed and Waiting Benchmark"),
    "S3": ("T03→P07 全甲板调运展示", "T03→P07 Full-Deck Demonstration"),
    "M1_T03_P07": ("T03→P07 跨甲板双通道归位", "T03→P07 Dual-Corridor Return"),
    "M2_P07_T04": ("P07→T04 紧急出动布列", "P07→T04 Launch Positioning"),
    "M3_P05_S03": ("P05→S03 进保障位转运", "P05→S03 Support Transfer"),
    "M4_P15_P13": ("P15→P13 停机位斜向调位", "P15→P13 Parking Reallocation"),
}


def format_scene_title(scene_id: str, *, lang: str = "zh") -> str:
    titles = _SCENE_TITLES.get(scene_id)
    return f"{scene_id} ({titles[lang != 'zh']})" if titles else scene_id


# Pre-verified C1 steering knot tables (travel_m, steer_rad) achieving <0.04 m goal error
# and exact Shapely solid/deck clearance > 1.7 m on M0 geometry.
_S1_PORT_FORWARD_KNOTS = (
    (0.0, 0.0),
    (10.089651, -0.052411),
    (23.542418, -0.115647),
    (36.995286, 0.143321),
    (50.448054, 0.017628),
    (94.169674, 0.0),
    (109.304150, 0.122034),
    (124.438526, 0.0470026),
    (139.573002, -0.18352969),
    (154.707378, 0.0101996),
    (168.160246, 0.0),
)
_S1_PORT_REV_DIST = 48.995

_S1_STARBOARD_FORWARD_KNOTS = (
    (0.0, 0.0),
    (10.693793, 0.13103),
    (24.952151, 0.141633),
    (39.210510, -0.195957),
    (53.468868, -0.051605),
    (99.808508, 0.0),
    (115.849198, -0.06668386),
    (131.889888, -0.10464493),
    (147.930479, 0.19028536),
    (163.971170, -0.00877009),
    (178.229528, 0.0),
)
_S1_STARBOARD_REV_DIST = 48.9945

_S3_T03_P07_FORWARD_KNOTS = (
    (0.0, 0.0),
    (6.084684, 0.0),
    (16.225823, 0.11170328),
    (42.592785, 0.14500056),
    (68.959747, 0.11170328),
    (79.100887, 0.0),
    (166.314684, 0.0),
    (180.512279, 0.24596973),
    (198.766330, -0.25012137),
    (217.020381, 0.0),
    (227.161520, 4.696e-05),
    (237.302660, 0.03781108),
    (249.472027, 0.439967),
    (259.613166, -0.08306013),
    (267.726077, 0.0),
)
_S3_T03_P07_REV_DIST = 33.03861


# Full-deck additions store tractor travel distance (m) and PCHIP steering (rad).
# Each reverse leg has zero steering from the aligned forward cusp.
# Starboard S04–S08 straight exit/reverse legs stay within 12.0 m (cusp y <= 22.0 m)
# to clear the P10–P12 diagonal row. T01 (x = 102.5 m) straight alignment stays within 12.0 m.
_M1_STARBOARD_SOUTH_FORWARD_KNOTS = (
    (0.00000000, 0.0000000000),
    (7.90907875, 0.0019009824),
    (15.81815750, -0.0541820703),
    (23.72723625, -0.3425521465),
    (31.63631500, 0.3142433353),
    (39.54539375, 0.3840181222),
    (47.45447250, 0.3059130251),
    (55.36355125, 0.3016869863),
    (63.27263000, 0.3020636918),
    (71.18170875, -0.2609282798),
    (79.09078750, 0.0367450190),
    (86.99986625, 0.0000000000),
    (195.99986625, 0.0000000000),
    (201.49978471, -0.3020120024),
    (206.99970316, -0.1759978265),
    (212.49962162, -0.0054254898),
    (217.99954007, 0.1744749247),
    (223.49945852, 0.1815712898),
    (228.99937698, 0.0745606216),
    (234.49929543, -0.0462788901),
    (239.99921389, 0.0000000000),
    (243.95446438, 0.0184596610),
    (249.22813170, 0.3422395228),
    (254.83140322, 0.4298734710),
    (259.44586213, 0.1465329865),
    (263.73071683, 0.0432419768),
    (268.67477994, -0.1017376533),
    (272.95963463, 0.0000000000),
)
_M1_STARBOARD_SOUTH_REV_DIST = 32.0

_M2_P07_T04_FORWARD_KNOTS = (
    (0.00000000, 0.0000000000),
    (5.33271785, 0.3758794872),
    (10.66543571, 0.0483247866),
    (15.99815356, 0.1469835817),
    (21.33087142, 0.1566800640),
    (26.66358927, -0.0782018211),
    (31.99630713, 0.0686993713),
    (37.32902498, -0.0232415140),
    (42.66174284, 0.0000000000),
    (48.78283901, 0.1031001370),
    (54.90393517, 0.2305452260),
    (61.02503134, 0.0073835128),
    (67.14612751, -0.2534583726),
    (73.26722367, -0.1810806320),
    (79.38831984, 0.0865001708),
    (85.50941601, 0.0031180611),
    (91.63051218, 0.0000000000),
    (137.63051218, 0.0000000000),
    (143.75105470, -0.0033096192),
    (149.87159723, -0.2926654552),
    (155.99213975, -0.1542980153),
    (162.11268228, 0.1831462817),
    (168.23322481, 0.3227473524),
    (174.35376733, -0.0206539210),
    (180.47430986, -0.0333087538),
    (186.59485239, 0.0000000000),
)
_M2_P07_T04_REV_DIST = 19.0

_M3_P05_S03_FORWARD_KNOTS = (
    (0.00000000, 0.0000000000),
    (9.24938982, -0.1284624419),
    (18.49882340, -0.0151820030),
    (27.74983704, 0.1221577669),
    (37.00040705, 0.0699204344),
    (46.25150479, -0.0038643587),
    (55.49164654, -0.0483841490),
    (64.74165578, 0.0088225372),
    (73.99709504, 0.0000000000),
    (81.12415238, 0.1147734560),
    (88.25051571, 0.1278185666),
    (95.37699453, 0.0206108589),
    (102.50487996, -0.1215008449),
    (109.63369027, -0.1507097706),
    (116.76276141, -0.0675781072),
    (123.88359075, 0.0126459472),
    (131.00950547, 0.0000000000),
    (136.63505091, -0.4429865065),
    (142.26729210, 0.0456494568),
    (147.89785319, -0.0611913760),
    (153.54451297, -0.0484467387),
    (159.15233917, -0.2718491387),
    (164.79217557, -0.4747731018),
    (170.51542489, 0.2229126158),
    (176.09484031, -0.3219409703),
    (181.66474860, 0.2669727463),
    (187.39315878, 0.0000000000),
    (190.58394668, -0.3322945835),
    (193.77448654, -0.4737919510),
    (196.96352433, -0.4230645014),
    (200.17028313, -0.2941687753),
    (203.25161055, -0.3225735271),
    (206.52046940, -0.2098062613),
    (210.10151587, 0.3112529066),
    (213.45713987, 0.0000000000),
)
_M3_P05_S03_REV_DIST = 20.0

_M4_P15_P13_FORWARD_KNOTS = (
    (0.00000000, 0.0000000000),
    (7.22222625, -0.0537076179),
    (14.44445250, 0.0463938682),
    (21.66667874, 0.0585195294),
    (28.88890499, 0.0814123140),
    (36.11113124, 0.0969998577),
    (43.33335749, 0.0972665494),
    (50.55558374, 0.3408204959),
    (57.77780998, -0.0828270444),
    (65.00003623, 0.0000000000),
    (70.33336929, 0.1737824215),
    (75.66670235, 0.2630285428),
    (81.00003541, 0.3672361484),
    (86.33336847, 0.3043439764),
    (91.66670153, 0.1702923905),
    (97.00003460, -0.1272956282),
    (102.33336766, -0.0762948044),
    (107.66670072, 0.0158423159),
    (113.00003378, 0.0000000000),
)
_M4_P15_P13_REV_DIST = 16.0

_FULL_DECK_CORRIDORS = {
    "S3": (("s3_t03_p07", _S3_T03_P07_FORWARD_KNOTS, _S3_T03_P07_REV_DIST),),
    "M1_T03_P07": (
        ("port_north", _S3_T03_P07_FORWARD_KNOTS, _S3_T03_P07_REV_DIST),
        ("starboard_south", _M1_STARBOARD_SOUTH_FORWARD_KNOTS, _M1_STARBOARD_SOUTH_REV_DIST),
    ),
    "M2_P07_T04": (("m2_p07_t04_port", _M2_P07_T04_FORWARD_KNOTS, _M2_P07_T04_REV_DIST),),
    "M3_P05_S03": (("m3_p05_s03", _M3_P05_S03_FORWARD_KNOTS, _M3_P05_S03_REV_DIST),),
    "M4_P15_P13": (("m4_p15_p13", _M4_P15_P13_FORWARD_KNOTS, _M4_P15_P13_REV_DIST),),
}


def load_frozen_params(root: Path = ROOT) -> dict[str, Any]:
    return load_json(Path(root) / "configs/params_v1_v2_m0.json")


def load_frozen_scenes(root: Path = ROOT) -> dict[str, Any]:
    return load_json(Path(root) / "configs/scenes_s1_s2_s3.json")


def load_deck_stations(root: Path = ROOT) -> dict[str, Any]:
    return load_json(Path(root) / "data/甲板功能站位位姿参数.json")


def build_v1_articulation(root: Path = ROOT) -> Articulation:
    """Build V1 flat-deck coaxial kinematics model (Sun et al. 2024 / Yu et al. 2020)."""
    v1 = load_frozen_params(root)["vehicle_sets"]["V1"]
    l_t = float(v1["tractor"]["wheelbase_m"])
    l_a = float(v1["aircraft"]["wheelbase_m"])
    a = 0.5 * l_t
    b = 0.5 * l_t
    return Articulation(
        a=a,
        b=b,
        c_h=-b,
        a_a=0.9 * l_a,
        b_a=0.1 * l_a,
        evaluation_offset=tuple(float(v) for v in v1["aircraft"]["b_ME_A_m"]),
    )


def build_v2_plant_config(root: Path = ROOT) -> PlantConfig:
    """Build V2 yaw-dynamics benchmark model (Qi et al. 2020 / 2024)."""
    params = load_frozen_params(root)
    g0 = float(params["constants"]["g0"])
    v2 = params["vehicle_sets"]["V2"]
    t = v2["tractor"]
    a = v2["aircraft"]
    geom = Articulation(
        a=float(t["a_m"]),
        b=float(t["b_m"]),
        c_h=float(t["c_H_m"]),
        a_a=float(a["a_A_m"]),
        b_a=float(a["b_A_m"]),
        evaluation_offset=(0.0, 0.0),
    )
    # Planar yaw benchmark: use nominal positive Ix, Iy consistent with vehicle size
    iz_t = float(t["Iz_kg_m2"])
    m_a = float(a["mass_kg"])
    base = PlantConfig(
        geometry=geom,
        tractor=Body(float(t["mass_kg"]), float(t["cg_height_m"]), (0.3 * iz_t, 0.8 * iz_t, iz_t), 2.0),
        trailer=Body(m_a, float(a["cg_height_m"]), (35000.0, 220000.0, 240000.0), 4.0),
        hitch_height=float(t["cg_height_m"]),
        mu=10.0,  # V2 literature model has no friction-circle saturation clip
        roll_front_share=0.5,
        front_drive_share=0.0,
        front_brake_share=0.0,
        gravity=g0,
    )
    nom = static_normal_loads(base)
    c_f = float(2.0 * (7.3741 * nom.axles[0] - 2302.0))
    c_r = float(2.0 * (7.3741 * nom.axles[1] - 2302.0))
    c_m = float(a["main_axle_cornering_stiffness_N_per_rad"])
    return base.with_overrides(cornering_stiffness=(c_f, c_r, c_m))


def build_m0_plant_config(
    root: Path = ROOT,
    *,
    mass_t: float | None = None,
    mass_a: float | None = None,
    mu: float | None = None,
    rwd_ablation: bool = False,
    use_rolling_resistance: bool = False,
    v_eps: float | None = None,
    relaxation_length: float = 0.0,
    m1_off_axle_m: float = 0.0,
) -> PlantConfig:
    """Build the frozen M0 fixed-wing + heavy 4WD towbarless tractor PlantConfig."""
    params = load_frozen_params(root)
    g0 = float(params["constants"]["g0"])
    m0 = params["vehicle_sets"]["M0"]
    dyn = params["dynamics_simulator"]
    t, a, tc = m0["tractor"], m0["aircraft"], m0["tire_and_contact"]

    a_m = float(t["a_m"])
    b_m = float(t["b_m"])
    c_h_m = float(t["c_H_m"]) - float(m1_off_axle_m)
    geom = Articulation(
        a=a_m,
        b=b_m,
        c_h=c_h_m,
        a_a=float(a["a_A_m"]),
        b_a=float(a["b_A_m"]),
        evaluation_offset=tuple(float(v) for v in a["b_ME_A_m"]),
    )
    drive_dist = tc["drive_distribution_rwd_ablation"] if rwd_ablation else tc["drive_distribution_4wd"]
    brake_dist = tc["brake_distribution_rwd_ablation"] if rwd_ablation else tc["brake_distribution_4wd"]
    rr = tc["rolling_resistance_sensitivity"] if use_rolling_resistance else tc["rolling_resistance_baseline"]

    m_t_val = float(t["mass_kg"]) if mass_t is None else float(mass_t)
    m_a_val = float(a["mass_kg"]) if mass_a is None else float(mass_a)
    scale_t = m_t_val / float(t["mass_kg"])
    scale_a = m_a_val / float(a["mass_kg"])

    return PlantConfig(
        geometry=geom,
        tractor=Body(
            m_t_val,
            float(t["cg_height_m"]),
            tuple(float(val) * scale_t for val in t["inertia_body_kg_m2"]),
            float(t["track_width_m"]),
        ),
        trailer=Body(
            m_a_val,
            float(a["cg_height_m"]),
            tuple(float(val) * scale_a for val in a["inertia_body_kg_m2"]),
            float(a["main_gear_track_width_m"]),
        ),
        hitch_height=float(t["hitch_height_m"]),
        mu=float(tc["mu_nominal"]) if mu is None else float(mu),
        roll_front_share=float(t["roll_stiffness_front_share"]),
        front_drive_share=float(drive_dist[0]),
        front_brake_share=float(brake_dist[0]),
        cornering_per_load=float(tc["normalized_cornering_stiffness_per_rad"]),
        rolling_resistance=tuple(float(v) for v in rr),
        gravity=g0,
        dt=float(dyn["dt_sim_s"]),
        velocity_eps=float(dyn["v_eps_m_s"]) if v_eps is None else float(v_eps),
        hold_enter=float(dyn["v_stop_enter_m_s"]),
        hold_exit=float(dyn["v_stop_exit_m_s"]),
        load_tolerance=float(dyn["load_fixed_point_tol_N"]),
        max_load_iterations=int(dyn["max_load_fixed_point_iters"]),
        beta_limit=float(np.deg2rad(params["planner_hybrid_astar"]["physical_limits"]["beta_max_deg"])),
        relaxation_length=float(relaxation_length),
    )


def build_planner_config(root: Path = ROOT, *, w_D: float = 1.0, **overrides) -> PlannerConfig:
    cfg = load_frozen_params(root)["planner_hybrid_astar"]
    b = cfg["bucket_resolution"]
    pl = cfg["tight_planning_limits"]
    col = cfg["collision_two_layer"]
    cost = cfg["cost"]
    base = PlannerConfig(
        dx=float(b["dx_m"]),
        dy=float(b["dy_m"]),
        dpsi=float(np.deg2rad(b["dpsi_A_deg"])),
        dbeta=float(np.deg2rad(b["dbeta_deg"])),
        dv=float(b["dv_m_s"]),
        dt=float(b["dt_grid_s"]),
        speed_primitives=tuple(float(v) for v in cfg["speed_primitives_m_s"]),
        accel_max=float(cfg["accel_max_m_s2"]),
        delta_rate_max=float(np.deg2rad(cfg["physical_limits"]["delta_rate_max_deg_s"])),
        primitive_dt=tuple(float(v) for v in cfg["primitive_dt_s"]),
        wait_edge_dt=float(cfg["wait_edge_dt_s"]),
        delta_fwd_max=float(np.deg2rad(pl["delta_fwd_max_deg"])),
        delta_rev_factor=float(pl["delta_rev_factor_of_arctan_LT_LA"]),
        beta_max=float(np.deg2rad(pl["beta_max_deg"])),
        rho_plan_max=float(pl["rho_plan_max"]),
        d_safe=float(col["d_safe_solid_m"]),
        d_edge=float(col["d_edge_wheel_m"]),
        T_max=float(cfg["T_max_s"]),
        L0=float(cost["L0_m"]),
        T0=float(cost["T0_s"]),
        w_L=float(cost["w_L"]),
        w_T=float(cost["w_T"]),
        w_G=float(cost["w_G"]),
        w_D=float(w_D),
        max_wait_at_switch=float(load_frozen_scenes(root)["replanning_protocol"]["max_wait_at_switch_s"]),
        capture_radius=float(cfg["analytic_goal_capture_radius_m"]),
    )
    return replace(base, **overrides) if overrides else base


def build_stage2_config(root: Path = ROOT, **overrides) -> Stage2Config:
    params = load_frozen_params(root)
    nmpc = params["tracker_and_baselines"]["nmpc"]
    phys = params["planner_hybrid_astar"]["physical_limits"]
    col = params["planner_hybrid_astar"]["collision_two_layer"]
    base = Stage2Config(
        Ts=float(nmpc["Ts_s"]),
        w_sigma=float(nmpc["soft_friction_penalty_w_sigma"]),
        delta_max=float(np.deg2rad(phys["delta_max_deg"])),
        delta_rate_max=float(np.deg2rad(phys["delta_rate_max_deg_s"])),
        beta_max=float(np.deg2rad(phys["beta_max_deg"])),
        d_safe=float(col["d_safe_solid_m"]),
        d_edge=float(col["d_edge_wheel_m"]),
        box_expand_step=0.05,
    )
    return replace(base, **overrides) if overrides else base


def build_nmpc_config(root: Path = ROOT, **overrides) -> NMPCConfig:
    params = load_frozen_params(root)
    nmpc = params["tracker_and_baselines"]["nmpc"]
    phys = params["planner_hybrid_astar"]["physical_limits"]
    term = params["terminal_acceptance"]
    scales = nmpc["state_error_scales"]
    in_scales = nmpc["input_scales"]
    ric = nmpc["terminal_riccati"]
    base = NMPCConfig(
        Ts=float(nmpc["Ts_s"]),
        N_steps=int(nmpc["N_steps"]),
        w_sigma=float(nmpc["soft_friction_penalty_w_sigma"]),
        v_ctrl_min=float(ric["v_ctrl_min_m_s"]),
        epsilon_decay_margin=float(ric["epsilon_decay_margin"]),
        state_error_scales=(
            float(scales["e_parallel_m"]),
            float(scales["e_perp_m"]),
            float(scales["e_psi_rad"]),
            float(scales["e_beta_rad"]),
            float(scales["e_v_parallel_m_s"]),
            float(scales["e_v_perp_m_s"]),
            float(scales["e_psi_dot_rad_s"]),
            float(scales["e_beta_dot_rad_s"]),
        ),
        input_scales=(float(in_scales["F_d_N"]), float(in_scales["delta_rad"])),
        Q_diag=tuple(float(v) for v in nmpc["Q_diag_initial"]),
        Su_diag=tuple(float(v) for v in nmpc["Su_diag_initial"]),
        R_diag=tuple(float(v) for v in nmpc["R_diag_initial"]),
        U_diag=tuple(float(v) for v in nmpc["U_diag_initial"]),
        delta_max=float(np.deg2rad(phys["delta_max_deg"])),
        delta_rate_max=float(np.deg2rad(phys["delta_rate_max_deg_s"])),
        beta_max=float(np.deg2rad(phys["beta_max_deg"])),
        position_tol_m=float(term["position_tolerance_m"]),
        heading_tol_deg=float(term["heading_tolerance_deg"]),
    )
    return replace(base, **overrides) if overrides else base


def build_ckin_config(root: Path = ROOT, **overrides) -> CKinConfig:
    params = load_frozen_params(root)
    ck = params["tracker_and_baselines"]["C_kin_sun2024"]
    phys = params["planner_hybrid_astar"]["physical_limits"]
    base = CKinConfig(
        forward_lookahead_m=float(ck["forward_pure_pursuit_lookahead_m"]),
        reverse_lq_Q_beta=float(ck["reverse_lq_Q_beta"]),
        reverse_lq_R_delta=float(ck["reverse_lq_R_delta"]),
        speed_kp=float(ck["speed_pi_gains"]["kp"]),
        speed_ki=float(ck["speed_pi_gains"]["ki"]),
        delta_max=float(np.deg2rad(phys["delta_max_deg"])),
        delta_rate_max=float(np.deg2rad(phys["delta_rate_max_deg_s"])),
    )
    return replace(base, **overrides) if overrides else base


def load_aircraft_polygons(root: Path = ROOT) -> tuple[Polygon, Polygon]:
    """Return folded aircraft polygons about main gear M and evaluation point E."""
    params = load_frozen_params(root)["vehicle_sets"]["M0"]["aircraft"]
    raw = load_json(Path(root) / params["outline_path"])
    pts = np.asarray(raw["outline"], dtype=float)
    st = params["stations_from_nose_tip_m"]
    poly_m = Polygon(np.column_stack((float(st["main_gear_midpoint_M"]) - pts[:, 1], -pts[:, 0])))
    poly_e = Polygon(np.column_stack((float(st["bbox_and_station_eval_E"]) - pts[:, 1], -pts[:, 0])))
    return poly_m, poly_e


def build_m0_footprints(
    root: Path = ROOT,
    *,
    use_two_layer_deck_boundary: bool = False,
    plant: PlantConfig | None = None,
) -> VehicleFootprints:
    """Build exact folded aircraft and tractor footprints with a tight 14-disc cover (12 + 2)."""
    plant = build_m0_plant_config(root) if plant is None else plant
    poly_m, _ = load_aircraft_polygons(root)
    # Split the wider sections across the centerline to limit protrusion at the folded wings.
    slices = (
        box(6.0, -5.0, 10.3, 5.0),
        box(2.0, -5.0, 6.0, 5.0),
        box(0.4, -5.0, 2.0, 5.0),
        box(-1.0, 0.0, 0.4, 5.0),
        box(-1.0, -5.0, 0.4, 0.0),
        box(-2.3, 0.0, -1.0, 5.0),
        box(-2.3, -5.0, -1.0, 0.0),
        box(-3.6, 0.0, -2.3, 5.0),
        box(-3.6, -5.0, -2.3, 0.0),
        box(-5.6, -5.0, -3.6, 5.0),
        box(-8.2, 0.0, -5.6, 5.0),
        box(-8.2, -5.0, -5.6, 0.0),
    )
    aircraft_discs = []
    for sl in slices:
        piece = poly_m.intersection(sl)
        circle = shapely.minimum_bounding_circle(piece)
        cx, cy = float(circle.centroid.x), float(circle.centroid.y)
        r = float(
            np.nextafter(
                np.max(np.linalg.norm(shapely.get_coordinates(piece) - np.array([cx, cy]), axis=-1)),
                np.inf,
            )
        )
        aircraft_discs.append(Disc(cx, cy, r))

    tb = load_frozen_params(root)["vehicle_sets"]["M0"]["tractor"]["outline_rect_m"]["bounds_about_hitch_H_m"]
    poly_t = box(float(tb["x_min"]), float(tb["y_min"]), float(tb["x_max"]), float(tb["y_max"]))
    r_t = float(np.nextafter(np.hypot(1.05, 1.20), np.inf))
    tractor_discs = (Disc(0.35, 0.0, r_t), Disc(2.45, 0.0, r_t))
    return VehicleFootprints(
        trailer_polygon=poly_m,
        tractor_polygon=poly_t,
        trailer_discs=tuple(aircraft_discs),
        tractor_discs=tractor_discs,
        use_two_layer_deck_boundary=bool(use_two_layer_deck_boundary),
        plant=plant,
    )


def build_scenario_bundle(
    scene_id: str,
    root: Path = ROOT,
    *,
    sdf_resolution: float | None = None,
    build_sdf: bool = True,
    plant_config: PlantConfig | None = None,
    z_deck_override: float | None = None,
) -> ScenarioBundle:
    """Build a picklable bundle for a frozen benchmark or full-deck mission."""
    if sdf_resolution is None:
        sdf_resolution = 0.10 if scene_id in BENCHMARK_SCENES else 0.15
    scenes_doc = load_frozen_scenes(root)
    if scene_id not in scenes_doc["scenes"]:
        raise ValueError(f"Unknown scene_id {scene_id!r}; expected one of {tuple(scenes_doc['scenes'])}")
    sc = scenes_doc["scenes"][scene_id]
    plant = build_m0_plant_config(root) if plant_config is None else plant_config
    geom = plant.geometry
    use_two_layer = bool(sc["use_two_layer_deck_boundary"])
    footprints = build_m0_footprints(root, use_two_layer_deck_boundary=use_two_layer, plant=plant)

    origin_raw = list(sc["oscillation_reference_O_m"])
    if z_deck_override is not None:
        origin_raw[2] = -float(z_deck_override)
    frame = SurfaceFrame(map_origin=tuple(float(v) for v in origin_raw))

    headings = tuple(float(v) for v in sc.get("wave_heading_pair_deg", (sc.get("wave_heading_deg", 45.0),)))
    if scene_id in PRIMARY_REAL_DECK_SCENES:
        stations = {station["编号"]: station for station in load_json(Path(root) / sc["stations_path"])["站位"]}
        for end in ("start", "goal"):
            station_id = sc[f"{end}_station_id"]
            station = stations[station_id]
            expected = [station["x_deck_m"], station["y_deck_m"], station["theta_deck_deg"]]
            if not np.allclose([*sc[end]["p_E_m"], sc[end]["psi_A_deg"]], expected, rtol=0, atol=1e-8):
                raise ValueError(f"{scene_id} {end} pose differs from frozen station {station_id}")

    start = np.array(
        [
            float(sc["start"]["p_M_m"][0]),
            float(sc["start"]["p_M_m"][1]),
            float(np.deg2rad(sc["start"]["psi_A_deg"])),
            float(np.deg2rad(sc["start"]["beta_deg"])),
        ],
        dtype=float,
    )
    goal = np.array(
        [
            float(sc["goal"]["p_M_m"][0]),
            float(sc["goal"]["p_M_m"][1]),
            float(np.deg2rad(sc["goal"]["psi_A_deg"])),
            float(np.deg2rad(sc["goal"]["beta_deg"])),
        ],
        dtype=float,
    )

    if scene_id in BENCHMARK_SCENES:
        deck = Polygon(sc["deck_outer_boundary_m"])
        solids = shapely.union_all([Polygon(item["polygon"]) for item in sc["solid_obstacles_m"]])
        scene = Scene(deck, solids)
        port = build_smooth_corridor_path(
            start,
            np.asarray(_S1_PORT_FORWARD_KNOTS, dtype=float),
            np.array([[0.0, 0.0], [_S1_PORT_REV_DIST, 0.0]], dtype=float),
            geom,
            corridor_id="port_corridor",
        )
        if scene_id == "S1":
            stbd = build_smooth_corridor_path(
                start,
                np.asarray(_S1_STARBOARD_FORWARD_KNOTS, dtype=float),
                np.array([[0.0, 0.0], [_S1_STARBOARD_REV_DIST, 0.0]], dtype=float),
                geom,
                corridor_id="starboard_corridor",
            )
            corridors: tuple[CorridorPath, ...] = (port, stbd)
        else:
            corridors = (port,)
        x_gate = float(scenes_doc["replanning_protocol"]["checkpoints"][1]["turn_gate_x_m"])
    else:
        env = load_json(Path(root) / sc["environment_path"])
        _, poly_e = load_aircraft_polygons(root)
        regions = {
            item["id"]: item
            for key in ("parking_regions", "support_regions", "takeoff_regions")
            for item in env[key]
        }
        excluded = set(sc["excluded_self_stations"]) | {sc["start_station_id"], sc["goal_station_id"]}
        obstacles = [Polygon(env["island"]["polygon"])]
        for sid in sc["occupied_static_aircraft_stations"]:
            if sid in excluded:
                continue
            reg = regions[sid]
            heading_rad = float(np.deg2rad(reg.get("heading_deg", reg.get("preferred_heading_deg"))))
            obstacles.append(place_polygon(poly_e, reg["center"], heading_rad))
        scene = Scene(Polygon(env["outer_boundary"]), shapely.union_all(obstacles))
        corridors = tuple(
            build_smooth_corridor_path(
                start, np.asarray(knots, dtype=float), np.array([[0.0, 0.0], [reverse, 0.0]]),
                geom, corridor_id=corridor_id,
            )
            for corridor_id, knots, reverse in _FULL_DECK_CORRIDORS[scene_id]
        )
        x_gate = float(sc.get("x_gate_m", 120.0))

    sdf = scene.sdf(sdf_resolution) if build_sdf else None
    return ScenarioBundle(
        scene_id=scene_id,
        scene=scene,
        sdf=sdf,
        footprints=footprints,
        plant_config=plant,
        frame=frame,
        corridors=corridors,
        x_gate=x_gate,
        wave_headings_deg=headings,
        goal_pose=goal,
        sdf_resolution=float(sdf_resolution),
    )


def build_scene_station_overlays(
    scene_id: str,
    *,
    lang: str = "zh",
    root: Path = ROOT,
) -> tuple[tuple[StationOverlay, ...], str, str]:
    """Return station overlays and endpoint labels for a frozen scene."""
    sc = load_frozen_scenes(root)["scenes"][scene_id]
    if scene_id in BENCHMARK_SCENES:
        bay_poly = Polygon(sc["goal"]["bay_polygon_m"])
        sp = sc["start"]["p_E_m"]
        gp = sc["goal"]["p_E_m"]
        bay_label = "目标泊位槽" if lang == "zh" else "Target bay"
        start_label = f"起点 ({sp[0]:g}, {sp[1]:g})" if lang == "zh" else f"Start ({sp[0]:g}, {sp[1]:g})"
        goal_label = f"终点 ({gp[0]:g}, {gp[1]:g})" if lang == "zh" else f"Goal ({gp[0]:g}, {gp[1]:g})"
        overlays = (
            StationOverlay(
                station_id="bay",
                category="bay",
                polygon=bay_poly,
                center=(float(bay_poly.centroid.x), float(bay_poly.centroid.y)),
                label=bay_label,
            ),
        )
        return overlays, start_label, goal_label

    env = load_json(Path(root) / sc["environment_path"])
    _, poly_e = load_aircraft_polygons(root)
    start_id = sc["start_station_id"]
    goal_id = sc["goal_station_id"]
    occupied = set(sc["occupied_static_aircraft_stations"]) - (
        set(sc["excluded_self_stations"]) | {start_id, goal_id}
    )
    start_label = f"{start_id} 起点" if lang == "zh" else f"{start_id} Start"
    goal_label = f"{goal_id} 终点" if lang == "zh" else f"{goal_id} Goal"
    endpoints = {start_id: ("start", start_label), goal_id: ("goal", goal_label)}

    def silhouettes(reg):
        heading = reg.get("heading_deg", reg.get("preferred_heading_deg"))
        return place_polygon(poly_e, reg["center"], float(np.deg2rad(heading)))

    overlays_list = []
    for group, category in (("support_regions", "support"), ("takeoff_regions", "takeoff"),
                            ("parking_regions", "parking_empty")):
        for reg in env[group]:
            sid = reg["id"]
            role, label = endpoints.get(sid, (None, sid))
            parking = group == "parking_regions"
            overlays_list.append(StationOverlay(
                station_id=sid,
                category="parking_occupied" if parking and sid in occupied else category,
                polygon=silhouettes(reg) if parking else Polygon(reg["polygon"]),
                center=tuple(map(float, reg["center"])),
                label=label,
                role=role,
            ))
    island = env["island"]
    overlays_list.append(StationOverlay(
        station_id="island", category="island", polygon=Polygon(island["polygon"]),
        center=tuple(map(float, island["center"])), label="舰岛" if lang == "zh" else "Island",
    ))
    for group in ("support_regions", "takeoff_regions"):
        for reg in env[group]:
            if reg["id"] in occupied:
                overlays_list.append(StationOverlay(
                    station_id=f"{reg['id']}_craft", category="parking_occupied", polygon=silhouettes(reg),
                    center=tuple(map(float, reg["center"])), label=" ",
                ))

    return tuple(overlays_list), start_label, goal_label
