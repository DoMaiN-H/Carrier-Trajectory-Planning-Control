"""Frozen vehicle parameters and benchmark and full-deck scenario bindings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from .config import (
    ROOT, Articulation, Body, PlantConfig, PredictorConfig,
    load_dataset_paths, load_json, load_predictor_config, load_wave_protocol,
)
from .dynamics.kinematics import pose_E_to_pose_M, reconstruct_pose, wrap_angle
from .dynamics.tire_load import static_normal_loads
from .environment.frames import SurfaceFrame
from .environment.geometry import Disc, Scene, place_polygon, polygon_disc_cover
from .planning.corridor_synth import _conservative_clearances, synthesize_corridor_paths
from .planning.planner import PlannerConfig, VehicleFootprints, build_smooth_corridor_path
from .scenarios import ScenarioBundle

if TYPE_CHECKING:
    from .control.baselines import CKinConfig
    from .control.nmpc import NMPCConfig
    from .experiments.plotting import StationOverlay
    from .planning.stage2_nlp import Stage2Config


def load_frozen_params(root: Path = ROOT, *, path: Path | None = None) -> dict[str, Any]:
    return load_json(load_dataset_paths(root).params if path is None else path)


def load_frozen_scenes(root: Path = ROOT, *, path: Path | None = None) -> dict[str, Any]:
    return load_json(load_dataset_paths(root).scenes if path is None else path)


def load_deck_stations(root: Path = ROOT, *, path: Path | None = None) -> dict[str, Any]:
    return load_json(load_dataset_paths(root).deck_stations if path is None else path)


def load_frozen_corridors(root: Path = ROOT, *, path: Path | None = None) -> dict[str, Any]:
    return load_json(load_dataset_paths(root).corridors if path is None else path)


_SCENES_DEFAULT = load_frozen_scenes(ROOT)
PRIMARY_REAL_DECK_SCENES = tuple(_SCENES_DEFAULT["primary_real_deck_scenes"])
BENCHMARK_SCENES = tuple(_SCENES_DEFAULT["benchmark_scenes"])


@dataclass(frozen=True)
class ResolvedDeckPose:
    """An endpoint specified at a station, the evaluation point, or the main axle."""

    pose_M: np.ndarray
    p_E: tuple[float, float]
    psi_A_deg: float
    beta_deg: float
    station_id: str | None
    label_zh: str
    label_en: str


def resolve_deck_pose(spec, plant_config, *, role: str | None = None, root: Path = ROOT) -> ResolvedDeckPose:
    """Resolve station IDs, explicit E/M-frame poses, and their CLI spellings."""
    station_id = None
    if isinstance(spec, str):
        spec = spec.strip()
        if spec.startswith("{"):
            try:
                spec = json.loads(spec)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed deck pose JSON: {exc.msg}") from exc
        elif "," in spec or ":" in spec:
            frame, delimiter, values = spec.partition(":")
            if not delimiter:
                frame, values = "E", frame
            items = values.split(",")
            if len(items) not in (3, 4):
                raise ValueError("Deck pose must use [E: or M:]x,y,psi_deg[,beta_deg]")
            spec = dict(zip(("x", "y", "psi_deg", "beta_deg"), items), frame=frame)
        else:
            station_id = spec.upper()
            doc = load_frozen_scenes(root)
            path = Path(root) / doc["default_full_deck_stations_path"]
            rows = load_deck_stations(root, path=path)["站位"]
            station = next((row for row in rows if row["编号"].upper() == station_id), None)
            if station is None:
                raise ValueError(f"Unknown deck station {spec!r}")
            spec = dict(x=station["x_deck_m"], y=station["y_deck_m"], psi_deg=station["theta_deck_deg"])
    if not isinstance(spec, Mapping):
        raise ValueError("Deck pose must be a station ID or an E/M-frame coordinate mapping")
    frame = str(spec.get("frame", "E")).strip().upper()
    if frame not in ("E", "M"):
        raise ValueError(f"Invalid deck pose frame {frame!r}; expected E or M")
    try:
        x, y = float(spec["x"]), float(spec["y"])
        psi = np.deg2rad(float(spec["psi_deg"])) if "psi_deg" in spec else float(spec["psi_rad"])
        beta = np.deg2rad(float(spec.get("beta_deg", 0.)))
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Deck pose requires numeric x, y, psi_deg or psi_rad, and optional beta_deg") from exc
    if not np.isfinite([x, y, psi, beta]).all():
        raise ValueError("Deck pose coordinates and angles must be finite")
    geometry = plant_config.geometry
    psi = float(wrap_angle(psi))
    pose = pose_E_to_pose_M(x, y, psi, beta, geometry) if frame == "E" else np.array([x, y, psi, beta])
    point = tuple(map(float, reconstruct_pose(pose, geometry).p_E))
    zh, en = {"start": ("起点", "Start"), "goal": ("终点", "Goal")}.get(role, ("位姿", "Pose"))
    coordinates = f"({point[0]:g}, {point[1]:g})"
    label_zh = f"{station_id} {zh}" if station_id else f"{zh} {coordinates}"
    label_en = f"{station_id} {en}" if station_id else f"{en} {coordinates}"
    return ResolvedDeckPose(pose, point, float(np.rad2deg(psi)), float(np.rad2deg(beta)), station_id, label_zh, label_en)


def format_scene_title(scene_id: str, *, lang: str = "zh", root: Path = ROOT) -> str:
    scene = load_frozen_scenes(root)["scenes"].get(scene_id, {})
    title = scene.get("title_zh" if lang == "zh" else "title_en")
    return f"{scene_id} ({title})" if title else scene_id


def build_predictor_config(root: Path = ROOT, *, params_path=None, seeds_path=None) -> PredictorConfig:
    return load_predictor_config(root, params_path=params_path, seeds_path=seeds_path)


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
    ix_ratio, iy_ratio = t["inertia_ratios_ix_iy_of_iz"]
    contact = v2["tire_and_contact"]
    m_a = float(a["mass_kg"])
    base = PlantConfig(
        geometry=geom,
        tractor=Body(float(t["mass_kg"]), float(t["cg_height_m"]), (ix_ratio * iz_t, iy_ratio * iz_t, iz_t),
                     float(t["track_width_m"])),
        trailer=Body(m_a, float(a["cg_height_m"]), tuple(a["inertia_body_kg_m2"]), float(a["main_gear_track_width_m"])),
        hitch_height=float(t["cg_height_m"]),
        mu=float(contact["mu_nominal"]),
        roll_front_share=float(t["roll_stiffness_front_share"]),
        front_drive_share=float(contact["front_drive_share"]),
        front_brake_share=float(contact["front_brake_share"]),
        gravity=g0,
    )
    nom = static_normal_loads(base)
    tire = v2["tire_formula"]
    slope = float(tire["slope_N_per_rad_per_N"])
    intercept = float(tire["intercept_N_per_rad"])
    c_f = float(2.0 * (slope * nom.axles[0] + intercept))
    c_r = float(2.0 * (slope * nom.axles[1] + intercept))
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
    m1_off_axle_m: float | None = None,
) -> PlantConfig:
    """Build the frozen M0 fixed-wing + heavy 4WD towbarless tractor PlantConfig."""
    params = load_frozen_params(root)
    g0 = float(params["constants"]["g0"])
    m0 = params["vehicle_sets"]["M0"]
    dyn = params["dynamics_simulator"]
    t, a, tc = m0["tractor"], m0["aircraft"], m0["tire_and_contact"]

    a_m = float(t["a_m"])
    b_m = float(t["b_m"])
    if m1_off_axle_m is None:
        m1_off_axle_m = float(t.get("M1_off_axle_m", 0.0))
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


def build_planner_config(root: Path = ROOT, *, w_D: float | None = None, **overrides) -> PlannerConfig:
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
        w_D=float(cost["w_D_default"] if w_D is None else w_D),
        w_peak=float(cost.get("w_peak_default", 0.0)),
        w_crit_peak=float(cost.get("w_crit_peak_default", 0.0)),
        max_expansions=int(cfg["max_expansions"]),
        sample_dt=float(cfg["sample_dt_s"]),
        corridor_step_m=float(cfg["corridor_step_m"]),
        goal_position_tol=float(cfg["goal_position_tol_m"]),
        goal_angle_tol=float(np.deg2rad(cfg["goal_angle_tol_deg"])),
        steering_fractions=tuple(cfg["steering_fractions"]),
        max_wait_at_switch=float(load_frozen_scenes(root)["replanning_protocol"]["max_wait_at_switch_s"]),
        capture_radius=float(cfg["analytic_goal_capture_radius_m"]),
    )
    return replace(base, **overrides) if overrides else base


def build_stage2_config(root: Path = ROOT, **overrides) -> Stage2Config:
    from .planning.stage2_nlp import Stage2Config

    params = load_frozen_params(root)
    nmpc = params["tracker_and_baselines"]["nmpc"]
    phys = params["planner_hybrid_astar"]["physical_limits"]
    col = params["planner_hybrid_astar"]["collision_two_layer"]
    stage2 = params["stage2_nlp"]
    term = params["terminal_acceptance"]
    base = Stage2Config(
        Ts=float(nmpc["Ts_s"]),
        w_sigma=float(nmpc["soft_friction_penalty_w_sigma"]),
        delta_max=float(np.deg2rad(phys["delta_max_deg"])),
        delta_rate_max=float(np.deg2rad(phys["delta_rate_max_deg_s"])),
        beta_max=float(np.deg2rad(phys["beta_max_deg"])),
        d_safe=float(col["d_safe_solid_m"]),
        d_edge=float(col["d_edge_wheel_m"]),
        F_d_max=float(stage2["F_d_max_N"]),
        box_expand_step=float(stage2["box_expand_step_m"]),
        max_box_half_width=float(stage2["max_box_half_width_m"]),
        ipopt_max_iter=int(stage2["ipopt_max_iter"]),
        ipopt_tol=float(stage2["ipopt_tol"]),
        default_sdf_resolution=float(stage2["default_sdf_resolution_m"]),
        position_tol_m=float(term["position_tolerance_m"]),
        heading_tol_deg=float(term["heading_tolerance_deg"]),
        state_scales=tuple(stage2["state_scales"]),
        w_u_dev=float(stage2["w_u_dev"]),
        w_du=float(stage2["w_du"]),
        w_terminal=float(stage2["w_terminal"]),
        capture_speed_margin=float(stage2["capture_speed_margin"]),
        ipopt_bound_relax_factor=float(stage2["ipopt_bound_relax_factor"]),
        ipopt_constr_viol_tol=float(stage2["ipopt_constr_viol_tol"]),
        ipopt_acceptable_tol=float(stage2["ipopt_acceptable_tol"]),
        ipopt_acceptable_constr_viol_tol=float(stage2["ipopt_acceptable_constr_viol_tol"]),
        ipopt_acceptable_iter=int(stage2["ipopt_acceptable_iter"]),
        collocation_residual_tol=float(stage2["collocation_residual_tol"]),
        constraint_check_tol=float(stage2["constraint_check_tol"]),
    )
    return replace(base, **overrides) if overrides else base


def build_nmpc_config(root: Path = ROOT, **overrides) -> NMPCConfig:
    from .control.nmpc import NMPCConfig

    params = load_frozen_params(root)
    nmpc = params["tracker_and_baselines"]["nmpc"]
    phys = params["planner_hybrid_astar"]["physical_limits"]
    term = params["terminal_acceptance"]
    scales = nmpc["state_error_scales"]
    in_scales = nmpc["input_scales"]
    ric = nmpc["terminal_riccati"]
    base = NMPCConfig(
        Ts=float(nmpc["Ts_s"]),
        F_d_max=float(nmpc["F_d_max_N"]),
        terminal_pose_weight_scale=float(nmpc["terminal_pose_weight_scale"]),
        ipopt_max_iter=int(nmpc["ipopt_max_iter"]),
        ipopt_tol=float(nmpc["ipopt_tol"]),
        ipopt_expand=bool(nmpc.get("ipopt_expand", True)),
        ipopt_mehrotra=bool(nmpc.get("ipopt_mehrotra", False)),
        gear_speed_tol_m_s=float(nmpc.get("gear_speed_tol_m_s", 0.10)),
        gear_transition_relax_steps=nmpc.get("gear_transition_relax_steps", 2),
        step_timeout_s=float(nmpc["step_timeout_s"]),
        hold_brake_gain=float(nmpc["hold_brake_gain_N_per_m_s"]),
        mean_decay_s=float(params["tracker_and_baselines"]["C0_mean"]["mean_decay_s"]),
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
    from .control.baselines import CKinConfig

    params = load_frozen_params(root)
    ck = params["tracker_and_baselines"]["C_kin_sun2024"]
    phys = params["planner_hybrid_astar"]["physical_limits"]
    base = CKinConfig(
        forward_lookahead_m=float(ck["forward_pure_pursuit_lookahead_m"]),
        F_d_max=float(ck["F_d_max_N"]),
        reverse_lq_Q_y=float(ck["reverse_lq_Q_y"]),
        reverse_lq_Q_psi=float(ck["reverse_lq_Q_psi"]),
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
    m0 = load_frozen_params(root)["vehicle_sets"]["M0"]
    slices = (box(*bounds) for bounds in m0["aircraft"]["disc_cover_slices_m"])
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

    tb = m0["tractor"]["outline_rect_m"]["bounds_about_hitch_H_m"]
    poly_t = box(float(tb["x_min"]), float(tb["y_min"]), float(tb["x_max"]), float(tb["y_max"]))
    # The cover computes conservative radii. Use the exact rectangle midpoints
    # to remove roundoff in the centroids of its polygonal bounding circles.
    x_min, y_min, x_max, y_max = (Decimal(str(tb[key])) for key in ("x_min", "y_min", "x_max", "y_max"))
    cut = (x_min + x_max) / 2
    y_center = float((y_min + y_max) / 2)
    tractor_discs = tuple(
        Disc(float((left + right) / 2), y_center, disc.radius)
        for left, right, disc in zip((x_min, cut), (cut, x_max), polygon_disc_cover(poly_t, (float(cut),)))
    )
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
    scenes_doc = load_frozen_scenes(root)
    if scene_id not in scenes_doc["scenes"]:
        raise ValueError(f"Unknown scene_id {scene_id!r}; expected one of {tuple(scenes_doc['scenes'])}")
    sc = scenes_doc["scenes"][scene_id]
    if sdf_resolution is None:
        sdf_resolution = float(sc["sdf_resolution_m"])
    plant = build_m0_plant_config(root) if plant_config is None else plant_config
    geom = plant.geometry
    use_two_layer = bool(sc["use_two_layer_deck_boundary"])
    footprints = build_m0_footprints(root, use_two_layer_deck_boundary=use_two_layer, plant=plant)

    origin_raw = list(sc["oscillation_reference_O_m"])
    if z_deck_override is not None:
        origin_raw[2] = -float(z_deck_override)
    frame = SurfaceFrame(map_origin=tuple(float(v) for v in origin_raw))

    heading_values = sc.get("wave_heading_pair_deg")
    if heading_values is None:
        heading = sc.get("wave_heading_deg")
        heading_values = (load_wave_protocol(root).dir.chi_primary_deg if heading is None else heading,)
    headings = tuple(map(float, heading_values))
    if "stations_path" in sc:
        stations = {station["\u7f16\u53f7"]: station for station in
                    load_deck_stations(root, path=Path(root) / sc["stations_path"])["\u7ad9\u4f4d"]}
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

    if sc.get("scene_kind", "benchmark" if scene_id in BENCHMARK_SCENES else "full_deck") == "benchmark":
        deck = Polygon(sc["deck_outer_boundary_m"])
        solids = shapely.union_all([Polygon(item["polygon"]) for item in sc["solid_obstacles_m"]])
        scene = Scene(deck, solids)
        gate = next(item for item in scenes_doc["replanning_protocol"]["checkpoints"]
                    if item["id"] == "ckpt2_turn_gate")
        x_gate = float(gate["turn_gate_x_m"])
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
        x_gate = float(sc["x_gate_m"])

    corridors = tuple(
        build_smooth_corridor_path(
            start, np.asarray(row["forward_knots"], dtype=float),
            np.array([[0.0, 0.0], [row["reverse_dist_m"], 0.0]], dtype=float),
            geom, corridor_id=row["corridor_id"],
        )
        for row in load_frozen_corridors(root)[scene_id]
    )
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


def _frozen_deck_match(doc, start, goal):
    if start.station_id is None or goal.station_id is None:
        return None
    scenes = doc["scenes"]
    for scene_id in dict.fromkeys((*doc["primary_real_deck_scenes"], *scenes)):
        entry = scenes[scene_id]
        if (entry.get("start_station_id"), entry.get("goal_station_id")) == (start.station_id, goal.station_id):
            return scene_id
    return None


def _custom_deck_geometry(doc, start, goal, occupied_stations, root, plant, config, resolution):
    env = load_json(Path(root) / doc["default_full_deck_environment_path"])
    deck = Polygon(env["outer_boundary"])
    island = Polygon(env["island"]["polygon"])
    footprints = build_m0_footprints(root, use_two_layer_deck_boundary=True, plant=plant)
    endpoints = np.stack((start.pose_M, goal.pose_M))

    def validate(scene, role, endpoint):
        result = footprints.check_path(scene, None, endpoint, config=config, plant=plant, exact=True)
        if not result.feasible:
            reason = "deck edge clearance" if result.deck_violation else "solid clearance"
            raise ValueError(f"{role} pose violates the {reason} requirement")

    bare = Scene(deck, island)
    for role, endpoint in zip(("Start", "Goal"), endpoints):
        validate(bare, role, endpoint)

    _, poly_e = load_aircraft_polygons(root)
    regions = {item["id"]: item for group in ("parking_regions", "support_regions", "takeoff_regions")
               for item in env[group]}
    if isinstance(occupied_stations, str):
        raise ValueError("Occupied stations must be a sequence of station IDs")
    requested = doc["default_occupied_stations"] if occupied_stations is None else occupied_stations
    active = {}
    reconstructed = reconstruct_pose(endpoints, plant.geometry)
    for station in requested:
        sid = str(station).strip().upper()
        if sid in (start.station_id, goal.station_id):
            continue
        if sid not in regions:
            raise ValueError(f"Unknown occupied station {station!r}")
        polygon = _station_silhouette(poly_e, regions[sid])
        if occupied_stations is None:
            # Screen by exact clearance first, then audit the rasterized geometry only
            # for nearby aircraft whose disc bounds could be affected by discretization.
            # Check each endpoint independently to avoid auditing a sweep between them.
            local_scene = Scene(deck, polygon)
            if any(not footprints.check_path(local_scene, None, pose, config=config,
                                             plant=plant, exact=True).feasible for pose in endpoints):
                continue
            nearby = np.asarray(shapely.distance(shapely.points(reconstructed.p_M), polygon))
            reach = max(plant.geometry.l_a + np.hypot(d.x, d.y) + d.radius for d in footprints.tractor_discs)
            reach = max(reach, *(np.hypot(d.x, d.y) + d.radius for d in footprints.trailer_discs))
            if np.min(nearby) < reach + config.d_safe + 4 * resolution:
                local_sdf = local_scene.sdf(resolution)
                solid, _ = _conservative_clearances(local_sdf, footprints, plant, endpoints)
                if np.any(solid < config.d_safe):
                    continue
        active[sid] = polygon

    scene = Scene(deck, shapely.union_all((island, *active.values())))
    if occupied_stations is not None:
        for role, endpoint in zip(("Start", "Goal"), endpoints):
            validate(scene, role, endpoint)
    return scene, footprints, env, poly_e, set(active)


def build_custom_deck_bundle(
    start_spec, goal_spec, *, occupied_stations=None, scene_preset=None, planner_w_D=None,
    sdf_resolution=None, plant_config=None, z_deck_override=None, wave_heading_deg=None, root=ROOT,
) -> ScenarioBundle:
    """Build a custom deck and verify any reusable frozen corridors on it."""
    if scene_preset is not None:
        bundle = build_scenario_bundle(scene_preset, root, sdf_resolution=sdf_resolution,
                                       plant_config=plant_config, z_deck_override=z_deck_override)
        return (bundle if wave_heading_deg is None else
                replace(bundle, wave_headings_deg=(float(wave_heading_deg),)))

    doc = load_frozen_scenes(root)
    plant = build_m0_plant_config(root) if plant_config is None else plant_config
    start = resolve_deck_pose(start_spec, plant, role="start", root=root)
    goal = resolve_deck_pose(goal_spec, plant, role="goal", root=root)
    resolution = float(doc["default_full_deck_sdf_resolution_m"] if sdf_resolution is None else sdf_resolution)
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("SDF resolution must be positive and finite")
    config = build_planner_config(root, w_D=planner_w_D)
    scene, footprints, _, _, _ = _custom_deck_geometry(
        doc, start, goal, occupied_stations, root, plant, config, resolution,
    )
    origin = list(doc["default_full_deck_oscillation_reference_O_m"])
    if z_deck_override is not None:
        origin[2] = -float(z_deck_override)
    frame = SurfaceFrame(map_origin=tuple(map(float, origin)))
    headings = (float(load_wave_protocol(root).dir.chi_primary_deg if wave_heading_deg is None else wave_heading_deg),)
    sdf = scene.sdf(resolution)
    matched = _frozen_deck_match(doc, start, goal) if occupied_stations is None else None
    if matched is not None:
        candidates = tuple(
            build_smooth_corridor_path(
                start.pose_M, np.asarray(row["forward_knots"], dtype=float),
                np.array([[0., 0.], [row["reverse_dist_m"], 0.]]),
                plant.geometry, corridor_id=row["corridor_id"],
            )
            for row in load_frozen_corridors(root)[matched]
        )
        for corridor in candidates:
            poses = np.concatenate([
                leg.evaluate(np.linspace(0., leg.length, int(np.ceil(leg.length / .25)) + 1))[0]
                for leg in (corridor.forward, corridor.reverse)
            ])
            exact = footprints.check_path(scene, None, poses, config=config, plant=plant, exact=True)
            solid, edge = _conservative_clearances(sdf, footprints, plant, poses)
            if not (exact.feasible and np.all(solid >= config.d_safe) and np.all(edge >= config.d_edge)):
                break
        else:
            if candidates:
                preset = doc["scenes"][matched]
                if wave_heading_deg is None:
                    headings = tuple(map(float, preset.get("wave_heading_pair_deg", (
                        preset.get("wave_heading_deg", headings[0]),
                    ))))
                return ScenarioBundle(matched, scene, sdf, footprints, plant, frame,
                                      candidates, float(preset["x_gate_m"]), headings, goal.pose_M, resolution)

    corridors, gate = synthesize_corridor_paths(
        scene, sdf, footprints, plant, start.pose_M, goal.pose_M, planner_config=config,
    )

    def tag(endpoint):
        return endpoint.station_id or f"E{endpoint.p_E[0]:g},{endpoint.p_E[1]:g},{endpoint.psi_A_deg:g},{endpoint.beta_deg:g}"

    return ScenarioBundle(f"CUSTOM_{tag(start)}_{tag(goal)}", scene, sdf, footprints, plant, frame,
                          corridors, gate, headings, goal.pose_M, resolution, allow_risk_corridor=True)


def build_custom_station_overlays(
    start_spec, goal_spec, *, occupied_stations=None, scene_preset=None, plant_config=None,
    lang: str = "zh", root: Path = ROOT, sdf_resolution=None,
) -> tuple[tuple[StationOverlay, ...], str, str]:
    """Label the same station geometry and occupancy used in the simulation."""
    if scene_preset is not None:
        return build_scene_station_overlays(scene_preset, lang=lang, root=root)
    doc = load_frozen_scenes(root)
    plant = build_m0_plant_config(root) if plant_config is None else plant_config
    start = resolve_deck_pose(start_spec, plant, role="start", root=root)
    goal = resolve_deck_pose(goal_spec, plant, role="goal", root=root)
    resolution = float(doc["default_full_deck_sdf_resolution_m"] if sdf_resolution is None else sdf_resolution)
    _, _, env, poly_e, occupied = _custom_deck_geometry(
        doc, start, goal, occupied_stations, root, plant, build_planner_config(root), resolution,
    )
    start_label = start.label_zh if lang == "zh" else start.label_en
    goal_label = goal.label_zh if lang == "zh" else goal.label_en
    return _full_deck_overlays(env, poly_e, occupied, start.station_id, goal.station_id,
                               start_label, goal_label, lang)


def build_scene_station_overlays(
    scene_id: str,
    *,
    lang: str = "zh",
    root: Path = ROOT,
) -> tuple[tuple[StationOverlay, ...], str, str]:
    """Return station overlays and endpoint labels for a frozen scene."""
    from .experiments.plotting import StationOverlay

    sc = load_frozen_scenes(root)["scenes"][scene_id]
    if sc.get("scene_kind", "benchmark" if scene_id in BENCHMARK_SCENES else "full_deck") == "benchmark":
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
    return _full_deck_overlays(env, poly_e, occupied, start_id, goal_id, start_label, goal_label, lang)


def _station_silhouette(poly_e, region):
    yaw = region.get("heading_deg", region.get("preferred_heading_deg"))
    return place_polygon(poly_e, region["center"], float(np.deg2rad(yaw)))


def _full_deck_overlays(env, poly_e, occupied, start_id, goal_id, start_label, goal_label, lang):
    from .experiments.plotting import StationOverlay

    endpoints = {start_id: ("start", start_label), goal_id: ("goal", goal_label)}

    def silhouettes(reg):
        return _station_silhouette(poly_e, reg)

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
