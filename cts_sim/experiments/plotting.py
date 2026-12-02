"""Bilingual figures for the measured quantities in the experiment outputs."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from textwrap import fill
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.polygon import orient

from ..dynamics.kinematics import reconstruct_pose, wrap_angle
from ..environment.geometry import place_polygon
from ..planning import PlanResult
from .stats import SUMMARY_KEYS, SUMMARY_METRICS


if mpl.rcParams._get_backend_or_none() is None:
    mpl.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, PathPatch
from matplotlib.patheffects import withStroke
from matplotlib.path import Path as PlotPath
from matplotlib.text import Text


COLUMN_SINGLE_MM = 88.0
COLUMN_DOUBLE_MM = 180.0
MM_TO_INCH = 1.0 / 25.4

_TERMS = {
    "deck_x": ("甲板 x (m)", "Deck x (m)"),
    "deck_y": ("甲板 y (m)", "Deck y (m)"),
    "boundary": ("甲板边界", "Deck boundary"),
    "obstacles": ("实体障碍", "Solid obstacles"),
    "bay": ("泊位槽", "Bay"),
    "station_bay": ("目标泊位槽", "Target bay"),
    "station_support": ("保障位(占位矩形)", "Support station (rect.)"),
    "station_takeoff": ("起飞位(占位矩形)", "Takeoff station (rect.)"),
    "station_parking_empty": ("空闲停机位(剪影)", "Empty parking (silhouette)"),
    "station_island": ("岛式上层建筑", "Island obstacle"),
    "station_parking_occupied": ("在位停机位(剪影)", "Occupied parking (silhouette)"),
    "key_tractor": ("无杆牵引车(关键节点)", "Towbarless tractor (key pose)"),
    "key_trailer": ("被牵引机体(关键节点)", "Towed body (key pose)"),
    "path_title": ("规划轨迹与扫掠包络", "Planned paths and swept envelopes"),
    "wait": ("等待 (s)", "Wait\n(s)"),
    "method": ("方法", "Method"),
    "clearance": ("净距 (m)", "Clearance\n(m)"),
    "edge": ("边距 (m)", "Edge\n(m)"),
    "area": ("面积 (m²)", "Area\n(m²)"),
    "beta_max": ("最大 |β| (°)", "Max |β|\n(°)"),
    "no_plan": ("无可用规划轨迹", "No available plan"),
    "time": ("出发后时间 (s)", "Time since departure (s)"),
    "simulation_time": ("仿真时间 t (s)", "Simulation time t (s)"),
    "wave_title": ("(a) 波浪生成器波浪幅度（波面高程）", "(a) Wave generator amplitude (surface elevation)"),
    "wave_amplitude": ("波浪幅度 η (m)", "Wave amplitude η (m)"),
    "deck_motion_title": ("(b) 同步甲板三自由度运动响应", "(b) Synchronized deck 3-DOF motion response"),
    "deck_angles": ("横摇 φ / 纵摇 θ (°)", "Roll φ / Pitch θ (°)"),
    "deck_heave": ("升沉位移 z_D (m)", "Heave z_D (m)"),
    "roll": ("横摇", "Roll"),
    "pitch": ("纵摇", "Pitch"),
    "heave": ("升沉", "Heave"),
    "tracking_title": ("跟踪误差与终点验收", "Tracking errors and terminal acceptance"),
    "forward": ("前进", "Forward"),
    "hold": ("静止保持", "Hold"),
    "reverse": ("倒车", "Reverse"),
    "perp": ("横向误差 (m)", "Lateral error (m)"),
    "parallel": ("纵向误差 (m)", "Longitudinal error (m)"),
    "heading": ("航向误差 (°)", "Heading error (°)"),
    "beta": ("铰接角误差 (°)", "Articulation error (°)"),
    "ref_offset": ("终点相对参考轨迹", "Terminal offset from reference"),
    "target_offset": ("终点相对泊位目标", "Terminal offset from target"),
    "acceptance": ("位置容差 0.5 m", "Position tolerance 0.5 m"),
    "heading_band": ("航向容差 ±1°", "Heading tolerance ±1°"),
    "terminal_heading": ("终点航向误差 (°)", "Terminal heading error (°)"),
    "terminal_heading_abs": ("终点航向误差绝对值 (°)", "Absolute terminal heading error (°)"),
    "stats_cont": ("位置 n={n}，HL={hl:.3g} m，95% CI [{lo:.3g}, {hi:.3g}] m，Holm p={p:.3g}",
                   "Position n={n}, HL={hl:.3g} m, 95% CI [{lo:.3g}, {hi:.3g}] m, Holm p={p:.3g}"),
    "stats_binary": ("达标率 n={n}，精确 McNemar p={raw:.3g}，Holm p={p:.3g}",
                     "Pass n={n}, exact McNemar p={raw:.3g}, Holm p={p:.3g}"),
    "response_title": ("控制响应、轮载与附着需求", "Control response, wheel loads and adhesion demand"),
    "steering": ("转角 δ (°)", "Steering δ (°)"),
    "drive": ("驱动力 Fd (kN)", "Drive force Fd (kN)"),
    "load": ("轮载 N (kN)", "Wheel load N (kN)"),
    "rho": ("峰值单轮附着 ρ", "Peak wheel adhesion ρ"),
    "planning_limit": ("规划限值 0.85", "Planning limit 0.85"),
    "adhesion_limit": ("附着极限 1.0", "Adhesion limit 1.0"),
    "diagnostic": ("诊断范数", "Diagnostic norm"),
    "xi": ("‖ξ‖ 状态偏差", "‖ξ‖ State deviation"),
    "eta": ("‖η‖ 预报变化", "‖η‖ Preview change"),
    "wheel_fl": ("前左", "Front L"),
    "wheel_fr": ("前右", "Front R"),
    "wheel_rl": ("后左", "Rear L"),
    "wheel_rr": ("后右", "Rear R"),
    "wheel_al": ("挂车左", "Trailer L"),
    "wheel_ar": ("挂车右", "Trailer R"),
    "total_time": ("总耗时 (s)", "Total time (s)"),
    "rho_crit": ("关键窗峰值附着 ρ", "Peak adhesion\nin window"),
    "pareto_front": ("帕累托前沿", "Pareto frontier"),
    "threshold": ("等待激活阈值", "Waiting activation threshold"),
    "activation_rate": ("激活比例", "Activation rate"),
    "threshold_value": ("阈值", "Threshold"),
    "mu": ("附着系数 μ", "Friction coefficient μ"),
    "predictor_title": ("预报误差与有效视界", "Forecast errors and valid horizon"),
    "horizon": ("预报时距 τ (s)", "Forecast horizon τ (s)"),
    "rmse": ("均方根误差 ({unit})", "RMSE ({unit})"),
    "rmse_generic": ("均方根误差", "RMSE"),
    "mismatch": ("跨海况 {name}", "Cross-sea-state {name}"),
    "external": ("外部平台 {name}", "External platform {name}"),
    "sea_level": ("海况 {name}", "Sea state {name}"),
    "valid_horizon": ("严格视界 Hd", "Strict horizon Hd"),
    "sigma_y": ("观测标准差 σy", "Observed standard deviation σy"),
    "Direct-VAR": ("直接 VAR", "Direct-VAR"),
    "Recursive-VAR": ("递推 VAR", "Recursive-VAR"),
    "Wiener": ("维纳", "Wiener"),
    "RBF-KELM": ("RBF-KELM", "RBF-KELM"),
    "ZOH": ("零阶保持", "ZOH"),
    "Zero-Mean": ("零均值", "Zero-Mean"),
    "Damped-Hold": ("衰减保持", "Damped-Hold"),
    "OnlineAdaptiveRidgeVAR": ("在线自适应 VAR", "Online adaptive VAR"),
    "P_flat": ("平甲板几何规划", "Flat-Deck Geometric"),
    "P0": ("零阶瞬时风险规划", "Frozen-Deck Risk"),
    "P_env": ("空间统计包络规划", "Stationary-Envelope Risk"),
    "P1": ("VAR预报同伦STDP", "VAR-Forecast STDP"),
    "P_oracle": ("真值波场STDP上界", "Oracle-Wave STDP"),
    "C_kin": ("纯追踪-倒车LQ控制", "Pure Pursuit + Rev. LQ"),
    "C0_zoh": ("零阶保持甲板NMPC", "ZOH-Deck NMPC"),
    "C0_mean": ("平甲板均值NMPC", "Zero-Mean NMPC"),
    "C1": ("VAR前馈预测NMPC", "VAR-Preview NMPC"),
    "C_oracle": ("真值前馈NMPC上界", "Oracle-Preview NMPC"),
    "track": ("试验组别", "Track"),
    "scene_id": ("场景", "Scene"),
    "sea_state": ("海况", "Sea state"),
    "group": ("方法组", "Group"),
    "n_total": ("总试次", "Trials"),
    "plan_fail_rate": ("规划失败率", "Plan failure"),
    "offload_rate": ("车轮卸载率", "Wheel offload"),
    "instability_rate": ("失稳率", "Instability"),
    "collision_rate": ("碰撞率", "Collision"),
    "deck_violation_rate": ("甲板越界率", "Deck violation"),
    "hold_fail_rate": ("静止保持失败率", "Hold failure"),
    "solver_fail_rate": ("控制求解失败率", "Solver failure"),
    "terminal_pass_rate": ("终点达标率", "Terminal pass"),
    "plan_time_median_s": ("规划中位耗时 (s)", "Median plan time (s)"),
    "control_step_median_ms": ("控制步中位耗时 (ms)", "Median control step (ms)"),
}
_MODE_ALIASES = {"P_ora": "P_oracle", "C_ora": "C_oracle"}
_TERMS.update({alias: _TERMS[key] for alias, key in _MODE_ALIASES.items()})
LABELS = {lang: {key: pair[i] for key, pair in _TERMS.items()} for i, lang in enumerate(("zh", "en"))}
_PALETTE = ("#4d5966", "#0072b2", "#009e73", "#d55e00", "#9e507d", "#a37300", "#376b78", "#7a5c8d")
_PLAN_ORDER = ("P_flat", "P0", "P_env", "P1", "P_oracle")
_MODE_ORDER = ("C_kin", "C0_zoh", "C0_mean", "C1", "C_oracle")
_METHOD_KEYS = {*_PLAN_ORDER, *_MODE_ORDER, *_MODE_ALIASES}
_STATION_STYLES = {
    "bay": dict(facecolor="#c7dded", edgecolor="#406884", linewidth=.8, zorder=1.),
    "support": dict(facecolor="#f9ecd2", edgecolor="#b87c14", linewidth=.65, alpha=.88, zorder=1.2),
    "takeoff": dict(facecolor="#d6ecf7", edgecolor="#0072b2", linewidth=.85, alpha=.92, zorder=1.3),
    "parking_empty": dict(facecolor="#e5eef4", edgecolor="#688296", linestyle="--",
                          linewidth=.55, alpha=.85, zorder=1.4),
    "island": dict(facecolor="#85909b", edgecolor="#343d46", linewidth=.75, alpha=.95, zorder=1.6),
    "parking_occupied": dict(facecolor="#9aa5b0", edgecolor="#3d4752", linewidth=.6, alpha=.94, zorder=1.8),
}
_STATION_ROLE_STYLES = {
    (category, role): style
    for category in ("takeoff", "support", "parking_empty")
    for role, style in (
        ("start", dict(facecolor="#fde0cc", edgecolor="#d55e00", linestyle="-", linewidth=1.2)),
        ("goal", dict(facecolor="#d2f0e4", edgecolor="#008a60", linestyle="-", linewidth=1.15)),
    )
}
_ROLE_INK = {"start": "#b84a00", "goal": "#00704e"}
_KEY_TRAILER = dict(facecolor="#fffdf7", edgecolor="#1d3557", linewidth=.72, alpha=.88, zorder=4.5)
_KEY_TRACTOR = dict(facecolor="#e06d1a", edgecolor="#5e2a00", linewidth=.68, alpha=.95, zorder=5.2)
_PREDICTORS = ("Direct-VAR", "Recursive-VAR", "Wiener", "RBF-KELM", "ZOH", "Zero-Mean", "Damped-Hold",
               "OnlineAdaptiveRidgeVAR")
_DASHES = ("-", "--", "-.", ":", (0, (6, 1, 1, 1)), (0, (3, 1, 1, 1)), "-", "--")
_PHASES = {"forward": "#b7d6ea", "hold": "#ebc96e", "reverse": "#c7b6db"}
_CJK_FONTS = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
              "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans")
_STYLE = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
          "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": .6, "lines.linewidth": 1.1,
          "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "none"}


@dataclass(frozen=True)
class StationOverlay:
    """Deck station geometry with its label anchor and optional endpoint role."""

    station_id: str
    category: str
    polygon: Any
    center: tuple[float, float]
    label: str | None = None
    role: str | None = None


def _publication(function):
    @wraps(function)
    def render(*args, lang="zh", **kwargs):
        if lang not in LABELS:
            raise ValueError("lang must be 'zh' or 'en'")
        available = {font.name for font in fontManager.ttflist}
        fonts = [family for family in _CJK_FONTS if family in available]
        if lang == "en":
            fonts = ["DejaVu Sans", *[font for font in fonts if font != "DejaVu Sans"]]
        with mpl.rc_context({**_STYLE, "font.family": "sans-serif", "font.sans-serif": fonts}):
            fig = function(*args, lang=lang, **kwargs)
            for artist in fig.findobj(Text):
                if artist.get_fontfamily() == ["sans-serif"]:
                    artist.set_fontfamily(fonts)
            return fig
    return render


def _figure(width_mm, height_mm):
    fig = Figure(figsize=(width_mm * MM_TO_INCH, height_mm * MM_TO_INCH), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def save_publication_figure(fig, output_stem, *, dpi=600):
    """Save at the original figure dimensions with embedded PDF fonts."""
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = Path(f"{stem}.pdf"), Path(f"{stem}.png")
    with mpl.rc_context({"pdf.fonttype": 42, "savefig.bbox": None, "axes.unicode_minus": False}):
        fig.savefig(paths[0], format="pdf")
        fig.savefig(paths[1], format="png", dpi=dpi)
    return paths


def _finish(fig, output_stem):
    if output_stem is not None:
        save_publication_figure(fig, output_stem)
    return fig


def _geometry(ax, geometry, **style):
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        polygon = orient(geometry)
        rings = (polygon.exterior, *polygon.interiors)
        paths = [PlotPath(np.asarray(ring.coords), closed=True) for ring in rings]
        ax.add_patch(PathPatch(PlotPath.make_compound_path(*paths), **style))
    elif hasattr(geometry, "geoms"):
        for member in geometry.geoms:
            _geometry(ax, member, **style)
    elif geometry.geom_type in ("LineString", "LinearRing"):
        ax.plot(*np.asarray(geometry.coords).T[:2], color=style["edgecolor"],
                lw=style.get("linewidth", .7), alpha=style.get("alpha", 1))


def _name(key):
    return getattr(key, "value", str(key))


def format_method_label(name, *, lang="zh") -> str:
    """Translate planner and controller names, including combined experiment groups."""
    key = str(_name(name))
    if "+" in key:
        return " + ".join(format_method_label(part.strip(), lang=lang) for part in key.split("+"))
    return LABELS[lang][key] if key in _METHOD_KEYS else key


def _style_for(name, order, fallback):
    key = _name(name)
    key = _MODE_ALIASES.get(key, key)
    i = order.index(key) if key in order else fallback
    return _PALETTE[i % len(_PALETTE)], _DASHES[i % len(_DASHES)]


def _print_value(value, spec=".2f"):
    if pd.isna(value):
        return "—"
    return f"{value:{spec}}" if np.isfinite(value) else "∞" if value > 0 else "-∞"


def _endpoint_label(ax, xy, label, role, *, marker=False):
    color = _ROLE_INK[role]
    if marker:
        ax.scatter(*xy, s=14, color=color, edgecolor="white", linewidth=.5, zorder=6.5)
    ax.annotate(label, xy, xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                color=color, fontsize=6, fontweight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=.2", facecolor="white", edgecolor="none", alpha=.88))


def _draw_station(ax, overlay):
    style = _STATION_STYLES[overlay.category] | _STATION_ROLE_STYLES.get((overlay.category, overlay.role), {})
    _geometry(ax, overlay.polygon, **style)
    label = overlay.label or overlay.station_id
    if overlay.role in _ROLE_INK:
        _endpoint_label(ax, overlay.center, label, overlay.role)
    else:
        x, y = overlay.center
        if overlay.category == "support" and not overlay.polygon.is_empty:
            y = overlay.polygon.bounds[3]
        elif overlay.category == "bay" and not overlay.polygon.is_empty:
            y = overlay.polygon.bounds[1]
        alignment = {"support": "bottom", "bay": "top"}.get(overlay.category, "center")
        ax.text(x, y, label, ha="center", va=alignment, color="#263038", fontsize=5.2, zorder=6,
                path_effects=[withStroke(linewidth=1.1, foreground="white", alpha=.8)])


def _representative_plan(plans):
    preference = ("P1", "P_oracle", "P_env", "P0")

    def rank(item):
        name = _name(item[0])
        name = _MODE_ALIASES.get(name, name)
        return preference.index(name) if name in preference else len(preference)

    return min(reversed(plans), key=rank)[1] if plans else None


def _draw_key_silhouettes(ax, plan, footprints, geometry, diagonal):
    trajectory = plan.trajectory
    states = trajectory.pose
    positions = states[:, :2]
    indices = [0] if len(positions) == 1 else [0, len(positions) - 1]

    def keep(index, spacing):
        if index not in indices and np.all(np.linalg.norm(positions[indices] - positions[index], axis=1) >= spacing):
            indices.append(index)

    for log in plan.checkpoint_logs:
        keep(int(np.argmin(np.abs(trajectory.t - log.t_c))), .08 * diagonal)
    keep(int(np.argmax(np.abs(trajectory.beta))), .14 * diagonal)
    for index in sorted(indices):
        pose = reconstruct_pose(states[index], geometry)
        _geometry(ax, place_polygon(footprints.trailer_polygon, pose.p_M, trajectory.psi_A[index]), **_KEY_TRAILER)
        _geometry(ax, place_polygon(footprints.tractor_polygon, pose.p_H, pose.psi_T), **_KEY_TRACTOR)
        ax.scatter(*pose.p_H, color="#1d3557", s=6, zorder=5.6)


def _with_title_suffix(title, suffix):
    if not suffix:
        return title
    separator = " " if suffix.startswith(("(", "（")) else " — "
    return title + separator + suffix


@_publication
def plot_path_planning_results(scene, footprints, plant_config, plans_by_panel, *, lang="zh",
                               output_stem=None, bay=None, station_overlays=None,
                               show_key_silhouettes=True, start_label=None, goal_label=None, width_mm=None,
                               title_suffix: str = ""):
    """Plot one method mapping or a mapping of one or two panel labels to method mappings.

    A numeric panel label denotes encounter heading in degrees. A supplied bay
    polygon (or scene.bay) provides the parking-bay outline.
    Station overlays add categorized geometry and can supply the endpoint labels.
    """
    terms = LABELS[lang]
    panels = plans_by_panel
    if not panels or all(isinstance(plan, PlanResult) for plan in panels.values()):
        panels = {None: panels}
    if len(panels) > 2:
        raise ValueError("Provide one or two planning panels")
    overlays = tuple(station_overlays) if station_overlays is not None else ()
    categories = {overlay.category for overlay in overlays}
    roles = {overlay.role for overlay in overlays}
    draw_solids = not categories.intersection({"island", "parking_occupied"})
    bay = getattr(scene, "bay", None) if bay is None else bay
    if "bay" in categories:
        bay = None
    deck_style = (dict(facecolor="#f4f6f7", edgecolor="#4c5864", linewidth=.75, zorder=.5) if overlays else
                  dict(facecolor="#f4f6f7", edgecolor="#64717e", linewidth=.7))
    solid_style = dict(facecolor="#9ba3aa", edgecolor="#424951", linewidth=.55)
    handles = [Patch(**deck_style, label=terms["boundary"])]
    if draw_solids:
        handles.append(Patch(**solid_style, label=terms["obstacles"]))
    if bay is not None:
        handles.append(Patch(facecolor="#c7dded", edgecolor="#406884", label=terms["bay"]))
    handles.extend(Patch(**style, label=terms[f"station_{category}"])
                   for category, style in _STATION_STYLES.items() if category in categories)
    markers = ("o", "s", "^")
    handles.extend(Line2D([], [], color="#4d5966", marker=marker, ls="none", ms=3.3, label=f"ckpt{i}")
                   for i, marker in enumerate(markers, start=1))
    plotted = {heading: [(mode, plan, *_style_for(mode, _PLAN_ORDER, i))
                         for i, (mode, plan) in enumerate(plans.items())
                         if plan.trajectory is not None and len(plan.trajectory.t)]
               for heading, plans in panels.items()}
    planner_handles = {}
    for plans in plotted.values():
        for line in _mode_handles(plans, lang=lang):
            planner_handles.setdefault(line.get_label(), line)
    handles.extend(planner_handles.values())
    if show_key_silhouettes and planner_handles:
        handles.extend([Patch(**_KEY_TRACTOR, label=terms["key_tractor"]),
                        Patch(**_KEY_TRAILER, label=terms["key_trailer"])])
    if width_mm is None:
        width_mm = COLUMN_DOUBLE_MM if len(panels) > 1 or overlays else COLUMN_SINGLE_MM
    width_mm = float(width_mm)
    ncols = 4 if width_mm >= COLUMN_DOUBLE_MM else 2
    legend_rows = (len(handles) + ncols - 1) // ncols
    fig = _figure(width_mm, 108)
    grid = fig.add_gridspec(3, len(panels), height_ratios=[.11 * legend_rows + .06, 1, .54])
    _legend_axis(fig.add_subplot(grid[0, :]), handles, ncols=ncols)
    fig.suptitle(_with_title_suffix(terms["path_title"], title_suffix), fontsize=9)
    xmin, ymin, xmax, ymax = scene.deck.bounds
    diagonal = np.hypot(xmax - xmin, ymax - ymin)
    for column, (heading, plans) in enumerate(plotted.items()):
        ax, summary = fig.add_subplot(grid[1, column]), fig.add_subplot(grid[2, column])
        _geometry(ax, scene.deck, **deck_style)
        _geometry(ax, bay, facecolor="#c7dded", edgecolor="#406884", linewidth=.7)
        if draw_solids:
            _geometry(ax, scene.solids, **solid_style)
        for overlay in overlays:
            _draw_station(ax, overlay)
        rows, colors = [], []
        for mode, plan, color, dash in plans:
            trajectory = plan.trajectory
            pose = reconstruct_pose(trajectory.pose, plant_config.geometry)
            trailer = footprints._batch_polygons(footprints.trailer_polygon, pose.p_M, trajectory.psi_A)
            tractor = footprints._batch_polygons(footprints.tractor_polygon, pose.p_H, pose.psi_T)
            envelope = shapely.union_all(np.concatenate((trailer, tractor)))
            _geometry(ax, envelope, facecolor=color, edgecolor="none", alpha=.15, zorder=2)
            ax.plot(trajectory.x_M, trajectory.y_M, color=color, ls=dash, zorder=3)
            if np.any(np.diff(trajectory.t) <= 0):
                raise ValueError("Plan trajectory times must be strictly increasing")
            for j, log in enumerate(plan.checkpoint_logs):
                x = np.interp(log.t_c, trajectory.t, trajectory.x_M)
                y = np.interp(log.t_c, trajectory.t, trajectory.y_M)
                ax.scatter(x, y, s=11, marker=markers[j % len(markers)], color=color, zorder=4)
            rows.append([format_method_label(mode, lang=lang), _print_value(plan.min_solid_clearance_m),
                         _print_value(plan.min_deck_edge_margin_m), _print_value(plan.swept_area_m2, ".1f"),
                         _print_value(np.rad2deg(np.max(np.abs(trajectory.beta))), ".1f"),
                         _print_value(plan.wait_time_switch_s, ".1f")])
            colors.append(color)
        representative = _representative_plan([(mode, plan) for mode, plan, _, _ in plans])
        if representative is not None:
            if show_key_silhouettes:
                _draw_key_silhouettes(ax, representative, footprints, plant_config.geometry, diagonal)
            trajectory = representative.trajectory
            for role, label, index in (("start", start_label, 0), ("goal", goal_label, -1)):
                if label is not None and role not in roles:
                    _endpoint_label(ax, (trajectory.x_M[index], trajectory.y_M[index]), label, role, marker=True)
        if heading is not None:
            ax.set_title(f"χ = {heading:+g}°" if isinstance(heading, (int, float, np.number)) else str(heading))
        ax.set(xlim=(xmin - .03*(xmax-xmin), xmax + .03*(xmax-xmin)),
               ylim=(ymin - .05*(ymax-ymin), ymax + .05*(ymax-ymin)),
               xlabel=terms["deck_x"], ylabel=terms["deck_y"], aspect="equal")
        summary.set_axis_off()
        if rows:
            names = [terms[key] for key in ("method", "clearance", "edge", "area", "beta_max", "wait")]
            table = summary.table(cellText=rows, colLabels=names, cellLoc="center",
                                  colWidths=(.34, .15, .12, .12, .14, .13), loc="upper center")
            table.auto_set_font_size(False)
            table.set_fontsize(6.)
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor("#d9dee3")
                cell.set_linewidth(.35)
                cell.get_text().set_fontfamily(mpl.rcParams["font.sans-serif"])
                if row == 0:
                    if lang == "en":
                        cell.set_height(1.55 * cell.get_height())
                    cell.set_facecolor("#edf1f4")
                elif col == 0:
                    cell.PAD = .025
                    cell.get_text().set_color(colors[row-1])
        else:
            summary.text(.5, .75, terms["no_plan"], ha="center")
    return _finish(fig, output_stem)


def _track_styles(results):
    order = {mode: i for i, mode in enumerate(_MODE_ORDER)}
    items = sorted(results.items(), key=lambda pair: order.get(_name(pair[0]), len(order)))
    return [(name, result, *_style_for(name, _MODE_ORDER, i))
            for i, (name, result) in enumerate(items) if result is not None]


def _legend_axis(ax, handles, *, ncols=5, **kwargs):
    ax.set_axis_off()
    if handles:
        ax.legend(handles=handles, ncols=min(ncols, len(handles)), loc="center", frameon=False, **kwargs)


def _mode_handles(styles, *, lang):
    return [Line2D([], [], color=color, ls=dash, label=format_method_label(mode, lang=lang))
            for mode, _, color, dash in styles]


def _phase_shading(ax, result):
    phase = np.asarray(result.phase)[:-1]
    t = result.t - result.t[0]
    for first, last in _runs(phase):
        if phase[first] in _PHASES:
            ax.axvspan(t[first], t[last], color=_PHASES[phase[first]], alpha=.23, linewidth=0)


def _runs(values):
    cuts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return zip(cuts[:-1], cuts[1:]) if len(values) else ()


def _terminal_offsets(result, snapshot, plant_config):
    if snapshot is None or plant_config is None:
        return result.e_parallel_m, result.e_perp_m, result.terminal_e_psi_deg
    geometry = plant_config.geometry
    target = snapshot.x8[-1] if snapshot.terminal_target is None else snapshot.terminal_target
    difference = reconstruct_pose(result.x8_actual, geometry).p_E - reconstruct_pose(target, geometry).p_E
    c, s = np.cos(target[2]), np.sin(target[2])
    angle = np.rad2deg(wrap_angle(result.x8_actual[-1, 2] - target[2]))
    return difference @ [c, s], difference @ [-s, c], angle


def _stats_text(annotations, terms):
    if isinstance(annotations, str):
        return annotations
    if not isinstance(annotations, Mapping):
        return "\n".join(map(str, annotations))
    if "Q3_tracking" not in annotations:
        return "\n".join(f"{name} = {value}" for name, value in annotations.items())
    q3 = annotations["Q3_tracking"]
    holm = annotations.get("holm")
    adjusted = {} if holm is None else dict(zip(annotations["primary_tests"], holm.p_adjusted))
    lines = []
    continuous = q3.get("terminal_e_p_m")
    if continuous is not None:
        lo, hi = continuous.bootstrap_ci
        lines.append(terms["stats_cont"].format(n=continuous.n_valid, hl=continuous.hodges_lehmann,
                     lo=lo, hi=hi, p=adjusted.get("Q3_tracking.terminal_e_p_m", np.nan)))
    binary = q3.get("terminal_passed")
    if binary is not None:
        lines.append(terms["stats_binary"].format(n=binary.n_total, raw=binary.p_value,
                     p=adjusted.get("Q3_tracking.terminal_passed", np.nan)))
    return "\n".join(lines)


@_publication
def plot_tracking_error_comparison(results_by_mode, *, stats_annotations=None, lang="zh",
                                   output_stem=None, snapshot=None, plant_config=None, title_suffix: str = ""):
    """Plot reference-relative errors and terminal acceptance on a common time base.

    Supplying the snapshot and plant config locates the true evaluation point
    relative to the terminal target. The default XY panel shows reference-knot
    offsets and the heading panel uses the result's absolute terminal error.
    """
    terms = LABELS[lang]
    styles = _track_styles(results_by_mode)
    target_relative = snapshot is not None and plant_config is not None
    fig = _figure(COLUMN_DOUBLE_MM, 151 if stats_annotations is not None else 140)
    fig.suptitle(_with_title_suffix(terms["tracking_title"], title_suffix), fontsize=9)
    context_handles = []
    if styles:
        phases = set(styles[0][1].phase)
        context_handles.extend(Patch(facecolor=color, alpha=.5, label=terms[phase])
                               for phase, color in _PHASES.items() if phase in phases)
    context_handles.extend(Patch(fc="#dce8ec", ec="#708b97", lw=.65, ls=dash, label=terms[name])
                           for name, dash in (("acceptance", "--"), ("heading_band", "-")))
    heights = [.17 * (1 + (len(styles) + 2) // 3) + .08, 1, 1, 1.36]
    if stats_annotations is not None:
        heights.append(.34)
    grid = fig.add_gridspec(len(heights), 2, height_ratios=heights)
    legend = fig.add_subplot(grid[0, :])
    _legend_axis(legend, context_handles, bbox_to_anchor=(.5, .78 if styles else .5))
    if styles:
        legend.add_artist(legend.get_legend())
        _legend_axis(legend, _mode_handles(styles, lang=lang), ncols=3, bbox_to_anchor=(.5, .28))
    series = (("perp", "e_perp_m", False), ("parallel", "e_parallel_m", False),
              ("heading", "e_psi_rad", True), ("beta", "e_beta_rad", True))
    first = None
    for i, (label, field, degrees) in enumerate(series):
        axis = fig.add_subplot(grid[1+i//2, i%2], sharex=first)
        first = axis if first is None else first
        if styles:
            _phase_shading(axis, styles[0][1])
        for _, result, color, dash in styles:
            values = getattr(result, field)
            axis.plot(result.t - result.t[0], np.rad2deg(values) if degrees else values, color=color, ls=dash)
        axis.axhline(0, color="#74808a", lw=.5, zorder=1)
        axis.set_ylabel(terms[label])
        if i >= 2:
            axis.set_xlabel(terms["time"])
        else:
            axis.tick_params(labelbottom=False)
    xy = fig.add_subplot(grid[3, 0])
    angles = fig.add_subplot(grid[3, 1])
    xy.add_patch(Circle((0, 0), .5, fc="#dce8ec", ec="#708b97", lw=.75,
                        ls="--", label=terms["acceptance"]))
    xy.plot(0, 0, "+", c="#65747d", ms=5)
    angles.axhspan(-1., 1., fc="#dce8ec", ec="#708b97", lw=.6, label=terms["heading_band"])
    extent = .6
    for i, (_, result, color, dash) in enumerate(styles):
        parallel, lateral, angle = _terminal_offsets(result, snapshot, plant_config)
        tail = result.t >= result.t[-1] - min(1., np.ptp(result.t) * .15)
        xy.plot(parallel[tail], lateral[tail], color=color, ls=dash, alpha=.65)
        xy.scatter(parallel[-1], lateral[-1], marker="o", s=13, color=color, zorder=3)
        angles.scatter(i, angle, color=color, s=19, zorder=3)
        for final in (parallel[-1], lateral[-1]):
            if np.isfinite(final):
                extent = max(extent, abs(final) * 1.10)
    xy.set(xlabel=terms["parallel"], ylabel=terms["perp"], xlim=(-extent, extent), ylim=(-extent, extent),
           aspect="equal", title=terms["target_offset" if target_relative else "ref_offset"])
    angles.set_ylabel(terms["terminal_heading" if target_relative else "terminal_heading_abs"])
    angles.set_xticks(range(len(styles)), [format_method_label(mode, lang=lang) for mode, *_ in styles],
                     rotation=16, ha="right", fontsize=6.3, rotation_mode="anchor")
    if stats_annotations is not None:
        text_ax = fig.add_subplot(grid[4, :])
        text_ax.set_axis_off()
        lines = _stats_text(stats_annotations, terms).splitlines()
        text_ax.text(0, .95, "\n".join(fill(line, width=105) for line in lines), va="top", fontsize=7)
    return _finish(fig, output_stem)


def _plot_pareto(ax, df, terms):
    columns = ["total_time_s", "peak_rho_crit_window"]
    values = df[columns].apply(pd.to_numeric, errors="coerce")
    t, rho = values.loc[np.isfinite(values).all(axis=1)].to_numpy().T
    ax.scatter(t, rho, color=_PALETTE[1], alpha=.7, s=13)
    order = np.lexsort((rho, t))
    if len(order):
        sorted_rho = rho[order]
        best = np.r_[True, sorted_rho[1:] < np.minimum.accumulate(sorted_rho[:-1])]
        front = order[best]
        ax.plot(t[front], rho[front], "o-", ms=2, color=_PALETTE[3], label=terms["pareto_front"])
        _panel_legend(ax)
    ax.set(xlabel=terms["total_time"], ylabel=terms["rho_crit"])


def _plot_threshold(fig, ax, df, terms):
    sources = ("activation_rate", "activated", "activation_threshold", "effect_activated",
               "wait_time_switch_s")
    metric = next((name for name in sources if name in df), None)
    if metric is None:
        raise ValueError("threshold_df requires an activation indicator, rate, threshold, or wait time")
    df = df.loc[:, ["sea_state", "mu", metric]].copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    if metric == "wait_time_switch_s":
        df[metric] = df[metric].gt(0).where(df[metric].notna())
    grid = df.pivot_table(index="sea_state", columns="mu", values=metric, dropna=False, observed=True)
    ax.set(xlabel=terms["mu"], ylabel=terms["sea_state"], title=terms["threshold"])
    if grid.empty:
        return
    is_rate = metric != "activation_threshold"
    data = grid.to_numpy(dtype=float)
    image = ax.pcolormesh(np.arange(len(grid.columns)+1)-.5, np.arange(len(grid.index)+1)-.5,
                          np.ma.masked_invalid(data), cmap="cividis", shading="flat",
                          vmin=0 if is_rate else None, vmax=1 if is_rate else None)
    ax.set_xticks(np.arange(len(grid.columns)), [str(value) for value in grid.columns])
    ax.set_yticks(np.arange(len(grid.index)), [str(value) for value in grid.index])
    if grid.size <= 40:
        for (i, j), value in np.ndenumerate(data):
            if np.isfinite(value):
                color = "white" if image.norm(value) < .48 else "black"
                ax.text(j, i, f"{value:.2g}", ha="center", va="center", color=color, fontsize=6)
    bar = fig.colorbar(image, cax=ax.inset_axes([1.035, 0., .045, 1.]),
                       label=terms["activation_rate" if is_rate else "threshold_value"])
    if bar.solids is not None:
        bar.solids.set_rasterized(False)


def _panel_legend(ax, *, handles=None, ncols=2):
    ax.legend(handles=handles, ncols=ncols, loc="lower left", bbox_to_anchor=(0, 1.015),
              borderaxespad=0, frameon=False, columnspacing=1.)


@_publication
def plot_control_response_and_pareto(tracking_results, *, pareto_df=None, threshold_df=None,
                                     lang="zh", output_stem=None, title_suffix: str = ""):
    """Plot controls and measured plant responses with optional sweep panels."""
    terms = LABELS[lang]
    styles = _track_styles(tracking_results)
    panels = 5 + (pareto_df is not None) + (threshold_df is not None)
    n_rows = (panels + 1) // 2
    fig = _figure(COLUMN_DOUBLE_MM, 22 + n_rows * 38)
    fig.set_layout_engine(None)
    right = .92 if threshold_df is not None and pareto_df is None else .975
    fig.subplots_adjust(left=.105, right=right, bottom=.095, top=.845, wspace=.34, hspace=.98)
    grid = fig.add_gridspec(n_rows, 2)
    fig.suptitle(_with_title_suffix(terms["response_title"], title_suffix), fontsize=9, y=.98)
    _legend_axis(fig.add_axes([.08, .865, .84, .08]), _mode_handles(styles, lang=lang), ncols=3)
    # Use a shared time scale for the five response panels.
    first = None
    axes = []
    for i in range(panels):
        ax = fig.add_subplot(grid[i//2, i%2], sharex=first if i < 5 else None)
        first = ax if first is None else first
        axes.append(ax)
    steering, drive, loads, adhesion, diagnostic = axes[:5]
    wheel_keys = ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr", "wheel_al", "wheel_ar")
    wheel_colors = ("#0072b2", "#567d9d", "#a74a16", "#d78a37", "#008466", "#668c63")
    wheel_handles = [Line2D([], [], color=col, label=terms[key]) for key, col in zip(wheel_keys, wheel_colors)]
    for _, result, color, dash in styles:
        time = result.t - result.t[0]
        steering.plot(time, np.rad2deg(result.u_cmd[:, 1]), color=color, ls=dash)
        drive.plot(time, result.u_cmd[:, 0] / 1000, color=color, ls=dash)
        for i, wheel_color in enumerate(wheel_colors):
            loads.plot(time, result.wheel_loads_6[:, i] / 1000, color=wheel_color, ls=dash, alpha=.8)
        adhesion.plot(time, result.rho_wheel_max, color=color, ls=dash)
        diagnostic.plot(time[:-1], result.xi_norm[:-1], color=color)
        diagnostic.plot(time[:-1], result.eta_norm[:-1], color=color, ls=":", alpha=.8)
    if styles:
        _panel_legend(loads, handles=wheel_handles, ncols=3)
    for rho, dash, key in ((.85, "--", "planning_limit"), (1., ":", "adhesion_limit")):
        adhesion.axhline(rho, c="#455560", ls=dash, lw=.75, label=terms[key])
    _panel_legend(adhesion)
    _panel_legend(diagnostic, handles=[Line2D([], [], color="#586874", label=terms["xi"]),
                                      Line2D([], [], color="#586874", ls=":", label=terms["eta"])])
    for ax, key in zip(axes[:5], ("steering", "drive", "load", "rho", "diagnostic")):
        ax.set(xlabel=terms["time"], ylabel=terms[key])
        ax.grid(axis="y", color="#e0e5e8", lw=.5)
        ax.set_axisbelow(True)
    if pareto_df is not None:
        _plot_pareto(axes[5], pareto_df, terms)
    if threshold_df is not None:
        _plot_threshold(fig, axes[-1], threshold_df, terms)
    return _finish(fig, output_stem)


@_publication
def plot_wave_and_deck_motion(motion, *, sea_state=None, t_window=(120.0, 240.0), dt=0.10,
                              title_suffix="", lang="zh", output_stem=None):
    """Show wave elevation and the simultaneous deck response on the same grid."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    count = max(1, round(motion.period / dt))
    step = dt if np.isclose(count * dt, motion.period, rtol=0., atol=1e-9) else motion.period / count
    time, values = motion.sample_grid(step)
    if t_window is None:
        t_window = (0., min(120., motion.period))
    start, end = np.clip(t_window, 0., motion.period)
    selected = (time >= start) & (time <= end)
    if not np.any(selected):
        raise ValueError("t_window contains no synchronized motion samples")
    t = time[selected]
    eta, heave, roll, pitch = values[selected, :4].T
    roll, pitch = np.rad2deg(roll), np.rad2deg(pitch)
    terms = LABELS[lang]

    fig = _figure(COLUMN_DOUBLE_MM, 106.)
    wave, deck = fig.subplots(2, 1, sharex=True)
    right = deck.twinx()
    wave.plot(t, eta, color="#0072b2", lw=1.05)
    wave.fill_between(t, 0., eta, color="#0072b2", alpha=.14)
    stats = []
    if sea_state is not None:
        hs, t1 = sea_state.height, sea_state.period
        stats.extend([f"Hs = {hs:.2f} m", f"T1 = {t1:.2f} s"])
        wave.axhline(hs / 2, color="#5a6772", ls="--", lw=.75, label="±Hs/2")
        wave.axhline(-hs / 2, color="#5a6772", ls="--", lw=.75)
        wave.legend(loc="upper right", framealpha=.9)
    stats.extend([rf"$4\sigma_\eta$ = {4 * np.std(eta):.2f} m", f"max|η| = {np.max(np.abs(eta)):.2f} m"])
    title = " ".join(part for part in (terms["wave_title"], title_suffix) if part)
    wave.set_title(title + "\n" + "   ".join(stats), loc="left")
    wave.set_ylabel(terms["wave_amplitude"])

    lines = []
    for ax, channel, data, unit, color, lw, dash in (
        (deck, "roll", roll, "°", "#d55e00", 1.05, "-"),
        (deck, "pitch", pitch, "°", "#009e73", 1., "--"),
        (right, "heave", heave, "m", "#6a4c93", .95, "-."),
    ):
        rms = np.sqrt(np.mean(data**2))
        line, = ax.plot(t, data, color=color, lw=lw, ls=dash, label=f"{terms[channel]} (RMS {rms:.2f} {unit})")
        lines.append(line)
    deck.set_title(terms["deck_motion_title"], loc="left", pad=19.)
    _panel_legend(deck, handles=lines, ncols=3)
    deck.set(xlabel=terms["simulation_time"], ylabel=terms["deck_angles"])
    right.set_ylabel(terms["deck_heave"])
    if end > start:
        deck.set_xlim(start, end)
    for ax in (wave, deck):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e5e8", lw=.5)
    return _finish(fig, output_stem)


def _report_value(report, name, default=None):
    return report.get(name, default) if isinstance(report, Mapping) else getattr(report, name, default)


def _report_items(reports, key):
    if reports is None:
        return []
    if isinstance(reports, Mapping) and "rmse" not in reports:
        return [(key, name, report) for name, report in reports.items()]
    return [(key, "", reports)]


@_publication
def plot_predictor_horizon_benchmark(sea_state_reports, *, external_reports=None, mismatch_reports=None,
                                     lang="zh", output_stem=None, channel=0):
    """Plot one channel per report so RMSE retains its physical units.

    Use the channel index or a name such as 'roll_rad'. The default shows heave
    for the standard PredictionBenchmark channel ordering.
    """
    terms = LABELS[lang]
    reports = (_report_items(sea_state_reports, "sea_level") + _report_items(mismatch_reports, "mismatch")
               + _report_items(external_reports, "external"))
    cols = 2 if len(reports) > 1 else 1
    n_rows = max(1, (len(reports) + cols - 1) // cols)
    fig = _figure(COLUMN_SINGLE_MM if cols == 1 else COLUMN_DOUBLE_MM, 29 + 44*n_rows)
    grid = fig.add_gridspec(n_rows+1, cols, height_ratios=[.52] + [1]*n_rows)
    fig.suptitle(terms["predictor_title"], fontsize=9)
    legend = fig.add_subplot(grid[0, :])
    handles = {}
    for i, (kind, name, report) in enumerate(reports):
        ax = fig.add_subplot(grid[1+i//cols, i%cols])
        t = np.asarray(_report_value(report, "leads_s"))
        channels = tuple(_report_value(report, "channels", ())) or (
            "heave_m", "roll_rad", "pitch_rad", "heave_rate_m/s", "roll_rate_rad/s", "pitch_rate_rad/s",
            "heave_acc_m/s²", "roll_acc_rad/s²", "pitch_acc_rad/s²",
        )
        j = channels.index(channel) if isinstance(channel, str) else channel
        channel_name = channels[j]
        unit = channel_name.rsplit("_", 1)[-1] if "_" in channel_name else None
        for k, (method, series) in enumerate(_report_value(report, "rmse").items()):
            series = np.asarray(series)
            values = series if series.ndim == 1 else series[:, j]
            color, dash = _style_for(method, _PREDICTORS, k)
            line, = ax.plot(t, values, color=color, ls=dash, label=terms.get(method, method))
            handles[method] = line
        sigma = _report_value(report, "sigma_y")
        if sigma is not None:
            sigma = np.asarray(sigma)
            handles["sigma_y"] = ax.axhline(sigma.item() if sigma.ndim == 0 else sigma[j], color="#777777",
                                            ls=(0, (1, 1)), lw=.65, label=terms["sigma_y"])
        horizon = _report_value(report, "H_d")
        if horizon is not None and np.isfinite(horizon):
            handles["valid_horizon"] = ax.axvline(horizon, color="#252525", ls="--", lw=.75,
                                                  label=terms["valid_horizon"])
        ax.set(xlabel=terms["horizon"], ylabel=terms["rmse"].format(unit=unit) if unit else terms["rmse_generic"])
        if name != "":
            ax.set_title(terms[kind].format(name=name))
        ax.grid(axis="y", color="#e0e5e8", lw=.5)
        ax.set_axisbelow(True)
    order = (*_PREDICTORS, "sigma_y", "valid_horizon")
    legend_order = [handles[key] for key in order if key in handles]
    legend_order.extend(handles[key] for key in handles if key not in order)
    _legend_axis(legend, legend_order, ncols=3 if cols == 1 else 5)
    return _finish(fig, output_stem)


def format_support_summary_table(summary_df, *, lang="zh", output_csv=None, output_md=None):
    """Translate table headers and format full-denominator rates for publication."""
    terms = LABELS[lang]
    columns = (*SUMMARY_KEYS, *SUMMARY_METRICS)
    table = summary_df.reindex(columns=columns).copy()
    table["group"] = table["group"].map(lambda value: format_method_label(value, lang=lang), na_action="ignore")
    display = table.copy()
    for name in SUMMARY_METRICS:
        spec = ".1%" if name.endswith("_rate") else ".0f" if name == "n_total" else ".3f"
        display[name] = display[name].map(lambda value: _print_value(value, spec))
    display = display.rename(columns=terms)

    def md_row(values):
        return "| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in values) + " |"

    lines = [md_row(display.columns), md_row(["---"]*len(SUMMARY_KEYS) + ["---:"]*len(SUMMARY_METRICS))]
    lines.extend(md_row(row) for row in display.itertuples(index=False, name=None))
    markdown = "\n".join(lines) + "\n"
    if output_csv is not None:
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.rename(columns=terms).to_csv(path, index=False, encoding="utf-8-sig")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
    return markdown
