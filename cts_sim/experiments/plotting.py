"""Bilingual figures for the measured quantities in the experiment outputs."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
import os
from pathlib import Path
import sys
from textwrap import fill
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.polygon import orient

from ..config import MODE_ALIASES
from ..dynamics.kinematics import reconstruct_pose, wrap_angle
from ..environment.geometry import place_polygon
from ..planning import PlanResult
from .stats import SUMMARY_KEYS, SUMMARY_METRICS


from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, PathPatch, Rectangle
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
    "plan_rho": ("规划附着\n$\\tilde{\\rho}$", "Plan $\\tilde{\\rho}$"),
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
_MODE_ALIASES = MODE_ALIASES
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


def save_publication_figure(fig, output_stem, *, dpi=600, formats=("pdf", "png")) -> tuple[Path, ...]:
    """Save at the original figure dimensions with embedded PDF fonts."""
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    formats = tuple(formats)
    if any(fmt not in ("pdf", "png", "svg") for fmt in formats):
        raise ValueError("Publication formats must be pdf, png, or svg")
    paths = tuple(Path(f"{stem}.{fmt}") for fmt in formats)
    with mpl.rc_context({"pdf.fonttype": 42, "savefig.bbox": None, "axes.unicode_minus": False}):
        for path, fmt in zip(paths, formats):
            fig.savefig(path, format=fmt, dpi=dpi)
    return paths


def _finish(fig, output_stem, *, dpi=600, formats=("pdf", "png")):
    if output_stem is not None:
        save_publication_figure(fig, output_stem, dpi=dpi, formats=formats)
    return fig


def _geometry(ax, geometry, *, clip=None, **style):
    if geometry is None or geometry.is_empty:
        return
    if clip is not None:
        geometry = geometry.intersection(clip)
        if geometry.is_empty:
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


def _endpoint_label(ax, xy, label, role, *, marker=False, callout=None, align="center"):
    color = _ROLE_INK[role]
    if marker:
        ax.scatter(*xy, s=14, color=color, edgecolor="white", linewidth=.5, zorder=6.5)
    placement = dict(xytext=(0, 5), textcoords="offset points", va="bottom")
    if callout is not None:
        placement = dict(xytext=callout, textcoords="data", va="center",
                         arrowprops=dict(arrowstyle="-", color=color, lw=.55, shrinkA=4, shrinkB=2))
    ax.annotate(label, xy, ha=align, **placement,
                color=color, fontsize=6, fontweight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=.2", facecolor="white", edgecolor="none", alpha=.88))


def _free_endpoint_labels(ax, entries):
    """Place free-pose callouts outside the moving bodies and point to the exact anchors."""
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    xspan, yspan = xmax - xmin, ymax - ymin
    entries = sorted(entries, key=lambda entry: entry[2][0])
    offsets = [(0., "center")] * len(entries)
    if len(entries) == 2:
        dx, dy = np.abs(np.asarray(entries[1][2]) - entries[0][2])
        if dx < .30*xspan and dy < .14*yspan:
            offsets = [(-.018*xspan, "right"), (.018*xspan, "left")]
    gap = min(20., max(6.5, .22*yspan))
    for (role, label, point), (offset, align) in zip(entries, offsets):
        x, y = point
        if x < xmin + .13*xspan:
            offset, align = abs(offset), "left"
        elif x > xmax - .13*xspan:
            offset, align = -abs(offset), "right"
        placed_y = y + gap if y + gap < ymax - .04*yspan else y - gap
        _endpoint_label(ax, point, label, role, marker=True, callout=(x + offset, placed_y), align=align)


def _draw_station(ax, overlay, *, clip=None, compact=False):
    style = _STATION_STYLES[overlay.category] | _STATION_ROLE_STYLES.get((overlay.category, overlay.role), {})
    _geometry(ax, overlay.polygon, clip=clip, **style)
    label = overlay.label or overlay.station_id
    if overlay.role in _ROLE_INK:
        _endpoint_label(ax, overlay.center, label, overlay.role)
    else:
        x, y = overlay.center
        alignment = "center"
        if overlay.category == "support" and not overlay.polygon.is_empty:
            _, ymin, _, ymax = overlay.polygon.bounds
            y = ymin + .28 * (ymax - ymin)
        elif overlay.category == "bay" and not overlay.polygon.is_empty:
            y = overlay.polygon.bounds[1]
            alignment = "top"
        suffix = overlay.station_id[1:]
        if (compact and overlay.category in {"support", "parking_empty", "parking_occupied"}
                and suffix.isdecimal() and not overlay.polygon.is_empty):
            _, ymin, _, ymax = overlay.polygon.bounds
            y += (.12 if int(suffix) % 2 else -.12) * (ymax - ymin)
        ax.text(x, y, label, ha="center", va=alignment, color="#263038", alpha=.78,
                fontsize=4.2 if compact else 4.8, zorder=6,
                path_effects=[withStroke(linewidth=1.2, foreground="white", alpha=.95)])


def _space_station_labels(ax, overlays, renderer):
    """Resolve close labels in display space while keeping endpoint callouts anchored."""
    stations = [(overlay, text) for overlay, text in zip(overlays, ax.texts)
                if text.get_text().strip()]
    padding = renderer.points_to_pixels(.6)
    placed = [text.get_window_extent(renderer).padded(padding)
              for overlay, text in stations if overlay.role in _ROLE_INK]
    to_data = ax.transData.inverted()
    for overlay, text in stations:
        if overlay.role in _ROLE_INK:
            continue
        box = text.get_window_extent(renderer).padded(padding)
        # Try the nominal anchor first and then nearby offsets. For support labels,
        # prefer downward moves so the upper edge of the bay stays clear.
        height = box.height
        vertical = -height if overlay.category == "support" else height
        offsets = ((0., 0.), (0., .75*vertical), (0., -.75*vertical),
                   (0., 1.5*vertical), (0., -1.5*vertical),
                   (-.5*box.width, vertical), (.5*box.width, vertical),
                   (-.5*box.width, -vertical), (.5*box.width, -vertical))
        anchor = ax.transData.transform(text.get_position())
        for dx, dy in offsets:
            candidate = box.translated(dx, dy)
            if (ax.bbox.contains(candidate.x0, candidate.y0)
                    and ax.bbox.contains(candidate.x1, candidate.y1)
                    and not any(candidate.overlaps(other) for other in placed)):
                text.set_position(to_data.transform(anchor + (dx, dy)))
                box = candidate
                break
        placed.append(box)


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
                               title_suffix: str = "",
                               dpi=600, formats=("pdf", "png"), endpoint_points=None):
    """Plot one method mapping or a mapping of one or two panel labels to method mappings.

    A numeric panel label denotes encounter heading in degrees. A supplied bay
    polygon (or scene.bay) provides the parking-bay outline.
    Station overlays add categorized geometry and can supply the endpoint labels.
    Use endpoint_points to anchor free-pose labels to specified XY coordinates.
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
    compact_decks = []
    for column, (heading, plans) in enumerate(plotted.items()):
        ax, summary = fig.add_subplot(grid[1, column]), fig.add_subplot(grid[2, column])
        _geometry(ax, scene.deck, **deck_style)
        _geometry(ax, bay, facecolor="#c7dded", edgecolor="#406884", linewidth=.7)
        if draw_solids:
            _geometry(ax, scene.solids, **solid_style)
        for overlay in overlays:
            _draw_station(ax, overlay, compact=len(panels) > 1)
        if overlays and len(panels) > 1:
            compact_decks.append(ax)
            for text in ax.texts:
                text.set_in_layout(False)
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
                         _print_value(plan.wait_time_switch_s, ".1f"), _print_value(plan.peak_rho_tilde)])
            colors.append(color)
        ax.set(xlim=(xmin - .03*(xmax-xmin), xmax + .03*(xmax-xmin)),
               ylim=(ymin - .05*(ymax-ymin), ymax + .05*(ymax-ymin)),
               xlabel=terms["deck_x"], ylabel=terms["deck_y"], aspect="equal")
        representative = _representative_plan([(mode, plan) for mode, plan, _, _ in plans])
        if representative is not None:
            if show_key_silhouettes:
                _draw_key_silhouettes(ax, representative, footprints, plant_config.geometry, diagonal)
            trajectory = representative.trajectory
            entries = []
            for role, label, index in (("start", start_label, 0), ("goal", goal_label, -1)):
                if label is not None and role not in roles:
                    if endpoint_points is None:
                        _endpoint_label(ax, (trajectory.x_M[index], trajectory.y_M[index]), label, role, marker=True)
                    else:
                        entries.append((role, label, endpoint_points[role]))
            if entries:
                _free_endpoint_labels(ax, entries)
        if heading is not None:
            ax.set_title(f"χ = {heading:+g}°" if isinstance(heading, (int, float, np.number)) else str(heading))
        summary.set_axis_off()
        if rows:
            names = [terms[key] for key in ("method", "clearance", "edge", "area", "beta_max", "wait", "plan_rho")]
            if lang == "zh":
                names = [name.replace(" (", "\n(", 1) for name in names]
            table = summary.table(cellText=rows, colLabels=names, cellLoc="center",
                                  colWidths=(.32, .13, .10, .11, .12, .10, .12), loc="upper center")
            table.auto_set_font_size(False)
            table.set_fontsize(5.5 if len(panels) > 1 or width_mm < 120 else 6.)
            for (row, col), cell in table.get_celld().items():
                cell.PAD = .025
                cell.set_edgecolor("#d9dee3")
                cell.set_linewidth(.35)
                cell.get_text().set_fontfamily(mpl.rcParams["font.sans-serif"])
                if row == 0:
                    cell.set_height(1.65 * cell.get_height())
                    cell.set_facecolor("#edf1f4")
                elif col == 0:
                    cell.get_text().set_color(colors[row-1])
        else:
            summary.text(.5, .75, terms["no_plan"], ha="center")
    if compact_decks:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in compact_decks:
            _space_station_labels(ax, overlays, renderer)
    return _finish(fig, output_stem, dpi=dpi, formats=formats)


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
                                   output_stem=None, snapshot=None, plant_config=None, title_suffix: str = "",
                                 position_tol_m: float = 0.5, heading_tol_deg: float = 1.0, dpi=600, formats=("pdf", "png")):
    """Plot reference-relative errors and terminal acceptance on a common time base.

    Supplying the snapshot and plant config locates the true evaluation point
    relative to the terminal target. The default XY panel shows reference-knot
    offsets and the heading panel uses the result's absolute terminal error.
    """
    terms = {
        **LABELS[lang],
        "acceptance": f"{'位置容差' if lang == 'zh' else 'Position tolerance'} {position_tol_m:g} m",
        "heading_band": f"{'航向容差' if lang == 'zh' else 'Heading tolerance'} ±{heading_tol_deg:g}°",
    }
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
    xy.add_patch(Circle((0, 0), position_tol_m, fc="#dce8ec", ec="#708b97", lw=.75,
                        ls="--", label=terms["acceptance"]))
    xy.plot(0, 0, "+", c="#65747d", ms=5)
    angles.axhspan(-heading_tol_deg, heading_tol_deg, fc="#dce8ec", ec="#708b97", lw=.6, label=terms["heading_band"])
    extent = max(position_tol_m * 1.2, 0.1)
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
    return _finish(fig, output_stem, dpi=dpi, formats=formats)


def _plot_pareto(ax, df, terms):
    columns = ["total_time_s", "peak_rho_crit_window"]
    values = df[columns].apply(pd.to_numeric, errors="coerce")
    t, rho = values.loc[np.isfinite(values).all(axis=1)].to_numpy().T
    ax.scatter(t, rho, color=_PALETTE[1], alpha=.7, s=13)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    if len(t) and np.ptp(t) < 1e-3:
        center = float(t[0])
        half = max(2., .015 * abs(center))
        ax.set_xlim(center - half, center + half)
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


_WHEELS = ("FL", "FR", "RL", "RR", "AL", "AR")
_WHEEL_COLORS = ("#0072b2", "#567d9d", "#a74a16", "#d78a37", "#008466", "#668c63")


def _plot_wheel_loads_panel(ax, styles, *, wheel_labels):
    for _, result, _, dash in styles:
        time = result.t - result.t[0]
        for index, color in enumerate(_WHEEL_COLORS):
            ax.plot(time, result.wheel_loads_6[:, index] / 1000, color=color, ls=dash, alpha=.8)
    if styles:
        handles = [Line2D([], [], color=color, label=label) for label, color in zip(wheel_labels, _WHEEL_COLORS)]
        _panel_legend(ax, handles=handles, ncols=3)


def _plot_adhesion_panel(ax, styles, terms, rho_plan_max):
    for _, result, color, dash in styles:
        ax.plot(result.t - result.t[0], result.rho_wheel_max, color=color, ls=dash)
    for rho, dash, key in ((rho_plan_max, "--", "planning_limit"), (1., ":", "adhesion_limit")):
        ax.axhline(rho, c="#455560", ls=dash, lw=.75, label=terms[key])
    _panel_legend(ax)


@_publication
def plot_control_response_and_pareto(tracking_results, *, pareto_df=None, threshold_df=None,
                                     lang="zh", output_stem=None, title_suffix: str = "",
                                 rho_plan_max: float = 0.85, dpi=600, formats=("pdf", "png")):
    """Plot controls and measured plant responses with optional sweep panels."""
    terms = {
        **LABELS[lang],
        "planning_limit": f"{'规划限值' if lang == 'zh' else 'Planning limit'} {rho_plan_max:g}",
    }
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
    _plot_wheel_loads_panel(loads, styles, wheel_labels=[terms[key] for key in wheel_keys])
    _plot_adhesion_panel(adhesion, styles, terms, rho_plan_max)
    for _, result, color, dash in styles:
        time = result.t - result.t[0]
        steering.plot(time, np.rad2deg(result.u_cmd[:, 1]), color=color, ls=dash)
        drive.plot(time, result.u_cmd[:, 0] / 1000, color=color, ls=dash)
        diagnostic.plot(time[:-1], result.xi_norm[:-1], color=color)
        diagnostic.plot(time[:-1], result.eta_norm[:-1], color=color, ls=":", alpha=.8)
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
    return _finish(fig, output_stem, dpi=dpi, formats=formats)


def _tracking_styles(results):
    if not isinstance(results, Mapping):
        results = {results.mode.value: results}
    styles = _track_styles(results)
    if not styles:
        raise ValueError("Provide at least one tracking result")
    return styles


def _tracking_bodies(ax, state, footprints, geometry, trailer_style, tractor_style):
    pose = reconstruct_pose(state, geometry)
    _geometry(ax, place_polygon(footprints.trailer_polygon, pose.p_M, state[2]), **trailer_style)
    _geometry(ax, place_polygon(footprints.tractor_polygon, pose.p_H, pose.psi_T), **tractor_style)


def _docking_tail(phase):
    reverse = np.flatnonzero(np.asarray(phase) == "reverse")
    return slice(int(reverse[0]) if len(reverse) else int(.85 * len(phase)), None)


@_publication
def plot_trajectory_tracking_schematic(
    scene, footprints, plant_config, snapshot, tracking_results, *,
    station_overlays=None, bay=None, start_label=None, goal_label=None,
    position_tol_m: float = 0.5, heading_tol_deg: float = 1.0,
    show_key_silhouettes: bool = True, lang: str = "zh", output_stem=None,
    width_mm: float = COLUMN_DOUBLE_MM, title_suffix: str = "", dpi: int = 600, formats=("pdf", "png"),
) -> Figure:
    """Plot closed-loop paths, an evaluation-point docking detail, and controller metrics."""
    zh = lang == "zh"
    terms = LABELS[lang]
    styles = [(name, result, color, "-") for name, result, color, _ in _tracking_styles(tracking_results)]
    overlays = tuple(station_overlays or ())
    roles = {overlay.role for overlay in overlays}
    categories = {overlay.category for overlay in overlays}
    solid_overlays = categories.intersection({"island", "parking_occupied"})
    bay = getattr(scene, "bay", None) if bay is None else bay
    geometry = plant_config.geometry
    reference = snapshot.x8
    target = reference[-1] if snapshot.terminal_target is None else snapshot.terminal_target
    ref_points = reconstruct_pose(reference, geometry).p_E
    goal_point = reconstruct_pose(target, geometry).p_E
    deck_style = dict(facecolor="#f4f6f7", edgecolor="#4c5864", linewidth=.75, zorder=.5)
    solid_style = dict(facecolor="#9ba3aa", edgecolor="#424951", linewidth=.55)
    ref_style = dict(color="#344958", ls="--", lw=1.2, zorder=4.2)
    handles = [
        Patch(**deck_style, label=terms["boundary"]),
        Patch(**solid_style, label="站位与障碍" if zh else "Stations and obstacles"),
        Line2D([], [], **ref_style, label="Stage-2 参考轨迹" if zh else "Stage-2 reference"),
        *_mode_handles(styles, lang=lang),
    ]
    if show_key_silhouettes:
        handles.extend(Patch(**style, label=label) for style, label in (
            (_KEY_TRACTOR, "牵引车" if zh else "Tractor"), (_KEY_TRAILER, "机体" if zh else "Aircraft"),
        ))
    tolerance_style = dict(facecolor="#a9dfc9", edgecolor="#087f5b", lw=.8, alpha=.7, zorder=3)
    handles.append(Patch(**tolerance_style, label=(f"位置容差 {position_tol_m:g} m" if zh else
                                                    f"Position tolerance {position_tol_m:g} m")))
    fig = _figure(width_mm, 132)
    fig.suptitle(_with_title_suffix("轨迹跟踪与终点停靠" if zh else "Trajectory tracking and docking",
                                    title_suffix), fontsize=9)
    legend_rows = int(np.ceil(len(handles) / 4))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.85, 1],
                            height_ratios=[.11 * legend_rows, 1, .15 + .063 * len(styles)])
    _legend_axis(fig.add_subplot(grid[0, :]), handles, ncols=4)
    deck_ax = fig.add_subplot(grid[1, 0])
    detail_grid = grid[1, 1].subgridspec(2, 1, height_ratios=[1, .14 + .085 * len(styles)])
    detail = fig.add_subplot(detail_grid[0])
    status = fig.add_subplot(detail_grid[1])
    status.set_axis_off()

    bounds = np.asarray(scene.deck.bounds).reshape(2, 2)
    span = bounds[1] - bounds[0]
    view = bounds + np.array([-1, 1])[:, None] * span * [.025, .06]
    route = np.concatenate((reference[:, :2], *(result.x8_actual[:, :2] for _, result, _, _ in styles)))
    if np.ptp(route[:, 0]) < .42 * span[0]:
        view[0] = np.maximum(view[0], np.min(route, axis=0) - [24., 18.])
        view[1] = np.minimum(view[1], np.max(route, axis=0) + [24., 18.])
    terminals = np.stack((reference[-1], *(result.x8_actual[-1] for _, result, _, _ in styles)))
    body_extent = max(np.max(np.abs(footprints.trailer_polygon.bounds)),
                      geometry.l_a + np.max(np.abs(footprints.tractor_polygon.bounds)))
    radius = max(body_extent + 1.4, position_tol_m + 1., np.max(np.abs(terminals[:, :2] - goal_point)) + body_extent + 1.)
    zoom = goal_point + np.array([-radius, radius])[:, None]
    for ax, viewport in ((deck_ax, view), (detail, zoom)):
        clip = shapely.box(*viewport.ravel())
        _geometry(ax, scene.deck, clip=clip, **deck_style)
        if not solid_overlays:
            _geometry(ax, scene.solids, clip=clip, **solid_style)
        if "bay" not in categories:
            _geometry(ax, bay, clip=clip, **_STATION_STYLES["bay"])
        for overlay in overlays:
            if ax is deck_ax and np.all((view[0] <= overlay.center) & (overlay.center <= view[1])):
                _draw_station(ax, overlay, clip=clip)
            else:
                _geometry(ax, overlay.polygon, clip=clip, **_STATION_STYLES[overlay.category])
        ax.set(xlim=viewport[:, 0], ylim=viewport[:, 1],
               xlabel=terms["deck_x"], ylabel=terms["deck_y"], aspect="equal")
    deck_ax.set_title("(a) 甲板跟踪轨迹" if zh else "(a) Tracked paths on deck")
    deck_ax.plot(*reference[:, :2].T, **ref_style)
    _, representative, _, _ = styles[0]
    if show_key_silhouettes:
        reverse = np.flatnonzero(representative.phase == "reverse")
        switch = int(reverse[0]) if len(reverse) else len(representative.t) // 2
        for index in dict.fromkeys((0, switch, len(representative.t) - 1)):
            _tracking_bodies(deck_ax, representative.x8_actual[index], footprints, geometry,
                             _KEY_TRAILER, _KEY_TRACTOR)
    _free_endpoint_labels(deck_ax, [
        (role, label, point) for role, label, point in
        (("start", start_label, ref_points[0]), ("goal", goal_label, goal_point))
        if label is not None and role not in roles
    ])

    detail.set_title("(b) 终点停靠放大" if zh else "(b) Terminal docking detail")
    deck_ax.add_patch(Rectangle(goal_point-radius, 2*radius, 2*radius, fill=False,
                                ls="--", lw=.85, ec="#344958", zorder=6))
    detail.add_patch(Circle(goal_point, position_tol_m, **tolerance_style))
    detail.plot(*ref_points[_docking_tail(snapshot.phase)].T, **ref_style)
    detail.scatter(*goal_point, s=10, color="#087f5b", zorder=7, marker="+")
    outline = dict(facecolor="none", edgecolor=ref_style["color"], linestyle="--", linewidth=.75, zorder=5.8)
    _tracking_bodies(detail, reference[-1], footprints, geometry, outline, outline)

    rows = []
    for index, (name, result, color, _) in enumerate(styles):
        label = format_method_label(name, lang=lang)
        deck_ax.plot(*result.x8_actual[:, :2].T, color=color, lw=1.05, zorder=4.4)
        points = reconstruct_pose(result.x8_actual, geometry).p_E
        detail.plot(*points[_docking_tail(result.phase)].T, color=color, lw=1.15, zorder=5)
        detail.scatter(*points[-1], s=8, color=color, zorder=7)
        body = dict(facecolor="none", edgecolor=color, linewidth=.88, zorder=5.5)
        _tracking_bodies(detail, result.x8_actual[-1], footprints, geometry, body, body)
        error_p = result.terminal_e_p_m
        error_psi = result.terminal_e_psi_deg
        passed = error_p <= position_tol_m and abs(error_psi) <= heading_tol_deg
        verdict = ("达标" if passed else "未达标") if zh else ("Pass" if passed else "Fail")
        status.text(.03, 1-(index+.6)/len(styles),
                    f"{_name(name)}  $e_p$ {error_p:.3f} m  $e_\\psi$ {error_psi:.3f}°  {verdict}",
                    color=color, va="center", fontsize=7.2, transform=status.transAxes)
        rms = [np.sqrt(np.mean(values**2)) for values in
               (result.e_perp_m, result.e_parallel_m, np.rad2deg(result.e_psi_rad))]
        rows.append([label, *(_print_value(value, ".3f") for value in
                             (*rms, error_p, error_psi, np.max(result.rho_wheel_max))), verdict])

    summary = fig.add_subplot(grid[2, :])
    summary.set_axis_off()
    labels = [
        terms["method"], ("横向 RMS" if zh else "Lateral RMS") + "\n$e_\\perp$ (m)",
        ("纵向 RMS" if zh else "Long. RMS") + "\n$e_\\parallel$ (m)",
        ("航向 RMS" if zh else "Heading RMS") + "\n$e_\\psi$ (°)",
        ("终点位置" if zh else "Terminal pos.") + "\n$e_p$ (m)",
        ("终点航向" if zh else "Terminal yaw") + "\n$e_\\psi$ (°)",
        ("峰值附着" if zh else "Peak adhesion") + "\n$\\rho_{\\mathrm{max}}$",
        "终点验收" if zh else "Acceptance",
    ]
    table = summary.table(cellText=rows, colLabels=labels, bbox=(0, .03, 1, .94), cellLoc="center",
                          colWidths=[.24, .105, .105, .12, .11, .11, .11, .10])
    table.auto_set_font_size(False)
    table.set_fontsize(7.2)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d9dee3")
        cell.set_linewidth(.45)
        cell.get_text().set_fontfamily(mpl.rcParams["font.sans-serif"])
        if row == 0:
            cell.set_facecolor("#edf1f4")
            cell.set_height(1.45 * cell.get_height())
        elif col == 0:
            cell.get_text().set_color(styles[row-1][2])
    return _finish(fig, output_stem, dpi=dpi, formats=formats)


@_publication
def plot_tracking_control_response(
    tracking_results, *, snapshot=None, rho_plan_max: float = 0.85,
    lang: str = "zh", output_stem=None, width_mm: float = COLUMN_DOUBLE_MM,
    title_suffix: str = "", dpi: int = 600, formats=("pdf", "png"),
) -> Figure:
    """Plot commands, vehicle response, wheel loads, adhesion and tracking errors."""
    zh = lang == "zh"
    terms = {**LABELS[lang], "planning_limit": f"{'规划限值' if zh else 'Planning limit'} {rho_plan_max:g}"}
    styles = _tracking_styles(tracking_results)
    signal_key = "#4b5661"
    ref_style = dict(color=signal_key, ls="--", lw=.9)
    primary_style = dict(ls="-", lw=1.1)
    secondary_style = dict(ls="-.", lw=1.05, alpha=.85)
    handles = [Patch(color=color, alpha=.35, label=terms[name]) for name, color in _PHASES.items()]
    handles.append(Line2D([], [], **ref_style, label="参考" if zh else "Reference"))
    handles.extend(_mode_handles(styles, lang=lang))
    fig = _figure(width_mm, 172)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=.095, right=.885, bottom=.088, top=.825, wspace=.44, hspace=.64)
    fig.suptitle(_with_title_suffix("轨迹跟踪控制响应" if zh else "Trajectory tracking control response",
                                    title_suffix), fontsize=9, y=.98)
    _legend_axis(fig.add_axes([.06, .845, .88, .10]), handles, ncols=4)
    steering, drive, velocity, loads, adhesion, errors = fig.subplots(3, 2, sharex=True).ravel()
    beta = velocity.twinx()
    yaw = errors.twinx()
    sample = styles[0][1]
    phase_source = sample if snapshot is None else snapshot
    for ax in (steering, drive, velocity, loads, adhesion, errors):
        _phase_shading(ax, phase_source)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e7", lw=.5)
    time_ref = sample.t - sample.t[0]
    steering.plot(time_ref, np.rad2deg(sample.u_ref[:, 1]), **ref_style)
    drive.plot(time_ref, sample.u_ref[:, 0] / 1000, **ref_style)
    velocity.plot(time_ref, sample.x8_ref[:, 4], **ref_style)
    errors.axhline(0., c="#526571", ls=":", lw=.7)
    for _, result, color, dash in styles:
        t = result.t - result.t[0]
        steering.plot(t, np.rad2deg(result.u_cmd[:, 1]), color=color, ls=dash)
        drive.plot(t, result.u_cmd[:, 0] / 1000, color=color, ls=dash)
        velocity.plot(t, result.x8_actual[:, 4], color=color, **primary_style)
        errors.plot(t, result.e_perp_m, color=color, **primary_style)
        beta.plot(t, np.rad2deg(result.x8_actual[:, 3]), color=color, **secondary_style)
        yaw.plot(t, np.rad2deg(result.e_psi_rad), color=color, **secondary_style)
    with mpl.rc_context({"legend.fontsize": 7.2}):
        _panel_legend(velocity, ncols=3, handles=[
            Line2D([], [], color=signal_key, label="$v$", **primary_style),
            Line2D([], [], label=r"$v_{\mathrm{ref}}$", **ref_style),
            Line2D([], [], color=signal_key, label=r"$\beta$", **secondary_style),
        ])
        _panel_legend(errors, handles=[
            Line2D([], [], color=signal_key, label=r"$e_\perp$", **primary_style),
            Line2D([], [], color=signal_key, label=r"$e_\psi$", **secondary_style),
        ])
    _plot_wheel_loads_panel(loads, styles, wheel_labels=_WHEELS)
    _plot_adhesion_panel(adhesion, styles, terms, rho_plan_max)
    titles = ("转向", "驱动与制动", "速度与铰接", "六轮轮载", "单轮附着需求", "闭环跟踪误差") if zh else (
        "Steering", "Drive and brake", "Speed and articulation", "Six-wheel loads", "Wheel adhesion", "Tracking errors")
    drive_label = ("驱动/制动" if zh else "Drive/brake") + " $F_d$ (kN)"
    ylabels = (terms["steering"], drive_label, "$v$ (m/s)", terms["load"], terms["rho"], "$e_\\perp$ (m)")
    title_padding = (5, 5, 23, 29, 20, 23)
    for index, (ax, title, label) in enumerate(zip(
        (steering, drive, velocity, loads, adhesion, errors), titles, ylabels,
    )):
        ax.set_title(f"({chr(97 + index)}) {title}", loc="left", pad=title_padding[index])
        ax.set_ylabel(label)
    beta.set_ylabel("$\\beta$ (°)")
    yaw.set_ylabel("$e_\\psi$ (°)")
    for ax in (adhesion, errors):
        ax.set_xlabel(terms["time"])
    return _finish(fig, output_stem, dpi=dpi, formats=formats)


def finalize_figures(
    named_figures: Mapping[str, Figure], *, save: bool | str = True,
    output_dir: str | Path | None = None, show: bool | str = "auto", formats=("png", "pdf"), dpi: int = 600,
) -> dict[str, list[Path]]:
    """Optionally export figures and attach them to an available GUI backend."""
    if save == "ask":
        try:
            save = (sys.stdin is not None and sys.stdin.isatty()
                    and input("Save publication figures? [y/N] ").strip().lower() in {"y", "yes"})
        except (EOFError, OSError):
            save = False
    if not isinstance(save, bool) or (show != "auto" and not isinstance(show, bool)):
        raise ValueError("Use save=True, False or 'ask' and show=True, False or 'auto'")
    paths = {name: [] for name in named_figures}
    if save:
        if output_dir is None:
            raise ValueError("output_dir is required when saving figures")
        for name, fig in named_figures.items():
            paths[name] = list(save_publication_figure(fig, Path(output_dir) / name, dpi=dpi, formats=formats))
    if show is not False and named_figures:
        _show_figures(named_figures, announce=show is True)
    return paths


def _show_figures(named_figures, *, announce):
    if os.name == "posix" and sys.platform != "darwin" and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        if announce:
            print("Figure display skipped: no graphical display.")
        return
    from matplotlib import _pylab_helpers, pyplot as plt

    attached = []
    try:
        backend = plt._get_backend_mod()
        if not backend.FigureCanvas.required_interactive_framework:
            if announce:
                print("Figure display skipped: the current backend has no GUI.")
            return
        for name, fig in named_figures.items():
            canvas = fig.canvas
            number = max(plt.get_fignums(), default=0) + 1
            try:
                manager = plt.new_figure_manager(number, FigureClass=lambda *_, **__: fig)
            except Exception:
                fig.set_canvas(canvas)
                raise
            _pylab_helpers.Gcf._set_new_active_manager(manager)
            attached.append((number, fig, canvas))
            manager.set_window_title(name)
        plt.show()
    except Exception as exc:
        for number, fig, canvas in attached:
            plt.close(number)
            fig.set_canvas(canvas)
        if announce:
            print(f"Figure display skipped: {exc}")


@_publication
def plot_wave_and_deck_motion(motion, *, sea_state=None, t_window=(120.0, 240.0), dt=0.10,
                              title_suffix="", lang="zh", output_stem=None,
                                 dpi=600, formats=("pdf", "png")):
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
    return _finish(fig, output_stem, dpi=dpi, formats=formats)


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
                                     lang="zh", output_stem=None, channel=0,
                                 dpi=600, formats=("pdf", "png")):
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
    return _finish(fig, output_stem, dpi=dpi, formats=formats)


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
