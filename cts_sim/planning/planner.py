"""Collision- and adhesion-constrained planning for articulated vehicles."""

from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from itertools import count
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import shapely
from shapely.geometry import Polygon

from ..config import PlantConfig
from ..dynamics.kinematics import (
    MotionPrimitive, delta_limit, generalized_reference, kinematic_rhs, reconstruct_pose, wrap_angle,
)
from ..dynamics.plant import wheel_contacts
from ..environment.frames import SurfaceFrame
from ..environment.geometry import (
    CollisionResult, check_wheel_tracks, place_polygon, polygon_disc_cover, trajectory_swept_area,
)
from .risk_field import AdhesionRiskEvaluator, RiskMode


@dataclass(frozen=True)
class PlannerConfig:
    dx: float = 0.5
    dy: float = 0.5
    dpsi: float = np.deg2rad(5)
    dbeta: float = np.deg2rad(5)
    dv: float = 0.5
    dt: float = 0.5
    speed_primitives: tuple[float, ...] = (-1., -0.5, 0., 0.5, 1., 1.5)
    accel_max: float = 0.35
    delta_rate_max: float = np.deg2rad(20)
    primitive_dt: tuple[float, ...] = (1., 2.)
    wait_edge_dt: float = 1.
    delta_fwd_max: float = np.deg2rad(28)
    delta_rev_factor: float = 0.85
    beta_max: float = np.deg2rad(50)
    rho_plan_max: float = 0.85
    d_safe: float = 0.80
    d_edge: float = 0.80
    T_max: float = 240.
    L0: float = 100.
    T0: float = 100.
    w_L: float = 1.
    w_T: float = 1.
    w_G: float = 0.15
    w_D: float = 1.
    max_wait_at_switch: float = 6.
    capture_radius: float = 12.
    max_expansions: int = 2000
    sample_dt: float = 0.5
    corridor_step_m: float = 8.
    goal_position_tol: float = 0.35
    goal_angle_tol: float = np.deg2rad(6)
    steering_fractions: tuple[float, ...] = (-1., -0.5, 0., 0.5, 1.)
    w_peak: float = 0.
    w_crit_peak: float = 0.

    def __post_init__(self):
        positive = (self.dx, self.dy, self.dpsi, self.dbeta, self.dv, self.dt, self.sample_dt,
                    self.accel_max, self.delta_rate_max, self.wait_edge_dt, self.T_max, self.L0, self.T0,
                    self.beta_max, self.rho_plan_max, self.corridor_step_m, *self.primitive_dt)
        nonnegative = (self.w_L, self.w_T, self.w_G, self.w_D, self.w_peak, self.w_crit_peak,
                       self.d_safe, self.d_edge,
                       self.max_wait_at_switch, self.capture_radius, self.goal_position_tol, self.goal_angle_tol)
        if (not np.isfinite((*positive, *nonnegative, *self.speed_primitives, *self.steering_fractions)).all()
                or min(positive) <= 0 or min(nonnegative) < 0 or not self.primitive_dt
                or not self.speed_primitives or min(self.speed_primitives) >= 0 or max(self.speed_primitives) <= 0
                or 0 not in self.speed_primitives or self.max_expansions < 1
                or not 0 < self.delta_fwd_max < np.pi / 2 or not 0 < self.delta_rev_factor <= 1
                or not self.steering_fractions or max(map(abs, self.steering_fractions)) > 1):
            raise ValueError("Invalid planner scales, bounds or primitive controls")


@dataclass(frozen=True)
class VehicleFootprints:
    """Body polygons about M and H, with optional conservative disc covers."""

    trailer_polygon: Polygon
    tractor_polygon: Polygon
    trailer_discs: tuple = ()
    tractor_discs: tuple = ()
    use_two_layer_deck_boundary: bool = True
    plant: PlantConfig | None = None

    def __post_init__(self):
        for name, polygon, n in (("trailer_discs", self.trailer_polygon, 6),
                                 ("tractor_discs", self.tractor_polygon, 2)):
            if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
                raise ValueError("Use valid nonempty body polygons")
            discs = tuple(getattr(self, name))
            if not discs:
                xmin, _, xmax, _ = polygon.bounds
                discs = polygon_disc_cover(polygon, np.linspace(xmin, xmax, n + 1)[1:-1])
            if any(not np.isfinite((d.x, d.y, d.radius)).all() or d.radius <= 0 for d in discs):
                raise ValueError("Disc centers and radii must be finite and radii positive")
            object.__setattr__(self, name, discs)

    @staticmethod
    def disc_coords(discs, xy, yaw):
        local = np.array([(d.x, d.y) for d in discs])
        c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
        rotated = np.stack((c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]), axis=-1)
        return xy[..., None, :] + rotated

    _disc_coords = disc_coords

    def check_path(self, scene, sdf, states, *, d_safe=0.80, d_edge=0.80,
                   config=None, plant=None, exact=False) -> CollisionResult:
        """Audit a path with the supplied margins and vehicle geometry."""
        plant = self.plant if plant is None else plant
        if plant is None:
            raise ValueError("Path checking requires a PlantConfig")
        margins = SimpleNamespace(d_safe=d_safe, d_edge=d_edge) if config is None else config
        return self._check_path(scene, sdf, states, margins, plant, exact=exact)[0]

    def _check_path(self, scene, sdf, states, config, plant, *, exact=False):
        states = np.atleast_2d(states)
        pose = reconstruct_pose(states, plant.geometry)
        yaw = states[:, 2]
        q, _, _ = generalized_reference(states, 0, 0, 0, 0, plant.geometry)
        wheels, hitch = wheel_contacts(q, plant)
        contacts = np.concatenate((wheels.reshape(len(states), 6, 2), hitch[:, None]), axis=1)
        solid = np.full(len(states), np.inf)
        edge = np.full(len(states), np.inf)
        fast = np.zeros(len(states), dtype=bool)
        polygons = []
        if sdf is not None and not exact:
            centers = np.concatenate((self.disc_coords(self.trailer_discs, pose.p_M, yaw),
                                      self.disc_coords(self.tractor_discs, pose.p_H, pose.psi_T)), axis=1)
            radii = [disc.radius for disc in (*self.trailer_discs, *self.tractor_discs)]
            solid = np.min(sdf.lookup(centers, conservative=True) - radii, axis=1)
            if self.use_two_layer_deck_boundary:
                # The disk about the hitch encloses the complete wheel/hitch hull.
                radius = np.max(np.linalg.norm(contacts - hitch[:, None], axis=-1), axis=1)
                edge = sdf.lookup(hitch, layer="edge", conservative=True) - radius
            else:
                edge = np.min(sdf.lookup(centers, layer="edge", conservative=True) - radii, axis=1)
            fast = (solid > config.d_safe) & (edge > config.d_edge)
        solid_collision = deck_violation = False
        if exact:
            trailer = self._batch_polygons(self.trailer_polygon, pose.p_M, yaw)
            tractor = self._batch_polygons(self.tractor_polygon, pose.p_H, pose.psi_T)
            polygons = np.concatenate((trailer, tractor))
            if not scene.solids.is_empty:
                distances = shapely.distance(polygons, scene.solids)
                solid = np.minimum(distances[:len(states)], distances[len(states):])
                solid_collision = bool(np.any(distances < config.d_safe) or np.any(distances == 0))
            supports = shapely.convex_hull(shapely.multipoints(contacts)) if self.use_two_layer_deck_boundary else polygons
            boundary = scene.deck.boundary
            inside = shapely.covers(scene.deck, supports)
            distances = np.where(inside, shapely.distance(supports, boundary), -shapely.distance(supports, scene.deck))
            edge = distances if self.use_two_layer_deck_boundary else np.minimum(distances[:len(states)], distances[len(states):])
            deck_violation = bool(np.any(~inside) or np.any(edge < config.d_edge))
            fast[:] = True
        for i in np.flatnonzero(~fast):
            bodies = (place_polygon(self.trailer_polygon, pose.p_M[i], yaw[i]),
                      place_polygon(self.tractor_polygon, pose.p_H[i], pose.psi_T[i]))
            check = scene.check(bodies, contacts[i], solid_margin=config.d_safe, deck_margin=config.d_edge)
            solid[i], edge[i] = check.solid_clearance, check.deck_clearance
            solid_collision |= check.solid_collision
            if self.use_two_layer_deck_boundary:
                deck_violation |= check.deck_violation
            else:
                edge[i] = min(body.distance(scene.deck.boundary) for body in bodies)
                deck_violation |= not all(scene.deck.covers(body) for body in bodies) or edge[i] < config.d_edge
            if solid_collision or deck_violation:
                break
        if len(states) > 1 and not (solid_collision or deck_violation):
            # Screen adjacent samples using the maximum body displacement.
            # Near obstacles, check the piecewise-linear sweep with Shapely.
            movement = np.maximum(
                self._body_step(self.trailer_polygon, pose.p_M, yaw),
                self._body_step(self.tractor_polygon, pose.p_H, pose.psi_T),
            )
            near_solid = np.minimum(solid[:-1], solid[1:]) <= config.d_safe + 0.5 * movement
            near_boundary = ((np.minimum(edge[:-1], edge[1:]) <= config.d_edge + 0.5 * movement)
                             & (not self.use_two_layer_deck_boundary))
            for i in np.flatnonzero(near_solid | near_boundary):
                if exact:
                    endpoints = (polygons[[i, i + 1]], polygons[len(states) + np.array([i, i + 1])])
                else:
                    j = slice(i, i + 2)
                    endpoints = (self._batch_polygons(self.trailer_polygon, pose.p_M[j], yaw[j]),
                                 self._batch_polygons(self.tractor_polygon, pose.p_H[j], pose.psi_T[j]))
                for pair in endpoints:
                    sweep = shapely.union_all(pair).convex_hull
                    if near_solid[i]:
                        gap = sweep.distance(scene.solids)
                        solid[i] = min(solid[i], gap)
                        solid_collision |= gap < config.d_safe or gap == 0
                    if near_boundary[i]:
                        gap = sweep.distance(scene.deck.boundary)
                        edge[i] = min(edge[i], gap)
                        deck_violation |= not scene.deck.covers(sweep) or gap < config.d_edge
                if solid_collision or deck_violation:
                    break
        if not deck_violation and self.use_two_layer_deck_boundary and len(states) > 1:
            # For a segment whose endpoints have sufficient certified clearance,
            # the 1-Lipschitz distance bound also certifies each contact chord.
            step = np.max(np.linalg.norm(np.diff(contacts, axis=0), axis=-1), axis=1)
            uncertain = np.flatnonzero(np.minimum(edge[:-1], edge[1:]) <= config.d_edge + 0.5 * step)
            for index in uncertain:
                if not check_wheel_tracks(scene, contacts[index:index + 2].transpose(1, 0, 2), config.d_edge):
                    deck_violation = True
                    break
        return CollisionResult(float(solid.min()), float(edge.min()), solid_collision, deck_violation), polygons

    @staticmethod
    def _body_step(polygon, xy, yaw):
        xmin, ymin, xmax, ymax = polygon.bounds
        radius = np.hypot(max(abs(xmin), abs(xmax)), max(abs(ymin), abs(ymax)))
        return np.linalg.norm(np.diff(xy, axis=0), axis=1) + radius * np.abs(wrap_angle(np.diff(yaw)))

    @staticmethod
    def _batch_polygons(polygon, xy, yaw):
        exterior = VehicleFootprints._rotate_ring(polygon.exterior, xy, yaw)
        holes = [VehicleFootprints._rotate_ring(ring, xy, yaw) for ring in polygon.interiors]
        return shapely.polygons(exterior, holes=np.column_stack(holes) if holes else None)

    @staticmethod
    def _rotate_ring(ring, xy, yaw):
        local = np.asarray(ring.coords)[:, :2]
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        rotated = np.stack((c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]), axis=-1)
        return shapely.linearrings(xy[:, None] + rotated)

    def check_pose(self, scene, sdf, x_M, y_M, psi_A, beta, config, *, plant=None):
        """Check a pose using planner margins, or a plant and the default margins."""
        if isinstance(config, PlantConfig):
            plant, config = config, PlannerConfig()
        plant = self.plant if plant is None else plant
        if plant is None:
            raise ValueError("Supply a PlantConfig to locate the wheels and hitch")
        return self._check_path(scene, sdf, [x_M, y_M, psi_A, beta], config, plant)[0]


@dataclass(frozen=True)
class PlanTrajectory:
    t: np.ndarray
    x_M: np.ndarray
    y_M: np.ndarray
    psi_A: np.ndarray
    beta: np.ndarray
    v: np.ndarray
    delta: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    rho_tilde: np.ndarray
    min_wheel_load: np.ndarray

    @property
    def pose(self):
        return np.column_stack((self.x_M, self.y_M, self.psi_A, self.beta))

    def slice(self, index):
        return PlanTrajectory(*(getattr(self, name)[index] for name in self.__dataclass_fields__))

    @classmethod
    def join(cls, pieces):
        pieces = list(pieces)
        return cls(*(np.concatenate([getattr(piece, name)[:-1] if i < len(pieces) - 1 else getattr(piece, name)
                                     for i, piece in enumerate(pieces)])
                     for name in cls.__dataclass_fields__))


@dataclass(frozen=True)
class PlanCost:
    length: float = 0.
    time: float = 0.
    gear: float = 0.
    risk: float = 0.

    @property
    def total(self):
        return self.length + self.time + self.gear + self.risk


@dataclass(frozen=True)
class CheckpointLog:
    event: str
    t_c: float
    corridor_id: str
    history_sample_count: int
    wait_time_switch_s: float = 0.
    H_d: float = 0.


@dataclass(frozen=True)
class PlanResult:
    success: bool
    trajectory: PlanTrajectory | None = None
    cost: PlanCost = field(default_factory=PlanCost)
    corridor_id: str | None = None
    wait_time_switch_s: float = 0.
    num_reversals: int = 0
    arc_length_m: float = 0.
    total_time_s: float = 0.
    peak_rho_tilde: float = 0.
    peak_rho_crit_window: float = 0.
    min_solid_clearance_m: float = np.inf
    min_deck_edge_margin_m: float = np.inf
    swept_area_m2: float = 0.
    checkpoint_logs: tuple[CheckpointLog, ...] = ()
    solve_time_s: float = 0.
    failure_reason: str | None = None
    search_complete: bool = True


def _duration_samples(duration, step):
    return np.linspace(0, duration, max(1, int(np.ceil(duration / step))) + 1)


def _include_samples(grid, extra):
    """Keep endpoints and exclude numerically duplicated samples."""
    grid = np.asarray(grid)
    additions = [value for value in extra if np.min(np.abs(grid - value)) > 1e-10]
    return np.union1d(grid, additions)


def _trajectory(t, poses, v, delta, a, delta_rate, plant, risk):
    q, qd, qdd = generalized_reference(poses, v, delta, a, delta_rate, plant.geometry)
    adhesion = risk.evaluate(np.maximum(t - risk.t_c, 0), q, qd, qdd, delta)
    return PlanTrajectory(t, *poses.T, v, delta, q, qd, qdd, adhesion.rho_tilde, adhesion.min_wheel_load)


def _risk_feasible(trajectory, config):
    return (np.all(trajectory.rho_tilde <= config.rho_plan_max)
            and np.all(trajectory.min_wheel_load > 0))


def _edge_cost(trajectory, length, flips, config):
    return PlanCost(config.w_L * length / config.L0,
                    config.w_T * (trajectory.t[-1] - trajectory.t[0]) / config.T0,
                    config.w_G * flips,
                    config.w_D * trapezoid(trajectory.rho_tilde**2, trajectory.t) / config.T0)


def _window_peak(trajectory, start, end):
    mask = (trajectory.t >= start - 1e-9) & (trajectory.t <= end + 1e-9)
    return float(np.max(trajectory.rho_tilde[mask], initial=0.))


def _with_peak_cost(base, config, peak, critical_peak):
    return replace(base, risk=base.risk + config.w_peak * peak**2 + config.w_crit_peak * critical_peak**2)


def _path_length(trajectory, plant):
    pose = trajectory.pose
    velocity = kinematic_rhs(pose, trajectory.v, trajectory.delta, plant.geometry)
    return float(trapezoid(np.linalg.norm(velocity[:, :2], axis=1), trajectory.t))


class _Planner:
    def __init__(self, scene, plant, footprints, config=PlannerConfig(), *, sdf=None):
        self.scene, self.plant, self.footprints, self.config = scene, plant, footprints, config
        self.sdf = scene.sdf(min(config.dx, config.dy)) if sdf is None else sdf
        self.reverse_limit = config.delta_rev_factor * delta_limit(plant.geometry)

    def _valid_pose(self, poses):
        return (np.all(np.abs(poses[:, 3]) <= min(self.config.beta_max, self.plant.beta_limit))
                and self.footprints._check_path(self.scene, self.sdf, poses, self.config, self.plant)[0].feasible)

    def _result(self, trajectory, start_clock, *, corridor_id=None, wait=None, critical=None,
                H_d=0., length=None, logs=()):
        collision, polygons = self.footprints._check_path(self.scene, None, trajectory.pose, self.config,
                                                         self.plant, exact=True)
        if not collision.feasible:
            return self._failure(start_clock, "EXACT_COLLISION_CHECK_FAILED", logs)
        moving = np.flatnonzero(np.abs(trajectory.v) > 1e-9)
        changes = np.flatnonzero(np.diff(np.sign(trajectory.v[moving])))
        flips = len(changes)
        if wait is None:
            stops = [(moving[i] + 1, moving[i + 1] - 1) for i in changes]
            wait = float(sum(trajectory.t[b] - trajectory.t[a] for a, b in stops if a <= b))
            if critical is None and stops:
                switch = trajectory.t[stops[0][0]]
                critical = (switch, switch + H_d)
        length = _path_length(trajectory, self.plant) if length is None else length
        peak = float(np.max(trajectory.rho_tilde))
        peak_crit = 0. if critical is None else _window_peak(trajectory, *critical)
        base = _edge_cost(trajectory, length, flips, self.config)
        return PlanResult(
            success=True, trajectory=trajectory, cost=_with_peak_cost(base, self.config, peak, peak_crit),
            corridor_id=corridor_id, wait_time_switch_s=wait, num_reversals=flips,
            arc_length_m=length, total_time_s=float(trajectory.t[-1] - trajectory.t[0]), peak_rho_tilde=peak,
            peak_rho_crit_window=peak_crit,
            min_solid_clearance_m=collision.solid_clearance, min_deck_edge_margin_m=collision.deck_clearance,
            swept_area_m2=trajectory_swept_area(polygons), checkpoint_logs=tuple(logs),
            solve_time_s=perf_counter() - start_clock,
        )

    @staticmethod
    def _failure(start_clock, reason, logs=()):
        return PlanResult(False, corridor_id=logs[-1].corridor_id if logs else None, failure_reason=reason,
                          checkpoint_logs=tuple(logs),
                          solve_time_s=perf_counter() - start_clock)


@dataclass
class _SearchNode:
    pose: np.ndarray
    speed: float
    steer: float
    t: float
    gear: int
    cost: float = 0.
    parent: "_SearchNode | None" = None
    edge: PlanTrajectory | None = None


class TimeExpandedHybridAStar(_Planner):
    """Hybrid A* over continuous poses with six-dimensional dominance buckets."""

    def _bucket(self, node, t0):
        c = self.config
        heading_bins = int(np.ceil(2 * np.pi / c.dpsi))
        heading = int(np.rint((node.pose[2] % (2 * np.pi)) * heading_bins / (2 * np.pi))) % heading_bins
        return (round(node.pose[0] / c.dx), round(node.pose[1] / c.dy), heading,
                round(node.pose[3] / c.dbeta), round(node.speed / c.dv), round((node.t - t0) / c.dt))

    def _primitive(self, node, duration, speed, steer, risk):
        c = self.config
        if node.speed * speed < 0:
            return None
        bound = self.reverse_limit if min(node.speed, speed) < 0 else c.delta_fwd_max
        if (max(abs(node.steer), abs(steer)) > bound + 1e-12
                or 1.5 * abs(speed - node.speed) > c.accel_max * duration + 1e-12
                or 1.5 * abs(steer - node.steer) > c.delta_rate_max * duration + 1e-12):
            return None
        primitive = MotionPrimitive(node.pose, self.plant.geometry, duration, speed_start=node.speed,
                                    speed_end=speed, steer_start=node.steer, steer_end=steer,
                                    max_accel=c.accel_max, max_steer_rate=c.delta_rate_max)
        local = _duration_samples(duration, c.sample_dt)
        poses = primitive.pose(local)
        if not self._valid_pose(poses):
            return None
        control, rate = primitive.controls(local)
        edge = _trajectory(node.t + local, poses, *control.T, *rate.T, self.plant, risk)
        return edge if _risk_feasible(edge, c) else None

    def _reverse_shot(self, node, goal, t_max, risk):
        """Connect an aligned capture pose with short reverse ramp, coast and brake primitives."""
        c = self.config
        heading = np.array([np.cos(node.pose[2]), np.sin(node.pose[2])])
        offset = goal[:2] - node.pose[:2]
        distance = -offset @ heading
        lateral = np.linalg.norm(offset + distance * heading)
        if (not 0 < distance <= c.capture_radius or lateral > c.goal_position_tol
                or abs(wrap_angle(node.pose[2] - goal[2])) > c.goal_angle_tol
                or max(abs(node.pose[3]), abs(node.steer)) > 1e-10 or abs(goal[3]) > c.goal_angle_tol
                or node.speed > 0):
            return None
        minimum = abs(node.speed)
        peak = min(abs(min(c.speed_primitives)), np.sqrt((distance * c.accel_max / 1.5) + minimum**2 / 2))
        if peak < minimum:
            return None
        acceleration = 1.5 * (peak - minimum) / c.accel_max
        braking = 1.5 * peak / c.accel_max
        cruise = max(0., (distance - acceleration * (peak + minimum) / 2 - braking * peak / 2) / peak)
        if node.t + acceleration + cruise + braking > t_max:
            return None
        current, edges = node, []
        for duration, speed in ((acceleration, -peak), (cruise, -peak), (braking, 0.)):
            if duration > 1e-10:
                edge = self._primitive(current, duration, speed, 0., risk)
                if edge is None:
                    return None
                edges.append(edge)
                current = _SearchNode(edge.pose[-1], speed, 0., edge.t[-1], -1)
        return PlanTrajectory.join(edges)

    def plan(self, start, goal, risk=None, *, t0=0., start_speed=0., start_steer=0., max_expansions=None):
        started = perf_counter()
        c = self.config
        risk = risk if risk is not None else AdhesionRiskEvaluator(self.plant, t_c=t0)
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        if start.shape != (4,) or goal.shape != (4,) or not np.isfinite([start, goal]).all():
            raise ValueError("Start and goal must be finite (x_M, y_M, psi_A, beta) poses")
        if (not np.isfinite([t0, start_speed, start_steer]).all() or t0 < risk.t_c
                or not min(c.speed_primitives) <= start_speed <= max(c.speed_primitives)
                or abs(start_steer) > (self.reverse_limit if start_speed < 0 else c.delta_fwd_max)):
            raise ValueError("Invalid initial time, speed or steering")
        if not self._valid_pose(start[None]) or not self._valid_pose(goal[None]):
            return self._failure(started, "START_OR_GOAL_COLLISION")
        start_ref = _trajectory(np.array([t0]), start[None], np.array([start_speed]), np.array([start_steer]),
                                0, 0, self.plant, risk)
        if not _risk_feasible(start_ref, c):
            return self._failure(started, "START_ADHESION_INFEASIBLE")
        model = self.plant.geometry
        vmax = max(map(abs, c.speed_primitives)) * np.hypot(1, model.m1 * np.tan(
            max(c.delta_fwd_max, self.reverse_limit)) / model.l_t)

        def heuristic(pose):
            distance = max(0., np.linalg.norm(goal[:2] - pose[:2]) - c.goal_position_tol)
            return c.w_L * distance / c.L0 + c.w_T * distance / (vmax * c.T0)

        def goal_reached(node):
            return (abs(node.speed) < 1e-10 and np.linalg.norm(node.pose[:2] - goal[:2]) <= c.goal_position_tol
                    and np.max(np.abs(wrap_angle(node.pose[2:] - goal[2:]))) <= c.goal_angle_tol)

        serial, queue, best = count(), [], {}
        incumbent = None

        def offer(node):
            nonlocal incumbent
            if goal_reached(node) and (incumbent is None or node.cost < incumbent.cost):
                incumbent = node
            # Steering, exact speed and last gear affect successor feasibility
            # even when their six-dimensional occupancy bucket is identical.
            tag = (round(node.steer, 10), round(node.speed, 10), node.gear)
            labels = best.setdefault(self._bucket(node, t0), {})
            if node.cost >= labels.get(tag, np.inf) - 1e-12:
                return
            labels[tag] = node.cost
            heappush(queue, (node.cost + heuristic(node.pose), next(serial), node, labels, tag))

        def finish(node, complete):
            edges = []
            while node.parent is not None:
                edges.append(node.edge)
                node = node.parent
            trajectory = PlanTrajectory.join(reversed(edges)) if edges else start_ref
            return replace(self._result(trajectory, started, H_d=risk.H_d), search_complete=complete)

        offer(_SearchNode(start, start_speed, start_steer, t0, int(np.sign(start_speed))))
        speeds = np.sort(np.unique(c.speed_primitives))
        # Intermediate endpoints make the lattice reachable under the cubic
        # ramp's acceleration limit while retaining every requested speed.
        spacing = c.accel_max * max(c.primitive_dt) / 1.5
        controls = np.unique(np.concatenate([
            np.linspace(a, b, int(np.ceil((b - a) / spacing)) + 1) for a, b in zip(speeds[:-1], speeds[1:])
        ]))
        limit = c.max_expansions if max_expansions is None else max_expansions
        if int(limit) != limit or limit < 1:
            raise ValueError("The expansion budget must be a positive integer")
        expansions, t_max = 0, t0 + c.T_max
        while queue:
            _, _, node, labels, tag = heappop(queue)
            if node.cost > labels[tag] + 1e-12:
                continue
            if goal_reached(node):
                return finish(node, True)
            if expansions >= limit:
                break
            expansions += 1
            shot = self._reverse_shot(node, goal, t_max, risk)
            if shot is not None:
                cost = _edge_cost(shot, _path_length(shot, self.plant), int(node.gear > 0), c)
                offer(_SearchNode(shot.pose[-1], 0., 0., shot.t[-1], -1, node.cost + cost.total, node, shot))
            offset = goal[:2] - node.pose[:2]
            toward_goal = None
            if 0 < offset @ offset <= c.capture_radius**2 and node.speed <= 0:
                yaw = node.pose[2] + node.pose[3]
                side = offset @ np.array([-np.sin(yaw), np.cos(yaw)])
                toward_goal = np.clip(np.arctan2(2 * model.l_t * side, offset @ offset),
                                      -self.reverse_limit, self.reverse_limit)
            for duration in sorted(set((*c.primitive_dt, c.wait_edge_dt))):
                if node.t + duration > t_max + 1e-10:
                    continue
                for speed in controls:
                    pure_wait = node.speed == speed == 0
                    if not pure_wait and duration not in c.primitive_dt:
                        continue
                    if node.speed * speed < 0 or 1.5 * abs(speed - node.speed) > c.accel_max * duration + 1e-12:
                        continue
                    bound = self.reverse_limit if min(node.speed, speed) < 0 else c.delta_fwd_max
                    steer_values = np.array(c.steering_fractions) * bound
                    if toward_goal is not None and min(node.speed, speed) < 0 and duration == min(c.primitive_dt):
                        reachable = c.delta_rate_max * duration / 1.5
                        target = np.clip(toward_goal, node.steer - reachable, node.steer + reachable)
                        steer_values = np.union1d(steer_values, target)
                    if pure_wait and duration == c.wait_edge_dt:
                        steer_values = np.union1d(steer_values, node.steer)
                    for steer in steer_values:
                        if pure_wait and steer == node.steer and (duration != c.wait_edge_dt or node.t - risk.t_c >= risk.plateau_s):
                            continue
                        edge = self._primitive(node, duration, speed, steer, risk)
                        if edge is None:
                            continue
                        gear = int(np.sign(speed)) or node.gear
                        flips = int(node.gear * gear < 0)
                        cost = _edge_cost(edge, _path_length(edge, self.plant), flips, c)
                        offer(_SearchNode(edge.pose[-1], speed, steer, edge.t[-1], gear, node.cost + cost.total, node, edge))
        if incumbent is not None:
            return finish(incumbent, expansions < limit)
        failure = self._failure(started, "EXPANSION_LIMIT" if expansions >= limit else "NO_FEASIBLE_PATH")
        return replace(failure, search_complete=expansions < limit)


class _CorridorLeg:
    """An integrated pose and steering curve in unsigned tractor travel distance."""

    def __init__(self, start, knots, direction, model):
        knots = np.asarray(knots, dtype=float)
        if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2 or not np.isfinite(knots).all()
                or knots[0, 0] != 0 or np.any(np.diff(knots[:, 0]) <= 0)
                or np.any(np.abs(knots[:, 1]) >= np.pi / 2)):
            raise ValueError("Use increasing (distance, steering) knots starting at zero distance")
        self.knots, self.direction, self.length = knots.copy(), direction, knots[-1, 0]
        self.steering = PchipInterpolator(knots[:, 0], knots[:, 1])
        self.steering_rate = self.steering.derivative()
        self.steer_rate_extrema = self.steering_rate.derivative().roots(extrapolate=False)
        self.steer_rate_extrema = self.steer_rate_extrema[np.isfinite(self.steer_rate_extrema)]

        def rhs(u, coordinates):
            derivative = kinematic_rhs(coordinates[:4], direction, self.steering(u), model)
            return np.r_[derivative, np.linalg.norm(derivative[:2])]

        solution = solve_ivp(rhs, (0., self.length), np.r_[start, 0.], method="DOP853",
                             dense_output=True, rtol=2e-10, atol=1e-11, max_step=2.)
        if not solution.success:
            raise RuntimeError(solution.message)
        self.solution = solution.sol
        self.arc_length = float(solution.y[4, -1])

    def evaluate(self, u):
        u = np.clip(u, 0., self.length)
        values = self.solution(u).T
        return values[..., :4], self.steering(u), self.steering_rate(u), values[..., 4]

    def _rate_bound(self, a, b):
        candidates = np.r_[a, b, self.steer_rate_extrema, self.knots[:, 0]]
        return np.max(np.abs(self.steering_rate(candidates[(candidates >= a) & (candidates <= b)])))


@dataclass(frozen=True)
class CorridorPath:
    """A fixed, non-slip forward/turnaround leg followed by a reverse leg."""

    corridor_id: str
    forward: _CorridorLeg
    reverse: _CorridorLeg
    model: object

    @property
    def switch_s(self):
        return self.forward.arc_length

    @property
    def arc_length_m(self):
        return self.switch_s + self.reverse.arc_length

    @property
    def goal(self):
        return self.reverse.evaluate(self.reverse.length)[0]

    def sample(self, s):
        """Evaluate pose, steering and its arc-length derivative at trailer arc length s."""
        s = float(s)
        if not 0 <= s <= self.arc_length_m:
            raise ValueError("Arc length lies outside the corridor")
        leg, target = (self.forward, s) if s <= self.switch_s else (self.reverse, s - self.switch_s)
        if target <= 0:
            u = 0.
        elif target >= leg.arc_length:
            u = leg.length
        else:
            u = brentq(lambda value: leg.evaluate(value)[3] - target, 0., leg.length)
        pose, steering, derivative, _ = leg.evaluate(u)
        arc_rate = np.linalg.norm(kinematic_rhs(pose, leg.direction, steering, self.model)[:2])
        return pose, float(steering), float(derivative / arc_rate)

    def turn_gate(self, x_gate):
        """Return forward travel distance at the first crossing of a vertical gate."""
        if not np.isfinite(x_gate):
            raise ValueError("Gate coordinate must be finite")
        leg = self.forward
        u = _duration_samples(leg.length, 0.25)
        distance = leg.evaluate(u)[0][:, 0] - x_gate
        crossing = np.flatnonzero((distance[:-1] == 0) | (distance[:-1] * distance[1:] < 0))
        if len(crossing):
            idx = crossing[0]
            return brentq(lambda value: leg.evaluate(value)[0][0] - x_gate, u[idx], u[idx + 1])
        exact = np.flatnonzero(distance == 0)
        return float(u[exact[0]]) if len(exact) else None


def build_smooth_corridor_path(start, forward_knots, reverse_knots, model, *, corridor_id="corridor"):
    """Integrate C1 steering knots in metres of tractor travel, with a zero-speed gear change.

    The forward input includes the turnaround. Each knot row is (travel, steering
    in radians). Gear changes preserve pose and may only occur at matching steering.
    """
    if isinstance(model, PlantConfig):
        model = model.geometry
    start = np.asarray(start, dtype=float)
    if start.shape != (4,) or not np.isfinite(start).all():
        raise ValueError("Start must be a finite four-coordinate pose")
    forward = _CorridorLeg(start, forward_knots, 1, model)
    switch = forward.evaluate(forward.length)
    reverse = _CorridorLeg(switch[0], reverse_knots, -1, model)
    if abs(switch[1] - reverse.steering(0.)) > 1e-12:
        raise ValueError("Steering must agree at the gear switch")
    return CorridorPath(corridor_id, forward, reverse, model)


@dataclass
class _ScheduleLabel:
    t: float
    speed: float
    cost: float
    parent: "_ScheduleLabel | None" = None
    edge: PlanTrajectory | None = None
    wait: float = 0.
    switch_t: float | None = None
    peak_rho: float = 0.
    crit_peak_rho: float = 0.


def _peak_increment(edge, label, risk, config):
    peak = max(label.peak_rho, float(np.max(edge.rho_tilde)))
    critical_peak = label.crit_peak_rho
    if label.switch_t is not None and risk.H_d > 0. and config.w_crit_peak > 0.:
        critical_peak = max(critical_peak, _window_peak(edge, label.switch_t, label.switch_t + risk.H_d))
    delta = (config.w_peak * (peak**2 - label.peak_rho**2)
             + config.w_crit_peak * (critical_peak**2 - label.crit_peak_rho**2))
    return delta, peak, critical_peak


class HomotopySTDPPlanner(_Planner):
    """Dynamic programming on corridor position, arrival time and ramp endpoint speed."""

    def _geometry_feasible(self, path):
        c = self.config
        if path.model != self.plant.geometry:
            raise ValueError("Corridor geometry and plant geometry must agree")
        for leg, bound in ((path.forward, c.delta_fwd_max), (path.reverse, self.reverse_limit)):
            u = np.union1d(leg.knots[:, 0], _duration_samples(leg.length, min(c.dx, c.dy) / 2))
            pose, steer, _, _ = leg.evaluate(u)
            if np.max(np.abs(steer)) > bound + 1e-12 or not self._valid_pose(pose):
                return False
        return True

    def _sections(self, a, b, gate=None):
        c = self.config
        intervals = [a, gate, b] if gate is not None and a < gate < b else [a, b]
        for start, stop in zip(intervals, intervals[1:]):
            if stop > start + 1e-10:
                nodes = np.linspace(start, stop, max(2, int(np.ceil((stop - start) / c.corridor_step_m))) + 1)
                yield from zip(nodes[:-1], nodes[1:])

    def _ramp(self, leg, a, b, v0, v1):
        c = self.config
        distance = b - a
        top = max(v0, v1)
        if not top or top * leg._rate_bound(a, b) > c.delta_rate_max + 1e-12:
            return None
        ramp = 1.5 * abs(v1 - v0) / c.accel_max
        ramp_distance = ramp * (v0 + v1) / 2
        if ramp_distance > distance + 1e-10:
            return None
        coast = max(0., (distance - ramp_distance) / top)
        ramp_start = coast if v0 > v1 else 0.
        duration = ramp + coast
        local = _include_samples(_duration_samples(duration, c.sample_dt), (ramp_start, ramp_start + ramp))
        if ramp:
            u = np.clip((local - ramp_start) / ramp, 0, 1)
            v = v0 + (v1 - v0) * u**2 * (3 - 2 * u)
            accel = (v1 - v0) * 6 * u * (1 - u) / ramp
            travel = (v0 * np.minimum(local, ramp_start)
                      + ramp * (v0 * u + (v1 - v0) * u**3 * (1 - 0.5 * u))
                      + v1 * np.maximum(local - ramp_start - ramp, 0))
        else:
            v, accel, travel = np.full(len(local), v0), np.zeros(len(local)), v0 * local
        travel[-1] = distance
        pose, steer, rate, arc = leg.evaluate(a + travel)
        return local, pose, leg.direction * v, steer, leg.direction * accel, rate * v, arc[-1] - arc[0]

    def _score_edges(self, ramp, labels, risk, references, stationary_risk):
        """Score all arrival times for a kinematic edge, sharing stationary risk work."""
        local, pose, v, delta, _, _, _ = ramp
        q, qd, qdd = references
        stationary = [label for label in labels if label.t - risk.t_c >= risk.plateau_s]
        transient = [label for label in labels if label.t - risk.t_c < risk.plateau_s]
        if stationary_risk is not None:
            rho, loads = stationary_risk
            for label in stationary:
                yield label, PlanTrajectory(label.t + local, *pose.T, v, delta, q, qd, qdd, rho, loads)
        if transient:
            leads = np.array([label.t - risk.t_c for label in transient])[:, None] + local
            adhesion = risk.evaluate(leads, q, qd, qdd, delta)
            for i, label in enumerate(transient):
                yield label, PlanTrajectory(label.t + local, *pose.T, v, delta, q, qd, qdd,
                                            adhesion.rho_tilde[i], adhesion.min_wheel_load[i])

    def _advance(self, leg, labels, a, b, gate, risk, deadline, terminal_stop):
        c = self.config
        speeds = sorted(abs(v) for v in c.speed_primitives if v * leg.direction > 0)
        sections = list(self._sections(a, b, gate))
        if sections:
            shortest = min(right - left for left, right in sections)
            rate = max(leg._rate_bound(left, right) for left, right in sections)
            low = min(np.sqrt(2 * shortest * c.accel_max / 1.5), c.delta_rate_max / rate if rate else np.inf)
            if 0 < low < speeds[0]:
                speeds.insert(0, low)
        for i, (left, right) in enumerate(sections):
            candidates = {}
            edges, stationaries = [], []
            targets = [0.] if terminal_stop and i == len(sections) - 1 else speeds
            for v0 in sorted({label.speed for label in labels}):
                source = [label for label in labels if label.speed == v0]
                for v1 in targets:
                    ramp = self._ramp(leg, left, right, v0, v1)
                    if ramp is None:
                        continue
                    local, pose, v, delta, accel, delta_rate, _ = ramp
                    duration = local[-1]
                    possible = [label for label in source if label.t + duration <= deadline + 1e-10]
                    if not possible:
                        continue
                    reference = generalized_reference(pose, v, delta, accel, delta_rate, self.plant.geometry)
                    stationary = min((label.t - risk.t_c for label in possible
                                      if label.t - risk.t_c >= risk.plateau_s), default=None)
                    edges.append((v1, ramp, possible, reference, stationary is not None))
                    if stationary is not None:
                        stationaries.append((stationary + local, *reference, delta))
            by_edge = iter(())
            if stationaries:
                values = risk.evaluate(*(np.concatenate(column) for column in zip(*stationaries)))
                ends = np.cumsum([len(edge[0]) for edge in stationaries])[:-1]
                by_edge = zip(np.split(values.rho_tilde, ends), np.split(values.min_wheel_load, ends))
            for v1, ramp, possible, reference, stationary in edges:
                adhesion = next(by_edge) if stationary else None
                for label, edge in self._score_edges(ramp, possible, risk, reference, adhesion):
                    if not _risk_feasible(edge, c):
                        continue
                    delta, peak, critical_peak = _peak_increment(edge, label, risk, c)
                    total = label.cost + _edge_cost(edge, ramp[-1], 0, c).total + delta
                    arrival = edge.t[-1]
                    key = v1, round((arrival - risk.t_c) / c.dt)
                    old = candidates.get(key)
                    if old is None or (total, arrival) < (old.cost, old.t):
                        candidates[key] = _ScheduleLabel(arrival, v1, total, label, edge,
                                                         label.wait, label.switch_t, peak, critical_peak)
            # In the stationary phase the same future edge risks apply to early
            # and late labels. Keep only the time/cost Pareto frontier per speed.
            labels, pareto = [], {}
            for label in sorted(candidates.values(), key=lambda item: (item.t, item.cost)):
                # An open critical window can still accrue a different peak
                # for stationary labels with different remaining window lengths.
                window_open = (c.w_crit_peak > 0. and risk.H_d > 0. and label.switch_t is not None
                               and label.t <= label.switch_t + risk.H_d + 1e-9)
                if label.t - risk.t_c >= risk.plateau_s and not window_open:
                    if c.w_peak == 0.:
                        if label.cost >= pareto.get(label.speed, np.inf) - 1e-12:
                            continue
                        pareto[label.speed] = label.cost
                    else:
                        frontier = pareto.setdefault(label.speed, [])
                        base = label.cost - c.w_peak * label.peak_rho**2
                        if any(cost <= label.cost + 1e-12 and past <= base + 1e-12 for cost, past in frontier):
                            continue
                        frontier[:] = [(cost, past) for cost, past in frontier
                                       if not (label.cost <= cost and base <= past)]
                        frontier.append((label.cost, base))
                labels.append(label)
            if not labels:
                break
        return labels

    def _switch_labels(self, path, labels, risk, deadline):
        c = self.config
        duration = 0.
        if risk.mode in (RiskMode.P1, RiskMode.P_oracle):
            duration = min(c.max_wait_at_switch, risk.H_d)
        pose, steer, _, _ = path.reverse.evaluate(0.)
        candidates = []
        for label in labels:
            switched = _ScheduleLabel(label.t, 0., label.cost, label.parent, label.edge, 0., label.t,
                                      label.peak_rho, 0.)
            candidates.append(switched)
            # Waiting is available only while this checkpoint has valid phase information.
            horizon = max(0., risk.t_c + risk.H_d - label.t)
            maximum = min(duration, deadline - label.t, horizon)
            if maximum <= 1e-10:
                continue
            waits = np.unique(np.r_[np.arange(0., maximum, c.wait_edge_dt), maximum])
            local = np.union1d(_include_samples(waits, _duration_samples(maximum, c.sample_dt)), [0., maximum])
            zero = np.zeros(len(local))
            evaluated = _trajectory(label.t + local, np.broadcast_to(pose, (len(local), 4)),
                                    zero, np.full(len(local), steer), zero, zero, self.plant, risk)
            for wait in waits[1:]:
                end = np.searchsorted(local, wait, side="right")
                edge = evaluated.slice(slice(0, end))
                if _risk_feasible(edge, c):
                    delta, peak, critical_peak = _peak_increment(edge, switched, risk, c)
                    cost = label.cost + _edge_cost(edge, 0., 0, c).total + delta
                    candidates.append(_ScheduleLabel(label.t + wait, 0., cost, label, edge, wait, label.t,
                                                     peak, critical_peak))
        return candidates

    def _schedule(self, path, risk, t0, deadline, *, gate=None, forward_start=0., start_speed=0., reverse_only=False):
        labels = [_ScheduleLabel(t0, start_speed, 0.)]
        if not reverse_only:
            labels = self._advance(path.forward, labels, forward_start, path.forward.length,
                                   gate, risk, deadline, True)
        labels = self._switch_labels(path, labels, risk, deadline)
        labels = self._advance(path.reverse, labels, 0., path.reverse.length, None, risk, deadline, True)
        if not labels:
            return None
        winner = min(labels, key=lambda label: (label.cost, label.t, label.wait))
        label, edges = winner, []
        while label is not None:
            if label.edge is not None:
                edges.append(label.edge)
            label = label.parent
        trajectory = PlanTrajectory.join(reversed(edges))
        return trajectory, winner.wait, winner.switch_t

    def plan(self, corridors, risk=None, *, t0=0., x_gate=None):
        started = perf_counter()
        risk = risk if risk is not None else AdhesionRiskEvaluator(self.plant, t_c=t0)
        if not np.isfinite(t0) or t0 < risk.t_c:
            raise ValueError("Planning start must be finite and at or after the risk checkpoint")
        if isinstance(corridors, CorridorPath):
            corridors = (corridors,)
        schedules = []
        for path in corridors:
            if not self._geometry_feasible(path):
                continue
            gate = path.turn_gate(x_gate) if x_gate is not None else None
            if x_gate is not None and (gate is None or not 0 < gate < path.forward.length):
                continue
            schedule = self._schedule(path, risk, t0, t0 + self.config.T_max, gate=gate)
            if schedule is None:
                continue
            trajectory, wait, switch = schedule
            base = _edge_cost(trajectory, path.arc_length_m, 1, self.config)
            peak = float(np.max(trajectory.rho_tilde))
            critical_peak = _window_peak(trajectory, switch, switch + risk.H_d)
            cost = _with_peak_cost(base, self.config, peak, critical_peak).total
            schedules.append((cost, path, trajectory, wait, switch))
        for _, path, trajectory, wait, switch in sorted(schedules, key=lambda item: item[0]):
            result = self._result(trajectory, started, corridor_id=path.corridor_id, wait=wait,
                                  critical=(switch, switch + risk.H_d), length=path.arc_length_m)
            if result.success:
                return result
        return self._failure(started, "NO_FEASIBLE_CORRIDOR_SCHEDULE")


class ThreeCheckpointReplanner:
    """Freeze topology at departure and reschedule only the unexecuted suffix at each event."""

    def __init__(self, planner, frame=None, mode=RiskMode.P1, predictor=None, H_d=0., *, dt=0.25, window_s=120.,
                 quantile: float = 0.90, augment_risk_corridor: bool = False,
                 risk_corridor_weight: float = 3.0, risk_cache_grid: tuple[int, int, int] = (9, 5, 12),
                 risk_corridor_max_expansions: int | None = None):
        if not np.isfinite([dt, window_s, H_d]).all() or min(dt, window_s) <= 0 or H_d < 0:
            raise ValueError("Sampling interval and window must be positive and the valid horizon nonnegative")
        if not np.isfinite(risk_corridor_weight) or risk_corridor_weight < 0.:
            raise ValueError("Corridor risk weight must be finite and nonnegative")
        if len(risk_cache_grid) != 3 or any(not isinstance(size, (int, np.integer)) or size < 2
                                           for size in risk_cache_grid):
            raise ValueError("The risk cache needs three integer axis sizes of at least two")
        self.planner, self.frame, self.mode = planner, SurfaceFrame() if frame is None else frame, RiskMode(mode)
        self.predictor, self.H_d, self.dt = predictor, H_d, dt
        self.quantile = quantile
        self.window_samples = max(1, round(window_s / dt))
        self.augment_risk_corridor = augment_risk_corridor
        self.risk_corridor_weight = risk_corridor_weight
        self.risk_cache_grid = risk_cache_grid
        self.risk_corridor_max_expansions = risk_corridor_max_expansions

    def _checkpoint_risk(self, motion, t_c):
        # A causal source is invoked only on this explicit, trailing slice.
        history = None
        if self.mode not in (RiskMode.P_flat, RiskMode.P_oracle):
            times = t_c - self.dt * np.arange(self.window_samples - 1, -1, -1)
            sampler = motion.sample_at if hasattr(motion, "sample_at") else motion
            history = sampler(times)
            if np.shape(history) != (len(times), 9):
                raise ValueError("The history source must return nine DeckState fields for each requested time")
        return AdhesionRiskEvaluator(self.planner.plant, self.frame, self.mode, history, self.predictor,
                                     self.H_d, dt=self.dt, t_c=t_c, quantile=self.quantile,
                                     trajectory=motion if self.mode is RiskMode.P_oracle else None)

    @staticmethod
    def _prefix(trajectory, pose, *, speed=None):
        matches = np.all(np.isclose(trajectory.pose, pose, rtol=0., atol=1e-8), axis=1)
        if speed is not None:
            matches &= np.abs(trajectory.v - speed) < 1e-9
        indices = np.flatnonzero(matches)
        if not len(indices):
            raise RuntimeError("Checkpoint is missing from the scheduled trajectory")
        return trajectory.slice(slice(0, indices[0] + 1))

    def plan(self, corridors, motion, *, x_gate, t0=0.):
        started = perf_counter()
        planner = self.planner
        paths = (corridors,) if isinstance(corridors, CorridorPath) else tuple(corridors)
        if len({path.corridor_id for path in paths}) != len(paths):
            raise ValueError("Candidate corridor identifiers must be unique")
        history_count = 0 if self.mode in (RiskMode.P_flat, RiskMode.P_oracle) else self.window_samples
        departure = self._checkpoint_risk(motion, t0)
        if (self.augment_risk_corridor and paths and self.risk_corridor_weight > 0.
                and self.mode in (RiskMode.P0, RiskMode.P_env, RiskMode.P1, RiskMode.P_oracle)):
            from .corridor_synth import synthesize_risk_guided_corridor

            xmin, ymin, xmax, ymax = planner.scene.deck.bounds
            nx, ny, npsi = self.risk_cache_grid
            tau = 0. if self.mode in (RiskMode.P0, RiskMode.P_oracle) else None
            cache = departure.build_spatial_cache(np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny),
                                                  np.linspace(-np.pi, np.pi, npsi, endpoint=False), tau=tau)
            corridor, gate = synthesize_risk_guided_corridor(
                planner.scene, planner.sdf, planner.footprints, planner.plant,
                paths[0].forward.evaluate(0.)[0], paths[0].goal, cache, planner_config=planner.config,
                risk_weight=self.risk_corridor_weight, existing_corridors=paths,
                max_expansions=self.risk_corridor_max_expansions,
            )
            if corridor is not None and gate is not None and corridor.corridor_id not in {p.corridor_id for p in paths}:
                paths = (*paths, corridor)
                x_gate = gate
        initial = planner.plan(paths, departure, t0=t0, x_gate=x_gate)
        if not initial.success:
            return replace(initial, solve_time_s=perf_counter() - started)
        path = next(path for path in paths if path.corridor_id == initial.corridor_id)
        gate = path.turn_gate(x_gate)
        logs = [CheckpointLog("ckpt1_departure", t0, path.corridor_id, history_count, H_d=self.H_d)]
        prefix = self._prefix(initial.trajectory, path.forward.evaluate(gate)[0])
        second_t = prefix.t[-1]
        gate_risk = self._checkpoint_risk(motion, second_t)
        logs.append(CheckpointLog("ckpt2_turn_gate", second_t, path.corridor_id, history_count, H_d=self.H_d))
        deadline = t0 + planner.config.T_max
        gate_plan = planner._schedule(path, gate_risk, second_t, deadline,
                                      forward_start=gate, start_speed=prefix.v[-1])
        if gate_plan is None:
            return planner._failure(started, "TURN_GATE_REPLAN_INFEASIBLE", logs)
        approach = self._prefix(gate_plan[0], path.reverse.evaluate(0.)[0], speed=0.)
        switch_t = approach.t[-1]
        switch_risk = self._checkpoint_risk(motion, switch_t)
        reverse_plan = planner._schedule(path, switch_risk, switch_t, deadline, reverse_only=True)
        wait = reverse_plan[1] if reverse_plan is not None else 0.
        logs.append(CheckpointLog("ckpt3_zero_speed_gear_switch", switch_t, path.corridor_id,
                                  history_count, wait, self.H_d))
        if reverse_plan is None:
            return planner._failure(started, "GEAR_SWITCH_REPLAN_INFEASIBLE", logs)
        reverse = reverse_plan[0]
        combined = PlanTrajectory.join((prefix, approach, reverse))
        result = planner._result(combined, started, corridor_id=path.corridor_id, wait=wait,
                                 critical=(switch_t, switch_t + self.H_d), length=path.arc_length_m, logs=logs)
        if result.success:
            mask = reverse.t <= switch_t + self.H_d + 1e-9
            result = replace(result, peak_rho_crit_window=float(np.max(reverse.rho_tilde[mask])))
        return result
