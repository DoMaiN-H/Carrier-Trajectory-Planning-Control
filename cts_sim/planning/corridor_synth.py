"""Geometric search and certification of forward/reverse articulated corridors."""

from heapq import heappop, heappush
from itertools import count

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..config import PlantConfig
from ..dynamics._terms import wheel_contacts
from ..dynamics.kinematics import (
    delta_limit, heading, independent_to_generalized, kinematic_rhs, reconstruct_pose, wrap_angle,
)
from ..environment.geometry import Scene, SceneSDF
from .planner import CorridorPath, PlannerConfig, VehicleFootprints, _CorridorLeg, build_smooth_corridor_path
from .risk_field import SpatialRiskCache


def _conservative_clearances(sdf, footprints, plant, states):
    """Stage-2 lower bounds at every body disc and wheel/hitch contact."""
    pose = reconstruct_pose(states, plant.geometry)
    centers = np.concatenate((
        footprints.disc_coords(footprints.trailer_discs, pose.p_M, states[..., 2]),
        footprints.disc_coords(footprints.tractor_discs, pose.p_H, pose.psi_T),
    ), axis=-2)
    radii = np.array([disc.radius for disc in (*footprints.trailer_discs, *footprints.tractor_discs)])
    solid = sdf.lookup(centers, layer="solid", conservative=True) - radii
    if footprints.use_two_layer_deck_boundary:
        x8 = np.concatenate((states, np.zeros_like(states)), axis=-1)
        q, _ = independent_to_generalized(x8, plant.geometry)
        wheels, hitch = wheel_contacts(q, plant)
        contacts = np.concatenate((wheels.reshape(*states.shape[:-1], 6, 2), hitch[..., None, :]), axis=-2)
        edge = sdf.lookup(contacts, layer="edge", conservative=True)
    else:
        edge = sdf.lookup(centers, layer="edge", conservative=True) - radii
    return solid, edge


def _integrate(start, steering, step, model):
    """Batched RK4 in tractor travel, used only for search and shooting."""
    states = [np.broadcast_to(start, (*steering.shape[1:], 4))]
    midpoint = (steering.shape[0] - 1) // 2
    step = np.asarray(step)[..., None]
    for i in range(midpoint):
        y = states[-1]
        a, b, c = steering[2*i:2*i + 3]
        k1 = kinematic_rhs(y, 1., a, model)
        k2 = kinematic_rhs(y + .5 * step * k1, 1., b, model)
        k3 = kinematic_rhs(y + .5 * step * k2, 1., b, model)
        k4 = kinematic_rhs(y + step * k3, 1., c, model)
        states.append(y + (step / 6.) * (k1 + 2*k2 + 2*k3 + k4))
    return np.stack(states)


def _capped_risk(cache, x, y, heading):
    x = np.clip(x, cache.x[0], cache.x[-1])
    y = np.clip(y, cache.y[0], cache.y[-1])
    rho = cache.query_cache(x, y, heading).rho_tilde
    return np.where(np.isfinite(rho), np.minimum(rho, 1.5), 1.5)


class _DeckDistance:
    """Clearance-weighted 8-connected distance to an aligned approach point."""

    def __init__(self, scene, sdf, target, *, clearance_weight,
                 risk_cache=None, risk_weight: float = 0.0, repulsion_points=None,
                 repulsion_weight: float = 0.0, repulsion_sigma: float = 12.0):
        if (not np.isfinite([risk_weight, repulsion_weight, repulsion_sigma]).all()
                or min(risk_weight, repulsion_weight) < 0. or repulsion_sigma <= 0.):
            raise ValueError("Risk and repulsion weights must be finite and nonnegative, with positive sigma")
        xmin, ymin, xmax, ymax = scene.deck.bounds
        self.origin = np.array([xmin, ymin])
        self.spacing = 2.
        nx, ny = 1 + np.ceil((np.array([xmax, ymax]) - self.origin) / self.spacing).astype(int)
        x, y = np.meshgrid(np.arange(nx), np.arange(ny))
        points = self.origin + self.spacing * np.stack((x, y), axis=-1)
        self.penalty_grid = None
        if repulsion_points is not None and len(repulsion_points) and repulsion_weight > 0.:
            distance, _ = cKDTree(repulsion_points).query(points)
            self.penalty_grid = repulsion_weight * np.exp(-0.5 * (distance / repulsion_sigma)**2)
        edge = sdf.lookup(points, layer="edge", conservative=True)
        solid = sdf.lookup(points, conservative=True)
        clearance = np.minimum(edge, solid)
        valid = clearance > 1.
        nodes = np.arange(nx * ny).reshape(ny, nx)
        rows, cols, weights = [], [], []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = (slice(0, ny-dy), slice(max(0, -dx), min(nx, nx-dx)))
            b = (slice(dy, ny), slice(max(0, dx), min(nx, nx+dx)))
            connected = valid[a] & valid[b]
            gap = np.minimum(clearance[a][connected], clearance[b][connected])
            rows.extend((nodes[a][connected], nodes[b][connected]))
            cols.extend((nodes[b][connected], nodes[a][connected]))
            multiplier = 1 + clearance_weight * np.exp(-gap / 4.)
            if self.penalty_grid is not None:
                multiplier += 0.5 * (self.penalty_grid[a][connected] + self.penalty_grid[b][connected])
            if risk_cache is not None and risk_weight > 0.:
                mx, my = (0.5 * (points[a][connected] + points[b][connected])).T
                forward = _capped_risk(risk_cache, mx, my, np.arctan2(dy, dx))
                backward = _capped_risk(risk_cache, mx, my, np.arctan2(-dy, -dx))
                multiplier += risk_weight * np.minimum(forward, backward)**2
            cost = self.spacing * np.hypot(dx, dy) * multiplier
            weights.extend((cost, cost))
        graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(nodes.size, nodes.size)).tocsr()
        distance = np.linalg.norm(points - target, axis=-1)
        nearest = int(np.argmin(np.where(valid, distance, np.inf)))
        self.grid = dijkstra(graph, indices=nearest).reshape(ny, nx)
        self.target = target

    def local_penalty(self, position) -> float:
        if self.penalty_grid is None:
            return 0.
        coords = (position - self.origin) / self.spacing
        ny, nx = self.penalty_grid.shape
        if not (0. <= coords[0] <= nx - 1 and 0. <= coords[1] <= ny - 1):
            return 0.
        x, y = np.rint(coords).astype(int)
        return float(self.penalty_grid[y, x])

    def estimate(self, position):
        x, y = np.rint((position - self.origin) / self.spacing).astype(int)
        ny, nx = self.grid.shape
        value = self.grid[y, x] if 0 <= x < nx and 0 <= y < ny else np.inf
        return value if np.isfinite(value) else np.linalg.norm(position - self.target) + 15.


class _Search:
    def __init__(self, scene, sdf, footprints, plant, config, start, goal):
        self.scene, self.sdf, self.footprints = scene, sdf, footprints
        self.plant, self.config = plant, config
        self.model = plant.geometry
        self.start, self.goal = start, goal
        self.step = 7.
        self.ramp = 4.
        self.initial = .5
        self.steers = np.linspace(-.93 * config.delta_fwd_max, .93 * config.delta_fwd_max, 5)
        speed = min(v for v in config.speed_primitives if v > 0)
        self.rate_bound = min(.28, config.delta_rate_max / speed)
        self.max_length = config.T_max * max(config.speed_primitives)
        self.prefix = _CorridorLeg(start, [(0., 0.), (self.initial, 0.)], 1, self.model)

    def gaps(self, states):
        return _conservative_clearances(self.sdf, self.footprints, self.plant, states)

    def feasible(self, states, *, reserve=0.):
        solid, edge = self.gaps(states)
        return ((np.min(solid, axis=-1) >= self.config.d_safe + reserve)
                & (np.min(edge, axis=-1) >= self.config.d_edge + reserve)
                & (np.abs(states[..., 3]) <= self.config.beta_max))

    def reverse_cusps(self):
        """Integrate zero steering from the goal in the inverse direction."""
        distances = (24., 30., 18., 12., 16., 10., 8., 6., 4., 2., 1., 36., 42.)
        delta = self.goal - self.start
        if np.linalg.norm(delta[:2]) < 35. and abs(wrap_angle(delta[2])) < .35:
            if abs(delta[:2] @ heading(self.goal[2])) < .7 * np.linalg.norm(delta[:2]):
                distances = (30., 36., 24., 42., 18., 16., 12., 10., 8., 6., 4., 2., 1.)
            else:
                distances = (8., 12., 16., 24., 30., 18., 10., 6., 4., 2., 1., 36., 42.)
        leg = _CorridorLeg(self.goal, [(0., 0.), (max(distances), 0.)], 1, self.model)
        u = np.linspace(0., leg.length, 1 + int(np.ceil(leg.length / .20)))
        states = leg.evaluate(u)[0]
        clear = self.feasible(states)
        for distance in distances:
            cusp = leg.evaluate(distance)[0]
            if clear[u <= distance].all() and self.feasible(cusp):
                yield cusp, distance

    def _finish(self, controls, cusp, distance, corridor_id):
        knots = [(0., 0.), (self.initial, 0.)]
        for (_, previous), (u, steer) in zip(controls, controls[1:]):
            if steer != previous:
                knots.append((u - self.step + self.ramp, steer))
            knots.append((u, steer))
        prefix = self.prefix if len(knots) == 2 else _CorridorLeg(self.start, knots, 1, self.model)
        state, steer, _, _ = prefix.evaluate(prefix.length)
        tangent = heading(cusp[2])
        offset = cusp[:2] - state[:2]
        along = float(offset @ tangent)
        if along < 3.:
            return None
        lateral = np.array([-tangent[1], tangent[0]])
        side = float(offset @ lateral)
        vertical = len(controls) == 1 and abs(tangent[0]) < 1e-4 and abs(side) < 1e-4
        # The equal-steering first interval joins the prefix with zero derivative.
        fractions = np.array([0., .08, .26, .47, .66, .83, .92, 1.])
        n_steps = max(12, int(np.ceil(along / .55)))
        samples = np.linspace(0., 1., 2 * n_steps + 1)
        # Reverse travel amplifies cusp articulation errors. Account for that
        # sensitivity when matching the forward shot to the reverse leg.
        scale = self.model.l_a * np.array([1., np.exp(distance / self.model.l_a)])
        length = max(along, np.linalg.norm(offset))

        def profile(params):
            ends = np.broadcast_to(steer, (2, *params.shape[1:]))
            return np.concatenate((ends, params[1:], np.zeros_like(ends)), axis=0)

        def residuals(params):
            steering = profile(params)
            spline = PchipInterpolator(fractions, steering)
            poses = _integrate(state, spline(samples), params[0] / n_steps, self.model)
            error = poses[-1] - cusp
            terminal = np.concatenate((error[..., :2], scale * wrap_angle(error[..., 2:])), axis=-1)
            solid, edge = self.gaps(poses)
            violations = np.concatenate((
                np.maximum(0., self.config.d_safe + .20 - np.min(solid, axis=-1)),
                np.maximum(0., self.config.d_edge + .20 - np.min(edge, axis=-1)),
                5 * np.maximum(0., np.abs(poses[..., 3]) - self.config.beta_max + .04),
                5 * np.maximum(0., np.abs(spline.derivative()(samples) / params[0]) - self.rate_bound),
                .05 * np.diff(steering, n=2, axis=0),
            ))
            mid_offset = (poses[n_steps // 2, ..., :2] - state[:2]) @ lateral
            gate_offset = np.asarray(mid_offset - .6)[None, ...] if vertical else violations[:0]
            return np.concatenate((100 * terminal.T, violations, gate_offset), axis=0)

        def jacobian(params):
            eps = 1e-5
            perturbations = params[:, None] + eps * np.column_stack((np.zeros(len(params)), np.eye(len(params))))
            values = residuals(perturbations)
            return (values[:, 1:] - values[:, :1]) / eps

        steer_bound = .98 * self.config.delta_fwd_max
        initial = np.array([length, .45*steer, .12*steer, -.005, .002])
        if len(controls) == 1 and abs(side) > 1.:
            curvature = np.arctan(8. * self.model.l_t * side / length**2)
            bend = float(np.clip(curvature, -.85 * steer_bound, .85 * steer_bound))
            initial[1:] = bend * np.array([1., .68, -.68, -1.])
        elif vertical:
            initial[1:] = np.array([.20, -.17, -.12, .18]) * steer_bound
        solution = least_squares(
            residuals, initial, jac=jacobian,
            bounds=([max(2., .70*length), *([-steer_bound]*4)], [1.7*length+3., *([steer_bound]*4)]),
            x_scale=[10., .1, .1, .1, .1], max_nfev=40,
            ftol=1e-5, xtol=1e-5,
        )
        if np.max(np.abs(solution.fun[:4])) > 2.:
            return None
        suffix = np.column_stack((prefix.length + fractions[1:] * solution.x[0], profile(solution.x)[1:]))
        corridor = build_smooth_corridor_path(
            self.start, np.vstack((knots, suffix)), [(0., 0.), (distance, 0.)], self.model,
            corridor_id=corridor_id,
        )
        return corridor if self.certify(corridor) and _shared_gate([corridor]) is not None else None

    def certify(self, corridor):
        """Apply exact and conservative checks to the final integrated PCHIP legs."""
        cfg, model = self.config, self.model
        forward, reverse = corridor.forward, corridor.reverse
        if (forward.steering(forward.length) != reverse.steering(0.)
                or forward._rate_bound(0., forward.length) > self.rate_bound
                or forward.length / max(cfg.speed_primitives) + reverse.length / abs(min(cfg.speed_primitives))
                >= cfg.T_max):
            return False
        states = []
        for leg, bound in ((forward, cfg.delta_fwd_max), (reverse, cfg.delta_rev_factor * delta_limit(model))):
            # The bound also covers tractor-to-trailer travel amplification for off-axle hitches.
            step = .25 / np.hypot(1., model.m1 * np.tan(bound) / model.l_t)
            u = np.union1d(leg.knots[:, 0], np.linspace(0., leg.length, 1 + int(np.ceil(leg.length / step))))
            poses, steer, _, _ = leg.evaluate(u)
            if np.max(np.abs(steer)) > bound or not self.feasible(poses).all():
                return False
            states.append(poses)
        ends = reconstruct_pose(np.stack((corridor.goal, self.goal)), model).p_E
        error = np.abs(wrap_angle(corridor.goal[2:] - self.goal[2:]))
        if np.linalg.norm(ends[0] - ends[1]) > .15 or np.any(error > np.deg2rad([.5, 2.])):
            return False
        return self.footprints.check_path(
            self.scene, None, np.concatenate(states), config=cfg, plant=self.plant, exact=True,
        ).feasible

    def search(self, cusp, distance, corridor_id, *, clearance_weight,
               risk_cache=None, risk_weight: float = 0., repulsion_points=None,
               repulsion_weight: float = 0., repulsion_sigma: float = 12.,
               max_expansions: int | None = None):
        use_risk = risk_cache is not None and risk_weight > 0.
        use_repulsion = repulsion_points is not None and repulsion_weight > 0.
        tangent = heading(cusp[2])
        guide = _DeckDistance(self.scene, self.sdf, cusp[:2] - 13. * tangent,
                              clearance_weight=clearance_weight, risk_cache=risk_cache,
                              risk_weight=risk_weight, repulsion_points=repulsion_points,
                              repulsion_weight=repulsion_weight, repulsion_sigma=repulsion_sigma)
        serial = count()
        start = self.prefix.evaluate(self.initial)[0]
        initial_controls = ((self.initial, 0.),)
        lateral_axis = np.array([-tangent[1], tangent[0]])
        offset = cusp[:2] - start[:2]
        along = offset @ tangent
        if (not (use_risk or use_repulsion)
                and 8. <= along <= 49. and abs(offset @ lateral_axis) <= .8 * along
                and abs(wrap_angle(start[2] + start[3] - cusp[2] - cusp[3])) < .50):
            direct = self._finish(initial_controls, cusp, distance, corridor_id)
            if direct is not None:
                return direct
        queue = [(0., next(serial), 0., start, initial_controls)]
        settled = set()
        shot_cells = set()
        steps = np.linspace(0., self.step, 9)
        fraction = np.minimum(1., steps / self.ramp)
        ramp = (fraction**2 * (3 - 2*fraction))[:, None]
        max_travel = self.max_length - distance * max(self.config.speed_primitives) / abs(min(self.config.speed_primitives))
        limit = self.config.max_expansions if max_expansions is None else max_expansions
        while queue and len(settled) < limit:
            _, _, cost, state, controls = heappop(queue)
            u, steer = controls[-1]
            key = (*np.rint(state[:2] / 2.).astype(int), round(wrap_angle(state[2]) / .21),
                   round(state[3] / .25), steer)
            if key in settled:
                continue
            settled.add(key)
            offset = cusp[:2] - state[:2]
            along, side = float(offset @ tangent), float(offset @ lateral_axis)
            angle = abs(wrap_angle(state[2] + state[3] - cusp[2] - cusp[3]))
            if 6. <= along <= 32. and abs(side) <= min(5., .32 * along) and angle < .45:
                shot_key = (*np.rint(state[:2] / 3.).astype(int), round(wrap_angle(state[2]) / .25))
                if shot_key not in shot_cells:
                    shot_cells.add(shot_key)
                    corridor = self._finish(controls, cusp, distance, corridor_id)
                    if corridor is not None:
                        return corridor
            if u + self.step + np.linalg.norm(offset) > max_travel:
                continue
            allowed = self.steers[np.abs(self.steers - steer) * 1.5 <= self.rate_bound * self.ramp]
            rollouts = _integrate(state, steer + ramp * (allowed - steer), self.step / 4., self.model)
            clear = self.feasible(rollouts[1:], reserve=.12).all(axis=0)
            if not np.any(clear):
                continue
            if use_risk:
                rx, ry, rpsi, _ = np.moveaxis(rollouts[1:, clear], -1, 0)
                risk_penalty = risk_weight * np.mean(_capped_risk(risk_cache, rx, ry, rpsi)**2, axis=0)
            else:
                risk_penalty = np.zeros(np.count_nonzero(clear))
            solid, edge = self.gaps(rollouts[-1])
            gap = np.minimum(solid.min(axis=-1), edge.min(axis=-1))
            for following, target, clearance, penalty in zip(
                rollouts[-1, clear], allowed[clear], gap[clear], risk_penalty,
            ):
                remaining = guide.estimate(following[:2])
                position = cusp[:2] - following[:2]
                if position @ tangent > 0 and abs(position @ lateral_axis) < 5.:
                    angle = abs(wrap_angle(following[2] + following[3] - cusp[2] - cusp[3]))
                    remaining = min(remaining + 13., np.linalg.norm(position) + 17.*angle)
                else:
                    remaining += 13.
                multiplier = 1. + .10*abs(target)/self.steers[-1] + clearance_weight * np.exp(-clearance / 2.)
                if use_risk:
                    multiplier += penalty
                if use_repulsion:
                    multiplier += guide.local_penalty(following[:2])
                edge_cost = self.step * multiplier
                total = cost + edge_cost
                path = (*controls, (u + self.step, target))
                heappush(queue, (total + 1.65*remaining, next(serial), total, following, path))
        return None


def _shared_gate(corridors):
    leg = corridors[0].forward
    stations = leg.evaluate(leg.length * np.linspace(.5, .85, 37))[0][:, 0]
    ends = leg.evaluate([0., leg.length])[0][:, 0]
    for x in stations:
        if np.min(np.abs(ends - x)) < 1e-4:
            continue
        crossings = [corridor.turn_gate(x) for corridor in corridors]
        if all(crossing is not None and 0. < crossing < corridor.forward.length
               for corridor, crossing in zip(corridors, crossings)):
            return float(x)
    return None


def synthesize_corridor_paths(
    scene: Scene, sdf: SceneSDF, footprints: VehicleFootprints, plant_config: PlantConfig,
    start_pose: np.ndarray, goal_pose: np.ndarray, *, planner_config: PlannerConfig | None = None,
    max_corridors: int = 2, corridor_id_prefix: str = "custom",
) -> tuple[tuple[CorridorPath, ...], float]:
    """Search articulated rollouts, shoot to a reverse cusp, and certify each corridor."""
    config = PlannerConfig() if planner_config is None else planner_config
    start, goal = np.asarray(start_pose, dtype=float), np.asarray(goal_pose, dtype=float)
    if start.shape != (4,) or goal.shape != (4,) or not np.isfinite([start, goal]).all():
        raise ValueError("Start and goal must be finite four-coordinate M-frame poses")
    if not isinstance(max_corridors, int) or max_corridors < 1:
        raise ValueError("max_corridors must be a positive integer")
    search = _Search(scene, sdf, footprints, plant_config, config, start, goal)
    if not search.feasible(np.stack((start, goal))).all():
        raise ValueError("Start or goal violates the conservative safety or articulation margins")
    cusps = list(search.reverse_cusps())
    corridors = []
    x_gate = None
    repulsion_points = []
    for cusp, distance in cusps:
        corridor_id = f"{corridor_id_prefix}_{len(corridors) + 1}"
        candidate, gate = None, None
        if corridors:
            candidate = search.search(cusp, distance, corridor_id, clearance_weight=.60,
                                      repulsion_points=np.concatenate(repulsion_points),
                                      repulsion_weight=1.2, repulsion_sigma=12.)
            if candidate is not None:
                gate = _shared_gate([*corridors, candidate])
        if gate is None:
            candidate = search.search(cusp, distance, corridor_id, clearance_weight=.40 if not corridors else 1.)
            if candidate is not None:
                gate = _shared_gate([*corridors, candidate])
        if gate is not None:
            corridors.append(candidate)
            x_gate = gate
            leg = candidate.forward
            samples = np.linspace(.15 * leg.length, .85 * leg.length, 1 + int(np.ceil(.70 * leg.length)))
            repulsion_points.append(leg.evaluate(samples)[0][:, :2])
        if len(corridors) == max_corridors:
            break
    if x_gate is None:
        raise ValueError("No collision-free, kinematically feasible forward/reverse corridor found")
    return tuple(corridors), x_gate


def synthesize_risk_guided_corridor(
    scene: Scene, sdf: SceneSDF, footprints: VehicleFootprints, plant_config: PlantConfig,
    start_pose: np.ndarray, goal_pose: np.ndarray, risk_cache: SpatialRiskCache | None,
    *, planner_config: PlannerConfig | None = None, risk_weight: float = 3.0,
    corridor_id: str = "risk_guided", existing_corridors: tuple[CorridorPath, ...] = (),
    max_expansions: int | None = None, max_cusps: int = 4,
) -> tuple[CorridorPath | None, float | None]:
    """Search for a certified corridor using a checkpoint's static adhesion risk."""
    start, goal = np.asarray(start_pose, dtype=float), np.asarray(goal_pose, dtype=float)
    if start.shape != (4,) or goal.shape != (4,) or not np.isfinite([start, goal]).all():
        raise ValueError("Start and goal must be finite four-coordinate M-frame poses")
    if not np.isfinite(risk_weight) or risk_weight < 0.:
        raise ValueError("risk_weight must be finite and nonnegative")
    if not isinstance(max_cusps, int) or max_cusps < 1:
        raise ValueError("max_cusps must be a positive integer")
    if risk_cache is None or risk_weight == 0.:
        return None, None
    config = PlannerConfig() if planner_config is None else planner_config
    search = _Search(scene, sdf, footprints, plant_config, config, start, goal)
    if not search.feasible(np.stack((start, goal))).all():
        return None, None
    cusps = list(search.reverse_cusps())
    for cusp, distance in cusps[:max_cusps]:
        candidate = search.search(cusp, distance, corridor_id, clearance_weight=.40,
                                  risk_cache=risk_cache, risk_weight=risk_weight, max_expansions=max_expansions)
        if candidate is not None:
            gate = _shared_gate([*existing_corridors, candidate])
            if gate is not None:
                return candidate, gate
    return None, None
