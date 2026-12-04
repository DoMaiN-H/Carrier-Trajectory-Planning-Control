"""Implicit Radau tracking, causal deck preview, and closed-loop Plant replay."""

from dataclasses import dataclass
from enum import Enum
from time import perf_counter

import casadi as ca
import numpy as np
from scipy.linalg import solve_discrete_are

from ..dynamics.kinematics import generalized_to_independent, independent_to_generalized, terminal_errors
from ..dynamics.plant import Plant, PlantState
from ..environment.wave_deck import DeckState
from ..prediction.predictors import ConditionalDeckDistribution
from .baselines import CKinConfig, KinematicBaselineController
from ..dynamics.symbolic import IPOPT_QUIET, RADAU_NODES, SymbolicVehicleModel, _RadauTranscription
from ..dynamics.symbolic import body_projected_error_8d


@dataclass(frozen=True)
class NMPCConfig:
    Ts: float = 0.10
    N_steps: int = 30
    w_sigma: float = 10000.
    v_ctrl_min: float = 0.20
    epsilon_decay_margin: float = 1e-3
    state_error_scales: tuple = (0.5, 0.5, np.deg2rad(1), np.deg2rad(5), 0.5, 0.2, 0.1, 0.1)
    input_scales: tuple = (20000., np.deg2rad(35))
    Q_diag: tuple = (10., 20., 25., 6., 1., 2., 0.5, 0.5)
    Su_diag: tuple = (0.1, 0.5)
    R_diag: tuple = (0.05, 0.2)
    U_diag: tuple = (0.5, 2.)
    F_d_max: float = 40000.
    delta_max: float = np.deg2rad(35)
    delta_rate_max: float = np.deg2rad(20)
    beta_max: float = np.deg2rad(65)
    terminal_pose_weight_scale: float = 5.
    ipopt_max_iter: int = 80
    ipopt_tol: float = 1e-4
    step_timeout_s: float = 2.
    position_tol_m: float = 0.5
    heading_tol_deg: float = 1.
    hold_brake_gain: float = 8000.0
    mean_decay_s: float = 1.0
    gear_speed_tol_m_s: float = 0.10
    gear_transition_relax_steps: int = 2
    ipopt_expand: bool = True
    ipopt_mehrotra: bool = False

    def __post_init__(self):
        groups = (self.state_error_scales, self.input_scales, self.Q_diag, self.Su_diag,
                  self.R_diag, self.U_diag)
        if tuple(map(len, groups)) != (8, 2, 8, 2, 2, 2):
            raise ValueError("Invalid state or input weight dimensions")
        positive = (self.Ts, self.w_sigma, self.v_ctrl_min, self.epsilon_decay_margin,
                    self.F_d_max, self.delta_max, self.delta_rate_max, self.beta_max,
                    self.terminal_pose_weight_scale, self.ipopt_tol, self.step_timeout_s,
                    self.position_tol_m, self.heading_tol_deg, self.hold_brake_gain, self.mean_decay_s,
                    *self.state_error_scales,
                    *self.input_scales, *self.Q_diag, *self.Su_diag)
        if (not np.isfinite((*positive, *self.R_diag, *self.U_diag)).all() or min(positive) <= 0
                or min(*self.R_diag, *self.U_diag) < 0
                or np.any(np.add(self.R_diag, self.U_diag) <= 0)
                or self.N_steps < 1 or self.ipopt_max_iter < 1 or self.delta_max >= np.pi/2):
            raise ValueError("Invalid NMPC discretization, weights, bounds, or solver settings")
        if (not np.isfinite(self.gear_speed_tol_m_s) or self.gear_speed_tol_m_s < 0
                or not isinstance(self.gear_transition_relax_steps, (int, np.integer))
                or self.gear_transition_relax_steps < 0):
            raise ValueError("Gear speed tolerance and relaxation steps must be nonnegative")


class ControllerMode(str, Enum):
    C_kin = "C_kin"
    C0_zoh = "C0_zoh"
    C0_mean = "C0_mean"
    C1 = "C1"
    C_oracle = "C_oracle"


@dataclass(frozen=True)
class CruisingTerminalCertificate:
    P: np.ndarray
    K: np.ndarray
    A: np.ndarray
    B: np.ndarray
    A_c: np.ndarray
    D: np.ndarray
    cruise_mask: np.ndarray
    tail_mask: np.ndarray
    intervals: tuple


def _error_transform(x, ref, scales):
    """Jacobian of projected error with respect to the physical state."""
    angle = x[2] - ref[2]
    c, s = np.cos(ref[2]), np.sin(ref[2])
    cp, sp = np.cos(angle), np.sin(angle)
    t = np.eye(8)
    t[:2, :2] = ((c, s), (-s, c))
    t[4:6, 4:6] = ((cp, -sp), (sp, cp))
    t[4:6, 2] = (-sp * x[4] - cp * x[5], cp * x[4] - sp * x[5])
    return t / np.asarray(scales)[:, None]


def _nominal_nodes(snapshot, k):
    if snapshot.deck_nominal.shape == (2 * (len(snapshot.t) - 1), 9):
        return snapshot.deck_nominal[2*k:2*k+2]
    current, following = snapshot.deck_nominal[k:k+2]
    return np.stack(((2 * current + following) / 3, following))


def compute_backward_riccati_weights(sym_model, snapshot, nmpc_config=NMPCConfig()):
    """Certify each contiguous cruising interval in normalized augmented coordinates.

    Intervals are inclusive. At their endpoint the decrease test uses the
    frozen endpoint model and endpoint P on both sides of the inequality.
    """
    cfg, ref = nmpc_config, snapshot
    length = len(ref.t)
    p, a, ac, stage = (np.zeros((length, 10, 10)) for _ in range(4))
    k_gain, b = np.zeros((length, 2, 10)), np.zeros((length, 10, 2))
    cruise, tail = np.zeros(length, dtype=bool), np.zeros(length, dtype=bool)
    intervals = []
    q = np.diag((*cfg.Q_diag, *np.add(cfg.Su_diag, cfg.R_diag)))
    r = np.diag(np.add(cfg.R_diag, cfg.U_diag))
    cross = np.vstack((np.zeros((8, 2)), np.diag(cfg.R_diag)))
    epsilon = cfg.epsilon_decay_margin * np.eye(10)
    for segment in ref.segments:
        if segment.phase == "hold":
            continue
        start, stop = segment.start, segment.stop
        cruise[start:stop] = np.abs(ref.x8[start:stop, 4]) >= cfg.v_ctrl_min
        indices = np.flatnonzero(cruise[start:stop]) + start
        tail[(indices[-1] + 1 if indices.size else start):stop] = True
        if not indices.size:
            continue
        blocks = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        for block in blocks:
            first, last = int(block[0]), int(block[-1])
            intervals.append((first, last))
            for k in reversed(block):
                current, following = ref.x8[k:k+2]
                dt = ref.t[k+1] - ref.t[k]
                nxt, ad, bd = sym_model.radau2_step_and_jacobians(
                    current, ref.u[k], *_nominal_nodes(ref, k), dt,
                )
                t0 = _error_transform(current, current, cfg.state_error_scales)
                t1 = _error_transform(nxt, following, cfg.state_error_scales)
                ad = t1 @ np.linalg.solve(t0.T, ad.T).T
                bd = (t1 @ bd) * cfg.input_scales
                a[k] = np.block([[ad, bd], [np.zeros((2, 8)), np.eye(2)]])
                b[k] = np.vstack((bd, np.eye(2)))
                if k == last:
                    try:
                        p[k] = solve_discrete_are(a[k], b[k], q + epsilon, r, s=cross)
                    except np.linalg.LinAlgError as exc:
                        raise ValueError(f"Uncertifiable cruising linearization at t={ref.t[k]:g}") from exc
                successor = p[k] if k == last else p[k+1]
                gain = np.linalg.solve(r + b[k].T @ successor @ b[k],
                                       b[k].T @ successor @ a[k] + cross.T)
                k_gain[k] = gain
                ac[k] = a[k] - b[k] @ gain
                stage[k] = q - cross @ gain - gain.T @ cross.T + gain.T @ r @ gain
                if k != last:
                    updated = stage[k] + epsilon + ac[k].T @ successor @ ac[k]
                    p[k] = (updated + updated.T) / 2
                check = p[k] - ac[k].T @ successor @ ac[k] - stage[k]
                if (np.linalg.eigvalsh(p[k]).min() <= 0.
                        or np.linalg.eigvalsh(check).min() < cfg.epsilon_decay_margin - 1e-7):
                    raise ValueError(f"Numerical Riccati certificate failed at t={ref.t[k]:g}")
    return CruisingTerminalCertificate(p, k_gain, a, b, ac, stage, cruise, tail, tuple(intervals))


class DeckPreviewProvider:
    """Causal modes use a bounded history ending exactly at the decision time."""

    def __init__(self, mode, deck_motion, *, predictor=None, H_d=None, history_dt=0.25,
                 history_window_s=120., mean_decay_s=1., transition_s=None):
        self.mode, self.deck_motion = ControllerMode(mode), deck_motion
        if (not np.isfinite((history_dt, history_window_s, mean_decay_s)).all()
                or min(history_dt, history_window_s, mean_decay_s) <= 0):
            raise ValueError("Use positive finite history and decay settings")
        if self.mode == ControllerMode.C1 and predictor is None:
            raise ValueError("C1 requires a fitted DirectVARPredictor")
        self.predictor = predictor
        self.history_dt = history_dt
        self.count = max(getattr(predictor, "p", 1), int(np.ceil(history_window_s / history_dt)))
        self.H_d = (getattr(predictor, "max_horizon", 0) * history_dt if H_d is None else H_d)
        self.mean_decay_s = mean_decay_s
        self.transition_s = transition_s

    def preview(self, t_k, N_active, Ts=0.10, *, durations=None, history_samples=None):
        dt = np.full(N_active, Ts) if durations is None else np.asarray(durations)
        if dt.shape != (N_active,) or np.any(~np.isfinite(dt) | (dt <= 0)):
            raise ValueError("Preview requires one positive duration per active interval")
        offsets = (np.r_[0., np.cumsum(dt)[:-1]][:, None] + dt[:, None] * RADAU_NODES).ravel()
        if N_active == 0:
            return np.empty((0, 9))
        if self.mode == ControllerMode.C_oracle:
            return self.deck_motion.sample_at(t_k + offsets)
        if self.mode == ControllerMode.C_kin:
            return np.zeros((len(offsets), 9))
        if history_samples is None:
            lags = 0 if self.mode == ControllerMode.C0_zoh else self.count-1
            history_samples = self.deck_motion.sample_at(t_k - self.history_dt * np.arange(lags, -1, -1))
        history = np.atleast_2d(history_samples)
        if not len(history) or history.shape[1] != 9 or not np.isfinite(history).all():
            raise ValueError("Deck history must contain finite nine-channel samples")
        if self.mode == ControllerMode.C0_zoh:
            return np.repeat(history[-1:], len(offsets), axis=0)
        if self.mode == ControllerMode.C0_mean:
            mean = history.mean(axis=0)
            return mean + np.exp(-offsets[:, None] / self.mean_decay_s) * (history[-1] - mean)
        distribution = ConditionalDeckDistribution(history, self.predictor, self.H_d, self.history_dt,
                                                   self.transition_s)
        return distribution.moments(offsets)[0]


@dataclass(frozen=True)
class _ControlStep:
    u: np.ndarray
    hold: bool
    V_star: float
    slack_max: float
    solve_time_s: float
    used_fallback: bool
    solver_failed: bool
    predicted_next_z: np.ndarray


class _HorizonSolver:
    def __init__(self, model, footprints, cfg, n):
        n_discs = len(footprints.trailer_discs) + len(footprints.tractor_discs)
        coordinates = 2 * (n_discs + (7 if footprints.use_two_layer_deck_boundary else 0))
        parameters_before_boxes = 12 + 8*(n+1) + 2*n + 18*n + n + 100
        parameter_count = parameters_before_boxes + 4*n*coordinates
        p = ca.MX.sym("online_data", parameter_count)
        base = 12
        refs = ca.reshape(p[base:base+8*(n+1)], 8, n+1)
        base += 8*(n+1)
        commands = ca.reshape(p[base:base+2*n], 2, n)
        base += 2*n
        deck = ca.reshape(p[base:base+18*n], 9, 2*n)
        base += 18*n
        dt = p[base:base+n]
        terminal_p = ca.reshape(p[base+n:parameters_before_boxes], 10, 10)
        start = parameters_before_boxes
        middle = start + 2*n*coordinates
        low = ca.reshape(p[start:middle], coordinates, 2*n)
        high = ca.reshape(p[middle:], coordinates, 2*n)
        self.layout = layout = _RadauTranscription(model, footprints, cfg, n, p[:8], p[9], deck, dt,
                                                   box_bounds=(low, high))
        previous = (p[8:10] - p[10:12]) / ca.DM(cfg.input_scales)
        state_weight = ca.DM(cfg.Q_diag)
        cost = 0.
        for i, (u, slack) in enumerate(zip(layout.commands, layout.slacks)):
            e = body_projected_error_8d(layout.states[i], refs[:, i], cfg.state_error_scales)
            delta = (u - commands[:, i]) / ca.DM(cfg.input_scales)
            increment = delta - previous
            cost += (ca.dot(e**2, state_weight) + ca.dot(previous**2, ca.DM(cfg.Su_diag))
                     + ca.dot(delta**2, ca.DM(cfg.R_diag)) + ca.dot(increment**2, ca.DM(cfg.U_diag))
                     + cfg.w_sigma * ca.sumsqr(slack))
            previous = delta
        error = body_projected_error_8d(layout.states[-1], refs[:, n], cfg.state_error_scales)
        terminal = ca.vertcat(error, previous)
        cost += terminal.T @ terminal_p @ terminal
        problem = layout.problem(cost, p)
        self.evaluate = ca.Function("check_horizon", [problem["x"], p], [cost, problem["g"]])
        options = {
            **IPOPT_QUIET, "ipopt.max_iter": cfg.ipopt_max_iter, "ipopt.tol": cfg.ipopt_tol,
            "expand": bool(cfg.ipopt_expand),
            "ipopt.constr_viol_tol": min(1e-6, cfg.ipopt_tol),
            "ipopt.bound_relax_factor": 1e-9, "ipopt.mu_strategy": "adaptive",
            "ipopt.max_wall_time": cfg.step_timeout_s,
            "ipopt.warm_start_init_point": "yes", "ipopt.warm_start_bound_push": 1e-6,
            "ipopt.warm_start_slack_bound_push": 1e-6, "ipopt.warm_start_mult_bound_push": 1e-6,
        }
        if cfg.ipopt_mehrotra:
            options["ipopt.mehrotra_algorithm"] = "yes"
        self.solve = ca.nlpsol("tracking_horizon", "ipopt", problem, options)

    @staticmethod
    def admissible(decision, g, lb, ub, lower_g, upper_g):
        return bool(np.isfinite(decision).all() and np.isfinite(g).all()
                    and np.all(decision >= lb - 1e-8) and np.all(decision <= ub + 1e-8)
                    and np.all(g >= lower_g - 1e-6) and np.all(g <= upper_g + 1e-6))


class ImplicitRadauNMPC:
    """Receding-horizon controller. One parametric solver is cached per horizon length."""

    def __init__(self, sym_model, snapshot, footprints, config=NMPCConfig(), *, certificate=None):
        if not snapshot.success or snapshot.safe_boxes is None:
            raise ValueError("Tracking requires a successful reference with corridor boxes")
        if not np.isclose(config.Ts, snapshot.Ts, rtol=0., atol=1e-12):
            raise ValueError("NMPC and Stage-2 must use the same control period")
        self.model, self.snapshot, self.footprints, self.config = sym_model, snapshot, footprints, config
        self.certificate = (compute_backward_riccati_weights(sym_model, snapshot, config)
                            if certificate is None else certificate)
        self._horizons = np.zeros(len(snapshot.t) - 1, dtype=int)
        for segment in snapshot.segments:
            if segment.phase != "hold":
                remaining = np.arange(segment.stop - segment.start, 0, -1)
                indices = slice(segment.start, segment.stop)
                self._horizons[indices] = np.where(self.certificate.tail_mask[indices], remaining,
                                                    np.minimum(remaining, config.N_steps))
        self._solvers = {}
        self._warm = self._multipliers = None
        self._last_k = None

    def horizon(self, k):
        return int(self._horizons[k])

    def _solver_for(self, n):
        if n not in self._solvers:
            self._solvers[n] = _HorizonSolver(self.model, self.footprints, self.config, n)
        return self._solvers[n]

    def prepare(self):
        """Build the planned horizon solvers before the first control cycle."""
        for n in np.unique(self._horizons):
            if n:
                self._solver_for(int(n))

    def _terminal_weight(self, index):
        cfg = self.config
        if self.certificate.cruise_mask[index]:
            return self.certificate.P[index]
        return np.diag(np.r_[cfg.terminal_pose_weight_scale * np.asarray(cfg.Q_diag), cfg.Su_diag])

    def _box_bounds(self, k, n):
        ref = self.snapshot
        if ref.radau_boxes is None:
            indices = np.repeat(np.arange(k+1, k+n+1), 2)
            low, high = ref.safe_boxes.lower[indices], ref.safe_boxes.upper[indices]
        else:
            nodes = slice(2*k, 2*(k+n))
            low, high = ref.radau_boxes.lower[nodes], ref.radau_boxes.upper[nodes]
        if self.footprints.use_two_layer_deck_boundary:
            if ref.contact_boxes is None:
                raise ValueError("Two-layer corridors require Radau wheel/hitch contact boxes")
            nodes = slice(2*k, 2*(k+n))
            low = np.concatenate((low, ref.contact_boxes.lower[nodes]), axis=1)
            high = np.concatenate((high, ref.contact_boxes.upper[nodes]), axis=1)
        return low, high

    def _rollout(self, x, inputs, preview, dt):
        """Reconstruct collocation states and physical wheel slack for a fallback."""
        cfg = self.config
        result = []
        for i, (command, step) in enumerate(zip(inputs, dt)):
            d1, d2 = preview[2*i:2*i+2]
            stages = self.model.solve_stages(x, command, d1, d2, step)
            required = []
            for state, deck in zip(stages.reshape(2, 8), (d1, d2)):
                _, loads, _, forces = self.model.rhs_fn(state, command, deck)
                required.append(np.linalg.norm(np.asarray(forces), axis=1)
                                - self.model.config.mu * np.asarray(loads).ravel())
            slack = np.maximum(0., np.max(required, axis=0)) * np.sqrt(cfg.w_sigma)
            result.append(np.r_[stages, command / (cfg.F_d_max, cfg.delta_max), slack])
            x = stages[8:]
        return np.asarray(result)

    def _next_augmented_error(self, x, command, k):
        cfg, ref = self.config, self.snapshot
        return np.r_[body_projected_error_8d(x, ref.x8[k+1], cfg.state_error_scales),
                     (command - ref.u[k]) / cfg.input_scales]

    def command(self, x, k, previous_u, preview):
        cfg, ref = self.config, self.snapshot
        started = perf_counter()
        n = self.horizon(k)
        if n == 0:
            self._warm = self._last_k = self._multipliers = None
            dt = ref.t[k+1] - ref.t[k]
            rate = cfg.delta_rate_max * dt
            steering = np.clip(ref.u[k, 1], max(-cfg.delta_max, previous_u[1] - rate),
                               min(cfg.delta_max, previous_u[1] + rate))
            drive = -cfg.hold_brake_gain * x[4]
            if (preview is not None and np.ndim(preview) == 2
                    and preview.shape[0] >= 1 and preview.shape[1] == 9
                    and np.isfinite(preview[0]).all()):
                try:
                    drift = float(self.model.rhs_fn(x, np.array((0., steering)), preview[0])[0][4])
                    mass = self.model.config.tractor.mass + self.model.config.trailer.mass
                    if np.isfinite(drift):
                        brake_gain = max(cfg.hold_brake_gain, mass / max(2.0 * dt, 1e-3))
                        drive = -brake_gain * x[4] - mass * drift
                except RuntimeError:
                    pass
            command = np.array((np.clip(drive, -cfg.F_d_max, cfg.F_d_max), steering))
            predicted = np.r_[x[:4], np.zeros(4)]
            return _ControlStep(command, True, 0., 0., perf_counter() - started, False, False,
                                self._next_augmented_error(predicted, command, k))
        if np.shape(preview) != (2*n, 9) or not np.isfinite(preview).all():
            raise ValueError("Expected two finite nine-channel deck nodes per active interval")
        problem = self._solver_for(n)
        layout = problem.layout
        states = ref.x8[k:k+n+1]
        commands = ref.u[k:k+n]
        dt = np.diff(ref.t[k:k+n+1])
        previous_ref = ref.u[k-1] if k else ref.u[0]
        low, high = self._box_bounds(k, n)
        p = np.r_[x, previous_u, previous_ref, states.ravel(), commands.ravel(), preview.ravel(), dt,
                  self._terminal_weight(k+n).ravel(), low.ravel(), high.ravel()]
        direction = 1 if ref.phase[k] == "forward" else -1
        lb, ub = layout.decision_bounds(direction)
        tol = cfg.gear_speed_tol_m_s
        relax_n = min(n, cfg.gear_transition_relax_steps)
        phase_entry = k == 0 or ref.phase[k - 1] != ref.phase[k]
        # Both Radau states can still carry residual speed around a zero crossing.
        if (relax_n > 0 and tol > 0
                and (phase_entry or direction * x[4] < 0
                     or np.min(direction * states[:2, 4]) < tol)):
            allowance = max(tol, -direction * float(x[4]) + 0.05)
            speed_bound = lb if direction > 0 else ub
            speed_bound[:relax_n, [4, 12]] = -direction * tol
            speed_bound[0, [4, 12]] = -direction * allowance
        halfwidth = (high - low) / 2
        norm_width = halfwidth / np.maximum(halfwidth, 1e-6)
        gl, gu = layout.constraint_bounds(-norm_width, norm_width, dt)
        nodes = (ref.radau_x8[2*k:2*(k+n)] if ref.radau_x8 is not None
                 else np.stack(((2*states[:-1] + states[1:])/3, states[1:]), axis=1).reshape(2*n, 8))
        initial = np.column_stack((nodes.reshape(n, 16), commands / layout.input_scale, np.zeros((n, 6))))
        warm_start = {}
        reuse_warm = self._warm is not None and self._last_k == k - 1 and not phase_entry
        if reuse_warm:
            shifted = self._warm[1:n+1]
            initial[:len(shifted)] = shifted
            if self._multipliers is not None:
                for name, old in self._multipliers.items():
                    new = np.zeros((n, old.shape[1]))
                    new[:len(shifted)] = old[1:n+1]
                    warm_start[name] = new.ravel()
        solution = None
        multipliers = None
        solve_started = perf_counter()
        try:
            result = problem.solve(x0=np.clip(initial, lb, ub).ravel(), p=p, lbx=lb.ravel(),
                                   ubx=ub.ravel(), lbg=gl, ubg=gu, **warm_start)
            candidate = np.asarray(result["x"]).reshape(n, -1)
            cost = float(result["f"])
            if (perf_counter() - solve_started <= cfg.step_timeout_s and problem.solve.stats()["success"]
                    and np.isfinite(cost) and problem.admissible(candidate, np.asarray(result["g"]).ravel(),
                                                               lb, ub, gl, gu)):
                solution = candidate
                multipliers = {f"{name}0": np.asarray(result[name]).reshape(n, -1)
                               for name in ("lam_x", "lam_g")}
        except RuntimeError:
            pass
        used_fallback = False
        if solution is None:
            fallback_inputs = initial[:, 16:18] * layout.input_scale if reuse_warm else commands
            try:
                candidate = self._rollout(x, fallback_inputs, preview, dt)
                value, g = problem.evaluate(candidate.ravel(), p)
                if np.isfinite(float(value)) and problem.admissible(candidate, np.asarray(g).ravel(),
                                                                    lb, ub, gl, gu):
                    solution, cost, used_fallback = candidate, float(value), True
            except RuntimeError:
                pass
        if solution is None:
            # Emergency command, with no claim of finite-horizon feasibility.
            rate = cfg.delta_rate_max * dt[0]
            steer = np.clip(previous_u[1], -cfg.delta_max, cfg.delta_max)
            steer = np.clip(commands[0, 1], max(-cfg.delta_max, steer-rate), min(cfg.delta_max, steer+rate))
            drive = -cfg.hold_brake_gain * x[4]
            try:
                drift = float(self.model.rhs_fn(x, np.array((0., steer)), preview[0])[0][4])
                mass = self.model.config.tractor.mass + self.model.config.trailer.mass
                if np.isfinite(drift):
                    drive -= mass * drift
            except RuntimeError:
                pass
            command = np.array((np.clip(drive, -cfg.F_d_max, cfg.F_d_max), steer))
            try:
                predicted = self.model.solve_stages(x, command, *preview[:2], dt[0])[8:]
            except RuntimeError:
                predicted = x
            slack, cost = 0., 0.
        else:
            command = solution[0, 16:18] * layout.input_scale
            predicted = solution[0, 8:16]
            slack = float(np.max(solution[:, 18:])) * layout.slack_scale
        self._warm, self._last_k, self._multipliers = solution, k, multipliers
        return _ControlStep(command, False, cost, slack, perf_counter() - solve_started,
                            used_fallback, solution is None, self._next_augmented_error(predicted, command, k))


@dataclass(frozen=True)
class TrackingResult:
    mode: ControllerMode
    snapshot_id: str
    t: np.ndarray
    x8_actual: np.ndarray
    x8_ref: np.ndarray
    e8_norm: np.ndarray
    e_parallel_m: np.ndarray
    e_perp_m: np.ndarray
    e_psi_rad: np.ndarray
    e_beta_rad: np.ndarray
    u_cmd: np.ndarray
    u_ref: np.ndarray
    wheel_loads_6: np.ndarray
    rho_wheel_6: np.ndarray
    rho_wheel_max: np.ndarray
    sigma_max: np.ndarray
    xi_norm: np.ndarray
    eta_norm: np.ndarray
    V_star: np.ndarray
    delta_V_star: np.ndarray
    solve_time_s: np.ndarray
    phase: np.ndarray
    plant_flags: tuple
    min_solid_clearance_m: float
    min_deck_edge_margin_m: float
    collided: bool
    deck_violated: bool
    offload_events: int
    hold_failed: bool
    solver_failures: int
    terminal_e_p_m: float
    terminal_e_psi_deg: float
    terminal_passed: bool
    failure_category: str | None
    used_fallback: np.ndarray
    solver_failed: np.ndarray
    hold_engaged: np.ndarray

    @property
    def error_norm(self):
        """Euclidean magnitude of each eight-component normalized tracking error."""
        return np.linalg.norm(self.e8_norm, axis=1)


def run_closed_loop_tracking(plant, scene, footprints, snapshot, deck_motion, mode=ControllerMode.C1, *,
                             config=NMPCConfig(), ckin_config=CKinConfig(), predictor=None, H_d=None,
                             history_dt=0.25, history_window_s=120., mean_decay_s=None,
                             initial_state=None, symbolic_model=None, certificate=None):
    """Replay a frozen snapshot at its prescribed times using the numerical Plant.

    State/error histories align with snapshot knots. Command, load, and solve
    rows belong to outgoing intervals, with a repeated last command and last
    measured load at the plotting endpoint. V_star is zero when no optimization
    is available. A verified fallback records its feasible objective.
    Delta V is recorded for consecutive optimized steps in the same phase.
    """
    if not isinstance(plant, Plant):
        plant = Plant(plant)
    mode = ControllerMode(mode)
    cfg, ref = config, snapshot
    if mean_decay_s is None:
        mean_decay_s = cfg.mean_decay_s
    if not ref.success:
        raise ValueError("Tracking requires a successful reference")
    if not np.isclose(cfg.Ts, ref.Ts, rtol=0., atol=1e-12):
        raise ValueError("Tracking and Stage-2 must use the same control period")
    model = SymbolicVehicleModel(plant.config, plant.frame) if symbolic_model is None else symbolic_model
    if model.config != plant.config or model.frame != plant.frame:
        raise ValueError("Closed-loop replay and symbolic dynamics must use the same plant and frame")
    previewer = DeckPreviewProvider(mode, deck_motion, predictor=predictor, H_d=H_d, history_dt=history_dt,
                                    history_window_s=history_window_s, mean_decay_s=mean_decay_s)
    is_baseline = mode == ControllerMode.C_kin
    controller = (KinematicBaselineController(plant.config, ref, ckin_config) if is_baseline
                  else ImplicitRadauNMPC(model, ref, footprints, cfg, certificate=certificate))
    if not is_baseline:
        controller.prepare()
    geometry = plant.config.geometry
    if initial_state is None:
        q, qd = independent_to_generalized(ref.x8[0], geometry)
        state = PlantState(q, qd, t=ref.t[0], steer=ref.u[0, 1])
    else:
        state = initial_state
        if not np.isclose(state.t, ref.t[0], rtol=0., atol=1e-12):
            raise ValueError("Initial PlantState time must match the snapshot")
    length = len(ref.t)
    x8, inputs = np.empty((length, 8)), np.empty((length, 2))
    loads, rho = np.empty((length, 6)), np.empty((length, 6))
    sigma, xi, eta, value, delta_value, elapsed = np.zeros((6, length))
    fallback, failed, held = np.zeros((3, length), dtype=bool)
    flags = []
    offload_events = 0
    in_offload = False
    hold_failed = False
    hold_captured = False
    all_substeps = [generalized_to_independent(state.q, state.qd, geometry)]
    x8[0] = all_substeps[0]
    previous_u = np.array((ref.u[0, 0], state.steer))
    previous_preview = np.empty((0, 9))
    for k in range(length-1):
        dt = ref.t[k+1] - ref.t[k]
        if is_baseline:
            started = perf_counter()
            command, hold = controller.command(x8[k], k, previous_u)
            elapsed[k] = perf_counter() - started
            try:
                prediction = model.solve_stages(x8[k], command, np.zeros(9), np.zeros(9), dt)[8:]
            except RuntimeError:
                prediction = x8[k]
            if hold:
                prediction = np.r_[x8[k, :4], np.zeros(4)]
            predicted_error = body_projected_error_8d(prediction, ref.x8[k+1], cfg.state_error_scales)
        else:
            n = controller.horizon(k)
            if n == 0:
                preview = previewer.preview(ref.t[k], 1, durations=(dt,))
            else:
                preview = previewer.preview(ref.t[k], n, durations=np.diff(ref.t[k:k+n+1]))
            step = controller.command(x8[k], k, previous_u, preview)
            command, hold = step.u, step.hold
            value[k], sigma[k], elapsed[k] = step.V_star, step.slack_max, step.solve_time_s
            failed[k], fallback[k] = step.solver_failed, step.used_fallback
            predicted_error = step.predicted_next_z[:8]
            if k and n and len(previous_preview) and ref.phase[k] == ref.phase[k-1]:
                old = previous_preview[2:2+len(preview)]
                extension = np.repeat(previous_preview[-1:], len(preview) - len(old), axis=0)
                eta[k] = np.linalg.norm(preview - np.vstack((old, extension)))
                if not (failed[k] or failed[k-1] or fallback[k] or fallback[k-1]):
                    delta_value[k] = value[k] - value[k-1]
            previous_preview = preview if n else np.empty((0, 9))
        inputs[k] = previous_u = command
        plant_dt = plant.config.dt
        count = max(1, int(np.ceil(dt / plant_dt - 1e-10)))
        offsets = plant_dt * np.arange(count)
        substeps = np.diff(np.r_[offsets, dt])
        true_deck = deck_motion.sample_at(ref.t[k] + offsets)
        interval_flags = set()
        peak_rho = np.zeros(6)
        for disturbance, h in zip(true_deck, substeps):
            state, diagnostics = plant.step(state, *command, DeckState(*disturbance), hold=hold, dt=h)
            current = generalized_to_independent(state.q, state.qd, geometry)
            all_substeps.append(current)
            interval_flags.update(diagnostics.flags)
            peak_rho = np.maximum(peak_rho, diagnostics.wheels.rho_demand.reshape(6))
            offloaded = bool(diagnostics.loads.offload)
            offload_events += int(offloaded and not in_offload)
            in_offload = offloaded
            if hold:
                hold_failed |= ((hold_captured and not state.hold)
                                or "STATIC_HOLD_INFEASIBLE" in diagnostics.flags)
                hold_captured |= state.hold
        if hold and ref.phase[k+1] != "hold":
            hold_failed |= not state.hold
            hold_captured = False
        x8[k+1] = current
        loads[k], rho[k] = diagnostics.loads.wheels.reshape(6), peak_rho
        prediction_error = (body_projected_error_8d(current, ref.x8[k+1], cfg.state_error_scales)
                            - predicted_error)
        angle_scales = np.asarray(cfg.state_error_scales[2:4])
        angular = prediction_error[2:4] * angle_scales
        prediction_error[2:4] = np.arctan2(np.sin(angular), np.cos(angular)) / angle_scales
        xi[k] = np.linalg.norm(prediction_error)
        held[k] = state.hold
        flags.append(tuple(sorted(interval_flags)))
    if ref.phase[-1] == "hold":
        hold_failed |= not state.hold
    inputs[-1], loads[-1], rho[-1] = inputs[-2], loads[-2], rho[-2]
    held[-1] = state.hold
    flags.append(())
    actual_error = body_projected_error_8d(x8, ref.x8)
    target = ref.x8[-1] if ref.terminal_target is None else ref.terminal_target
    terminal_p, terminal_psi = terminal_errors(x8[-1], target, geometry)
    terminal_passed = terminal_p <= cfg.position_tol_m and terminal_psi <= np.deg2rad(cfg.heading_tol_deg)
    audit = footprints.check_path(scene, None, np.asarray(all_substeps)[:, :4],
                                  d_safe=ref.d_safe, d_edge=ref.d_edge, plant=plant.config, exact=True)
    categories = ((audit.solid_collision, "SOLID_CLEARANCE"), (audit.deck_violation, "DECK_BOUNDARY"),
                  (offload_events > 0, "OFFLOAD"), (hold_failed, "STATIC_HOLD"),
                  (failed.any(), "SOLVER_FAILURE"), (not terminal_passed, "TERMINAL_POSE"))
    failure = next((name for active, name in categories if active), None)
    return TrackingResult(
        mode, ref.snapshot_id, ref.t, x8, ref.x8, actual_error / cfg.state_error_scales,
        *actual_error[:, :4].T, inputs, ref.u, loads, rho, rho.max(axis=1), sigma, xi, eta, value, delta_value,
        elapsed, ref.phase, tuple(flags), audit.solid_clearance, audit.deck_clearance, audit.solid_collision,
        audit.deck_violation, offload_events, bool(hold_failed), int(failed.sum()), terminal_p,
        np.rad2deg(terminal_psi), bool(terminal_passed), failure, fallback, failed, held,
    )
