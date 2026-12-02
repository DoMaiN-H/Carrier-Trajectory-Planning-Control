"""Smooth constrained dynamics shared by reference refinement and tracking."""

from hashlib import sha256
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir

import casadi as ca
import numpy as np

from ._terms import mass_diagonal
from .tire_load import static_normal_loads
from ..environment.frames import SurfaceFrame


RADAU_NODES = np.array((1 / 3, 1.0))
IPOPT_QUIET = {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes"}


def _heading(angle):
    return ca.vertcat(ca.cos(angle), ca.sin(angle))


def _left(e):
    return ca.vertcat(-e[1], e[0])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def body_projected_error_8d(x8, x8_ref, scales=(1.,) * 8):
    """Express position and the two physical velocity vectors in the reference frame."""
    if isinstance(x8, (ca.SX, ca.MX, ca.DM)) or isinstance(x8_ref, (ca.SX, ca.MX, ca.DM)):
        x = ca.reshape(x8, 8, 1) if hasattr(x8, "numel") else ca.DM(x8)
        r = ca.reshape(x8_ref, 8, 1) if hasattr(x8_ref, "numel") else ca.DM(x8_ref)
        position = x[:2] - r[:2]
        psi, beta = (x - r)[2], (x - r)[3]
        direction, relative = _heading(r[2]), _heading(psi)
        error = ca.vertcat(ca.dot(direction, position), ca.dot(_left(direction), position),
                           ca.atan2(ca.sin(psi), ca.cos(psi)),
                           ca.atan2(ca.sin(beta), ca.cos(beta)),
                           relative * x[4] + _left(relative) * x[5] - r[4:6],
                           x[6:8] - r[6:8])
        return error / ca.DM(scales)
    x, r = np.asarray(x8), np.asarray(x8_ref)
    difference = x - r
    psi, beta = difference[..., 2], difference[..., 3]
    c, s = np.cos(r[..., 2]), np.sin(r[..., 2])
    dx, dy = difference[..., 0], difference[..., 1]
    u, w = x[..., 4], x[..., 5]
    error = np.stack((c * dx + s * dy, -s * dx + c * dy,
                      np.arctan2(np.sin(psi), np.cos(psi)),
                      np.arctan2(np.sin(beta), np.cos(beta)),
                      np.cos(psi) * u - np.sin(psi) * w - r[..., 4],
                      np.sin(psi) * u + np.cos(psi) * w - r[..., 5],
                      difference[..., 6], difference[..., 7]), axis=-1)
    return error / scales


class SymbolicVehicleModel:
    """Independent coordinates at the trailer axle, in the same order as Plant."""

    def __init__(self, config, frame=SurfaceFrame(), *, cache_dir=None, enable_codegen=False):
        self.config, self.frame = config, frame
        self._node_functions = {}
        nominal = static_normal_loads(config)
        if nominal.offload:
            raise ValueError("Vehicle geometry must admit positive nominal contact loads")
        self.stiffness = (config.cornering_per_load * nominal.axles if config.cornering_stiffness is None
                          else np.asarray(config.cornering_stiffness))
        x, u, d = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("deck", 9)
        rhs = ca.Function("vehicle_rhs", [x, u, d], self._rhs(x, u, d))
        self.rhs_fn = compile_or_wrap(
            rhs, "vehicle_rhs", cache_dir, enable_codegen,
        )
        sigma = ca.SX.sym("sigma", 6)
        # Build derivative graphs from SX even if the evaluation function is compiled.
        self._friction_fn = ca.Function(
            "wheel_friction", [x, u, d, sigma], [self._friction(rhs(x, u, d), sigma)]
        )
        stages = ca.SX.sym("stages", 16)
        d2, dt = ca.SX.sym("deck2", 9), ca.SX.sym("dt")
        f1 = rhs(stages[:8], u, d)[0]
        f2 = rhs(stages[8:], u, d2)[0]
        residual = ca.vertcat(stages[:8] - x - dt * (5 * f1 - f2) / 12,
                             stages[8:] - x - dt * (3 * f1 + f2) / 4)
        inputs = [stages, x, u, d, d2, dt]
        self._residual = ca.Function("radau_residual", inputs, [residual])
        self._derivatives = ca.Function("radau_derivatives", inputs, [
            ca.jacobian(residual, stages), ca.jacobian(residual, ca.vertcat(x, u)),
        ])
        self._root = ca.rootfinder("radau_root", "newton", self._residual,
                                   {"abstol": 1e-11, "max_iter": 50, "line_search": True})

    def _rhs(self, x, u, deck):
        cfg, model = self.config, self.config.geometry
        psi_a, psi_t = x[2], x[2] + x[3]
        ea, et = _heading(psi_a), _heading(psi_t)
        sa, st = x[6], x[6] + x[7]
        ma, mt = cfg.trailer, cfg.tractor
        p_h = x[:2] + model.l_a * ea
        p_t, p_a = p_h - model.c_h * et, x[:2] + model.b_a * ea
        vm = x[4] * ea + x[5] * _left(ea)
        vt = vm + model.l_a * sa * _left(ea) - model.c_h * st * _left(et)
        va = vm + model.b_a * sa * _left(ea)
        qd = ca.vertcat(vt, st, va, sa)
        phi, theta, dphi, dtheta, ddphi, ddtheta = (deck[i] for i in (1, 2, 4, 5, 7, 8))
        c, s = ca.cos(phi), ca.sin(phi)
        omega = ca.vertcat(dphi, c * dtheta, -s * dtheta)
        domega = ca.vertcat(ddphi, c * ddtheta - s * dphi * dtheta,
                            -s * ddtheta - c * dphi * dtheta)
        vertical = ca.vertcat(ca.sin(theta), -ca.cos(theta) * s, -ca.cos(theta) * c)

        def body_terms(position, velocity, direction, rate, body):
            r = ca.vertcat(position, body.height) - ca.DM(self.frame.map_origin)
            gravity = ((cfg.gravity + deck[6]) * vertical - ca.cross(domega, r)
                       - ca.cross(omega, ca.cross(omega, r))
                       - 2 * ca.cross(omega, ca.vertcat(velocity, 0)))
            yaw_rate = ca.vertcat(0, 0, rate)
            rotation = ca.vertcat(ca.horzcat(direction.T, 0), ca.horzcat(_left(direction).T, 0),
                                  ca.horzcat(0, 0, 1))
            angular_velocity = rotation @ (omega + yaw_rate)
            inertia = ca.DM(body.inertia)
            moment = (inertia * (rotation @ (domega + ca.cross(omega, yaw_rate)))
                      + ca.cross(angular_velocity, inertia * angular_velocity))
            return ca.vertcat(body.mass * gravity[:2], -moment[2]), -body.mass * gravity[2], moment

        qt, wt, moment_t = body_terms(p_t, vt, et, st, mt)
        qa, wa, moment_a = body_terms(p_a, va, ea, sa, ma)
        body_force = ca.vertcat(qt, qa)
        jac = ca.horzcat(ca.SX.eye(2), model.c_h * _left(et),
                         -ca.SX.eye(2), -model.a_a * _left(ea))
        inv_mass = ca.diag(ca.DM(1 / mass_diagonal(cfg)))
        normal = inv_mass @ jac.T
        schur = jac @ normal
        schur_inv = (ca.vertcat(ca.horzcat(schur[1, 1], -schur[0, 1]),
                                ca.horzcat(-schur[1, 0], schur[0, 0]))
                     / (schur[0, 0] * schur[1, 1] - schur[0, 1] * schur[1, 0]))
        hitch_rhs = model.c_h * st**2 * et - model.a_a * sa**2 * ea
        directions = (_heading(psi_t + u[1]), et, ea)
        arms = (model.a * et, -model.b * et, -model.b_a * ea)

        def axle_jacobian(vectors):
            rows = []
            for i, (direction, arm) in enumerate(zip(vectors, arms)):
                local = ca.vertcat(direction, _cross(arm, direction))
                row = ca.vertcat(local, ca.SX.zeros(3)) if i < 2 else ca.vertcat(ca.SX.zeros(3), local)
                rows.append(row.T)
            return ca.vertcat(*rows)

        gx, gy = axle_jacobian(directions), axle_jacobian(tuple(map(_left, directions)))
        speed, lateral = gx @ qd, gy @ qd
        fy = -ca.DM(self.stiffness) * ca.atan2(lateral, ca.sqrt(speed**2 + cfg.velocity_eps**2))
        share = cfg.front_drive_share
        if cfg.front_brake_share != cfg.front_drive_share:
            blend = 0.5 * (1 + ca.tanh(u[0] * speed[1] / (100 * cfg.velocity_eps)))
            share = cfg.front_brake_share + blend * (share - cfg.front_brake_share)
        drive = u[0] * ca.vertcat(share, 1 - share, 0)
        rolling = ca.DM(cfg.rolling_resistance) * ca.tanh(speed / cfg.velocity_eps)

        def transfer(tires_t, tires_a, hitch):
            pitch_roll_t = -mt.height * tires_t + (cfg.hitch_height - mt.height) * hitch
            pitch_roll_a = -ma.height * tires_a - (cfg.hitch_height - ma.height) * hitch
            pitch_t = ca.dot(et, pitch_roll_t) - moment_t[1]
            pitch_a = ca.dot(ea, pitch_roll_a) - moment_a[1]
            roll_t = -ca.dot(_left(et), pitch_roll_t) - moment_t[0]
            roll_a = -ca.dot(_left(ea), pitch_roll_a) - moment_a[0]
            hz = (pitch_a + model.b_a * wa) / model.l_a
            nf = (pitch_t + model.c_h * hz + model.b * (wt + hz)) / model.l_t
            axles = ca.vertcat(nf, wt + hz - nf, wa - hz)
            shifts = ca.vertcat(roll_t * cfg.roll_front_share / mt.track,
                                roll_t * (1 - cfg.roll_front_share) / mt.track, roll_a / ma.track)
            loads = ca.reshape(ca.horzcat(0.5 * axles - shifts, 0.5 * axles + shifts).T, 6, 1)
            return axles, loads, hz

        def forces(axles):
            fx = drive - rolling * axles
            free = inv_mass @ (gx.T @ fx + gy.T @ fy + body_force)
            hitch = schur_inv @ (hitch_rhs - jac @ free)
            return free + normal @ hitch, hitch, fx

        zero = ca.SX.zeros(2)
        axles, _, _ = transfer(zero, zero, zero)
        for _ in range(2):
            _, hitch, fx = forces(axles)
            tires = [fx[i] * e + fy[i] * _left(e) for i, e in enumerate(directions)]
            axles, loads, hz = transfer(tires[0] + tires[1], tires[2], hitch)
        acc, _, fx = forces(axles)
        am = acc[3:5] - model.b_a * (acc[5] * _left(ea) - sa**2 * ea)
        rhs = ca.vertcat(vm, sa, x[7], ca.dot(am, ea) + sa * x[5],
                         ca.dot(am, _left(ea)) - sa * x[4], acc[5], acc[2] - acc[5])
        wheels = ca.vertcat(*(ca.horzcat(0.5 * fx[i], fy[i] * loads[2*i+j] / axles[i])
                              for i in range(3) for j in range(2)))
        return [rhs, loads, hz, wheels]

    def _friction(self, outputs, sigma):
        _, loads, _, forces = outputs
        return ca.sum2(forces**2) - (self.config.mu * loads + sigma)**2

    def friction_circle_residuals(self, x8, u, deck9, sigma6):
        return self._friction_fn(x8, u, deck9, sigma6)

    def radau2_residuals(self, x_k, X_1, X_2, u_k, d_1, d_2, Ts):
        return self._residual(ca.vertcat(X_1, X_2), x_k, u_k, d_1, d_2, Ts)

    def radau2_step_and_jacobians(self, x_k, u_k, d_1, d_2, Ts):
        """Return the stiffly accurate end state and its exact state/input Jacobians."""
        stages = self.solve_stages(x_k, u_k, d_1, d_2, Ts)
        jac, rhs = self._derivatives(stages, x_k, u_k, d_1, d_2, Ts)
        solution = np.linalg.solve(np.asarray(jac), -np.asarray(rhs))[8:]
        return stages[8:], solution[:, :8], solution[:, 8:]

    def solve_stages(self, x, u, d1, d2, dt):
        result = self._root(np.tile(np.asarray(x).reshape(8), 2), x, u, d1, d2, dt)
        return np.asarray(result).reshape(16)

    _solve_stages = solve_stages

    def disc_centers_symbolic(self, x8, footprints):
        return disc_centers_symbolic(x8, footprints, self.config.geometry)

    def axle_speeds_squared_symbolic(self, x):
        """The three axle-center speeds tested by Plant before static capture."""
        m = self.config.geometry
        ea, et = _heading(x[2]), _heading(x[2] + x[3])
        sa, st = x[6], x[6] + x[7]
        vm = x[4] * ea + x[5] * _left(ea)
        vh = vm + m.l_a * sa * _left(ea)
        front = vh + (m.a - m.c_h) * st * _left(et)
        rear = vh - (m.b + m.c_h) * st * _left(et)
        return ca.vertcat(ca.sumsqr(front), ca.sumsqr(rear), ca.sumsqr(vm))

    def contact_centers_symbolic(self, x):
        """Locations of six wheel contacts and the hitch, in Plant order."""
        cfg, m = self.config, self.config.geometry
        ea, et = _heading(x[2]), _heading(x[2] + x[3])
        hitch = x[:2] + m.l_a * ea
        tractor = hitch - m.c_h * et
        axles = (tractor + m.a * et, tractor - m.b * et, x[:2])
        widths = (cfg.tractor.track, cfg.tractor.track, cfg.trailer.track)
        return ca.vertcat(*[(p + sign * width / 2 * _left(e)).T
                           for p, width, e in zip(axles, widths, (et, et, ea))
                           for sign in (1, -1)], hitch.T)

    def _node_function(self, footprints, force_scale):
        key = (footprints, force_scale)
        if key in self._node_functions:
            return self._node_functions[key]
        x, u, deck = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("d", 9)
        sigma = ca.SX.sym("sigma", 6)
        outputs = self._rhs(x, u, deck)
        centers = self.disc_centers_symbolic(x, footprints)
        if footprints.use_two_layer_deck_boundary:
            centers = ca.vertcat(centers, self.contact_centers_symbolic(x))
        physical = ca.vertcat(self._friction(outputs, sigma) / force_scale**2,
                              -outputs[1] / force_scale, -outputs[2] / force_scale)
        function = ca.Function("collocation_node", [x, u, deck, sigma], [
            outputs[0], physical, ca.reshape(centers.T, -1, 1),
        ])
        self._node_functions[key] = function
        return function


def disc_centers_symbolic(x8, footprints, geometry=None):
    """Footprint disc centers. Tractor cover coordinates are about the hitch."""
    if geometry is None:
        if footprints.plant is None:
            raise ValueError("Supply an articulation geometry or footprints with a PlantConfig")
        geometry = footprints.plant.geometry
    ea, et = _heading(x8[2]), _heading(x8[2] + x8[3])
    hitch = x8[:2] + geometry.l_a * ea
    return ca.vertcat(*[(origin + disc.x * e + disc.y * _left(e)).T
                        for discs, origin, e in ((footprints.trailer_discs, x8[:2], ea),
                                                 (footprints.tractor_discs, hitch, et))
                        for disc in discs])


class _RadauTranscription:
    """Shared decision layout and physical constraints for both IPOPT programs."""

    width = 24

    def __init__(self, model, footprints, config, n, x0, previous_steer, deck, dt, box_bounds=None):
        self.config = config
        self.n = n
        self.input_scale = np.array((config.F_d_max, config.delta_max))
        self.slack_scale = 1 / np.sqrt(config.w_sigma)
        self.beta_limit = min(model.config.beta_limit, config.beta_max)
        node = model._node_function(footprints, config.F_d_max)
        self.variables = ca.MX.sym("decisions", self.width, n)
        self.A, self.B = self.variables[:8, :], self.variables[8:16, :]
        self.U = self.variables[16:18, :] * ca.repmat(ca.DM(self.input_scale), 1, n)
        self.S = self.variables[18:, :] * self.slack_scale

        # Column-major reshape keeps each interval's two stages adjacent.
        x_all = ca.reshape(ca.vertcat(self.A, self.B), 8, 2*n)
        u_all = ca.reshape(ca.vertcat(self.U, self.U), 2, 2*n)
        s_all = ca.reshape(ca.vertcat(self.S, self.S), 6, 2*n)
        f_all, g_all, c_all = node.map(2*n)(x_all, u_all, deck, s_all)
        if box_bounds is not None:
            lower, upper = box_bounds
            midpoint = (lower + upper) / 2
            halfwidth = ca.fmax((upper - lower) / 2, 1e-6)
            c_all = (c_all - midpoint) / halfwidth
        fa, fb = f_all[:, 0::2], f_all[:, 1::2]
        ga, gb = g_all[:, 0::2], g_all[:, 1::2]
        ca_xy, cb_xy = c_all[:, 0::2], c_all[:, 1::2]

        x0_col = ca.reshape(x0 if isinstance(x0, ca.MX) else ca.DM(x0), 8, 1)
        self.X_prev = x0_col if n == 1 else ca.horzcat(x0_col, self.B[:, :-1])
        dt_row = ca.reshape(dt if isinstance(dt, ca.MX) else ca.DM(dt), 1, n)
        dt8 = ca.repmat(dt_row, 8, 1)
        steer0 = previous_steer if isinstance(previous_steer, ca.MX) else ca.DM(float(previous_steer))
        steer0 = ca.reshape(steer0, 1, 1)
        steer_prev = steer0 if n == 1 else ca.horzcat(steer0, self.U[1, :-1])

        # Each column has the same row layout as constraint_bounds.
        g_mat = ca.vertcat(
            self.A - self.X_prev - dt8 * (5*fa - fb) / 12,
            self.B - self.X_prev - dt8 * (3*fa + fb) / 4,
            ga, ca_xy, gb, cb_xy, self.U[1, :] - steer_prev,
        )
        self.constraints = [ca.vec(g_mat)]
        self.states = [x0_col, *(self.B[:, i] for i in range(n))]
        self.commands = [self.U[:, i] for i in range(n)]
        self.slacks = [self.S[:, i] for i in range(n)]

    def decision_bounds(self, direction):
        # Measured initial state is fixed separately, including any small speed at gear change.
        lower = np.full((self.n, self.width), -np.inf)
        upper = np.full((self.n, self.width), np.inf)
        lower[:, [3, 11]], upper[:, [3, 11]] = -self.beta_limit, self.beta_limit
        lower[:, 16:18], upper[:, 16:18] = -1., 1.
        lower[:, 18:] = 0.
        if direction > 0:
            lower[:, [4, 12]] = 0.
        else:
            upper[:, [4, 12]] = 0.
        return lower, upper

    def constraint_bounds(self, lower_xy, upper_xy, rate_steps):
        low = np.column_stack((np.zeros((2*self.n, 13)), lower_xy.reshape(2*self.n, -1)))
        high = np.column_stack((np.zeros((2*self.n, 13)), upper_xy.reshape(2*self.n, -1)))
        low[:, :13] = -np.inf
        rate = self.config.delta_rate_max * np.asarray(rate_steps)
        return (np.column_stack((np.zeros((self.n, 16)), low.reshape(self.n, -1), -rate)).ravel(),
                np.column_stack((np.zeros((self.n, 16)), high.reshape(self.n, -1), rate)).ravel())

    def problem(self, cost, parameters=None):
        problem = {"x": ca.vec(self.variables), "f": cost, "g": ca.vertcat(*self.constraints)}
        if parameters is not None:
            problem["p"] = parameters
        return problem


def compile_or_wrap(fn, name, cache_dir=None, enable_codegen=False):
    """Compile evaluation code when requested and a compatible compiler is available."""
    if not enable_codegen:
        return fn
    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        return fn
    digest = sha256(fn.serialize().encode()).hexdigest()[:16]
    cache = Path(cache_dir) if cache_dir is not None else Path(gettempdir()) / "cts_sim_casadi"
    suffix = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    target = cache.resolve() / f"{Path(name).name}_{digest}{suffix}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with TemporaryDirectory(dir=target.parent) as directory:
                source = Path(directory) / "generated.c"
                generator = ca.CodeGenerator(source.name)
                generator.add(fn)
                generator.generate(directory + os.sep)
                compiled = Path(directory) / target.name
                options = ["-fPIC"] if os.name != "nt" else []
                subprocess.run([compiler, "-shared", "-O3", *options, str(source), "-o",
                                str(compiled)], check=True, capture_output=True, timeout=60)
                try:
                    os.replace(compiled, target)
                except PermissionError:
                    if not target.exists():
                        raise
        return ca.external(fn.name(), str(target))
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return fn
