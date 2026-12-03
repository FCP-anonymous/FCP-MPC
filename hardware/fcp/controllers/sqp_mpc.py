"""
Gradient-based MPC using CasADi + IPOPT.

Key design choices for real-time performance:

1. **Parametric NLP built once** in ``__init__`` and reused at every
   control step -- only the parameter vector changes, avoiding the
   ~100 ms per-step ``nlpsol`` compilation cost.

2. **Linearised SDF constraints** for static obstacles.  The SDF is
   computed from the occupancy grid (via EDT, i.e. a TSDF with a
   configurable truncation band).  At each step the SDF and its
   gradient are evaluated at a reference trajectory (the warm-started
   previous solution) and encoded as N half-plane parameters in the
   NLP.  Because the SDF is concave near obstacle boundaries, the
   linear approximation is *conservative* (safe).

3. **Squared-distance constraints** for dynamic obstacles (smooth,
   avoids non-differentiable sqrt).

4. **CasADi AD** provides exact Jacobians and Hessians -- no
   hand-coded derivatives.

5. **IPOPT interior-point solver** with second-order convergence and
   warm starting (decision variables) across control steps.

No conformal prediction or confidence scores -- agent predictions are
treated as deterministic forecasts.
"""

import time

import numpy as np
import casadi as ca
from scipy.ndimage import distance_transform_edt, map_coordinates


class SqpMPC:
    """
    Standard MPC solved via CasADi + IPOPT for robot navigation among
    static and dynamic obstacles.

    Parameters
    ----------
    n_steps : int
        Planning horizon length.
    dt : float
        Discretisation timestep (seconds).
    min_linear_x, max_linear_x : float
        Linear velocity bounds (m/s).
    min_angular_z, max_angular_z : float
        Angular velocity bounds (rad/s).
    robot_rad : float
        Robot collision radius (m).
    obstacle_rad : float
        Dynamic-obstacle collision radius (m).
    safety_margin : float
        Extra clearance beyond the sum of radii (m).
    weight_goal : float
        Intermediate waypoint-to-goal cost weight.
    weight_terminal : float
        Terminal state-to-goal cost weight.
    weight_control : float
        Control-effort cost weight.
    weight_smoothness : float
        Control-rate-of-change cost weight.
    tsdf_trunc : float
        Truncation distance (m) for the signed distance field.
    max_dynamic_obs : int
        Maximum number of dynamic agents in the NLP.
    max_iter : int
        Maximum IPOPT iterations per solve.
    max_linear_acc, max_angular_acc : float or None
        Acceleration limits (m/s^2, rad/s^2) on the commanded velocity, as
        hard linear constraints ``|u_{k+1} - u_k| <= a*dt`` with the first
        step taken against the last issued command (``u_prev``, part of the
        parameter vector).  None = no constraint (legacy NLP, unchanged).
        The controller tracks the command it returned; call
        :meth:`set_last_command` when the runner publishes something else
        (a zero on an infeasible frame).
    ics_brake : bool
        Inevitable-collision-state guard (needs an acceleration limit): the
        deterministic rate-feasible stop after the horizon (v, w ramp to 0
        at the limits, K = ceil(max/(a*dt)) variable-free stages) must also
        satisfy the linearised static-SDF constraints, so a plan is never
        accepted whose terminal state cannot brake before the wall.
    """

    _FAR = 1e3  # sentinel position for unused dynamic-obstacle slots

    def __init__(
        self,
        n_steps=12,
        dt=0.2,
        min_linear_x=-1.0,
        max_linear_x=1.0,
        min_angular_z=-0.7,
        max_angular_z=0.7,
        robot_rad=0.4,
        obstacle_rad=0.5,
        safety_margin=0.05,
        static_margin=0.2,
        weight_goal=1.0,
        weight_terminal=10.0,
        weight_control=0.01,
        weight_smoothness=0.1,
        tsdf_trunc=10.0,
        max_dynamic_obs=10,
        max_iter=200,
        jit=False,
        soft_dynamic=False,
        w_safety=200.0,
        max_linear_acc=None,
        max_angular_acc=None,
        ics_brake=False,
        **_kwargs,           # absorb extra keys for interface compat
    ):
        self._N = n_steps
        self._dt = dt

        self._v_min = min_linear_x
        self._v_max = max_linear_x
        self._w_min = min_angular_z
        self._w_max = max_angular_z

        self._r_robot = robot_rad
        self._r_obs = obstacle_rad
        self._r_safe = robot_rad + obstacle_rad
        self._margin = safety_margin
        # Extra clearance from STATIC obstacles (occupancy SDF) beyond r_robot.
        # 0.45 m (r_robot+margin) alone grazes walls/pillars; the linearised SDF
        # is optimistic near corners, so a real buffer is needed.
        self._static_margin = static_margin

        self._wg = weight_goal
        self._wt = weight_terminal
        self._wc = weight_control
        self._ws = weight_smoothness
        self._trunc = tsdf_trunc
        self._nd = max_dynamic_obs
        # SOFT dynamic constraints, mirroring fcp_mpc_soft.py: static stays a
        # HARD constraint, the pedestrian constraint becomes w_safety*[g]_-^2
        # in the cost.  Needed for a fair comparison -- with hard-only
        # constraints IPOPT reports infeasible and the robot freezes, while a
        # soft-constrained FCP keeps making progress, so a soft-FCP vs
        # hard-SQP sweep measures the constraint mode, not the controllers.
        self._soft_dynamic = bool(soft_dynamic)
        self._w_safety = float(w_safety)
        self._max_iter = max_iter
        self._jit = jit
        # Acceleration limits on the commanded velocity (None = unlimited).
        self._a_v = None if max_linear_acc is None else float(max_linear_acc)
        self._a_w = None if max_angular_acc is None else float(max_angular_acc)
        # Last issued command (v, w); the robot starts at rest.
        self.u_prev = np.zeros(2)
        self._ics_brake = bool(ics_brake)
        if self._ics_brake and not self.rate_limited:
            raise ValueError("ics_brake requires max_linear_acc and/or max_angular_acc.")
        self._K = self.brake_steps() if self._ics_brake else 0

        # Pre-computed decision-variable bounds
        self._lbx = np.tile([self._v_min, self._w_min], n_steps)
        self._ubx = np.tile([self._v_max, self._w_max], n_steps)

        # Warm-start buffer
        self._prev_u = None

        # SDF state (rebuilt each step from the occupancy grid)
        self._sdf = None
        self._sdf_origin = None
        self._sdf_res = None
        self._sdf_ncells = None

        # Build the parametric NLP once
        self._build_nlp()

    # ================================================================== #
    #  One-time NLP construction                                          #
    # ================================================================== #

    def _build_nlp(self):
        """Construct the parametric CasADi NLP and IPOPT solver.

        Called once from ``__init__``.  The solver is reused at every
        control step; only the parameter vector P changes.

        Parameter layout
        ~~~~~~~~~~~~~~~~
        P = [ x0, y0, th0,                          # 3   initial state
              rx_0, ry_0, ..., rx_{N-1}, ry_{N-1},  # 2N  per-stage reference
              ax_0, ay_0, b_0, ..., ax_{N-1}, ...   # 3N  SDF linearisation
              d0_k0_x, d0_k0_y, ...,                # nd*N*2 dynamic obs
              v_prev, w_prev,                       # 2   last issued command
            ]
        With ``ics_brake`` the SDF block has N+K rows: K extra half-planes
        for the braking-tail positions (functions of U only).

        The per-stage reference replaces the previous single ``(gx, gy)`` goal:
        stage ``k`` tracks ``(rx_k, ry_k)`` and the terminal cost tracks the
        last waypoint ``(rx_{N-1}, ry_{N-1})``.  Broadcasting one goal across
        all stages recovers the original single-goal behaviour exactly.
        """
        N = self._N
        dt = self._dt
        nd = self._nd
        K = self._K

        n_ref_p = N * 2
        n_sdf_p = (N + K) * 3
        n_dyn_p = nd * N * 2
        n_p = 3 + n_ref_p + n_sdf_p + n_dyn_p + 2

        # ---- symbolic variables -----------------------------------------
        U = ca.MX.sym('U', 2 * N)
        P = ca.MX.sym('P', n_p)

        x, y, th = P[0], P[1], P[2]
        idx_ref = 3
        idx_s = 3 + n_ref_p
        idx_d = idx_s + n_sdf_p
        idx_u = idx_d + n_dyn_p

        r_d_sq = (self._r_safe + self._margin) ** 2

        # ---- rollout + cost + constraints --------------------------------
        cost = ca.MX(0)
        g = []

        for k in range(N):
            v, w = U[2 * k], U[2 * k + 1]
            x = x + dt * v * ca.cos(th)
            y = y + dt * v * ca.sin(th)
            th = th + dt * w

            if k == N - 1:
                x_T, y_T = x, y
            # Per-stage reference-tracking cost
            rgx = P[idx_ref + k * 2]
            rgy = P[idx_ref + k * 2 + 1]
            if k < N - 1:
                cost += self._wg * ((x - rgx) ** 2 + (y - rgy) ** 2)

            # Linearised SDF constraint:  ax*x + ay*y - b >= 0
            ax = P[idx_s + k * 3]
            ay = P[idx_s + k * 3 + 1]
            bk = P[idx_s + k * 3 + 2]
            g.append(ax * x + ay * y - bk)

            # Dynamic-obstacle constraints:  dist^2 - r^2 >= 0
            for j in range(nd):
                px = P[idx_d + j * N * 2 + k * 2]
                py = P[idx_d + j * N * 2 + k * 2 + 1]
                gd = (x - px) ** 2 + (y - py) ** 2 - r_d_sq
                if self._soft_dynamic:
                    cost += self._w_safety * ca.fmax(0.0, -gd) ** 2
                else:
                    g.append(gd)

        # Braking tail (ics_brake): v, w decay to 0 at the acceleration
        # limits from the last horizon control; each tail position must
        # respect its own linearised static-SDF half-plane.
        if K > 0:
            v_T, w_T = U[2 * (N - 1)], U[2 * (N - 1) + 1]
            for j in range(1, K + 1):
                if self._a_v is None:
                    v_j = 0.0
                else:
                    b = self._a_v * dt * j
                    v_j = v_T - ca.fmin(ca.fmax(v_T, -b), b)   # sign(v)*max(|v|-b,0)
                if self._a_w is None:
                    w_j = 0.0
                else:
                    b = self._a_w * dt * j
                    w_j = w_T - ca.fmin(ca.fmax(w_T, -b), b)
                x = x + dt * v_j * ca.cos(th)
                y = y + dt * v_j * ca.sin(th)
                th = th + dt * w_j
                kk = N + j - 1
                ax = P[idx_s + kk * 3]
                ay = P[idx_s + kk * 3 + 1]
                bk = P[idx_s + kk * 3 + 2]
                g.append(ax * x + ay * y - bk)

        # Terminal cost -- track the final reference waypoint
        gx_T = P[idx_ref + (N - 1) * 2]
        gy_T = P[idx_ref + (N - 1) * 2 + 1]
        cost += self._wt * ((x_T - gx_T) ** 2 + (y_T - gy_T) ** 2)
        # Control effort
        cost += self._wc * ca.dot(U, U)
        # Smoothness
        for k in range(N - 1):
            dv = U[2 * (k + 1)] - U[2 * k]
            dw = U[2 * (k + 1) + 1] - U[2 * k + 1]
            cost += self._ws * (dv ** 2 + dw ** 2)

        # Obstacle constraints are one-sided (g >= 0)
        n_obs_g = len(g)
        lbg = [0.0] * n_obs_g
        ubg = [np.inf] * n_obs_g

        # Acceleration limits: |u_{k+1} - u_k| <= a*dt as two-sided linear
        # constraints, the first step against the last issued command
        # (parameter), so the executed velocity never jumps by more than
        # a*dt per control period.
        for ax_idx, a_max in ((0, self._a_v), (1, self._a_w)):
            if a_max is None:
                continue
            bound = a_max * dt
            g.append(U[ax_idx] - P[idx_u + ax_idx])
            for k in range(N - 1):
                g.append(U[2 * (k + 1) + ax_idx] - U[2 * k + ax_idx])
            lbg += [-bound] * N
            ubg += [bound] * N

        # ---- compile ----------------------------------------------------
        self._n_g = len(g)
        nlp = {'x': U, 'f': cost, 'g': ca.vertcat(*g), 'p': P}

        opts = {
            'ipopt.max_iter': self._max_iter,
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.sb': 'yes',
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.tol': 1e-5,
            'ipopt.acceptable_tol': 1e-4,
            'ipopt.mu_strategy': 'adaptive',
        }
        if self._jit:
            import shutil
            cc = shutil.which('gcc') or shutil.which('cc')
            if cc:
                opts['jit'] = True
                opts['compiler'] = 'shell'
                opts['jit_options'] = {'compiler': cc, 'flags': ['-O2']}
        self._solver = ca.nlpsol('mpc', 'ipopt', nlp, opts)
        self._n_p = n_p
        self._idx_ref = idx_ref
        self._idx_s = idx_s
        self._idx_d = idx_d
        self._idx_u = idx_u
        self._lbg = np.asarray(lbg, dtype=float)
        self._ubg = np.asarray(ubg, dtype=float)

    # ================================================================== #
    #  Public interface                                                  #
    # ================================================================== #

    def __call__(
        self,
        pos_x, pos_y, orientation_z,
        predictions, goal=None,
        local_map=None,
        reference=None,
    ):
        """Solve one MPC step.

        Parameters
        ----------
        goal : (2,) array-like, optional
            Single target point.  Broadcast across all horizon stages when no
            ``reference`` is given (original single-goal behaviour).
        reference : (M, 2) array-like, optional
            Per-stage reference path in world coordinates.  Takes precedence
            over ``goal``; stage ``k`` tracks ``reference[k]``.  If ``M < N`` it
            is padded with its last point; if ``M > N`` it is truncated.

        Returns
        -------
        velocity : tuple (v, w) or None
        info : dict  (always has ``'feasible'``; when True also
            ``'final_path'`` and ``'cost'``)
        """
        N = self._N
        s0 = np.array([pos_x, pos_y, orientation_z], dtype=float)

        # Per-stage reference (N, 2): explicit path wins; else broadcast goal.
        if reference is not None:
            ref_arr = np.asarray(reference, dtype=float).reshape(-1, 2)
            if ref_arr.shape[0] >= N:
                ref_arr = ref_arr[:N]
            else:
                pad = np.repeat(ref_arr[-1:], N - ref_arr.shape[0], axis=0)
                ref_arr = np.vstack([ref_arr, pad])
        elif goal is not None:
            ref_arr = np.tile(np.asarray(goal, dtype=float).reshape(2), (N, 1))
        else:
            raise ValueError("SqpMPC.__call__ requires either `goal` or `reference`.")

        # Stage timers (ms) reported in ``info['timing']`` so the runner can
        # log SDF build / linearisation / NLP solve separately.
        t0 = time.perf_counter()

        # 1. Update SDF from occupancy grid
        if local_map is not None:
            self._build_sdf(local_map)
        else:
            self._sdf = None
        t_sdf = time.perf_counter()

        # 2. Compute reference trajectory for SDF linearisation
        u0 = self._warm_start(2 * N)        # left shift operator
        ref_traj = self._rollout_np(s0, u0, tail=True)   # (N+K+1, 3)

        # 3. Linearise SDF at reference trajectory
        sdf_p = self._linearise_sdf(ref_traj)       # (N+K, 3)
        t_lin = time.perf_counter()

        # 4. Pack dynamic predictions
        dyn_p = self._pack_dynamic_params(predictions)  # (nd, N, 2)

        # 5. Assemble parameter vector
        p_val = np.empty(self._n_p)
        p_val[:3] = s0
        p_val[self._idx_ref:self._idx_ref + 2 * N] = ref_arr.ravel()
        p_val[self._idx_s:self._idx_s + 3 * (N + self._K)] = sdf_p.ravel()
        p_val[self._idx_d:self._idx_u] = dyn_p.ravel()
        p_val[self._idx_u:] = self.u_prev

        # 6. Solve
        try:
            sol = self._solver(
                x0=u0, p=p_val,
                lbx=self._lbx, ubx=self._ubx,
                lbg=self._lbg, ubg=self._ubg,
            )
            success = self._solver.stats()['success']
        except Exception:
            success = False
        t_solve = time.perf_counter()
        _timing = {
            'total_ms': (t_solve - t0) * 1000.0,
            'sdf_build_ms': (t_sdf - t0) * 1000.0,
            'linearise_ms': (t_lin - t_sdf) * 1000.0,
            'solve_ms': (t_solve - t_lin) * 1000.0,
        }

        # Common visualisation payload (present regardless of feasibility)
        _sqp_vis = {
            'reference_path': ref_traj[:N + 1, :2].copy(), # SDF-linearisation rollout
            'tracking_reference': ref_arr.copy(),          # per-stage goal-tracking path
            'sdf_linearisation': sdf_p.copy(),
            'dynamic_obstacles': dyn_p.copy(),
            'r_static': self._r_robot + self._margin + self._static_margin,
            'r_dynamic': self._r_safe + self._margin,
        }

        if success:
            stats = self._solver.stats()
            u_opt = np.array(sol['x']).flatten()
            self._prev_u = u_opt.copy()
            self.set_last_command(u_opt[0], u_opt[1])
            traj = self._rollout_np(s0, u_opt, tail=True)
            return (float(u_opt[0]), float(u_opt[1])), {
                'feasible': True,
                'final_path': traj[:N + 1, :2],
                'brake_tail': traj[N + 1:, :2] if self._K > 0 else None,
                'cost': float(sol['f']),
                'solver_iters': int(stats.get('iter_count', 0)),
                'sqp_vis': _sqp_vis,
                'timing': _timing,
            }

        self._prev_u = None
        return None, {'feasible': False, 'sqp_vis': _sqp_vis, 'timing': _timing}

    @property
    def rate_limited(self):
        return self._a_v is not None or self._a_w is not None

    def set_last_command(self, linear_x, angular_z):
        """Record the command actually sent to the robot (see class doc)."""
        self.u_prev = np.array([float(linear_x), float(angular_z)])

    # ================================================================== #
    #  SDF from occupancy grid  (numpy, used for linearisation)           #
    # ================================================================== #

    def _build_sdf(self, local_map):
        """Compute a (truncated) SDF from the occupancy grid via EDT.

        If the map provides a layered fused SDF (LocalOccupancyMap with
        layered=True: clean full-resolution static EDT min-fused with the
        curated online EDT), use it directly; ``get_fused_sdf`` returns None
        in legacy mode, so the historical path below is unchanged."""
        fused_fn = getattr(local_map, 'get_fused_sdf', None)
        if callable(fused_fn):
            fused = fused_fn(self._trunc)
            if fused is not None:
                self._sdf = fused
                self._sdf_origin = local_map.origin.copy()
                self._sdf_res = local_map.resolution
                self._sdf_ncells = local_map.n_cells
                return

        prob = local_map._get_occupancy_prob()
        occ = prob > local_map.occupied_threshold

        if not np.any(occ):
            self._sdf = None
            return

        free = ~occ
        res = local_map.resolution
        sdf = (distance_transform_edt(free, sampling=res)
               - distance_transform_edt(occ, sampling=res))
        np.clip(sdf, -self._trunc, self._trunc, out=sdf)

        self._sdf = sdf
        self._sdf_origin = local_map.origin.copy()
        self._sdf_res = res
        self._sdf_ncells = local_map.n_cells

    def _query_sdf(self, xy):
        """Bilinear SDF look-up.  *xy*: (M, 2) -> (M,)."""
        if self._sdf is None:
            return np.full(xy.shape[0], self._trunc)
        gc = (xy - self._sdf_origin) / self._sdf_res
        n = self._sdf_ncells
        gi = np.clip(gc[:, 0], 0, n - 1.001)
        gj = np.clip(gc[:, 1], 0, n - 1.001)
        return map_coordinates(self._sdf, [gi, gj], order=1, mode='nearest')

    def _query_sdf_grad(self, xy):
        """Central-difference SDF gradient.  -> (M, 2)."""
        if self._sdf is None:
            return np.zeros((xy.shape[0], 2))
        h = self._sdf_res
        gx = (self._query_sdf(xy + [h, 0]) - self._query_sdf(xy - [h, 0])) / (2 * h)
        gy = (self._query_sdf(xy + [0, h]) - self._query_sdf(xy - [0, h])) / (2 * h)
        return np.column_stack([gx, gy])

    def get_tsdf_data(self):
        """Return the current TSDF grid and metadata for visualisation."""
        if self._sdf is None:
            return None
        return {
            'grid': self._sdf.copy(),
            'origin': self._sdf_origin.copy(),
            'resolution': self._sdf_res,
            'n_cells': self._sdf_ncells,
            'truncation': self._trunc,
        }

    # ================================================================== #
    #  SDF linearisation                                                   #
    # ================================================================== #

    def _linearise_sdf(self, ref_traj):
        """Linearise the SDF constraint at *ref_traj* positions.

        For each horizon step k the constraint is:
            sdf(ref) + grad^T (pos - ref) >= clearance
        ⟺  grad^T pos >= clearance - sdf(ref) + grad^T ref  =  b_k

        Returns (N, 3) array with rows [ax, ay, b].
        """
        NK = self._N + self._K
        params = np.zeros((NK, 3))

        if self._sdf is None:
            params[:, 2] = -100.0   # trivially satisfied
            return params

        ref_pos = ref_traj[1:1 + NK, :2]    # (N+K, 2)
        sdf_vals = self._query_sdf(ref_pos)
        sdf_grad = self._query_sdf_grad(ref_pos)
        clearance = self._r_robot + self._margin + self._static_margin

        params[:, :2] = sdf_grad
        params[:, 2] = clearance - sdf_vals + np.sum(sdf_grad * ref_pos, axis=-1)
        return params

    # ================================================================== #
    #  Dynamic obstacle packing                                          #
    # ================================================================== #

    def _pack_dynamic_params(self, predictions):
        """Return (nd, N, 2) array of predicted positions.  Unused slots
        are filled with ``_FAR``."""
        N = self._N
        out = np.full((self._nd, N, 2), self._FAR)
        if not predictions:
            return out
        vals = list(predictions.values())
        n = min(len(vals), self._nd)
        for i in range(n):
            p = vals[i]
            m = min(p.shape[0], N)
            out[i, :m] = p[:m]
            if m < N:
                out[i, m:] = p[-1]
        return out

    # ================================================================== #
    #  Helpers                                                            #
    # ================================================================== #

    def brake_steps(self):
        """Steps of the longest rate-feasible stop (from the velocity bounds)."""
        k = 0
        dt = self._dt
        if self._a_v is not None:
            k = max(k, int(np.ceil(max(abs(self._v_max), abs(self._v_min)) / (self._a_v * dt) - 1e-9)))
        if self._a_w is not None:
            k = max(k, int(np.ceil(max(abs(self._w_max), abs(self._w_min)) / (self._a_w * dt) - 1e-9)))
        return k

    def _rollout_np(self, s0, u, tail=False):
        """Pure-numpy unicycle rollout.  Returns (N+1, 3), or (N+K+1, 3)
        with the braking tail appended when ``tail`` and ``ics_brake``."""
        N, dt = self._N, self._dt
        K = self._K if tail else 0
        s = np.empty((N + K + 1, 3))
        s[0] = s0
        for k in range(N):
            x, y, th = s[k]
            v, w = u[2 * k], u[2 * k + 1]
            s[k + 1] = [x + dt * v * np.cos(th),
                        y + dt * v * np.sin(th),
                        th + dt * w]
        v_T, w_T = u[2 * (N - 1)], u[2 * (N - 1) + 1]
        for j in range(1, K + 1):
            x, y, th = s[N + j - 1]
            v = 0.0 if self._a_v is None else v_T - np.clip(v_T, -self._a_v * dt * j, self._a_v * dt * j)
            w = 0.0 if self._a_w is None else w_T - np.clip(w_T, -self._a_w * dt * j, self._a_w * dt * j)
            s[N + j] = [x + dt * v * np.cos(th),
                        y + dt * v * np.sin(th),
                        th + dt * w]
        return s

    def _warm_start(self, n_vars):
        """Shift previous solution forward by one timestep."""
        if self._prev_u is not None and self._prev_u.size == n_vars:
            u = np.empty(n_vars)
            u[:-2] = self._prev_u[2:]
            u[-2:] = self._prev_u[-2:]
            return u
        if self.rate_limited:
            # Holding the last command is always rate-feasible; a zero guess
            # is not when the robot is moving.
            return np.tile(self.u_prev, n_vars // 2)
        return np.zeros(n_vars)
