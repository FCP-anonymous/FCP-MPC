from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
import copy

import math
import time

import numpy as np

from fcp.cp.functional_cp import CPStepParameters, envelope_width
from fcp.utils import build_grid


class CPOnlineAdapter:
    """
    Maintains residual buffers and adapts coefficient quantiles using ACP.
    """

    def __init__(
        self,
        cp_params: List[CPStepParameters],
        *,
        world_center: np.ndarray,
        box: float,
        grid_H: int,
        grid_W: int,
        target_violation: float = 0.1,
        eta: float = 0.05,
        warmup_frames: int = 10,
        coeff_limits: Tuple[float, float] = (1e-4, 10.0),
        n_anchors: int = 256,
    ):
        if cp_params is None or len(cp_params) == 0:
            raise ValueError("CPOnlineAdapter requires non-empty cp_params.")

        self.base_params = sorted(copy.deepcopy(cp_params), key=lambda p: int(p.t_idx))
        self.idx_map = {int(p.t_idx): i for i, p in enumerate(self.base_params)}
        self.horizon = len(self.base_params)
        self.world_center = np.asarray(world_center, dtype=np.float32).reshape(2,)
        self.box = float(box)
        self.grid_H = int(grid_H)
        self.grid_W = int(grid_W)
        _, _, self.Xg, self.Yg = build_grid(self.box, self.grid_H, self.grid_W)
        self.vector_size = int(self.grid_H * self.grid_W)

        self.target_violation = float(target_violation)
        self.eta = float(eta)
        self.warmup_frames = max(0, int(warmup_frames))
        self.coeff_limits = (float(coeff_limits[0]), float(coeff_limits[1]))

        self.current_coeffs: List[np.ndarray] = [
            np.asarray(p.coeff_upper, dtype=np.float32).copy() for p in self.base_params
        ]

        self.pending_preds: Dict[int, Dict[int, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

        # --- anchor points for the cheap online projection (paper Eq. 9 & 23) ---
        # Projecting the realized residual through the full H*W grid SDF is the
        # online bottleneck (O(p*H*W) per matured step). Instead we evaluate the
        # residual field at a fixed strided subset of grid anchors and project
        # with the basis restricted to those anchors, realizing the O(p*M) update
        # the paper's complexity analysis claims. Basis/mean are fixed offline, so
        # the anchor slices are precomputed once.
        flat_x = self.Xg.reshape(-1).astype(np.float32)
        flat_y = self.Yg.reshape(-1).astype(np.float32)
        stride = max(1, int(round(math.sqrt(self.vector_size / float(max(1, n_anchors))))))
        ii = np.arange(0, self.grid_H, stride)
        jj = np.arange(0, self.grid_W, stride)
        anchor_idx = (ii[:, None] * self.grid_W + jj[None, :]).reshape(-1).astype(np.int64)
        self.anchor_idx = anchor_idx
        self.anchor_x = flat_x[anchor_idx]
        self.anchor_y = flat_y[anchor_idx]
        self.n_anchors = int(anchor_idx.size)
        # Rescale the anchor sum back to the full-grid inner product so the online
        # coeff stays on the same scale as the offline coeff_upper it is compared to.
        self.proj_scale = float(self.vector_size) / float(self.n_anchors)
        self._phi_anchor = [
            np.asarray(p.phi_basis, dtype=np.float32)[:, anchor_idx].T for p in self.base_params
        ]
        self._mean_anchor = [
            np.asarray(p.mean, dtype=np.float32).reshape(-1)[anchor_idx] for p in self.base_params
        ]

    def step(
        self,
        frame_idx: int,
        observations: Optional[Dict[Any, np.ndarray]],
        predictions: Optional[Dict[Any, np.ndarray]],
    ) -> Dict[int, np.ndarray]:
        self._register_predictions(frame_idx, predictions)
        actual_pts = self._extract_actual_points(observations)
        matured = self._pop_predictions(frame_idx)

        if actual_pts is None or actual_pts.size == 0 or not matured:
            self._cleanup(frame_idx)
            return {}

        updated_coeffs: Dict[int, np.ndarray] = {}
        for step_idx, pred_pts in matured.items():
            coeff = self._project_coefficients_from_points(step_idx, pred_pts, actual_pts)
            if coeff is None:
                continue
            if frame_idx >= self.warmup_frames:
                updated_coeff = self._apply_update(step_idx, coeff)
                if updated_coeff is not None:
                    updated_coeffs[int(step_idx)] = updated_coeff

        self._cleanup(frame_idx)
        return updated_coeffs

    def snapshot(self) -> List[CPStepParameters]:
        params = []
        for p in self.base_params:
            idx = self.idx_map[int(p.t_idx)]
            q = copy.deepcopy(p)
            q.coeff_upper = self.current_coeffs[idx].copy()
            params.append(q)
        return params

    # --- helpers ---

    def _register_predictions(self, frame_idx: int, predictions: Optional[Dict[Any, np.ndarray]]) -> None:
        if not predictions:
            return
        for traj in predictions.values():
            if traj is None:
                continue
            arr = np.asarray(traj, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            steps = min(arr.shape[0], self.horizon)
            for step_idx in range(steps):
                target_frame = frame_idx + step_idx + 1
                self.pending_preds[target_frame][step_idx].append(arr[step_idx, :2].copy())

    def _pop_predictions(self, frame_idx: int) -> Dict[int, np.ndarray]:
        frame_store = self.pending_preds.pop(frame_idx, None)
        if not frame_store:
            return {}
        out: Dict[int, np.ndarray] = {}
        for step_idx, pts in frame_store.items():
            if len(pts) == 0:
                continue
            out[step_idx] = np.asarray(pts, dtype=np.float32)
        return out

    def _extract_actual_points(self, observations: Optional[Dict[Any, np.ndarray]]) -> Optional[np.ndarray]:
        if not observations:
            return None
        pts = []
        for traj in observations.values():
            if traj is None or len(traj) == 0:
                continue
            arr = np.asarray(traj, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                pts.append(arr[-1, :2])
        if not pts:
            return None
        return np.asarray(pts, dtype=np.float32)

    def _project_coefficients_from_points(
        self,
        step_idx: int,
        pred_pts: np.ndarray,
        actual_pts: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Project the online residual field S_i(x) = D_pred(x) - D_true(x) into the
        cached FPCA basis to obtain the online coefficient xi^online (manual §2.1).

        The field is evaluated only at the fixed anchor set (M points), and the
        projection uses the basis/mean restricted to those anchors, rescaled by
        D/M back to the full-grid inner-product scale. This is the O(p*M) update
        that keeps online adaptation real-time on the robot.
        """
        idx = self.idx_map.get(int(step_idx))
        if idx is None:
            return None
        if pred_pts is None or pred_pts.size == 0 or actual_pts is None or actual_pts.size == 0:
            return None

        pred_rel = np.asarray(pred_pts, dtype=np.float32) - self.world_center[None, :]
        true_rel = np.asarray(actual_pts, dtype=np.float32) - self.world_center[None, :]
        sdf_pred = self._min_distance_to_anchors(pred_rel)
        sdf_true = self._min_distance_to_anchors(true_rel)
        vec = sdf_pred - sdf_true                       # residual at anchors (M,)
        centered = vec - self._mean_anchor[idx]
        coeff = self.proj_scale * (centered @ self._phi_anchor[idx])  # (p_eff,)
        return coeff.astype(np.float32)

    def _min_distance_to_anchors(self, pts_rel: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_rel, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 2 or pts.shape[0] == 0:
            return np.full((self.n_anchors,), 1.0e4, dtype=np.float32)

        d2_min = np.full((self.n_anchors,), np.inf, dtype=np.float32)
        for px, py in pts[:, :2]:
            d2 = (self.anchor_x - px) ** 2 + (self.anchor_y - py) ** 2
            np.minimum(d2_min, d2, out=d2_min)
        return np.sqrt(d2_min).astype(np.float32)

    def _apply_update(self, step_idx: int, coeff: np.ndarray) -> Optional[np.ndarray]:
        idx = self.idx_map.get(int(step_idx))
        if idx is None:
            return None

        current = self.current_coeffs[idx]
        # Paper Eq. (acp_update): compare the *magnitude* of the online coeff
        # against the upper bound -> I(|xi^on| > xi_hat). (Matches the simulation code.)
        indicator = (np.abs(coeff) > current).astype(np.float32)
        delta = self.eta * (indicator - self.target_violation)
        if not np.any(np.abs(delta) > 1e-6):
            return None

        updated = current + delta
        updated = np.clip(updated, self.coeff_limits[0], self.coeff_limits[1])
        self.current_coeffs[idx] = updated.astype(np.float32)
        return self.current_coeffs[idx].copy()

    def _cleanup(self, frame_idx: int) -> None:
        stale = [k for k in list(self.pending_preds.keys()) if k + self.horizon < frame_idx]
        for key in stale:
            self.pending_preds.pop(key, None)

# NOTE:
# - CPStepParameters is assumed to be produced offline for each horizon index (time-to-go),
#   and cached for online pointwise queries along rollouts.

# =============================================================================
# Configuration dataclasses
# =============================================================================

@dataclass
class FuncMPCWeights:
    """
    Weights for the MPC objective.

    Parameters
    ----------
    w_terminal : float
        Terminal goal tracking weight.
    w_intermediate : float
        Intermediate goal tracking weight (sum along the horizon).
    w_control : float
        Control effort weight.
    """
    w_terminal: float = 10.0
    w_intermediate: float = 1.0
    w_control: float = 0.001


# =============================================================================
# Functional CP-MPC Controller
# =============================================================================

class FunctionalCPMPC:
    """
    Functional CP-informed Monte Carlo MPC controller.

    Summary of the online logic:
      1) Sample candidate control sequences.
      2) Roll out unicycle dynamics to generate candidate paths.
      3) Filter infeasible paths using:
           - static obstacle collision checks, and
           - CP-conformalized distance lower bound to predicted dynamic obstacles.
      4) Score the remaining feasible paths with an MPC objective
         (goal tracking + control effort + optional soft safety shaping),
         and select the first control of the best plan.

    Key idea:
      - Offline, you precompute (per horizon index i) a parameterized upper envelope U_i(x)
        for the residual field, and cache its parameters.
      - Online, you only evaluate U_i(x) at the finite set of rollout states.
    """

    # ---------------------------------------------------------------------
    # Constructor
    # ---------------------------------------------------------------------

    def __init__(
        self,
        *,
        cp_params: Optional[List[CPStepParameters]] = None,
        box: float,
        world_center: np.ndarray,
        grid_H: int,
        grid_W: int,
        n_steps: int,
        dt: float,
        n_skip: int,
        robot_rad: float,
        obstacle_rad: float,
        min_linear_x: float,
        max_linear_x: float,
        min_angular_z: float,
        max_angular_z: float,
        n_paths: int,
        safety_margin: float = 0.0,
        static_margin: float = 0.2,
        seed: int = 0,
        weights: Optional[FuncMPCWeights] = None,
        CP: bool = True,
        max_linear_acc: Optional[float] = None,
        max_angular_acc: Optional[float] = None,
        ics_brake: bool = False,
        static_footprint: str = 'radius',
        footprint_half_extents: Tuple[float, float] = (0.254, 0.215),
        footprint_bins: int = 32,
    ):
        """
        Parameters
        ----------
        static_footprint
            Robot shape tested against the occupancy map (2026-11-10).
            'radius' (default, legacy) = the square maximum filter of
            +-ceil((robot_rad + static_margin)/res) cells around each path
            point.  'rect' = the Jackal rectangle ``footprint_half_extents``
            (half length, half width; base_link at its centre) inflated by
            ``static_margin`` on every side, at each pose's heading (heading
            bins of pi/``footprint_bins``, each kernel covering its whole
            bin): ``LocalOccupancyMap.check_paths_footprint``.  Applies to the
            hard static filter and the ICS brake tails; ``robot_rad`` keeps
            its role in the dynamic constraint and the OBB boxes.
        cp_params : list
            Offline-cached parameters for the CP envelope, one per horizon index i.
            Each element is expected to have a field `t_idx` used as a dictionary key.
        box, world_center, grid_H, grid_W
            Workspace grid configuration used for fast basis lookup:
              - world -> grid index -> basis vector phi(x).
        n_steps, dt, n_skip
            MPC horizon length, timestep, and control blocking factor.
        robot_rad, obstacle_rad
            Used to define the safety radius r_safe = robot_rad + obstacle_rad.
        min_linear_x, max_linear_x, min_angular_z, max_angular_z
            Sampling bounds for candidate controls.
        n_paths
            Number of Monte Carlo candidate paths per MPC call.
        seed
            RNG seed for reproducibility.
        weights
            MPC objective weights. If None, defaults are used.
        max_linear_acc, max_angular_acc
            Acceleration limits (m/s^2, rad/s^2) on the COMMANDED velocity, or
            None for no limit (legacy, bit-identical sampling).  With a limit,
            the first control epoch is sampled within ``u_prev +- a*dt`` of the
            last issued command and every later epoch within
            ``a*n_skip*dt`` of the previous one, so every candidate is
            rate-feasible by construction (no post-hoc clipping).  The
            controller tracks the command it returned; use
            :meth:`set_last_command` when the runner publishes something else
            (a zero on infeasibility, the escape creep).
        ics_brake
            Inevitable-collision-state guard for the rate-limited robot
            (requires an acceleration limit).  (1) Every candidate must admit
            the deterministic rate-feasible stop from its terminal state
            (v and w ramp to 0 at the acceleration limits) without hitting
            a STATIC obstacle -- the shifted previous plan plus its brake is
            always such a candidate, so feasibility w.r.t. the static map is
            recursive.  (2) The evasion budget Delta_i of the dynamic
            constraint is re-derived for a bounded angular acceleration
            (:meth:`evasion_budget`) instead of assuming w jumps to w_max.
        """
        # Workspace/grid configuration
        self.box = float(box)
        self.world_center = np.asarray(world_center, dtype=np.float32)
        self.grid_H, self.grid_W = int(grid_H), int(grid_W)

        self.params: Dict[int, CPStepParameters] = {}
        self.U_grid: Optional[np.ndarray] = None

        if cp_params is None or len(cp_params) == 0:
            raise ValueError("FunctionalCPMPC requires a non-empty cp_params list.")
        self.set_cp_params(cp_params)

        # MPC rollout configuration
        self.n_steps = int(n_steps)
        self.dt = float(dt)
        self.n_skip = int(n_skip)

        # Robot and safety geometry
        self.robot_rad = float(robot_rad)
        # Extra clearance kept from STATIC obstacles (occupancy map / boxes), on
        # top of robot_rad. Without it the planner grazes walls/pillars at ~8 cm.
        self.static_margin = float(static_margin)
        if static_footprint not in ('radius', 'rect'):
            raise ValueError("static_footprint must be 'radius' or 'rect', "
                             "got %r" % (static_footprint,))
        self.static_footprint = static_footprint
        self.footprint_half_extents = (float(footprint_half_extents[0]),
                                       float(footprint_half_extents[1]))
        self.footprint_bins = int(footprint_bins)
        self._yaw0 = None          # heading of the current call's start pose
        self._tail_yaws = None     # headings along the last brake tails
        self.obstacle_rad = float(obstacle_rad)
        self.safe_rad = self.robot_rad + self.obstacle_rad
        # Geometric keep-out from a PEDESTRIAN CENTRE for the dynamic
        # constraint.  None = legacy robot_rad + obstacle_rad (0.9 m), which
        # double-counts: a hand-tuned disc-sum on top of a conformal envelope
        # is exactly the conservatism the CP bound is meant to replace.  Set
        # it to the physical collision threshold and let U_i carry the
        # uncertainty.  safety_margin (delta + the Eq. 22 discretization term
        # delta_d) is still added on top -- delta_d is required for the
        # nearest-cell lookup to be sound, so it is never dropped.
        self.ped_keepout = None
        self.safety_margin = float(safety_margin)

        # Control bounds
        self.min_v, self.max_v = float(min_linear_x), float(max_linear_x)
        self.min_w, self.max_w = float(min_angular_z), float(max_angular_z)

        # Acceleration limits on the commanded velocity (None = unlimited).
        # Abrupt velocity steps destabilise the wheel-odometry estimate and
        # the Jackal's velocity PID overshoots/lags, so the command sequence
        # itself is kept smooth (see generate_paths_random).
        self.max_linear_acc = None if max_linear_acc is None else float(max_linear_acc)
        self.max_angular_acc = None if max_angular_acc is None else float(max_angular_acc)
        # Last issued command (v, w); the robot starts at rest.
        self.u_prev = np.zeros(2, dtype=np.float32)
        self.ics_brake = bool(ics_brake)
        if self.ics_brake and not self.rate_limited:
            raise ValueError("ics_brake requires max_linear_acc and/or max_angular_acc.")
        self._last_brake_tail: Optional[np.ndarray] = None

        # Monte Carlo sampling
        self.n_paths = int(n_paths)
        self.rng = np.random.default_rng(int(seed))
        self.weights = weights or FuncMPCWeights()
        self.last_best_vels: Optional[np.ndarray] = None  # warm-start storage

        self.CP = CP
        self._frame_idx = 0
        self._query_world_center = self.world_center.copy()
        self._cp_adapter: Optional[CPOnlineAdapter] = None
        if self.CP:
            self._cp_adapter = CPOnlineAdapter(
                self.get_cp_params(),
                world_center=self.world_center,
                box=self.box,
                grid_H=self.grid_H,
                grid_W=self.grid_W,
                target_violation=0.1,
                eta=0.05,
                warmup_frames=self.n_steps,
            )

    # ---------------------------------------------------------------------
    # Grid geometry helpers (world <-> grid)
    # ---------------------------------------------------------------------


    def base_keepout(self) -> float:
        """Geometric keep-out from a pedestrian centre, before margins/ICS.

        Single source of truth for BOTH the hard filter and the soft
        penalty -- they diverged once (the soft variant read ``safe_rad``
        directly and silently ignored ``ped_keepout``), which made a
        --ped-keepout sweep a no-op.
        """
        return self.safe_rad if self.ped_keepout is None else self.ped_keepout

    def _world_to_grid_ij(self, pos_world: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Map a world coordinate (x,y) to the nearest grid index (i,j).

        The grid represents coordinates in:
          rel = pos_world - world_center
          rel_x, rel_y in [-box/2, box/2].
        """
        rel = np.asarray(pos_world, dtype=np.float32) - self.world_center
        u = (rel[0] + self.box / 2.0) / self.box * (self.grid_W - 1)
        v = (rel[1] + self.box / 2.0) / self.box * (self.grid_H - 1)

        if not (0.0 <= u <= (self.grid_W - 1) and 0.0 <= v <= (self.grid_H - 1)):
            return None

        j = int(np.rint(u))
        i = int(np.rint(v))
        return (i, j)

    def _grid_flat_index(self, ij: Tuple[int, int]) -> int:
        """Flatten (i,j) index into [0, H*W)."""
        i, j = ij
        return i * self.grid_W + j

    def set_cp_params(self, params_list: List[CPStepParameters]) -> None:
        """
        Cache CPStepParameters for online envelope evaluations.
        """
        if params_list is None or len(params_list) == 0:
            raise ValueError("cp_params must be a non-empty list.")
        for p in params_list:
            if not hasattr(p, "mean"):
                raise ValueError(
                    "CPStepParameters missing PCA mean; regenerate the CP cache with the new format."
                )
        sorted_params = sorted(params_list, key=lambda p: int(p.t_idx))
        self.params = {int(p.t_idx): p for p in sorted_params}
        self._param_order = [int(p.t_idx) for p in sorted_params]
        self._param_row = {t_idx: row for row, t_idx in enumerate(self._param_order)}
        self.U_grid = self._build_cp_grid_from_params(sorted_params)

    def get_cp_params(self) -> List[CPStepParameters]:
        """
        Return the cached CPStepParameters sorted by horizon index.
        """
        return [self.params[k] for k in sorted(self.params.keys())]

    def _build_cp_grid_from_params(self, params_list: List[CPStepParameters]) -> np.ndarray:
        """
        Reconstruct the envelope grid from CPStepParameters.
        """
        H, W = self.grid_H, self.grid_W
        D = H * W
        grids: List[np.ndarray] = []

        for p in params_list:
            phi = np.asarray(p.phi_basis, dtype=np.float32)
            if phi.shape[1] != D:
                raise ValueError(
                    f"phi_basis dimension mismatch: expected {D}, got {phi.shape[1]}"
                )
            mean_vec = np.asarray(p.mean, dtype=np.float32).reshape(D,)
            # Exact Eq.(19) support-function width when the GMM params are
            # cached, else the box-corner surrogate (envelope_width handles both).
            g_upper_vec = mean_vec + envelope_width(p)
            grids.append(g_upper_vec.reshape(H, W))

        return np.stack(grids, axis=0).astype(np.float32)

    def _build_cp_grid_from_param(self, p: CPStepParameters) -> np.ndarray:
        H, W = self.grid_H, self.grid_W
        D = H * W
        phi = np.asarray(p.phi_basis, dtype=np.float32)
        if phi.shape[1] != D:
            raise ValueError(
                f"phi_basis dimension mismatch: expected {D}, got {phi.shape[1]}"
            )
        mean_vec = np.asarray(p.mean, dtype=np.float32).reshape(D,)
        g_upper_vec = mean_vec + envelope_width(p)  # exact Eq.(19) or surrogate
        return g_upper_vec.reshape(H, W).astype(np.float32)

    def update_cp_coefficients(self, coeffs_by_t_idx: Dict[int, np.ndarray]) -> None:
        """
        Apply online CP updates by replacing coeff_upper only.

        This intentionally avoids re-setting or deep-copying the full cached
        CPStepParameters; only the changed coefficient vectors and their U_grid
        rows are refreshed.
        """
        if not coeffs_by_t_idx:
            return
        for t_idx, coeff in coeffs_by_t_idx.items():
            t_idx = int(t_idx)
            p = self.params.get(t_idx)
            if p is None:
                continue
            p.coeff_upper = np.asarray(coeff, dtype=np.float32).copy()
            if self.U_grid is not None:
                row = self._param_row.get(t_idx)
                if row is not None:
                    self.U_grid[row] = self._build_cp_grid_from_param(p)

    # ---------------------------------------------------------------------
    # Functional CP envelope evaluation: U_i(x)
    # ---------------------------------------------------------------------

    def evaluate_U(self, pos_world: np.ndarray, t_idx: int) -> float:
        """
        Evaluate U_i(x) either from cached CPStepParameters or from the grid.
        """
        batch = self.evaluate_U_batch(np.asarray(pos_world, dtype=np.float32)[None, :], t_idx)
        return float(batch[0])

    def evaluate_U_batch(self, pos_world: np.ndarray, t_idx: int) -> np.ndarray:
        """
        pos_world: (P,2)
        returns: (P,) U_i(x)
        """
        X = np.asarray(pos_world, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError("pos_world must have shape (P, 2).")

        if self.U_grid is not None:
            return self._lookup_from_grid(X, t_idx)
        if self.params:
            return self._evaluate_from_params_batch(X, t_idx)
        return np.ones((X.shape[0],), dtype=np.float32)

    def _get_query_center_from_local_map(self, local_map) -> Optional[np.ndarray]:
        if local_map is None:
            return None
        if not hasattr(local_map, "origin") or not hasattr(local_map, "map_size"):
            return None
        origin = np.asarray(local_map.origin, dtype=np.float32).reshape(2,)
        center = origin + 0.5 * float(local_map.map_size)
        return center.astype(np.float32)

    def _to_cp_query_frame(self, pos_world: np.ndarray) -> np.ndarray:
        query_center = np.asarray(self._query_world_center, dtype=np.float32).reshape(1, 2)
        base_center = self.world_center.astype(np.float32).reshape(1, 2)
        return np.asarray(pos_world, dtype=np.float32) - query_center + base_center

    def _evaluate_from_params_batch(self, pos_world: np.ndarray, t_idx: int) -> np.ndarray:
        p = self.params.get(int(t_idx))
        if p is None:
            return np.ones((pos_world.shape[0],), dtype=np.float32)

        query_pos = self._to_cp_query_frame(pos_world)
        rel = query_pos - self.world_center[None, :]
        u = (rel[:, 0] + self.box / 2.0) / self.box * (self.grid_W - 1)
        v = (rel[:, 1] + self.box / 2.0) / self.box * (self.grid_H - 1)

        inside = (u >= 0.0) & (u <= (self.grid_W - 1)) & (v >= 0.0) & (v <= (self.grid_H - 1))
        out = np.ones((pos_world.shape[0],), dtype=np.float32)
        if not np.any(inside):
            return out

        j = np.rint(u[inside]).astype(np.int32)
        i = np.rint(v[inside]).astype(np.int32)
        idx = (i * self.grid_W + j).astype(np.int32)

        phi = p.phi_basis[:, idx].astype(np.float32, copy=False)
        coeff = p.coeff_upper.astype(np.float32, copy=False)
        mean_vec = np.asarray(p.mean, dtype=np.float32).reshape(-1)
        mean_vals = mean_vec[idx]
        Ui = (mean_vals + coeff @ phi + float(p.epsilon)).astype(np.float32)
        out[inside] = Ui
        return out

    def _lookup_from_grid(self, pos_world: np.ndarray, t_idx: int) -> np.ndarray:
        if self.U_grid is None:
            return np.ones((pos_world.shape[0],), dtype=np.float32)
        T = int(self.U_grid.shape[0])
        idx_t = min(max(int(t_idx), 0), T - 1)

        query_pos = self._to_cp_query_frame(pos_world)
        rel = query_pos - self.world_center[None, :]
        u = (rel[:, 0] + self.box / 2.0) / self.box * (self.grid_W - 1)
        v = (rel[:, 1] + self.box / 2.0) / self.box * (self.grid_H - 1)
        inside = (u >= 0.0) & (u <= (self.grid_W - 1)) & (v >= 0.0) & (v <= (self.grid_H - 1))
        out = np.ones((pos_world.shape[0],), dtype=np.float32)
        if not np.any(inside):
            return out

        j = np.rint(u[inside]).astype(np.int32)
        i = np.rint(v[inside]).astype(np.int32)
        out[inside] = self.U_grid[idx_t, i, j]
        return out

    # ---------------------------------------------------------------------
    # Public MPC API
    # ---------------------------------------------------------------------

    def __call__(
        self,
        pos_x: float,
        pos_y: float,
        orientation_z: float,
        boxes=None,
        predictions=None,
        goal=None,
        observations: Optional[Dict[Any, np.ndarray]] = None,
        local_map=None,
        *,
        obst_pred_traj: Optional[np.ndarray] = None,  # (H, M, 2) or (H,2)
        obst_mask: Optional[np.ndarray] = None,       # (H, M) or (H,)
    ):
        """
        Compute the control action [v, w] for the current state.

        Inputs
        ------
        pos_x, pos_y, orientation_z
            Current robot pose.
        goal
            Goal position as (2,) array-like in world coordinates.
        observations
            Optional dict of tracked agent trajectories used for online CP adaptation.
        local_map
            Optional `LocalOccupancyMap` used to reject paths that intersect the
            LiDAR-built occupancy grid for static obstacle handling.
        boxes
            Optional list of static obstacle boxes with fields: pos, w, h, rad.
        predictions
            Optional dict-format dynamic predictions:
              {agent_id: np.ndarray(T_pred, 2)}.

        Alternative input format (trajectory + mask)
        -------------------------------------------
        obst_pred_traj:
            Array with shape (H, M, 2) (or (H,2) for single obstacle).
        obst_mask:
            Visibility mask with shape (H, M) (or (H,) for single).
            Invisible steps are treated as "far away" and thus ignored.
        """
        if goal is None:
            raise ValueError("goal must be provided.")
        goal = np.asarray(goal, dtype=np.float32)

        # Normalize dynamic predictions into dict format if obst_pred_traj was provided.
        if obst_pred_traj is not None:
            predictions = self._normalize_predictions(obst_pred_traj, obst_mask)

        if predictions is None:
            predictions = {}
        if observations is None:
            obs_dict: Dict[Any, np.ndarray] = {}
        else:
            obs_dict = observations

        query_center = self._get_query_center_from_local_map(local_map)
        if query_center is None:
            self._query_world_center = self.world_center.copy()
        else:
            self._query_world_center = query_center

        self._frame_idx += 1
        # Online CP adaptation (legacy per-coefficient adapter).  Timed
        # separately so the runner can log "CP update" apart from the MPC
        # rollout/filter/score; subclasses that adapt elsewhere add their own
        # time to ``info['timing']['cp_update_ms']``.
        t_cp0 = time.perf_counter()
        if self.CP and self._cp_adapter is not None:
            updated_coeffs = self._cp_adapter.step(self._frame_idx, obs_dict, predictions)
            if updated_coeffs:
                self.update_cp_coefficients(updated_coeffs)
        cp_update_ms = (time.perf_counter() - t_cp0) * 1000.0

        boxes = boxes or []
        self._yaw0 = float(orientation_z)

        t0 = time.perf_counter()

        # 1) Sample candidate controls and roll out dynamics
        t_roll0 = time.perf_counter()
        paths, vels = self.generate_paths_random(pos_x, pos_y, orientation_z)
        n_ics_dropped = 0
        brake_tails = None
        if self.ics_brake:
            # ICS guard: keep only candidates that can still stop (at the
            # acceleration limits) without hitting the static map.
            paths, vels, brake_tails, n_ics_dropped = self._apply_ics_brake(
                paths, vels, boxes, local_map, orientation_z)
        t_roll1 = time.perf_counter()

        # 2) Hard feasibility filtering (static obstacles + CP-safe distance checks)
        t_filt0 = time.perf_counter()
        safe_paths, safe_vels, cp_violation = self.filter_unsafe_paths(
            paths,
            vels,
            boxes,
            predictions,
            local_map=local_map,
        )
        t_filt1 = time.perf_counter()

        stats = {
            "n_paths": int(self.n_paths),
            "n_ics_dropped": int(n_ics_dropped),
            "n_safe": int(0 if safe_paths is None else safe_paths.shape[0]),
            "cp_violation": float(cp_violation),
        }

        if safe_paths is None or safe_vels is None or safe_vels.shape[0] == 0:
            return None, {
                "feasible": False,
                "final_path": None,
                "cost": None,
                "timing": {
                    "total_ms": (time.perf_counter() - t0) * 1000.0,
                    "cp_update_ms": cp_update_ms,
                    "rollout_ms": (t_roll1 - t_roll0) * 1000.0,
                    "filter_ms": (t_filt1 - t_filt0) * 1000.0,
                },
                "counts": stats,
            }

        # 3) Score feasible candidates and pick the best
        t_score0 = time.perf_counter()
        best_idx, best_cost = self.score_paths(safe_paths, safe_vels, goal)
        self.last_best_vels = safe_vels[best_idx].copy()
        t_score1 = time.perf_counter()
        self._last_brake_tail = None
        if brake_tails is not None and brake_tails.shape[1] > 0:
            # Tail of the chosen plan (filter_unsafe_paths keeps row order
            # relative to `paths`; recover by matching the chosen velocities).
            m = np.flatnonzero(np.all(vels == safe_vels[best_idx], axis=(1, 2)))
            if m.size:
                self._last_brake_tail = brake_tails[m[0]].copy()

        # Apply the first control in the best plan
        act = np.asarray(safe_vels[best_idx, 0], dtype=np.float32)
        self.set_last_command(float(act[0]), float(act[1]))

        info = {
            "feasible": True,
            "final_path": safe_paths[best_idx],
            "brake_tail": self._last_brake_tail,
            "cost": float(best_cost),
            "timing": {
                "total_ms": (time.perf_counter() - t0) * 1000.0,
                "cp_update_ms": cp_update_ms,
                "rollout_ms": (t_roll1 - t_roll0) * 1000.0,
                "filter_ms": (t_filt1 - t_filt0) * 1000.0,
                "score_ms": (t_score1 - t_score0) * 1000.0,
            },
            "counts": stats,
        }
        return act, info

    # ---------------------------------------------------------------------
    # Prediction normalization helper
    # ---------------------------------------------------------------------

    def _normalize_predictions(
        self,
        obst_pred_traj: np.ndarray,
        obst_mask: Optional[np.ndarray],
    ) -> Dict[int, np.ndarray]:
        """
        Convert (H, M, 2) (+ mask) predictions into dict format:
          {m: (H,2)} in world coordinates.

        Invisible steps are set to a very large value so they do not constrain distances.
        """
        pred_arr = np.asarray(obst_pred_traj, dtype=np.float32)

        # Allow (H,2) for single obstacle
        if pred_arr.ndim == 2 and pred_arr.shape[-1] == 2:
            pred_arr = pred_arr[:, None, :]

        if pred_arr.ndim != 3 or pred_arr.shape[-1] != 2:
            raise ValueError("obst_pred_traj must have shape (H,M,2) or (H,2).")

        H, M, _ = pred_arr.shape

        if obst_mask is None:
            mask = np.ones((H, M), dtype=bool)
        else:
            mask = np.asarray(obst_mask, dtype=bool)
            if mask.ndim == 1 and M == 1 and mask.shape[0] == H:
                mask = mask[:, None]
            if mask.shape != (H, M):
                raise ValueError(f"obst_mask must have shape {(H, M)}, got {mask.shape}.")

        pred_dict: Dict[int, np.ndarray] = {}
        for m in range(M):
            traj_m = pred_arr[:, m, :].copy()
            invis = ~mask[:, m]
            if np.any(invis):
                traj_m[invis] = 1e9  # effectively removes obstacle at those steps
            pred_dict[m] = traj_m

        return pred_dict

    # ---------------------------------------------------------------------
    # Safety filtering (hard constraints)
    # ---------------------------------------------------------------------

    def filter_unsafe_paths(
        self,
        paths: np.ndarray,           # (P, T+1, 2)
        vels: np.ndarray,            # (P, T, 2)
        boxes: List[Any],
        predictions: Dict[Any, np.ndarray],
        local_map=None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """
        Hard feasibility filtering.

        A candidate path is rejected if:
          (A) It collides with any static box obstacle (expanded by robot radius), OR
          (B) It violates dynamic safety when compared against:
                d_lower(x) = max(d_nom(x) - U_i(x), 0).

        Notes
        -----
        - This stage is intentionally strict: it defines the feasible set.
        - Soft safety shaping (used in scoring) is only for ranking within feasible candidates.
        """
        P, T1, _ = paths.shape
        T = T1 - 1

        boxes = boxes or []
        predictions = predictions or {}

        # (A) Static obstacles: OBB collision check in obstacle local frame
        mask_static_unsafe = np.zeros(P, dtype=bool)
        if len(boxes) > 0:
            for box in boxes:
                center = box.pos
                sz = np.array([box.w, box.h], dtype=np.float32)
                th = float(box.rad)

                c, s = np.cos(th), np.sin(th)
                R = np.array([[c, -s], [s, c]], dtype=np.float32)

                # Expand box by robot radius (Minkowski sum approximation for axis-aligned bounds in local frame)
                lb = -0.5 * sz - self.robot_rad
                ub = 0.5 * sz + self.robot_rad

                # Transform candidate points into obstacle local coordinates
                transformed = (paths[:, 1:, :] - center) @ R  # (P, T, 2)

                coll = np.any(
                    np.all((transformed >= lb) & (transformed <= ub), axis=-1),
                    axis=-1,
                )
                mask_static_unsafe |= coll

        if local_map is not None:
            mask_static_unsafe |= self.map_static_mask(
                local_map, paths[:, 1:, :], self.path_yaws(paths, vels))

        # (B) Dynamic obstacles: CP-conformalized distance lower bound checks
        mask_dynamic_unsafe = np.zeros(P, dtype=bool)
        cp_violation = 0.0  # (reserved: you can accumulate margin violations here if desired)

        if len(predictions) > 0:
            pred_list = list(predictions.values())
            pred_arr = np.asarray(pred_list, dtype=np.float32)  # (M, T_pred, 2)
            if pred_arr.ndim != 3:
                raise ValueError("predictions must be a dict of arrays shaped (T_pred, 2).")
            pred_arr = pred_arr.transpose(1, 0, 2)  # (T_pred, M, 2)

            T_use = min(T, pred_arr.shape[0])

            # Track which paths are still "alive" (not yet marked unsafe)
            alive = ~mask_dynamic_unsafe  # (P,)

            for t in range(T_use):
                if not np.any(alive):
                    break

                x_t = paths[alive, t + 1, :]               # (Palive, 2)
                obs_t = pred_arr[t]                        # (M, 2)

                # d_nom for all alive paths: min_m ||x - obs||
                diff = x_t[:, None, :] - obs_t[None, :, :] # (Palive, M, 2)
                d_nom = np.min(np.linalg.norm(diff, axis=-1), axis=1)  # (Palive,)

                d_lower = d_nom
                if self.CP:
                    U_vec = self.evaluate_U_batch(x_t, t)  # (Palive,)
                    d_lower = np.maximum(d_nom - U_vec, 0.0)
                
                # ICS relaxation, paper Eq. (ics_budget):
                #   Delta_i = 0.5 * a_lat_max * ((i-1)*dt)^2,  a_lat_max = v_max*w_max.
                # Here the horizon step is i = t+1 (t is 0-indexed), so (i-1)*dt = t*dt,
                # giving Delta_1 = 0: the first (applied) step keeps full clearance
                # r_safe + eps, as the safety proof requires. (Matches the simulation code.)
                # (evasion_budget: legacy closed form, or the bounded-angular-
                # acceleration derivation under ics_brake.)
                elapsed_time = t * self.dt
                delta_evade = self.evasion_budget(elapsed_time)

                effective_r_safe = max(0.0, self.base_keepout()
                                       + self.safety_margin - delta_evade)

                hit = d_lower < effective_r_safe

                if np.any(hit):
                    idx_alive = np.flatnonzero(alive)      # indices in [0,P)
                    mask_dynamic_unsafe[idx_alive[hit]] = True
                    alive[idx_alive[hit]] = False

        mask_safe = ~(mask_static_unsafe | mask_dynamic_unsafe)

        if np.any(mask_safe):
            return paths[mask_safe], vels[mask_safe], float(cp_violation)

        return None, None, float(cp_violation)

    # ---------------------------------------------------------------------
    # Acceleration (control-rate) limits
    # ---------------------------------------------------------------------

    @property
    def rate_limited(self) -> bool:
        return self.max_linear_acc is not None or self.max_angular_acc is not None

    def set_last_command(self, linear_x: float, angular_z: float) -> None:
        """Record the command actually sent to the robot.

        Called automatically with the returned action; runners call it when
        they publish a command the controller did not produce (a zero on an
        infeasible frame, the boxed-in escape creep) so the next plan ramps
        from the true last command instead of a stale one.
        """
        self.u_prev = np.array([linear_x, angular_z], dtype=np.float32)

    def _epoch_windows(self, epoch_idx: int, prev_v: np.ndarray, prev_w: np.ndarray):
        """Per-path admissible (v, w) intervals for control epoch ``epoch_idx``.

        Epoch 0 follows the last issued command over one control period
        ``dt``; later epochs follow the previous epoch over the block length
        ``n_skip*dt``.  Windows are intersected with the velocity box; an
        unlimited axis returns the full box.  Returns ``(v_lo, v_hi, w_lo,
        w_hi)`` arrays broadcastable against ``prev_v``/``prev_w``.
        """
        span = self.dt if epoch_idx == 0 else self.dt * max(1, self.n_skip)
        if self.max_linear_acc is None:
            v_lo = np.full_like(prev_v, self.min_v)
            v_hi = np.full_like(prev_v, self.max_v)
        else:
            dv = self.max_linear_acc * span
            v_lo = np.clip(prev_v - dv, self.min_v, self.max_v)
            v_hi = np.clip(prev_v + dv, self.min_v, self.max_v)
        if self.max_angular_acc is None:
            w_lo = np.full_like(prev_w, self.min_w)
            w_hi = np.full_like(prev_w, self.max_w)
        else:
            dw = self.max_angular_acc * span
            w_lo = np.clip(prev_w - dw, self.min_w, self.max_w)
            w_hi = np.clip(prev_w + dw, self.min_w, self.max_w)
        return v_lo, v_hi, w_lo, w_hi

    # ---------------------------------------------------------------------
    # Inevitable-collision-state guard (--ics-brake)
    # ---------------------------------------------------------------------

    def evasion_budget(self, elapsed: float) -> float:
        """Lateral evasion displacement Delta_i achievable within ``elapsed``
        seconds (paper Eq. ics_budget), used to relax the dynamic keep-out at
        later horizon steps.

        Legacy (paper): ``0.5 * v_max * w_max * elapsed**2`` -- assumes w
        jumps to w_max instantly.  With ``ics_brake`` and an angular
        acceleration limit, w ramps as ``min(a_w t, w_max)`` from 0 (worst
        case), so with lateral acceleration ``v_max * w(t)``:
            t <= t1 = w_max/a_w :  Delta = v_max * a_w * t^3 / 6
            t >  t1             :  Delta(t1) + v_max*a_w*t1^2/2 * (t-t1)
                                   + 0.5 * v_max * w_max * (t-t1)^2
        which is <= the legacy budget for every t (equal only as a_w -> inf).
        """
        v_max = abs(self.max_v)
        w_max = abs(self.max_w)
        t = max(0.0, float(elapsed))
        if not (self.ics_brake and self.max_angular_acc is not None) or w_max <= 0.0:
            return 0.5 * v_max * w_max * t * t
        a_w = self.max_angular_acc
        t1 = w_max / a_w
        if t <= t1:
            return v_max * a_w * t ** 3 / 6.0
        d1 = v_max * a_w * t1 ** 3 / 6.0
        vy1 = v_max * a_w * t1 ** 2 / 2.0            # lateral speed reached at t1
        tau = t - t1
        return d1 + vy1 * tau + 0.5 * v_max * w_max * tau ** 2

    def brake_steps(self) -> int:
        """Number of steps of the longest rate-feasible stop (from v_max/w_max)."""
        k = 0
        if self.max_linear_acc is not None:
            k = max(k, int(math.ceil(max(abs(self.max_v), abs(self.min_v))
                                     / (self.max_linear_acc * self.dt) - 1e-9)))
        if self.max_angular_acc is not None:
            k = max(k, int(math.ceil(max(abs(self.max_w), abs(self.min_w))
                                     / (self.max_angular_acc * self.dt) - 1e-9)))
        return k

    def brake_tails(self, paths: np.ndarray, vels: np.ndarray,
                    orientation_z: float) -> np.ndarray:
        """Roll out the deterministic rate-feasible stop after each candidate.

        From the terminal state (last position, heading = orientation_z +
        dt*sum(w), last (v, w)) v and w decay linearly to 0 at the
        acceleration limits (an unlimited axis stops instantly).  Returns
        ``(P, K, 2)`` positions, K = :meth:`brake_steps` (positions repeat
        once the robot is at rest).
        """
        P, T1, _ = paths.shape
        K = self.brake_steps()
        dt = float(self.dt)
        tails = np.empty((P, K, 2), dtype=np.float32)
        tail_yaws = np.empty((P, K), dtype=np.float32)
        self._tail_yaws = tail_yaws
        if K == 0:
            return tails
        x = paths[:, -1, 0].astype(np.float32).copy()
        y = paths[:, -1, 1].astype(np.float32).copy()
        th = (float(orientation_z) + dt * np.sum(vels[:, :, 1], axis=1)).astype(np.float32)
        v0 = vels[:, -1, 0].astype(np.float32)
        w0 = vels[:, -1, 1].astype(np.float32)
        for j in range(1, K + 1):
            if self.max_linear_acc is None:
                v = np.zeros_like(v0)
            else:
                dv = np.float32(self.max_linear_acc * dt * j)
                v = np.sign(v0) * np.maximum(np.abs(v0) - dv, 0.0)
            if self.max_angular_acc is None:
                w = np.zeros_like(w0)
            else:
                dw = np.float32(self.max_angular_acc * dt * j)
                w = np.sign(w0) * np.maximum(np.abs(w0) - dw, 0.0)
            x = x + dt * v * np.cos(th)
            y = y + dt * v * np.sin(th)
            th = th + dt * w
            tails[:, j - 1, 0] = x
            tails[:, j - 1, 1] = y
            tail_yaws[:, j - 1] = th
        return tails

    def path_yaws(self, paths: np.ndarray, vels: np.ndarray) -> np.ndarray:
        """(P, T) headings at ``paths[:, 1:]``: the rollout's own heading
        after each step, yaw0 + dt * cumsum(w).  Without a start heading
        (filter called outside ``__call__``) the segment directions."""
        if self._yaw0 is not None and vels is not None \
                and vels.shape[1] == paths.shape[1] - 1:
            return (self._yaw0 + float(self.dt)
                    * np.cumsum(vels[:, :, 1], axis=1)).astype(np.float32)
        d = np.diff(paths, axis=1)
        return np.arctan2(d[..., 1], d[..., 0]).astype(np.float32)

    def map_static_mask(self, local_map, pts: np.ndarray,
                        yaws: Optional[np.ndarray]) -> np.ndarray:
        """(P, K, 2) centre positions (+ (P, K) headings) -> (P,) True
        where the robot hits the occupancy map, by ``static_footprint``."""
        if self.static_footprint == 'rect' and yaws is not None:
            return local_map.check_paths_footprint(
                pts, yaws, self.footprint_half_extents, self.static_margin,
                n_bins=self.footprint_bins)
        return local_map.check_paths_collision(
            pts, robot_rad=self.robot_rad + self.static_margin)

    def _static_collision_mask(self, pts: np.ndarray, boxes, local_map,
                               yaws: Optional[np.ndarray] = None) -> np.ndarray:
        """(P, K, 2) points -> (P,) True where any point hits a STATIC obstacle
        (OBB boxes expanded by robot_rad, occupancy map with the static margin).
        Same geometry as the hard filter's static stage."""
        P = pts.shape[0]
        mask = np.zeros(P, dtype=bool)
        if pts.shape[1] == 0:
            return mask
        for box in (boxes or []):
            center = box.pos
            sz = np.array([box.w, box.h], dtype=np.float32)
            th = float(box.rad)
            c, s_ = np.cos(th), np.sin(th)
            R = np.array([[c, -s_], [s_, c]], dtype=np.float32)
            lb = -0.5 * sz - self.robot_rad
            ub = 0.5 * sz + self.robot_rad
            transformed = (pts - center) @ R
            mask |= np.any(np.all((transformed >= lb) & (transformed <= ub), axis=-1), axis=-1)
        if local_map is not None:
            mask |= self.map_static_mask(local_map, pts, yaws)
        return mask

    def _apply_ics_brake(self, paths, vels, boxes, local_map, orientation_z):
        """Drop candidates whose rate-feasible stop hits a static obstacle.
        Returns (paths, vels, tails, n_dropped)."""
        tails = self.brake_tails(paths, vels, orientation_z)
        hit = self._static_collision_mask(tails, boxes, local_map,
                                          yaws=self._tail_yaws)
        keep = ~hit
        return paths[keep], vels[keep], tails[keep], int(hit.sum())

    def _sample_epochs_rate_limited(self, n_paths: int, n_epochs: int):
        """Uniform epoch-wise controls inside the sequential rate windows."""
        v_epoch = np.empty((n_paths, n_epochs), dtype=np.float32)
        w_epoch = np.empty((n_paths, n_epochs), dtype=np.float32)
        prev_v = np.full(n_paths, self.u_prev[0], dtype=np.float32)
        prev_w = np.full(n_paths, self.u_prev[1], dtype=np.float32)
        for j in range(n_epochs):
            v_lo, v_hi, w_lo, w_hi = self._epoch_windows(j, prev_v, prev_w)
            v_epoch[:, j] = v_lo + (v_hi - v_lo) * self.rng.random(n_paths, dtype=np.float32)
            w_epoch[:, j] = w_lo + (w_hi - w_lo) * self.rng.random(n_paths, dtype=np.float32)
            prev_v, prev_w = v_epoch[:, j], w_epoch[:, j]
        return v_epoch, w_epoch

    def _clip_epochs_rate_limited(self, v_epoch: np.ndarray, w_epoch: np.ndarray):
        """Sequentially project given epoch controls onto the rate windows
        (used for the warm-start / guided candidates).  In place."""
        prev_v = np.full(v_epoch.shape[0], self.u_prev[0], dtype=v_epoch.dtype)
        prev_w = np.full(w_epoch.shape[0], self.u_prev[1], dtype=w_epoch.dtype)
        for j in range(v_epoch.shape[1]):
            v_lo, v_hi, w_lo, w_hi = self._epoch_windows(j, prev_v, prev_w)
            v_epoch[:, j] = np.clip(v_epoch[:, j], v_lo, v_hi)
            w_epoch[:, j] = np.clip(w_epoch[:, j], w_lo, w_hi)
            prev_v, prev_w = v_epoch[:, j], w_epoch[:, j]
        return v_epoch, w_epoch

    # ---------------------------------------------------------------------
    # Candidate generation (Monte Carlo control sampling)
    # ---------------------------------------------------------------------

    def generate_paths_random(
        self,
        pos_x: float,
        pos_y: float,
        orientation_z: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample random piecewise-constant control sequences and roll out unicycle dynamics.

        Implementation details:
          - Control blocking: every `n_skip` steps share the same (v, w).
          - Warm start: if last_best_vels exists, reuse it (shifted) as the first candidate.
        """
        n_steps = int(self.n_steps)
        n_skip = int(self.n_skip)
        if n_steps <= 0:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")

        # Number of control epochs after blocking
        n_epochs = int(math.ceil(n_steps / max(1, n_skip)))

        # Sample epoch-wise controls
        if self.rate_limited:
            v_epoch, w_epoch = self._sample_epochs_rate_limited(self.n_paths, n_epochs)
        else:
            v_epoch = self.rng.uniform(self.min_v, self.max_v, size=(self.n_paths, n_epochs)).astype(np.float32)
            w_epoch = self.rng.uniform(self.min_w, self.max_w, size=(self.n_paths, n_epochs)).astype(np.float32)

        # Warm start (first candidate)
        if self.last_best_vels is not None and self.last_best_vels.shape[0] >= 2:
            v_warm = np.append(self.last_best_vels[1:, 0], self.rng.uniform(self.min_v, self.max_v))
            w_warm = np.append(self.last_best_vels[1:, 1], self.rng.uniform(self.min_w, self.max_w))
            v_epoch[0, :] = v_warm[:n_epochs]
            w_epoch[0, :] = w_warm[:n_epochs]
            if self.rate_limited:
                self._clip_epochs_rate_limited(v_epoch[0:1], w_epoch[0:1])

        # Expand to per-step controls and truncate to horizon length
        v = np.repeat(v_epoch, n_skip, axis=1)[:, :n_steps]  # (P, n_steps)
        w = np.repeat(w_epoch, n_skip, axis=1)[:, :n_steps]  # (P, n_steps)

        # Roll out positions
        paths = np.zeros((self.n_paths, n_steps + 1, 2), dtype=np.float32)
        paths[:, 0, 0] = float(pos_x)
        paths[:, 0, 1] = float(pos_y)

        th = np.full((self.n_paths,), float(orientation_z), dtype=np.float32)
        dt = float(self.dt)

        for t in range(n_steps):
            paths[:, t + 1, 0] = paths[:, t, 0] + dt * v[:, t] * np.cos(th)
            paths[:, t + 1, 1] = paths[:, t, 1] + dt * v[:, t] * np.sin(th)
            th = th + dt * w[:, t]

        vels = np.stack([v, w], axis=-1).astype(np.float32)  # (P, n_steps, 2)
        return paths, vels
    
    def generate_paths_guided(self, pos_x, pos_y, orientation_z):
        n_steps = self.n_steps
        n_skip = self.n_skip
        n_epochs = int(math.ceil(n_steps / max(1, n_skip)))
        
        n_explo = int(self.n_paths * 0.7)
        n_explor = self.n_paths - n_explo

        v_explor = self.rng.uniform(self.min_v, self.max_v, size=(n_explor, n_epochs))
        w_explor = self.rng.uniform(self.min_w, self.max_w, size=(n_explor, n_epochs))

        if self.last_best_vels is not None:
            prev_v = np.append(self.last_best_vels[1:, 0], self.last_best_vels[-1, 0])[:n_epochs]
            prev_w = np.append(self.last_best_vels[1:, 1], self.last_best_vels[-1, 1])[:n_epochs]
            
            v_explo = self.rng.normal(loc=prev_v, scale=(self.max_v - self.min_v)*0.1, size=(n_explo, n_epochs))
            w_explo = self.rng.normal(loc=prev_w, scale=(self.max_w - self.min_w)*0.1, size=(n_explo, n_epochs))
            
            v_explo = np.clip(v_explo, self.min_v, self.max_v)
            w_explo = np.clip(w_explo, self.min_w, self.max_w)
            
            v_epoch = np.vstack([v_explo, v_explor])
            w_epoch = np.vstack([w_explo, w_explor])
        else:
            v_epoch = self.rng.uniform(self.min_v, self.max_v, size=(self.n_paths, n_epochs))
            w_epoch = self.rng.uniform(self.min_w, self.max_w, size=(self.n_paths, n_epochs))

                # Warm start (first candidate)
        if self.last_best_vels is not None and self.last_best_vels.shape[0] >= 2:
            v_warm = np.append(self.last_best_vels[1:, 0], self.rng.uniform(self.min_v, self.max_v))
            w_warm = np.append(self.last_best_vels[1:, 1], self.rng.uniform(self.min_w, self.max_w))
            v_epoch[0, :] = v_warm[:n_epochs]
            w_epoch[0, :] = w_warm[:n_epochs]

        if self.rate_limited:
            self._clip_epochs_rate_limited(v_epoch, w_epoch)

        # Expand to per-step controls and truncate to horizon length
        v = np.repeat(v_epoch, n_skip, axis=1)[:, :n_steps]  # (P, n_steps)
        w = np.repeat(w_epoch, n_skip, axis=1)[:, :n_steps]  # (P, n_steps)

        # Roll out positions
        paths = np.zeros((self.n_paths, n_steps + 1, 2), dtype=np.float32)
        paths[:, 0, 0] = float(pos_x)
        paths[:, 0, 1] = float(pos_y)

        th = np.full((self.n_paths,), float(orientation_z), dtype=np.float32)
        dt = float(self.dt)

        for t in range(n_steps):
            paths[:, t + 1, 0] = paths[:, t, 0] + dt * v[:, t] * np.cos(th)
            paths[:, t + 1, 1] = paths[:, t, 1] + dt * v[:, t] * np.sin(th)
            th = th + dt * w[:, t]

        vels = np.stack([v, w], axis=-1).astype(np.float32)  # (P, n_steps, 2)
        return paths, vels

    # ---------------------------------------------------------------------
    # Scoring (MPC objective over feasible paths)
    # ---------------------------------------------------------------------

    def score_paths(
        self,
        paths: np.ndarray,                # (P, T+1, 2)
        vels: np.ndarray,                 # (P, T, 2)
        goal: np.ndarray,                 # (2,)
    ) -> Tuple[int, float]:

        # -----------------------------
        # Standard MPC terms
        # -----------------------------
        # Optional global guidance ("route on the prior", 2026-07-24): when a
        # fcp.planning.route_field.RouteField is attached as
        # ``self.route_field`` (runner flag --route-on-prior), goal distance
        # is the static map's geodesic cost-to-go instead of Euclidean --
        # rollouts are scored by actual route progress around static
        # structure.  Unset (the default) is bit-identical to the legacy
        # scoring.
        total_cost = self._goal_and_control_cost(paths, vels, goal)

        best_idx = int(np.argmin(total_cost))
        best_cost = float(total_cost[best_idx])
        return best_idx, best_cost

    def _goal_and_control_cost(self, paths, vels, goal):
        """Goal-progress + control terms of the MPC objective, (P,).

        Shared by every ``score_paths`` (base and soft, fixed
        2026-11-14): with ``self.route_field`` attached (--route-on-prior)
        goal distance is the static map's geodesic cost-to-go, else
        Euclidean.  Unchanged arithmetic for each case.
        """
        rf = getattr(self, 'route_field', None)
        if rf is not None:
            P, T1 = paths.shape[0], paths.shape[1]
            dists = rf.query(paths.reshape(-1, 2)).reshape(P, T1)
            intermediate = self.weights.w_intermediate * np.sum(
                dists[:, :-1] ** 2, axis=-1)
            terminal = self.weights.w_terminal * dists[:, -1] ** 2
        else:
            intermediate = self.weights.w_intermediate * np.sum((paths[:, :-1, :] - goal) ** 2, axis=(-2, -1))
            terminal = self.weights.w_terminal * np.sum((paths[:, -1, :] - goal) ** 2, axis=-1)
        control = self.weights.w_control * np.sum(vels ** 2, axis=(-2, -1))
        return intermediate + terminal + control
