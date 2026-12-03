"""Soft-safety variant of FunctionalCPMPC (experiment toggle).

The default FunctionalCPMPC enforces the dynamic conformal constraint as a HARD
filter: any candidate trajectory that violates D_lower >= max(r_safe+eps-Delta_i, 0)
against a pedestrian prediction is discarded. When the CP envelope + ICS budget
shrink the feasible set to empty, the controller returns infeasible and the robot
stops -- i.e. it can be over-conservative in tight dynamic scenes.

SoftFunctionalCPMPC keeps STATIC obstacles (boxes + LiDAR occupancy map) HARD --
you never want to "softly" drive into a wall -- but turns the DYNAMIC conformal
constraint into a quadratic penalty added to the MPC objective. The robot then
always picks the least-unsafe feasible-vs-static path instead of freezing.

This subclass does NOT modify FunctionalCPMPC; run_fcp_mpc.py selects it with
--constraint soft (the default; --constraint hard for the hard filter). Tune aggressiveness with w_safety
(larger => more conservative, closer to hard).

Penalty (mirrors the hard filter's geometry, paper Eq. ics_budget):
    eff_r_safe(i) = max(0, r_safe + eps - 0.5*v_max*w_max*((i-1)*dt)^2)
    D_lower       = max(D_nom - U_i, 0)
    penalty       = w_safety * sum_i max(0, eff_r_safe(i) - D_lower)^2
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from fcp.controllers.fcp_mpc import FunctionalCPMPC
from fcp.controllers.fcp_mpc_afcp import AFCPFunctionalCPMPC


class SoftFunctionalCPMPC(FunctionalCPMPC):
    # Class-level default so a runner can set it before construction
    # (run_fcp_mpc.main builds the controller without a w_safety kwarg).
    DEFAULT_W_SAFETY: float = 100.0

    def __init__(self, *args, w_safety: Optional[float] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.w_safety = float(w_safety) if w_safety is not None else float(type(self).DEFAULT_W_SAFETY)
        self._soft_predictions: Dict[Any, np.ndarray] = {}

    # --- ICS-relaxed effective radius (matches the hard filter, Delta_1 = 0) ---
    def _effective_r_safe(self, loop_t: int) -> float:
        elapsed = loop_t * self.dt                      # (i-1)*dt for horizon step i = loop_t+1
        delta = self.evasion_budget(elapsed)            # legacy form unless ics_brake
        return max(0.0, self.base_keepout() + self.safety_margin - delta)

    # --- SOFT filtering: static stays HARD, dynamic deferred to scoring ---
    def filter_unsafe_paths(self, paths, vels, boxes, predictions, local_map=None):
        # Stash predictions for the soft penalty in score_paths (same call cycle).
        self._soft_predictions = predictions or {}

        P = paths.shape[0]
        boxes = boxes or []
        mask_static_unsafe = np.zeros(P, dtype=bool)

        # (A) Static box obstacles (OBB, expanded by robot radius) -- HARD.
        for box in boxes:
            center = box.pos
            sz = np.array([box.w, box.h], dtype=np.float32)
            th = float(box.rad)
            c, s = np.cos(th), np.sin(th)
            R = np.array([[c, -s], [s, c]], dtype=np.float32)
            lb = -0.5 * sz - self.robot_rad
            ub = 0.5 * sz + self.robot_rad
            transformed = (paths[:, 1:, :] - center) @ R
            coll = np.any(np.all((transformed >= lb) & (transformed <= ub), axis=-1), axis=-1)
            mask_static_unsafe |= coll

        # (B) LiDAR occupancy map (static structure) -- HARD.
        if local_map is not None:
            mask_static_unsafe |= self.map_static_mask(
                local_map, paths[:, 1:, :], self.path_yaws(paths, vels))

        mask_safe = ~mask_static_unsafe
        if np.any(mask_safe):
            return paths[mask_safe], vels[mask_safe], 0.0
        return None, None, 0.0

    # --- Scoring with the soft dynamic-CP penalty ---
    def score_paths(self, paths, vels, goal) -> Tuple[int, float]:
        # Goal + control terms from the base class, so --route-on-prior's
        # geodesic cost-to-go applies here too (fixed 2026-11-14;
        # without a route field this is the old Euclidean arithmetic).
        total_cost = self._goal_and_control_cost(paths, vels, goal).astype(np.float64)

        preds = self._soft_predictions
        if preds:
            pred_arr = np.asarray(list(preds.values()), dtype=np.float32)  # (M, T_pred, 2)
            if pred_arr.ndim == 3:
                pred_arr = pred_arr.transpose(1, 0, 2)                     # (T_pred, M, 2)
                P = paths.shape[0]
                T = paths.shape[1] - 1
                T_use = min(T, pred_arr.shape[0])
                safety_pen = np.zeros(P, dtype=np.float64)
                for t in range(T_use):
                    x_t = paths[:, t + 1, :]                               # (P, 2)
                    obs_t = pred_arr[t]                                    # (M, 2)
                    diff = x_t[:, None, :] - obs_t[None, :, :]
                    d_nom = np.min(np.linalg.norm(diff, axis=-1), axis=1)  # (P,)
                    d_lower = d_nom
                    if self.CP:
                        d_lower = np.maximum(d_nom - self.evaluate_U_batch(x_t, t), 0.0)
                    violation = np.maximum(0.0, self._effective_r_safe(t) - d_lower)
                    safety_pen += violation ** 2
                total_cost = total_cost + self.w_safety * safety_pen

        best_idx = int(np.argmin(total_cost))
        return best_idx, float(total_cost[best_idx])


class SoftAFCPFunctionalCPMPC(SoftFunctionalCPMPC, AFCPFunctionalCPMPC):
    """Soft dynamic-CP constraint + paper-style field AFCP online adaptation.

    Cooperative-super multiple inheritance:
      - __init__      : Soft pops w_safety, AFCP pops afcp_*, both forward via
                        super() down to FunctionalCPMPC (no signature clash).
      - filter/score  : Soft wins the MRO -> dynamic constraint is the quadratic
                        penalty, static obstacles stay hard.
      - __call__      : AFCP wins the MRO -> each frame updates the envelope-width
                        rows of U_grid; Soft.score_paths reads them back through
                        evaluate_U_batch, so AFCP's width adaptation flows straight
                        into the soft penalty. No extra wiring needed.

    Use via run_fcp_mpc.py --constraint soft --afcp field.
    """
    pass
