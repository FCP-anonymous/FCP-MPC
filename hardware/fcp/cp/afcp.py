"""Field-level AFCP: adaptive conformal update on the functional envelope.

This module is a *separate* implementation of the paper's online adaptation
(Eq. 28-30 c-adaptation / Eq. 32 epsilon-adaptation); the legacy
``CPOnlineAdapter`` in ``fcp/controllers/fcp_mpc.py`` is left untouched.
Key differences from the legacy adapter:

1. The error indicator is the paper's FIELD violation event
       err_{t,i} = 1{ exists x in Xbar : S_{t|t-i}(x) > U_i(x; theta_{t-i,i}) }
   evaluated on a fixed anchor subset of the grid -- NOT a per-coefficient
   magnitude test.
2. Delayed feedback is handled explicitly: the envelope parameter value that
   was ACTIVE when the prediction was issued (frame t-i) is stored with the
   pending prediction and the violation is judged against that value, matching
   the c_{t+i|t} bookkeeping in the paper.
3. One scalar parameter per horizon index i is adapted:
       value_i <- clip(value_i + eta * (err - alpha), lo, hi)
   * mode='c'       : U_i(x; c) = Sbar_i(x) + c * W_i(x), c init 1, clip c >= 0
                      (W_i(x) = phi_i(x)^T coeff_upper_i + eps_i is the offline
                      envelope width around the FPCA mean field Sbar_i).
   * mode='epsilon' : U_i(x; e) = U_i^offline(x) + e, e init 0 (additive slack).

Both modes recover the offline envelope in their initial state. The long-run
violation frequency converges to alpha by the standard ACP argument; the exact
correspondence to Eq. 30 vs Eq. 32 should be cross-checked against the paper.

NOTE: residual fields are evaluated in the fixed calibration world frame
(``world_center``), consistent with the offline cache; see run_fcp_mpc.py for
the query-frame recentring caveat when the robot leaves the calibrated area.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fcp.cp.functional_cp import CPStepParameters, envelope_width

# Points with coordinates beyond this magnitude are visibility-mask sentinels
# (see FunctionalCPMPC._normalize_predictions, which uses 1e9) and must not
# enter the residual field.
_SENTINEL_COORD = 1.0e6


@dataclass
class AFCPRecord:
    """One matured feedback event, for post-run coverage/adaptation plots."""
    frame: int
    t_idx: int
    err: int            # 1 iff exists x: S(x) > U(x; value_used)
    value_used: float   # envelope parameter active when the prediction was issued
    value_new: float    # envelope parameter after the update
    worst_gap: float    # max_x (S(x) - U(x)); > 0 means violated


class FieldAFCP:
    """Per-horizon scalar adaptation of the cached functional envelope."""

    def __init__(
        self,
        cp_params: List[CPStepParameters],
        *,
        world_center: np.ndarray,
        box: float,
        grid_H: int,
        grid_W: int,
        alpha: float = 0.1,
        eta: float = 0.05,
        mode: str = "c",
        n_anchors: int = 1024,
        warmup_frames: int = 0,
        value_limits: Optional[Tuple[float, float]] = None,
    ):
        if not cp_params:
            raise ValueError("FieldAFCP requires non-empty cp_params.")
        if mode not in ("c", "epsilon"):
            raise ValueError(f"Unknown AFCP mode: {mode!r} (use 'c' or 'epsilon').")

        params = sorted(cp_params, key=lambda p: int(p.t_idx))
        self.idx_map = {int(p.t_idx): i for i, p in enumerate(params)}
        self.horizon = len(params)
        self.world_center = np.asarray(world_center, dtype=np.float32).reshape(2,)
        self.box = float(box)
        self.grid_H, self.grid_W = int(grid_H), int(grid_W)

        self.alpha = float(alpha)
        self.eta = float(eta)
        self.mode = mode
        self.warmup_frames = max(0, int(warmup_frames))
        if value_limits is None:
            value_limits = (0.0, 10.0) if mode == "c" else (-5.0, 5.0)
        self.value_limits = (float(value_limits[0]), float(value_limits[1]))

        init = 1.0 if mode == "c" else 0.0
        self.values = np.full(self.horizon, init, dtype=np.float64)

        # --- fixed anchor subset of the calibration grid (strided) ---
        stride = max(1, int(round(math.sqrt(
            (self.grid_H * self.grid_W) / float(max(1, n_anchors))
        ))))
        ii = np.arange(0, self.grid_H, stride)
        jj = np.arange(0, self.grid_W, stride)
        anchor_idx = (ii[:, None] * self.grid_W + jj[None, :]).reshape(-1).astype(np.int64)
        xs = np.linspace(-self.box / 2.0, self.box / 2.0, self.grid_W, dtype=np.float32)
        ys = np.linspace(-self.box / 2.0, self.box / 2.0, self.grid_H, dtype=np.float32)
        Xg, Yg = np.meshgrid(xs, ys)
        self.anchor_x = Xg.reshape(-1)[anchor_idx]
        self.anchor_y = Yg.reshape(-1)[anchor_idx]
        self.n_anchors = int(anchor_idx.size)

        # Envelope restricted to the anchors: mean field and offline width.
        self._mean_anchor: List[np.ndarray] = []
        self._width_anchor: List[np.ndarray] = []
        for p in params:
            mean = np.asarray(p.mean, dtype=np.float32).reshape(-1)[anchor_idx]
            # Exact Eq.(19) width at the anchors when the GMM params are cached,
            # else the box-corner surrogate -- so at c=1 the AFCP envelope
            # matches the controller's precomputed U_grid.
            phi_anchor = np.asarray(p.phi_basis, dtype=np.float32)[:, anchor_idx]
            width = envelope_width(p, phi_anchor)
            self._mean_anchor.append(mean)
            self._width_anchor.append(width)

        # pending[target_frame][t_idx] = (list of predicted points, value_used)
        self._pending: Dict[int, Dict[int, Tuple[List[np.ndarray], float]]] = (
            defaultdict(dict)
        )
        self._frame = 0
        self.history: List[AFCPRecord] = []

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def step(
        self,
        observations: Optional[Dict[Any, np.ndarray]],
        predictions: Optional[Dict[Any, np.ndarray]],
    ) -> Dict[int, float]:
        """Advance one control frame; returns {t_idx: new_value} for changed rows."""
        self._frame += 1
        self._register(self._frame, predictions)

        actual = self._extract_actual(observations)
        matured = self._pending.pop(self._frame, None)
        updated: Dict[int, float] = {}

        if matured and actual is not None and actual.shape[0] > 0:
            for t_idx, (pred_pts, value_used) in matured.items():
                if not pred_pts:
                    continue
                pred_arr = np.asarray(pred_pts, dtype=np.float32)
                S = self._field_at_anchors(pred_arr) - self._field_at_anchors(actual)
                U = self.envelope_at_anchors(t_idx, value_used)
                gap = float(np.max(S - U))
                err = 1 if gap > 0.0 else 0

                row = self.idx_map[int(t_idx)]
                old = float(self.values[row])
                new = old
                if self._frame > self.warmup_frames:
                    new = float(np.clip(
                        old + self.eta * (err - self.alpha),
                        self.value_limits[0], self.value_limits[1],
                    ))
                    if new != old:
                        self.values[row] = new
                        updated[int(t_idx)] = new
                self.history.append(AFCPRecord(
                    frame=self._frame, t_idx=int(t_idx), err=err,
                    value_used=float(value_used), value_new=new, worst_gap=gap,
                ))

        self._cleanup()
        return updated

    def envelope_at_anchors(self, t_idx: int, value: Optional[float] = None) -> np.ndarray:
        """U_i at the anchor points for the given (or current) parameter value."""
        row = self.idx_map[int(t_idx)]
        if value is None:
            value = float(self.values[row])
        if self.mode == "c":
            return self._mean_anchor[row] + value * self._width_anchor[row]
        return self._mean_anchor[row] + self._width_anchor[row] + value

    def current_values(self) -> Dict[int, float]:
        return {t_idx: float(self.values[row]) for t_idx, row in self.idx_map.items()}

    def violation_rate(self, t_idx: Optional[int] = None) -> float:
        recs = [r for r in self.history if t_idx is None or r.t_idx == int(t_idx)]
        if not recs:
            return float("nan")
        return float(np.mean([r.err for r in recs]))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _register(self, frame_idx: int, predictions: Optional[Dict[Any, np.ndarray]]) -> None:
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
                pt = arr[step_idx, :2]
                if not np.all(np.isfinite(pt)) or np.any(np.abs(pt) > _SENTINEL_COORD):
                    continue  # visibility-mask sentinel; not a real prediction
                target = frame_idx + step_idx + 1
                slot = self._pending[target].get(step_idx)
                if slot is None:
                    row = self.idx_map.get(int(step_idx))
                    if row is None:
                        continue
                    slot = ([], float(self.values[row]))
                    self._pending[target][step_idx] = slot
                slot[0].append(pt.copy())

    def _extract_actual(self, observations: Optional[Dict[Any, np.ndarray]]) -> Optional[np.ndarray]:
        if not observations:
            return None
        pts = []
        for traj in observations.values():
            if traj is None or len(traj) == 0:
                continue
            arr = np.asarray(traj, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                pt = arr[-1, :2]
                if np.all(np.isfinite(pt)) and not np.any(np.abs(pt) > _SENTINEL_COORD):
                    pts.append(pt)
        if not pts:
            return None
        return np.asarray(pts, dtype=np.float32)

    def _field_at_anchors(self, pts_world: np.ndarray) -> np.ndarray:
        """Min-distance field to the given points, evaluated at the anchors."""
        rel = np.asarray(pts_world, dtype=np.float32)[:, :2] - self.world_center[None, :]
        d2_min = np.full((self.n_anchors,), np.inf, dtype=np.float32)
        for px, py in rel:
            d2 = (self.anchor_x - px) ** 2 + (self.anchor_y - py) ** 2
            np.minimum(d2_min, d2, out=d2_min)
        return np.sqrt(d2_min).astype(np.float32)

    def _cleanup(self) -> None:
        stale = [k for k in self._pending if k + self.horizon < self._frame]
        for k in stale:
            self._pending.pop(k, None)
