"""FunctionalCPMPC variant driven by the field-level AFCP (fcp/cp/afcp.py).

Follows the same pattern as fcp_mpc_soft.py: a subclass that does NOT modify
FunctionalCPMPC. The legacy per-coefficient CPOnlineAdapter is disabled and
replaced by FieldAFCP, which adapts one scalar per horizon index using the
paper's field violation event (exists x: S(x) > U(x)) with delayed feedback.

Usage (drop-in for FunctionalCPMPC):

    from fcp.controllers.fcp_mpc_afcp import AFCPFunctionalCPMPC
    ctrl = AFCPFunctionalCPMPC(..., afcp_alpha=0.1, afcp_eta=0.05, afcp_mode='c')

The adapted envelope only changes the cached U_grid rows; all filtering,
scoring, and query-frame logic is inherited unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import time

import numpy as np

from fcp.controllers.fcp_mpc import FunctionalCPMPC
from fcp.cp.afcp import FieldAFCP
from fcp.cp.functional_cp import envelope_width


class AFCPFunctionalCPMPC(FunctionalCPMPC):
    def __init__(
        self,
        *args,
        afcp_alpha: float = 0.1,
        afcp_eta: float = 0.05,
        afcp_mode: str = "c",
        afcp_anchors: int = 1024,
        afcp_warmup: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        # Disable the legacy per-coefficient adapter; FieldAFCP replaces it.
        self._cp_adapter = None

        params = self.get_cp_params()
        self._afcp: Optional[FieldAFCP] = None
        if self.CP:
            self._afcp = FieldAFCP(
                params,
                world_center=self.world_center,
                box=self.box,
                grid_H=self.grid_H,
                grid_W=self.grid_W,
                alpha=float(afcp_alpha),
                eta=float(afcp_eta),
                mode=afcp_mode,
                n_anchors=int(afcp_anchors),
                warmup_frames=self.n_steps if afcp_warmup is None else int(afcp_warmup),
            )

        # Full-grid mean/width per horizon row so a scalar update rebuilds a
        # U_grid row with one saxpy instead of the D x p matvec in the base
        # class. Initial U_grid (c=1 / e=0) equals mean + width, matching the
        # offline envelope already built by set_cp_params.
        H, W = self.grid_H, self.grid_W
        D = H * W
        self._afcp_mean_rows = np.stack([
            np.asarray(p.mean, dtype=np.float32).reshape(D,) for p in params
        ], axis=0)
        # Exact Eq.(19) width per horizon row (surrogate for old caches), so the
        # initial U_grid (c=1) equals the offline envelope and a scalar AFCP
        # update rescales the correct width.
        self._afcp_width_rows = np.stack([
            envelope_width(p).reshape(D) for p in params
        ], axis=0)

    # ------------------------------------------------------------------

    def _apply_afcp_values(self, updated: Dict[int, float]) -> None:
        if not updated or self.U_grid is None or self._afcp is None:
            return
        H, W = self.grid_H, self.grid_W
        for t_idx, value in updated.items():
            row = self._param_row.get(int(t_idx))
            if row is None:
                continue
            mean = self._afcp_mean_rows[row]
            width = self._afcp_width_rows[row]
            if self._afcp.mode == "c":
                vec = mean + np.float32(value) * width
            else:
                vec = mean + width + np.float32(value)
            self.U_grid[row] = vec.reshape(H, W)

    # ------------------------------------------------------------------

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
        obst_pred_traj: Optional[np.ndarray] = None,
        obst_mask: Optional[np.ndarray] = None,
    ):
        afcp_ms = 0.0
        if self.CP and self._afcp is not None:
            t_cp0 = time.perf_counter()
            preds = predictions
            if obst_pred_traj is not None:
                preds = self._normalize_predictions(obst_pred_traj, obst_mask)
            updated = self._afcp.step(observations or {}, preds or {})
            self._apply_afcp_values(updated)
            afcp_ms = (time.perf_counter() - t_cp0) * 1000.0

        # Base class: _cp_adapter is None, so no second adaptation happens.
        act, info = super().__call__(
            pos_x,
            pos_y,
            orientation_z,
            boxes=boxes,
            predictions=predictions,
            goal=goal,
            observations=observations,
            local_map=local_map,
            obst_pred_traj=obst_pred_traj,
            obst_mask=obst_mask,
        )
        # Report the field-AFCP step as the CP-update time (the base class's
        # legacy adapter is disabled here, so its share is ~0).
        timing = info.setdefault("timing", {})
        timing["cp_update_ms"] = timing.get("cp_update_ms", 0.0) + afcp_ms
        return act, info

    # ------------------------------------------------------------------

    def afcp_snapshot(self) -> dict:
        """Current per-horizon values + running violation rates (for logging)."""
        if self._afcp is None:
            return {}
        return {
            "mode": self._afcp.mode,
            "values": self._afcp.current_values(),
            "violation_rate": {
                t: self._afcp.violation_rate(t) for t in self._afcp.idx_map
            },
            "n_feedback_events": len(self._afcp.history),
        }
