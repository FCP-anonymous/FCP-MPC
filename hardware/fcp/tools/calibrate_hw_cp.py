from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

from fcp.utils import build_grid, distance_field_points
from fcp.cp.functional_cp import (
    CPStepParameters,
    _log_norm_const,
    conformal_lower_quantile,
)


def _load_databuffer(path: str) -> Dict[str, List[Any]]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a dictionary dump.")
    if "predict" not in data or "track" not in data:
        raise ValueError(
            f"{path} is missing 'predict'/'track' entries. "
            "Run run_fcp_mpc.py to record a log first."
        )
    return data


def _extract_predictions(buffer: Dict[str, List[Any]], horizon: int) -> List[Dict[int, np.ndarray]]:
    preds: List[Dict[int, np.ndarray]] = []
    for entry in buffer["predict"]:
        if entry is None:
            preds.append({})
            continue
        pred_dict: Dict[int, np.ndarray] = {}
        for obj_id, traj in entry.items():
            if traj is None:
                continue
            arr = np.asarray(traj, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            if arr.shape[0] < horizon:
                continue
            pred_dict[int(obj_id)] = arr[:horizon, :2].copy()
        preds.append(pred_dict)
    return preds


def _extract_positions(buffer: Dict[str, List[Any]]) -> List[Dict[int, np.ndarray]]:
    frames: List[Dict[int, np.ndarray]] = []
    for entry in buffer["track"]:
        frame_pos: Dict[int, np.ndarray] = {}
        if isinstance(entry, dict):
            trajs = entry.get("trajectories", {})
            if isinstance(trajs, dict):
                for obj_id, traj in trajs.items():
                    arr = np.asarray(traj, dtype=np.float32)
                    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
                        continue
                    frame_pos[int(obj_id)] = arr[-1, :2].copy()
        frames.append(frame_pos)
    return frames


def _extract_object_types(buffer: Dict[str, List[Any]]) -> List[Dict[int, str]]:
    """Per-frame {obj_id: 'static'|'dynamic'} from the tracker output.

    Used to optionally restrict residuals to genuinely dynamic obstacles.  The
    conformal envelope must be fit on dynamic-obstacle prediction error only:
    static structure never moves, so its residual is identically zero and would
    both dilute the envelope and contaminate the low-rank / hot-spot analysis.
    """
    frames: List[Dict[int, str]] = []
    for entry in buffer["track"]:
        frame_types: Dict[int, str] = {}
        if isinstance(entry, dict):
            types = entry.get("object_types", {})
            if isinstance(types, dict):
                for obj_id, t in types.items():
                    frame_types[int(obj_id)] = str(t)
        frames.append(frame_types)
    return frames


def _build_future_sequences(
    preds: List[Dict[int, np.ndarray]],
    positions: List[Dict[int, np.ndarray]],
    horizon: int,
) -> List[Dict[int, np.ndarray]]:
    futures: List[Dict[int, np.ndarray]] = []
    n_frames = len(positions)
    for idx, pred_dict in enumerate(preds):
        future_dict: Dict[int, np.ndarray] = {}
        if not pred_dict:
            futures.append(future_dict)
            continue
        for obj_id in pred_dict.keys():
            seq: List[np.ndarray] = []
            for h in range(1, horizon + 1):
                j = idx + h
                if j >= n_frames:
                    break
                pos = positions[j].get(obj_id)
                if pos is None:
                    break
                seq.append(pos)
            if len(seq) == horizon:
                future_dict[obj_id] = np.stack(seq, axis=0).astype(np.float32)
        futures.append(future_dict)
    return futures


def _gather_dataset_from_logs(
    log_paths: List[str],
    horizon: int,
    keep_types: Optional[set] = None,
    return_source: bool = False,
) -> Dict[str, Dict[int, Dict[int, np.ndarray]]]:
    """Gather (prediction, realized-future) pairs from hardware logs.

    ``return_source`` (2026-11-14): also return ``"source"`` =
    {scenario_idx: (log_index, frame_index)}, for a time-block split of the
    scenarios. Default False = output unchanged.

    Parameters
    ----------
    keep_types : set of str or None
        If given (e.g. ``{"dynamic"}``), only tracked objects whose
        ``object_types`` label is in this set are kept.  ``None`` preserves the
        historical behaviour (no type filtering) so the calibration path is
        unchanged; the analysis tools pass ``{"dynamic"}`` to guarantee a
        dynamic-only residual field.  Note that predictions are already produced
        only for dynamic tracks, so this is primarily a defensive guard against
        a mistracked static object leaking in.
    """
    prediction_store: Dict[int, Dict[int, np.ndarray]] = {}
    future_store: Dict[int, Dict[int, np.ndarray]] = {}
    source_store: Dict[int, Tuple[int, int]] = {}
    scenario_idx = 0

    for log_index, path in enumerate(log_paths):
        buffer = _load_databuffer(path)
        preds = _extract_predictions(buffer, horizon)
        positions = _extract_positions(buffer)
        futures = _build_future_sequences(preds, positions, horizon)
        types_per_frame = _extract_object_types(buffer) if keep_types is not None else None

        for frame_idx, pred_dict in enumerate(preds):
            if not pred_dict:
                continue
            future_dict = futures[frame_idx]
            if not future_dict:
                continue

            frame_types = (
                types_per_frame[frame_idx]
                if types_per_frame is not None and frame_idx < len(types_per_frame)
                else None
            )

            usable_pred: Dict[int, np.ndarray] = {}
            usable_future: Dict[int, np.ndarray] = {}

            for obj_id, traj in pred_dict.items():
                if frame_types is not None and frame_types.get(obj_id) not in keep_types:
                    continue
                fut = future_dict.get(obj_id)
                if fut is None or fut.shape[0] < horizon:
                    continue
                usable_pred[obj_id] = traj.astype(np.float32)
                usable_future[obj_id] = fut.astype(np.float32)

            if not usable_pred:
                continue

            prediction_store[scenario_idx] = usable_pred
            future_store[scenario_idx] = usable_future
            source_store[scenario_idx] = (log_index, frame_idx)
            scenario_idx += 1

    if scenario_idx == 0:
        raise RuntimeError(
            "No usable prediction/future pairs were found. "
            "Ensure the log covers at least `horizon` frames for tracked agents."
        )

    if return_source:
        return {"prediction": prediction_store, "future": future_store,
                "source": source_store}
    return {"prediction": prediction_store, "future": future_store}


def _fit_gmm_robust(
    Xi_train: np.ndarray,
    n_components: int,
    random_state: int,
    cov_jitter: float,
) -> Tuple[GaussianMixture, int, bool]:
    K_init = int(min(n_components, max(1, len(Xi_train))))
    last_err: Optional[Exception] = None

    def _fit_exact(K_val: int, reg: float | None = None) -> GaussianMixture:
        return GaussianMixture(
            n_components=K_val,
            covariance_type="full",
            random_state=random_state,
            reg_covar=reg,
        ).fit(Xi_train)

    if K_init > 0:
        try:
            return _fit_exact(K_init), K_init, False
        except (ValueError, np.linalg.LinAlgError) as err:
            last_err = err

    Xi64 = np.asarray(Xi_train, dtype=np.float64)
    unique_count = int(np.unique(Xi64, axis=0).shape[0])
    K_max = max(1, min(K_init if K_init > 0 else n_components, unique_count))
    reg_candidates = tuple(sorted({cov_jitter, 1e-5, 1e-4, 1e-3}))

    for K_val in range(K_max, 0, -1):
        for reg in reg_candidates:
            try:
                return _fit_exact(K_val, reg), K_val, True
            except (ValueError, np.linalg.LinAlgError) as err:
                last_err = err

    if last_err is None:
        raise RuntimeError("Failed to fit GMM and no error captured.")
    raise last_err


def _recalibrate_coefficients(
    residuals: np.ndarray,
    base_params: List[CPStepParameters],
    *,
    alpha: float,
    test_size: float,
    random_state: int,
    k_mix: int,
    cov_jitter: float,
) -> List[CPStepParameters]:
    if residuals.ndim != 4:
        raise ValueError("Residuals must have shape (N, T, H, W).")
    N, T, H, W = residuals.shape
    D = H * W

    if len(base_params) != T:
        raise ValueError(
            f"Base cp_params length ({len(base_params)}) does not match residual horizon ({T})."
        )

    updated_params: List[CPStepParameters] = []

    for t_idx, param in enumerate(base_params):
        flat = residuals[:, t_idx].reshape(N, D)
        mean_vec = np.asarray(param.mean, dtype=np.float32).reshape(D,)
        phi = np.asarray(param.phi_basis, dtype=np.float32)
        centered = flat - mean_vec[None, :]
        scores = centered @ phi.T  # (N, p_eff)

        if scores.shape[0] < 2:
            raise RuntimeError(
                f"Not enough samples ({scores.shape[0]}) to recalibrate step {t_idx}."
            )

        Xi_train, Xi_cal = train_test_split(
            scores,
            test_size=min(max(test_size, 1e-3), 0.5),
            random_state=random_state,
        )
        if len(Xi_train) == 0 or len(Xi_cal) == 0:
            raise RuntimeError(f"Train/test split failed at t={t_idx}.")

        gmm, K_val, used_fallback = _fit_gmm_robust(
            Xi_train, k_mix, random_state, cov_jitter
        )
        Xi_cal_eval = Xi_cal
        if used_fallback and Xi_cal_eval.dtype != gmm.means_.dtype:
            Xi_cal_eval = Xi_cal_eval.astype(gmm.means_.dtype, copy=False)

        weighted_log_probs = gmm._estimate_weighted_log_prob(Xi_cal_eval)
        max_log_weighted_probs = np.max(weighted_log_probs, axis=1)
        # Keep the union-bound split consistent with functional_cp: epsilon is
        # inherited from the base cache (calibrated at alpha/2 there), so the
        # GMM superlevel set also gets alpha/2, with the conservative
        # finite-sample (-inf augmented) quantile.
        lam = float(np.exp(conformal_lower_quantile(
            max_log_weighted_probs, 0.5 * alpha, what=f"lambda(hw,t={t_idx})"
        )))

        sigmas = gmm.covariances_ + cov_jitter * np.eye(param.p_eff)
        rks = np.zeros(K_val, dtype=np.float32)
        for k in range(K_val):
            pi_k = float(gmm.weights_[k])
            threshold = lam / max(pi_k, 1e-12)
            logZk = _log_norm_const(sigmas[k], param.p_eff)
            val_log = np.log(max(threshold, 1e-300)) + logZk
            rk_sq = max(0.0, -2.0 * val_log)
            rks[k] = float(np.sqrt(rk_sq))

        diag_std = np.sqrt(
            np.clip(np.diagonal(sigmas, axis1=1, axis2=2), 0.0, None)
        )
        coeff_upper = np.max(
            gmm.means_ + rks[:, None] * diag_std,
            axis=0,
        ).astype(np.float32)

        new_param = CPStepParameters(
            t_idx=int(param.t_idx),
            phi_basis=phi.copy(),
            mean=mean_vec.copy(),
            epsilon=float(param.epsilon),
            coeff_upper=coeff_upper,
            p_eff=int(param.p_eff),
        )
        updated_params.append(new_param)

    return updated_params


def _build_cp_grid(params: List[CPStepParameters], grid_shape: Tuple[int, int]) -> np.ndarray:
    H, W = grid_shape
    grids: List[np.ndarray] = []
    for p in params:
        D = int(p.phi_basis.shape[1])
        vec = (
            np.asarray(p.mean, dtype=np.float32).reshape(D,)
            + p.phi_basis.T @ np.asarray(p.coeff_upper, dtype=np.float32).reshape(-1)
            + float(p.epsilon)
        )
        grids.append(vec.reshape(H, W))
    return np.stack(grids, axis=0).astype(np.float32)


def _compute_residuals_from_dataset(
    dataset: Dict[str, Dict[int, Dict[int, np.ndarray]]],
    Xg: np.ndarray,
    Yg: np.ndarray,
    world_center: np.ndarray,
    horizon: int,
) -> np.ndarray:
    pred_dict = dataset["prediction"]
    fut_dict = dataset["future"]
    scene_ids = sorted(pred_dict.keys())

    if len(scene_ids) == 0:
        raise RuntimeError("Dataset contains no prediction entries.")

    Hg, Wg = Xg.shape
    residuals: List[np.ndarray] = []

    for sid in scene_ids:
        if sid not in fut_dict:
            continue
        p_scene = pred_dict[sid]
        f_scene = fut_dict[sid]
        if not p_scene or not f_scene:
            continue

        shared_ids = [pid for pid in p_scene.keys() if pid in f_scene]
        if len(shared_ids) == 0:
            continue

        res_scene = np.zeros((horizon, Hg, Wg), dtype=np.float32)
        last_valid: Optional[int] = None

        for t in range(horizon):
            pred_pts = []
            true_pts = []
            for pid in shared_ids:
                pred_traj = np.asarray(p_scene[pid], dtype=np.float32)
                true_traj = np.asarray(f_scene[pid], dtype=np.float32)
                if (
                    pred_traj.ndim != 2
                    or true_traj.ndim != 2
                    or pred_traj.shape[1] < 2
                    or true_traj.shape[1] < 2
                ):
                    continue
                if t >= pred_traj.shape[0] or t >= true_traj.shape[0]:
                    continue
                pred_pts.append(pred_traj[t, :2])
                true_pts.append(true_traj[t, :2])

            if not pred_pts or not true_pts:
                if last_valid is not None:
                    res_scene[t] = res_scene[last_valid]
                else:
                    res_scene[t] = 0.0
                continue

            pred_arr = np.asarray(pred_pts, dtype=np.float32) - world_center
            true_arr = np.asarray(true_pts, dtype=np.float32) - world_center
            sdf_pred = distance_field_points(pred_arr, Xg, Yg)
            sdf_true = distance_field_points(true_arr, Xg, Yg)
            res_scene[t] = sdf_pred - sdf_true
            last_valid = t

        residuals.append(res_scene)

    if len(residuals) == 0:
        raise RuntimeError("No residuals could be computed from the provided logs.")

    return np.stack(residuals, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recalibrate CP coefficients using hardware logs while keeping ETH bases."
    )
    parser.add_argument(
        "--logs",
        nargs="+",
        required=True,
        help="List of DataBuffer pickles recorded by run_fcp_mpc.py.",
    )
    parser.add_argument(
        "--base-cache",
        required=True,
        help="Path to the baseline cp_cache pickle (e.g., ETH/Zara2).",
    )
    parser.add_argument(
        "--out-cache",
        required=True,
        help="Output path for the recalibrated cache.",
    )
    parser.add_argument("--horizon", type=int, default=17, help="Prediction horizon.")
    parser.add_argument("--grid-box", type=float, required=True, help="Grid side length.")
    parser.add_argument("--grid-H", type=int, default=128)
    parser.add_argument("--grid-W", type=int, default=128)
    parser.add_argument(
        "--world-center-x",
        type=float,
        required=True,
        help="World frame center X (must match controller config).",
    )
    parser.add_argument(
        "--world-center-y",
        type=float,
        required=True,
        help="World frame center Y.",
    )
    parser.add_argument("--alpha", type=float, default=0.1, help="Target miscoverage.")
    parser.add_argument("--test-size", type=float, default=0.3, help="Calibration split.")
    parser.add_argument("--k-mix", type=int, default=7, help="Max GMM components.")
    parser.add_argument("--cov-jitter", type=float, default=1e-6)
    parser.add_argument("--random-state", type=int, default=0)

    args = parser.parse_args()

    base_cache = args.base_cache
    if not os.path.isfile(base_cache):
        raise FileNotFoundError(f"Base cache not found: {base_cache}")

    with open(base_cache, "rb") as f:
        cache_obj = pickle.load(f)
    base_params: List[CPStepParameters] = cache_obj.get("cp_params")
    if not base_params:
        raise RuntimeError(f"{base_cache} does not contain 'cp_params'.")

    dataset = _gather_dataset_from_logs(args.logs, args.horizon)

    _, _, Xg, Yg = build_grid(args.grid_box, args.grid_H, args.grid_W)
    world_center = np.array([args.world_center_x, args.world_center_y], dtype=np.float32)
    residuals = _compute_residuals_from_dataset(
        dataset,
        Xg=Xg,
        Yg=Yg,
        world_center=world_center,
        horizon=args.horizon,
    )

    print(f"Built residual tensor with shape {residuals.shape} from {len(args.logs)} logs.")

    updated_params = _recalibrate_coefficients(
        residuals,
        base_params,
        alpha=args.alpha,
        test_size=args.test_size,
        random_state=args.random_state,
        k_mix=args.k_mix,
        cov_jitter=args.cov_jitter,
    )

    g_upper_grid = _build_cp_grid(updated_params, (args.grid_H, args.grid_W))

    os.makedirs(os.path.dirname(args.out_cache), exist_ok=True)
    with open(args.out_cache, "wb") as f:
        pickle.dump({"cp_params": updated_params, "g_upper_grid": g_upper_grid}, f)

    print(f"Saved recalibrated cache to {args.out_cache}")


if __name__ == "__main__":
    main()
