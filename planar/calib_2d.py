"""Held-out split-conformal calibration of the 2D envelope: every evaluation window has its own envelope, fitted on the other frames.

  * data: all frames of the scene outside [first - PURGE, last + PURGE] of the evaluated window, on that window's own grid;
  * a frame enters horizon step i only if some agent has both a prediction and a realized position at i (no copy from an earlier step);
  * contiguous blocks of BLOCK frames are assigned at random, 70 % to basis + GMM and 30 % to the two conformal quantiles;
  * fit: quadrotor/calib_3d.fit_step, as in the 3D benchmark (alpha/2 each, finite-sample rank, eps = quantile of sup_x [S - Pi S]).
"""
from __future__ import annotations
import os, sys, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "results", "planar", "envelopes")
PURGE, BLOCK, CAL_FRACTION = 12, 24, 0.30


def window_frames(data, begin, max_steps):
    """Frames the closed loop visits in this window (gap policy "skip"), as in run_fcp_mpc."""
    P, H = data["prediction"], data["history"]; out, t, last = [], int(begin) - 1, max(P)
    while len(out) < int(max_steps) and t < last:
        t += 1
        if t in P and t in H:
            out.append(t)
    return out


def residual_fields(data, frames, Xg, Yg, center, horizon):
    """S = D_pred - D_future on the grid, (n, horizon, D); NaN where a step has no agent with both positions."""
    from scipy.spatial import cKDTree
    G = np.stack([np.ravel(Xg), np.ravel(Yg)], 1); P, F = data["prediction"], data["future"]
    R = np.full((len(frames), horizon, len(G)), np.nan, np.float32)
    for n, t in enumerate(frames):
        pairs = [(np.asarray(P[t][a], float), np.asarray(F[t][a], float)) for a in P[t] if a in F.get(t, {})] if t in P else []
        pairs = [(p, f) for p, f in pairs if p.ndim == 2 and f.ndim == 2 and p.shape[1] == 2 and f.shape[1] == 2]
        for i in range(horizon):
            q = [(p[i], f[i]) for p, f in pairs if i < len(p) and i < len(f)]
            if q:
                a, b = (np.array(z) - np.asarray(center, float) for z in zip(*q))
                R[n, i] = cKDTree(a).query(G)[0] - cKDTree(b).query(G)[0]
    return R


def calibrate(data, dataset, begin, max_steps, Xg, Yg, center, horizon, p, K, alpha):
    """Envelope parameters of one window (cached)."""
    path = os.path.join(CACHE, f"{dataset}_w{int(begin)}_H{horizon}_G{Xg.shape[0]}x{Xg.shape[1]}_a{alpha:.3f}_p{p}_k{K}.pkl")
    if os.path.isfile(path):
        return pickle.load(open(path, "rb"))["params"]
    sys.path.append(os.path.join(ROOT, "quadrotor"))
    from calib_3d import fit_step
    used = window_frames(data, begin, max_steps)
    frames = [t for t in sorted(data["prediction"]) if t < used[0] - PURGE or t > used[-1] + PURGE]
    R = residual_fields(data, frames, Xg, Yg, center, horizon)
    block = np.array([t // BLOCK for t in frames]); ids = np.random.default_rng(0).permutation(np.unique(block))
    in_cal = np.isin(block, ids[:int(round(CAL_FRACTION * len(ids)))])
    params, info = [], []
    for i in range(horizon):
        ok = np.isfinite(R[:, i, 0]); Y = R[ok, i].astype(np.float64); cal = in_cal[ok]
        q = fit_step(Y, ~cal, cal, p, K, i, alpha=alpha)
        assert np.isfinite(q.epsilon), f"{dataset} w{begin} i={i + 1}: only {cal.sum()} calibration fields"
        params.append(q); info.append((int((~cal).sum()), int(cal.sum())))
    os.makedirs(CACHE, exist_ok=True); tmp = f"{path}.{os.getpid()}"
    pickle.dump(dict(params=params, n_train_cal=info, window=(used[0], used[-1])), open(tmp, "wb")); os.replace(tmp, path)
    return params
