#!/usr/bin/env python3
"""Early-to-late transfer of the residual field on ETH-UCY (panel (b) of the residual-field figure), p = 2 FPCA modes, K = 3.

For each scene and horizon step i in {1, 4, 8, 12}, on one 128 x 128 grid for the whole scene:
  * coverage: the envelope is fitted on the early half of the recording (last 12 frames dropped, 24-frame blocks, 70 % basis + GMM /
    30 % quantiles) and tested on every field of the late half (S <= U at every cell);
  * captured variance: share of the late half's variance explained by the two-mode basis of the early half, relative to the late half's
    own two-mode basis; 20 random splits into block halves give the reference without drift.

    python early_late.py   ->  results/planar/tables/early_late.json, early_late.md
"""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, PLANAR, TABLES, SCENES, HORIZON, GRID, P, K, ALPHA, predictions
sys.path[:0] = [ROOT, PLANAR, os.path.join(ROOT, "quadrotor"), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import stability as B                                    # noqa: E402
HS, N_NULL, PURGE, BLOCK, CAL = [0, 3, 7, 11], 20, 12, 24, 0.30


def stream(ds):
    """Residual fields in the order of the recording, (N, 4 horizon steps, GRID^2)."""
    from utils import build_grid
    from sims.sim_func_cp import _infer_world, build_training_residuals_from_file
    d = predictions(ds)
    pts = np.vstack([a for key in ("prediction", "future") for fr in d[key].values() for a in (np.asarray(tr, np.float32) for tr in fr.values())
                     if a.ndim == 2 and a.shape[1] == 2 and a.shape[0] > 0])
    wc, box, _ = _infer_world(pts, margin=2.0); _, _, Xg, Yg = build_grid(float(box), GRID, GRID)
    res = build_training_residuals_from_file(all_data_dict=d, scene_ids=sorted(d["prediction"]), Xg=Xg, Yg=Yg, world_center=wc, time_horizon=HORIZON)
    keep = np.array([np.any(np.abs(r) > 1e-9) for r in res])
    return res[keep][:, HS].astype(np.float32).reshape(-1, len(HS), GRID ** 2)


def envelope(X, mid, i):
    from calib_3d import fit_step
    from cp.functional_cp import PCAGMMResidualCP
    Y = X[:mid - PURGE].astype(np.float64); b = np.arange(len(Y)) // BLOCK
    ids = np.random.default_rng(0).permutation(np.unique(b)); cal = np.isin(b, ids[:int(round(CAL * len(ids)))])
    return PCAGMMResidualCP.support_envelope_flat(fit_step(Y, ~cal, cal, P, K, i, alpha=ALPHA))


def capture(A, Bx, p=P):
    _, PA, _ = B.pca(A, p); mB, _, _ = B.pca(Bx, 1); Bc = Bx.astype(np.float64) - mB
    w = np.clip(np.linalg.eigvalsh(Bc @ Bc.T)[::-1], 0, None)
    return float(np.sum((Bc @ PA.T) ** 2) / np.sum(Bc ** 2) / (w[:p].sum() / w.sum()))


if __name__ == "__main__":
    rng, out = np.random.default_rng(0), {}
    L = ["# Early-to-late transfer on ETH-UCY (p = 2, K = 3)", "", "| scene | i | coverage of the late half | captured variance, early -> late | random halves (mean) |", "|---|---|---|---|---|"]
    for ds in SCENES:
        S = stream(ds); mid = len(S) // 2; out[ds] = {}
        for hi, h in enumerate(HS):
            X = S[:, hi]; U = envelope(X, mid, h); cov = float(np.mean(np.all(X[mid:] <= U[None], axis=1))); cap = capture(X[:mid], X[mid:]); null = []
            for _ in range(N_NULL):
                a = B.block_halves(len(X), BLOCK, rng); null.append(capture(X[a], X[~a]))
            out[ds][f"i{h + 1}"] = dict(coverage=cov, capture=cap, random_mean=float(np.mean(null)), random_q05=float(np.quantile(null, 0.05)))
            L.append(f"| {ds} | {h + 1} | {cov:.3f} | {cap:.3f} | {np.mean(null):.3f} |"); print(L[-1], flush=True)
        del S
    os.makedirs(TABLES, exist_ok=True); json.dump(out, open(os.path.join(TABLES, "early_late.json"), "w"), indent=1)
    open(os.path.join(TABLES, "early_late.md"), "w").write("\n".join(L) + "\n")
