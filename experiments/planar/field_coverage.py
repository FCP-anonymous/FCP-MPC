#!/usr/bin/env python3
"""Empirical field coverage of the offline envelope on held-out data (appendix table), p = 2, K = 3.

  * test: each recording is cut into five contiguous segments (20 % of the frames each); each is held out in turn, so every frame is
    tested once and no split seed is chosen;
  * fit: as deployed (planar/calib_2d.py), with the held-out segment in the place of the evaluation window: frames outside the segment and
    its 12-frame margins, 24-frame blocks 70/30 (seed 0), quadrotor/calib_3d.fit_step. One 128 x 128 grid per scene (all agents, 2 m margin);
  * event at horizon step i: S(x) <= U_i(x) at every grid cell, over the agents with both a forecast and a realized position at i;
    a frame without such an agent is not a sample. 'All' pools the samples of the five scenes.

    python field_coverage.py   ->  results/planar/tables/table_field_coverage.tex, table_field_coverage_horizon.tex, field_coverage.json
"""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, PLANAR, TABLES, SCENES, HORIZON, GRID, P, K, predictions
ALPHAS, SHOW, FOLDS = [0.05, 0.10, 0.20, 0.30], [1, 4, 8, 12], 5


def scene(ds):
    """{alpha/i: [covered, samples]} of one scene, summed over the five folds."""
    from scipy.spatial import cKDTree
    sys.path[:0] = [ROOT, PLANAR, os.path.join(ROOT, "quadrotor")]
    import calib_2d as C
    from calib_3d import fit_step
    from sims.sim_func_cp import _infer_world
    from utils import build_grid
    from cp.functional_cp import PCAGMMResidualCP as M
    data = predictions(ds); Pr, Fu = data["prediction"], data["future"]
    pts = [np.asarray(tr, np.float32) for key in ("prediction", "future") for fr in data[key].values() for tr in fr.values()]
    c, box, _ = _infer_world(np.vstack([p for p in pts if p.ndim == 2 and p.shape[1] == 2 and len(p)]), margin=2.0)
    _, _, X, Y = build_grid(float(box), GRID, GRID); G = np.stack([X.ravel(), Y.ravel()], 1)
    frames = sorted(Pr); folds = np.array_split(np.array(frames), FOLDS); out = {}
    for i in range(1, HORIZON + 1):
        R, T = [], []
        for t in frames:
            m = [a for a in Pr[t] if a in Fu.get(t, {}) and len(Pr[t][a]) >= i and len(Fu[t][a]) >= i]
            if m:
                p, f = (np.array([np.asarray(Z[t][a], float)[i - 1] for a in m]) - np.asarray(c, float) for Z in (Pr, Fu))
                R.append((cKDTree(p).query(G)[0] - cKDTree(f).query(G)[0]).astype(np.float32)); T.append(t)
        R, T = np.array(R), np.array(T)
        for seg in folds:
            test = (T >= seg[0]) & (T <= seg[-1]); fit = (T < seg[0] - C.PURGE) | (T > seg[-1] + C.PURGE)
            fr = np.array([t for t in frames if t < seg[0] - C.PURGE or t > seg[-1] + C.PURGE])          # blocks from all frames, as in calib_2d
            ids = np.random.default_rng(0).permutation(np.unique(fr // C.BLOCK)); cal = np.isin(T // C.BLOCK, ids[:int(round(C.CAL_FRACTION * len(ids)))])
            A, ca = R[fit].astype(np.float64), cal[fit]
            for a in (ALPHAS if i == 1 else [0.10]):
                q = fit_step(A, ~ca, ca, P, K, i - 1, alpha=a); assert np.isfinite(q.epsilon), (ds, i, a, int(ca.sum()))
                r = out.setdefault(f"{a}/{i}", [0, 0]); r[0] += int((R[test] <= M.support_envelope_flat(q)).all(1).sum()); r[1] += int(test.sum())
    print("done", ds, flush=True)
    return ds, out


if __name__ == "__main__":
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        res = dict(pool.map(scene, SCENES, chunksize=1))
    os.makedirs(TABLES, exist_ok=True); json.dump(res, open(os.path.join(TABLES, "field_coverage.json"), "w"), indent=1)
    pct = lambda c: f"{100 * c[0] / c[1]:.1f}"                                      # noqa: E731
    add = lambda L: [sum(x[0] for x in L), sum(x[1] for x in L)]                    # noqa: E731
    L = [r"\begin{tabular}{lcccc}", r"\hline", r"Scene & \multicolumn{4}{c}{Target field coverage $1-\alpha$} \\", r"\cline{2-5}", r" & $0.95$ & $0.90$ & $0.80$ & $0.70$ \\", r"\hline"]
    L += [rf"\texttt{{{d}}} & " + " & ".join(pct(res[d][f"{a}/1"]) for a in ALPHAS) + r" \\" for d in SCENES]
    L += [r"\hline", r"\textbf{All} & " + " & ".join(pct(add([res[d][f"{a}/1"] for d in SCENES])) for a in ALPHAS) + r" \\", r"\hline", r"\end{tabular}"]
    open(os.path.join(TABLES, "table_field_coverage.tex"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    L = [r"\begin{tabular}{lccccc}", r"\hline", r"Scene & \multicolumn{4}{c}{Horizon index $i$ (target $1-\alpha=0.90$)} & Pooled \\", r"\cline{2-5}",
         r" & $i=1$ & $i=4$ & $i=8$ & $i=12$ & $i\!=\!1..12$ \\", r"\hline"]
    L += [rf"\texttt{{{d}}} & " + " & ".join(pct(res[d][f"0.1/{i}"]) for i in SHOW) + " & " + pct(add([res[d][f"0.1/{i}"] for i in range(1, HORIZON + 1)])) + r" \\" for d in SCENES]
    open(os.path.join(TABLES, "table_field_coverage_horizon.tex"), "w").write("\n".join(L + [r"\hline", r"\end{tabular}"]) + "\n"); print("\n".join(L))
