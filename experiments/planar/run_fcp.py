#!/usr/bin/env python3
"""FCP-MPC on ETH-UCY: the four FCP rows of the 2D results table and of the online-adaptation ablation.

One envelope per evaluation window, fitted offline on the frames of the scene outside that window (planar/calib_2d.py): p = 2 FPCA modes,
K = 3 GMM components, alpha = 0.1. Soft variant: per-step penalty weight with the incursion budget eta_bar = delta = 0.707 m.
10 sampler seeds x 5 scenes x 3 windows.

    python run_fcp.py                 # envelopes + 200 runs                       -> results/planar/runs/{scene}_{controller}__s{seed}.json
    python run_fcp.py --budget-sweep  # soft, eta_bar = 0.5, 1, 1.41, 2 m (trade-off figure)     -> ...__eta{value}__s{seed}.json
    python run_fcp.py --time-cost     # hard, objective = time to reach the goal                 -> ...__time__s{seed}.json
    python run_fcp.py --grid-margin   # constraint evaluated at the nearest grid point with the margin delta_d   -> ...__dd__s{seed}.json
    python run_fcp.py --offline-cost  # wall-clock of the offline stage per window               -> results/planar/offline_cost.json
"""
import os, sys, json, time, itertools, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, PLANAR, OUT, RUNS, SCENES, SEEDS, WINDOWS, STEPS, HORIZON, P, K, ALPHA, FCP, ENV, run_all, window_grid, predictions

BUDGETS = ["0.5", "1.0", "1.41", "2.0"]


def envelope(job):
    """Fit (or load) the envelope of one evaluation window."""
    ds, b = job; sys.path[:0] = [ROOT, PLANAR]
    import calib_2d as C
    data = predictions(ds); X, Y, c = window_grid(ds, b, data)
    C.calibrate(data, ds, b, STEPS[ds], X, Y, c, HORIZON, P, K, ALPHA)
    return job


def envelopes():
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as ex:
        n = len(list(ex.map(envelope, [(d, b) for d in SCENES for b in WINDOWS[d]])))
    print(n, "envelopes ready", flush=True)


def offline_cost():
    """Residual-field construction and envelope fitting of every window, one process; cache size of the fitted parameters and grids."""
    sys.path[:0] = [ROOT, PLANAR, os.path.join(ROOT, "quadrotor")]
    import calib_2d as C
    from calib_3d import fit_step
    from cp.functional_cp import PCAGMMResidualCP
    out = {}
    for ds in SCENES:
        data = predictions(ds)
        for b in WINDOWS[ds]:
            X, Y, c = window_grid(ds, b, data); used = C.window_frames(data, b, STEPS[ds])
            fr = [t for t in sorted(data["prediction"]) if t < used[0] - C.PURGE or t > used[-1] + C.PURGE]
            t0 = time.perf_counter(); R = C.residual_fields(data, fr, X, Y, c, HORIZON); t1 = time.perf_counter()
            bl = np.array([t // C.BLOCK for t in fr]); ids = np.random.default_rng(0).permutation(np.unique(bl))
            ca = np.isin(bl, ids[:int(round(C.CAL_FRACTION * len(ids)))]); ps = []
            for i in range(HORIZON):
                ok = np.isfinite(R[:, i, 0]); ps.append(fit_step(R[ok, i].astype(np.float64), ~ca[ok], ca[ok], P, K, i, alpha=ALPHA))
            U = np.stack([PCAGMMResidualCP.support_envelope_flat(q) for q in ps]); t2 = time.perf_counter()
            mb = (sum(q.phi_basis.nbytes + q.mean.nbytes + q.means.nbytes + q.sigmas.nbytes + q.radii.nbytes for q in ps) + U.astype(np.float32).nbytes) / 1e6
            out[f"{ds}_{b}"] = dict(n_fields=int(len(R)), residual_s=t1 - t0, fit_s=t2 - t1, cache_mb=mb)
            print(ds, b, {k: round(v, 2) for k, v in out[f"{ds}_{b}"].items()}, flush=True); del R
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "offline_cost.json"), "w"), indent=1)


if __name__ == "__main__":
    if "--offline-cost" in sys.argv:
        offline_cost(); sys.exit()
    envelopes(); os.makedirs(RUNS, exist_ok=True)
    if "--budget-sweep" in sys.argv:
        jobs = [dict(ds=d, ctrl="fcp-soft-nonadaptive", seed=s, tag=f"__eta{e}", extra=("--w-delta", e)) for d, e, s in itertools.product(SCENES, BUDGETS, SEEDS)]
    elif "--time-cost" in sys.argv:
        jobs = [dict(ds=d, ctrl="fcp-hard-nonadaptive", seed=s, tag="__time", extra=("--cost", "time")) for d, s in itertools.product(SCENES, SEEDS)]
    elif "--grid-margin" in sys.argv:
        jobs = [dict(ds=d, ctrl=c, seed=s, tag="__dd", env={**ENV, "FCP_GRID_MARGIN": "1"}) for d, c, s in itertools.product(SCENES, FCP, SEEDS)]
    else:
        jobs = [dict(ds=d, ctrl=c, seed=s) for d, c, s in itertools.product(SCENES, FCP, SEEDS)]
    run_all(jobs)
