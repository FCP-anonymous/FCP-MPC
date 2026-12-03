"""Shared paths and helpers of the 3D (quadrotor) experiments."""
import os, sys, glob, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); QUAD = os.path.join(ROOT, "quadrotor")
OUT = os.path.join(ROOT, "results", "quadrotor")
RUNS, TIMING, TABLES = (os.path.join(OUT, d) for d in ("runs", "timing", "tables"))
TIMING_STEPS, TIMING_SKIP, TIMING_SEEDS = 45, 30, [20, 21, 22, 23, 24]
ONE_THREAD = {v: "1" for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}


def setup():
    """Make the benchmark importable; the simulators expect the quadrotor folder as working directory."""
    os.chdir(QUAD)
    for p in (ROOT, QUAD):
        if p not in sys.path:
            sys.path.insert(0, p)
    import benchmark
    return benchmark


def timing_files(slug, n_obs):
    return sorted(glob.glob(os.path.join(TIMING, f"{slug}__N{n_obs}__s*.json")))


def control_time(slug, n_obs):
    """Mean control time (ms) over the steady steps of the sequential pass; None if the pass was not run."""
    fs = timing_files(slug, n_obs)
    return float(np.mean([json.load(open(f))["steady_mean_ms"] for f in fs])) if fs else None


def period_profile(slug, n_obs, dt=0.1):
    """Planning periods of the solve started at step k: ceil(mean control time of step k in the timing pass / dt) for the steps of the
    pass; the last entry (from the steady mean, the value in the table) holds for all later steps."""
    fs = timing_files(slug, n_obs)
    if not fs:
        raise FileNotFoundError(f"no control-time pass for {slug} at N_obs = {n_obs}: run `python run_table.py --timing` first")
    M = np.array([json.load(open(f))["ctrl_ms"] for f in fs]).mean(0)
    return [max(1, math.ceil(m / (1000.0 * dt))) for m in list(M) + [float(M[TIMING_SKIP:].mean())]]
