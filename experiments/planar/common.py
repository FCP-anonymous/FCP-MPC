"""Shared settings of the 2D (ETH-UCY) experiments: scenes, evaluation windows, controllers, where results go, and how runs are read."""
import os, sys, json, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); PLANAR = os.path.join(ROOT, "planar")
OUT = os.path.join(ROOT, "results", "planar")
RUNS, TRAJ, TIMING, TABLES = (os.path.join(OUT, d) for d in ("runs", "traj", "timing", "tables"))
PY = sys.executable

SCENES = ["eth", "hotel", "univ", "zara1", "zara2"]
SEEDS = range(10)
WINDOWS = {"eth": [732, 339, 653], "hotel": [1001, 1245, 1582], "univ": [40, 140, 240], "zara1": [100, 200, 300], "zara2": [100, 200, 300]}
TASK = {"eth": ((5., 1.), (3., 10.)), "hotel": ((-1.5, 0.), (2., -6.)), "univ": ((3.5, 2.), (11.5, 8.5)),
        "zara1": ((12., 5.), (3., 6.)), "zara2": ((1., 6.), (14., 5.))}                      # (start, goal)
GOALS = {d: TASK[d][1] for d in SCENES}
STEPS = {d: 300 if d == "univ" else 100 for d in SCENES}                                      # step budget of an episode
R_SAFE = 0.4 + 1.0 / np.sqrt(2.0)                                                              # r_robot + r_obs: collision threshold (m)
HORIZON, GRID, P, K, ALPHA = 12, 128, 2, 3, 0.1                                                # envelope: FPCA modes P, GMM components K

BASELINES = ["acp-mpc", "cc", "ecp-mpc"]
FCP = ["fcp-hard-nonadaptive", "fcp-soft-nonadaptive", "fcp-hard-adaptive", "fcp-soft-adaptive"]
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def runner(ds, ctrl, seed, tag="", extra=(), out=RUNS, env=None):
    """One call of planar/runner_2d.py (three evaluation windows) -> out/{ds}_{ctrl}{tag}__s{seed}.json. Finished runs are skipped."""
    if os.path.isfile(os.path.join(out, f"{ds}_{ctrl}{tag}__s{seed}.json")):
        return 0
    r = subprocess.run([PY, "runner_2d.py", "--dataset", ds, "--controller", ctrl, "--seed", str(seed), "--out-suffix", f"{tag}__s{seed}",
                        "--out-dir", out, "--traj-dir", TRAJ, *extra], cwd=PLANAR, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env or ENV)
    if r.returncode:
        print("FAILED", ds, ctrl, tag, seed, r.stderr.decode()[-300:], flush=True)
    return r.returncode


def run_all(jobs, workers=8):
    """jobs: iterable of keyword dicts for runner()."""
    jobs = list(jobs)
    with ThreadPoolExecutor(workers) as ex:
        rc = list(ex.map(lambda j: runner(**j), jobs))
    print(f"{len(jobs)} runs, {sum(map(bool, rc))} failed", flush=True)
    return rc


def load(ds, ctrl, seed, tag="", folder=RUNS):
    return json.load(open(os.path.join(folder, f"{ds}_{ctrl}{tag}__s{seed}.json")))


def first_arrival(ds, ctrl, seed, tag=""):
    """Step of the first arrival within 0.6 m of the goal, per window, from the saved trajectory (step budget if never). The baseline
    simulators keep running after the goal is reached; FCP-MPC's simulator stops there."""
    tr = np.load(os.path.join(TRAJ, f"{ds}_{ctrl}{tag}__s{seed}.npy"), allow_pickle=True); g = np.array(GOALS[ds]); out = []
    for k in range(len(tr)):
        hit = np.flatnonzero(np.linalg.norm(np.asarray(tr[k], float) - g, axis=1) <= 0.6)
        out.append(int(hit[0]) + 1 if hit.size else STEPS[ds])
    return out


def episodes(ds, ctrl, tag="", folder=RUNS):
    """Per run (10 seeds x 3 windows): steps to the first arrival, goal reached, per-step collision indicators up to the arrival."""
    out = []
    for s in SEEDS:
        d = load(ds, ctrl, s, tag, folder); arr = first_arrival(ds, ctrl, s, tag) if ctrl in BASELINES else d["time"]
        for k in range(len(arr)):
            ps = d["per_step"][k]
            col = np.asarray(ps["collisions"], float) if "collisions" in ps else (np.asarray(ps["dmin"], float) < R_SAFE).astype(float)
            out.append(dict(seed=s, window=k, steps=int(arr[k]), reached=bool(arr[k] < STEPS[ds] - 0.5), collisions=col[:arr[k]],
                            infeasible=float(d["infeasible"][k])))
    return out


def window_grid(ds, begin, data):
    """Grid of one evaluation window, as built by the simulator (planar/sims/sim_func_cp.py)."""
    sys.path[:0] = [p for p in (ROOT, PLANAR) if p not in sys.path]
    from sims.sim_func_cp import _collect_points_for_bounds, _infer_world
    from utils import build_grid
    a, g = TASK[ds]
    pts = _collect_points_for_bounds(data["prediction"], data["history"], begin, min(STEPS[ds], 200), HORIZON, np.array([*a, 0.], np.float32), np.array(g, np.float32))
    c, box, _ = _infer_world(pts, margin=2.0); _, _, X, Y = build_grid(float(box), GRID, GRID)
    return X, Y, c


def predictions(ds, predictor="tpp"):
    import pickle
    sub = () if predictor == "tpp" else (predictor,)
    return pickle.load(open(os.path.join(PLANAR, "predictions", *sub, f"{ds}.pkl"), "rb"))
