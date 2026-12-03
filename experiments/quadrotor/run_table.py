#!/usr/bin/env python3
"""3D quadrotor benchmark: the five controllers at N_obs = 50 and 280, 17 seeds (results table and control-time plot of the paper).

Runs are in real time: a plan is applied when its computation ends. A solve started at step k occupies
ceil(mean control time of step k / 0.1 s) planning periods, the control time being that of the sequential pass (--timing). A controller
that always plans within one period runs the standard loop; ECP-MPC, and ACP-MPC at N_obs = 280, keep executing the plan they have while
the next one is computed (quadrotor/sim_ecp_3d_delay.py). One episode per process.

    python ../../quadrotor/calib_3d.py --n-obs 50 280      # offline envelopes of FCP-MPC (once)
    python run_table.py --timing                           # control time: 5 seeds x 45 steps, one process at a time, 1 BLAS thread
    python run_table.py                                    # 170 episodes  -> results/quadrotor/runs/{method}__N{n}__s{seed}.pkl
    python run_table.py --paused --methods ECP-MPC ACP-MPC # same controllers with the simulation waiting for the planner ({method}-paused__...)
Options: --n-obs 10 50 100 150 200 280 (control-time plot, with --timing), --methods, --seeds, --workers.
"""
import os, sys, json, pickle, argparse, time, inspect, subprocess, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, TIMING, TIMING_STEPS, TIMING_SKIP, TIMING_SEEDS, ONE_THREAD, setup, period_profile

METHODS = ["ACP-MPC", "CC-MPC", "ECP-MPC", "FCP-MPC (hard)", "FCP-MPC (soft)"]
SLUG = {"ACP-MPC": "acp", "CC-MPC": "cc", "ECP-MPC": "ecp", "FCP-MPC (hard)": "fcp-hard", "FCP-MPC (soft)": "fcp-soft"}
REAL_TIME = ("ECP-MPC", "ACP-MPC")                 # the controllers whose control time can exceed the planning period


def run_path(label, n, seed, paused=False):
    return os.path.join(RUNS, f"{SLUG[label]}{'-paused' if paused else ''}__N{n}__s{seed}.pkl")


def worker(job):
    label, seed, n, paused = job
    B = setup()
    periods = None if (paused or label not in REAL_TIME) else {label: period_profile(SLUG[label], n)}
    if label == "ACP-MPC":
        import numpy as np
        np.random.seed(seed)                       # the ACP module resamples its score window with the global NumPy generator
    r = B.run_episode(label, seed, n, plan_periods=periods); m = r["metrics"]; r.pop("result")
    r["end"] = "goal" if m["reached_goal"] else ("timeout" if m["steps"] >= 250 else "ground")       # ground: z <= 0.1 m ends the episode
    if label in REAL_TIME:
        import importlib
        r["aci"] = dict(importlib.import_module("controllers.ecp_mpc_3d" if label == "ECP-MPC" else "controllers.acp_3d_mpc").LAST_STATS)
    pickle.dump(r, open(run_path(label, n, seed, paused), "wb"))
    return f"{label:15s} N={n:3d} s{seed} end={r['end']:7s} steps={m['steps']:3d} coll={m['collision_rate']:.3f} infeas={m['infeas_rate']:.3f} ({r['elapsed']:.0f}s)"


def timing_one(label, seed, n):
    """One episode of exactly TIMING_STEPS control steps (no goal stop, no floor stop) with the standard loop, alone on the machine."""
    import numpy as np
    B = setup(); run_fn, extras = B.methods(n)[label]
    exp = {**B.EXP_BASE, **extras, "max_steps": TIMING_STEPS, "break_on_collision": False, "goal_finish_dist": -1.0}
    exp = {k: v for k, v in exp.items() if k in set(inspect.signature(run_fn).parameters)}
    ms = list(run_fn(B.build_env(seed, n, **B.EPISODE_ENV), **exp).get("ctrl_times_ms", []))
    json.dump({"label": label, "n_obs": n, "seed": seed, "ctrl_ms": ms, "steady_mean_ms": float(np.mean(ms[TIMING_SKIP:]))},
              open(os.path.join(TIMING, f"{SLUG[label]}__N{n}__s{seed}.json"), "w"))


if __name__ == "__main__":
    from common import ROOT
    sys.path.insert(0, os.path.join(ROOT, "quadrotor"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS); ap.add_argument("--n-obs", dest="n_obs", type=int, nargs="+", default=[280, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=None); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timing", action="store_true"); ap.add_argument("--paused", action="store_true")
    ap.add_argument("--one", nargs=3, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    for d in (RUNS, TIMING):
        os.makedirs(d, exist_ok=True)
    if a.one:
        timing_one(a.one[0], int(a.one[1]), int(a.one[2])); sys.exit()
    if a.timing:
        for n in a.n_obs:
            for label in a.methods:
                for s in TIMING_SEEDS:
                    f = os.path.join(TIMING, f"{SLUG[label]}__N{n}__s{s}.json")
                    if os.path.isfile(f):
                        continue
                    t0 = time.time()
                    subprocess.run([sys.executable, os.path.abspath(__file__), "--one", label, str(s), str(n)], env={**os.environ, **ONE_THREAD},
                                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    print(f"[timing] {label} N={n} s{s} mean={json.load(open(f))['steady_mean_ms']:.1f} ms ({time.time() - t0:.0f}s)", flush=True)
        sys.exit()
    from benchmark import SEEDS
    jobs = [(lab, s, n, a.paused) for n in a.n_obs for lab in sorted(a.methods, key=lambda m: m != "ECP-MPC") for s in (a.seeds or SEEDS)
            if not os.path.isfile(run_path(lab, n, s, a.paused))]
    print(len(jobs), "episodes", flush=True)
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for i, line in enumerate(pool.imap_unordered(worker, jobs), 1):
            print(f"[{i}/{len(jobs)}] {line}", flush=True)
