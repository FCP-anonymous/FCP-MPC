#!/usr/bin/env python3
"""FCP-MPC in the 3D benchmark with the projection slack updated online: eps_i <- eps_i + gamma (err_i - alpha), gamma = alpha = 0.1,
where err_i is the full-field violation of the i-step envelope issued i steps earlier. The envelope grid is set to U0 + eps before each
plan; seeds, planner, penalty rule and loop are those of the results table (run_table.py).

    python slack_update.py             # 34 episodes at N_obs = 280 (soft, hard), 3 processes  -> results/quadrotor/runs/{method}-slack__N280__s{seed}.pkl
    python slack_update.py --summary   # coverage per horizon step, closed-loop results, change of the slack  -> results/quadrotor/tables/slack_update.md
    python slack_update.py --timing    # control time with the update inside the timed controller call, measured as the control times of
                                       # the table (5 seeds x 45 steps, sequential, 1 BLAS thread); distance fields on one thread or all cores
The episodes run the standard loop (the simulation waits for the planner), so the time of the update is not scheduled in them.
"""
import os, sys, json, time, glob, pickle, inspect, subprocess, multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, TIMING, TABLES, TIMING_STEPS, TIMING_SKIP, TIMING_SEEDS, ONE_THREAD, setup

ALPHA = GAMMA = 0.1
ROWS = {"FCP-MPC (soft)": "fcp-soft", "FCP-MPC (hard)": "fcp-hard"}
N_OBS = 280


def with_update(log, workers=1):
    """Wrap the controller call: update the slacks from the fields that have matured, store the fields just forecast, then plan."""
    from scipy.spatial import cKDTree
    import controllers.func_3d_mpc as M
    orig = M.FunctionalCPMPC3D.__call__

    def call(self, **kw):
        t0 = time.perf_counter(); st = self.__dict__.get("_slack"); H = self.U_grid.shape[0]
        if st is None:
            G = np.stack([self.Xg.ravel(), self.Yg.ravel(), self.Zg.ravel()], 1)
            eps0 = np.array([float(self.params[t].epsilon) for t in sorted(self.params)], np.float64)
            st = self._slack = dict(G=G, eps0=eps0, U0=self.U_grid.reshape(H, -1).astype(np.float64) - eps0[:, None], eps=eps0.copy(), pend={}, used={}, k=0,
                                    shape=self.U_grid.shape)
            log.update(eps0=eps0, eps=[], err=[], err_static=[], update_ms=[])
        k = st["k"]; field = lambda pts: cKDTree(np.asarray(pts, np.float64)).query(st["G"], workers=workers)[0]      # noqa: E731
        D = field(kw["observed_xyz"]); err = np.full(H, np.nan); errs = np.full(H, np.nan)
        for h in range(1, H + 1):
            if (k - h) in st["pend"]:
                m = float(np.max(st["pend"][k - h][h - 1] - D - st["U0"][h - 1]))
                err[h - 1] = float(m > st["used"][k - h][h - 1]); errs[h - 1] = float(m > st["eps0"][h - 1])
                st["eps"][h - 1] += GAMMA * (err[h - 1] - ALPHA)
        P, mask = kw["pred_xyz"], kw["pred_mask"]
        st["pend"][k] = [field(P[h][mask[h]]) for h in range(H)]; st["used"][k] = st["eps"].copy(); st["pend"].pop(k - H, None)
        self.U_grid = (st["U0"] + st["eps"][:, None]).reshape(st["shape"]).astype(np.float32)
        log["eps"].append(st["eps"].copy()); log["err"].append(err); log["err_static"].append(errs)
        st["k"] = k + 1; log["update_ms"].append((time.perf_counter() - t0) * 1e3)
        return orig(self, **kw)

    M.FunctionalCPMPC3D.__call__ = call


def worker(job):
    label, seed = job; B = setup(); log = {}; with_update(log)
    r = B.run_episode(label, seed, N_OBS); r.pop("result"); r["slack"] = {k: np.asarray(v) for k, v in log.items()}
    pickle.dump(r, open(os.path.join(RUNS, f"{ROWS[label]}-slack__N{N_OBS}__s{seed}.pkl"), "wb")); m = r["metrics"]
    return f"{label} s{seed} steps={m['steps']} coll={m['collision_rate']:.3f} reached={m['reached_goal']} ({r['elapsed']:.0f}s)"


def timing_one(label, seed, workers):
    B = setup(); log = {}
    if workers != 0:                               # 0: no update (reference, reproduces the control time of the table)
        with_update(log, workers)
    run_fn, extras = B.methods(N_OBS)[label]
    exp = {**B.EXP_BASE, **extras, "max_steps": TIMING_STEPS, "break_on_collision": False, "goal_finish_dist": -1.0}
    exp = {k: v for k, v in exp.items() if k in set(inspect.signature(run_fn).parameters)}
    ms = list(run_fn(B.build_env(seed, N_OBS, **B.EPISODE_ENV), **exp).get("ctrl_times_ms", []))
    json.dump({"ctrl_ms": ms, "update_ms": list(log.get("update_ms", []))}, open(os.path.join(TIMING, f"{ROWS[label]}-slack-w{workers}__N{N_OBS}__s{seed}.json"), "w"))


def timing():
    L = ["# Control time with the slack update included (ms)", "", f"N_obs = {N_OBS}, {len(TIMING_SEEDS)} seeds x {TIMING_STEPS} steps, sequential; steady mean over steps {TIMING_SKIP}-{TIMING_STEPS - 1}.", "",
         "| row | distance fields on | update | update + planning, steady mean | 95th percentile / max over all steps | steps above the 100 ms period |", "|---|---|---|---|---|---|"]
    for label in ROWS:
        for w, name in ((0, "(no update)"), (1, "one thread"), (-1, "all cores")):
            for s in TIMING_SEEDS:
                if not os.path.isfile(os.path.join(TIMING, f"{ROWS[label]}-slack-w{w}__N{N_OBS}__s{s}.json")):
                    subprocess.run([sys.executable, os.path.abspath(__file__), "--one", label, str(s), str(w)], env={**os.environ, **ONE_THREAD}, check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            D = [json.load(open(os.path.join(TIMING, f"{ROWS[label]}-slack-w{w}__N{N_OBS}__s{s}.json"))) for s in TIMING_SEEDS]
            C = np.array([d["ctrl_ms"] for d in D]); U = np.array([d["update_ms"] or [0.0] * TIMING_STEPS for d in D])
            L.append(f"| {label} | {name} | {U[:, TIMING_SKIP:].mean():.0f} | {C[:, TIMING_SKIP:].mean():.0f} | {np.percentile(C, 95):.0f} / {C.max():.0f} | {100 * np.mean(C > 100):.1f} % |")
            print(L[-1], flush=True)
    os.makedirs(TABLES, exist_ok=True); open(os.path.join(TABLES, "slack_update_time.md"), "w").write("\n".join(L) + "\n")


def summary():
    setup()
    from benchmark import SEEDS                    # noqa: E402 (path set by setup())
    load = lambda slug, tag: [pickle.load(open(os.path.join(RUNS, f"{slug}{tag}__N{N_OBS}__s{s}.pkl"), "rb")) for s in SEEDS]      # noqa: E731
    L = ["# FCP-MPC with the projection slack updated online", "", f"N_obs = {N_OBS}, 17 seeds; steps over the runs that reach the goal.", "",
         "| row | collision | infeasible | steps | reached | field coverage in the episodes, i = 1, 2, 3, 6, 12 | static slack on the same steps | slack eps_1 (m) |", "|---|---|---|---|---|---|---|---|"]
    for label, slug in ROWS.items():
        for tag, name in (("", "static slack (table)"), ("-slack", "online update")):
            R = load(slug, tag); m = [r["metrics"] for r in R]; st = [x["steps"] for x in m if x["reached_goal"]]
            cov = covs = eps = "--"
            if tag:
                S = [r["slack"] for r in R]; idx = [0, 1, 2, 5, 11]
                cov = " / ".join(f"{v:.3f}" for v in np.mean([1 - np.nanmean(s["err"], 0) for s in S], 0)[idx])
                covs = " / ".join(f"{v:.3f}" for v in np.mean([1 - np.nanmean(s["err_static"], 0) for s in S], 0)[idx])
                eps = f"{S[0]['eps0'][0]:.3f} -> {np.mean([s['eps'].mean(0)[0] for s in S]):.3f}"
            L.append(f"| {label}, {name} | {np.mean([x['collision_rate'] for x in m]):.3f} ± {np.std([x['collision_rate'] for x in m]):.3f} | {np.mean([x['infeas_rate'] for x in m]):.3f} | "
                     f"{np.mean(st):.1f} ± {np.std(st):.1f} | {100 * np.mean([x['reached_goal'] for x in m]):.0f}% | {cov} | {covs} | {eps} |")
    os.makedirs(TABLES, exist_ok=True); open(os.path.join(TABLES, "slack_update.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    for d in (RUNS, TIMING):
        os.makedirs(d, exist_ok=True)
    if "--one" in sys.argv:
        i = sys.argv.index("--one"); timing_one(sys.argv[i + 1], int(sys.argv[i + 2]), int(sys.argv[i + 3]))
    elif "--timing" in sys.argv:
        timing()
    elif "--summary" in sys.argv:
        summary()
    else:
        from common import ROOT
        sys.path.insert(0, os.path.join(ROOT, "quadrotor"))
        from benchmark import SEEDS
        jobs = [(lab, s) for lab in ROWS for s in SEEDS if not os.path.isfile(os.path.join(RUNS, f"{ROWS[lab]}-slack__N{N_OBS}__s{s}.pkl"))]
        with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as pool:
            for i, line in enumerate(pool.imap_unordered(worker, jobs), 1):
                print(f"[{i}/{len(jobs)}] {line}", flush=True)
        summary()
