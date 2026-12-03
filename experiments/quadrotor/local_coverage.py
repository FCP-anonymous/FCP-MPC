#!/usr/bin/env python3
"""Coverage of the applied-step envelope (i = 1, static) restricted to the grid points the robot can reach in one step.
Robot positions: the paths of the FCP-MPC runs of the results table (run_table.py). The obstacles do not depend on the robot, so they are
replayed with a hovering robot. Control: the path of another seed on the same obstacles (a path not chosen in view of these obstacles).

    python local_coverage.py      # -> results/quadrotor/tables/local_coverage.md  (about 4 min, 2 workers)
"""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, QUAD, RUNS, TABLES
sys.path[:0] = [ROOT, QUAD]
ROWS = {"soft": "fcp-soft", "hard": "fcp-hard"}
RADII = [0.51, 1.0, 2.0]                     # 0.51 m: the grid points within one step of the robot plus the grid resolution


def traj(kind, n, s):
    return np.asarray(pickle.load(open(os.path.join(RUNS, f"{ROWS[kind]}__N{n}__s{s}.pkl"), "rb"))["traj"], np.float64)


def episode(job):
    n, seed = job
    from scipy.spatial import cKDTree
    import benchmark as F
    import sim_func_3d as SF
    from calib_3d import env_path
    from cp.functional_cp import PCAGMMResidualCP
    P = pickle.load(open(env_path(n, F.P_MODES, F.K_MIX), "rb"))
    U = np.asarray(PCAGMMResidualCP.support_envelope_flat(P[0]), np.float64)
    env = F.build_env(seed, n); obs = env.reset()
    _, _, _, X, Y, Z = SF.build_grid_3d(env.xlim, env.ylim, env.zlim, 40, 40, 40)
    G = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float64); tree = cKDTree(G)
    field = lambda pts: cKDTree(np.asarray(pts, np.float64)).query(G)[0]      # noqa: E731
    other = F.SEEDS[(F.SEEDS.index(seed) + 1) % len(F.SEEDS)]
    paths = {(k, own): traj(k, n, seed if own else other) for k in ROWS for own in (True, False)}
    out = {key: [] for key in paths}; full = []; prev = None
    for t in range(250):
        D = field(SF._get_obs_positions_from_history(obs))
        if prev is not None:
            viol = (prev - D) > U                                   # S_{t|t-1}(x) > U_1(x)
            full.append(bool(viol.any()))
            for key, tr in paths.items():
                if t < len(tr):
                    x0, x1 = tr[t - 1], tr[t]
                    row = [bool(viol[tree.query(x1)[1]])] + [bool(viol[tree.query_ball_point(x0, r)].any()) for r in RADII]
                    row.append(len(tree.query_ball_point(x0, RADII[0]))); out[key].append(row)
        P1 = obs["prediction"]; prev = field([P1[i][0] for i in P1])
        obs = env.step(np.asarray(obs["robot_xyz"], np.float32), (0.0, 0.0, 0.0, 0.0))
    env.close()
    return n, seed, full, {f"{k}/{int(own)}": v for (k, own), v in out.items()}


if __name__ == "__main__":
    import multiprocessing as mp
    from benchmark import SEEDS
    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        res = pool.map(episode, [(n, s) for n in (280, 50) for s in SEEDS], chunksize=1)
    L = ["# Field coverage at i = 1 over the grid points reachable in one step", ""]
    for n in (280, 50):
        R = [r for r in res if r[0] == n]
        L += [f"## N_obs = {n}", "", f"Full field, 250 steps with a hovering robot: {1 - np.mean([np.mean(r[2]) for r in R]):.3f}", "",
              "| path | applied point | within 0.51 m (pooled; violated steps / steps) | within 1 m | within 2 m | full field on the same steps |", "|---|---|---|---|---|---|"]
        for kind in ROWS:
            for own in (1, 0):
                A = [np.array(r[3][f"{kind}/{own}"], float) for r in R]; cat = np.concatenate(A); per = np.array([1 - a[:, :4].mean(0) for a in A])
                same = np.mean([1 - np.mean(r[2][:len(a)]) for r, a in zip(R, A)])
                L.append(f"| FCP-MPC ({kind}), {'own seed' if own else 'other seed'} | {per[:, 0].mean():.3f} | {1 - cat[:, 1].mean():.4f} ({int(cat[:, 1].sum())} / {len(cat)}) | "
                         f"{per[:, 2].mean():.3f} | {per[:, 3].mean():.3f} | {same:.3f} |")
        L.append("")
    os.makedirs(TABLES, exist_ok=True); open(os.path.join(TABLES, "local_coverage.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
