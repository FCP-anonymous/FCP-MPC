#!/usr/bin/env python3
"""Field coverage under a deployment-time density shift (table of the paper).

  * envelope: the N_obs = 50 envelope of the 3D results table (quadrotor/calib_3d.py), never re-fitted;
  * deployment: N_obs = 50, 80, 120, the 17 seeds and the environment of the results table, 250 steps;
  * event at horizon step i: S(x) = D_pred(x) - D(x) <= U_i(x) at every grid cell, D from the realized obstacle positions at t + i
    (the calibration uses the oracle future, which differs from the realized motion); "near-obs." keeps the cells with D(x) <= 1 m;
  * static: eps_i fixed. Adaptive: eps <- eps + gamma (err - alpha), gamma = alpha = 0.1, err = full-field violation, applied once the
    outcome is known (i steps later);
  * open loop: the robot hovers. The obstacle motion does not depend on the robot (--check), so a controller would see the same fields.

    python density_shift.py --check     # hover against random robot motion: obstacle positions and forecasts must be identical
    python density_shift.py             # -> results/quadrotor/tables/table_density_shift.tex, density_shift.md, density_shift.json
"""
import os, sys, copy, json, pickle, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, QUAD, TABLES
sys.path[:0] = [ROOT, QUAD]
DENSITIES, HORIZONS, T = [50, 80, 120], [1, 2, 3, 4, 8, 12], 250
ALPHA = GAMMA = 0.1
NEAR = 1.0


def episode(job):
    """max_x (S - U_i|eps=0) over the field and over the near-obstacle cells, per horizon and step."""
    n, seed, U0 = job
    from scipy.spatial import cKDTree
    import benchmark as F
    import sim_func_3d as SF
    env = F.build_env(seed, n); obs = env.reset()
    _, _, _, X, Y, Z = SF.build_grid_3d(env.xlim, env.ylim, env.zlim, 40, 40, 40)
    G = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    field = lambda pts: cKDTree(np.asarray(pts)).query(G)[0].astype(np.float32)      # noqa: E731
    out = {h: [] for h in HORIZONS}; pending = {}
    for t in range(T + max(HORIZONS)):                       # every horizon gets T forecasts
        D = field(SF._get_obs_positions_from_history(obs)); near = D <= NEAR
        for h, Dp in pending.pop(t, []):
            r = Dp - D - U0[h]; out[h].append((float(r.max()), float(r[near].max())))
        if t < T:
            P = obs["prediction"]
            for h in HORIZONS:
                pending.setdefault(t + h, []).append((h, field([P[i][h - 1] for i in P])))
        obs = env.step(np.asarray(obs["robot_xyz"], np.float32), (0.0, 0.0, 0.0, 0.0))
    env.close()
    return n, seed, {h: out[h] for h in HORIZONS}


def replay(m, m_near, eps0, h, adaptive):
    """Coverage (field, near-obs.) and the eps trace of one episode."""
    eps, err, cov, cov_n, trace = eps0, [], [], [], []
    for t in range(len(m)):
        if adaptive and t >= h:
            eps += GAMMA * (err[t - h] - ALPHA)
        err.append(float(m[t] > eps)); cov.append(m[t] <= eps); cov_n.append(m_near[t] <= eps); trace.append(eps)
    return np.mean(cov), np.mean(cov_n), np.mean(trace), np.min(trace)


def check():
    import benchmark as F
    import sim_func_3d as SF
    rng = np.random.default_rng(0); worst = 0.0
    for n, seed in ((50, 20), (120, 31)):
        runs = []
        for move in (False, True):
            env = F.build_env(seed, n); obs = env.reset(); tr = []
            for _ in range(T):
                tr.append(np.concatenate([SF._get_obs_positions_from_history(obs)] + [np.asarray(obs["prediction"][i]) for i in obs["prediction"]]))
                r = np.asarray(obs["robot_xyz"], np.float32); v = rng.uniform(-1.5, 1.5, 3) if move else np.zeros(3)
                obs = env.step((r + v * env.dt).astype(np.float32), (*map(float, v), 0.0))
            env.close(); runs.append(np.array(tr))
        worst = max(worst, float(np.abs(runs[0] - runs[1]).max())); print(f"N={n} seed={seed}: max difference {np.abs(runs[0] - runs[1]).max():.2e} m")
    print("ok" if worst == 0 else "FAILED: obstacle motion depends on the robot")


def main():
    import multiprocessing as mp
    from benchmark import SEEDS, P_MODES, K_MIX
    from calib_3d import env_path
    from cp.functional_cp import PCAGMMResidualCP
    P = pickle.load(open(env_path(50, P_MODES, K_MIX), "rb")); eps0, U0 = {}, {}
    for h in HORIZONS:
        q = copy.deepcopy(P[h - 1]); eps0[h] = float(q.epsilon); q.epsilon = 0.0
        U0[h] = PCAGMMResidualCP.support_envelope_flat(q)
    with mp.get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        res = pool.map(episode, [(n, s, U0) for n in DENSITIES for s in SEEDS], chunksize=1)
    S = {}
    for n in DENSITIES:
        for h in HORIZONS:
            for mode in ("static", "adaptive"):
                R = np.array([replay(*np.array(o[h]).T, eps0[h], h, mode == "adaptive") for nn, _, o in res if nn == n])
                S[f"{n}/{h}/{mode}"] = dict(field=[R[:, 0].mean(), R[:, 0].std()], near=[R[:, 1].mean(), R[:, 1].std()],
                                            eps_mean=R[:, 2].mean(), eps_min=R[:, 3].min(), n_seeds=len(R))
    os.makedirs(TABLES, exist_ok=True); json.dump(dict(eps0=eps0, seeds=SEEDS, steps=T, summary=S), open(os.path.join(TABLES, "density_shift.json"), "w"), indent=1)
    pm = lambda v, b: (f"\\mathbf{{{v[0]:.3f}}}" if b else f"{v[0]:.3f}") + f"\\pm{v[1]:.3f}"     # noqa: E731
    L = [r"\begin{tabular}{llcc}", r"\hline", r"$N_{\mathrm{obs}}$ & Method & Field cov.\ ($\forall\mathrm{x}$) & Near-obs.\ cov. \\", r"\hline"]
    for n in DENSITIES:
        for mode, lab in (("static", "Static"), ("adaptive", "Adaptive")):
            s = S[f"{n}/1/{mode}"]
            L.append(f"{f'${n}$' if mode == 'static' else ''} & {lab} & ${pm(s['field'], mode == 'adaptive')}$ & ${pm(s['near'], mode == 'adaptive')}$ \\\\")
        L.append(r"\hline")
    open(os.path.join(TABLES, "table_density_shift.tex"), "w").write("\n".join(L + [r"\end{tabular}"]) + "\n")
    c = lambda n, h, mode: f"{S[f'{n}/{h}/{mode}']['field'][0]:.3f}"                # noqa: E731
    md = ["# Field coverage under a density shift", "", "Mean over 17 seeds, 250 steps each; target 0.90.", "",
          "| i | eps_i (m) | static, N = 50 / 80 / 120 | adaptive, N = 50 / 80 / 120 | mean (min) adapted eps at N = 120 (m) |", "|---|---|---|---|---|"]
    for h in HORIZONS:
        a = S[f"120/{h}/adaptive"]
        md.append(f"| {h} | {eps0[h]:.3f} | {' / '.join(c(n, h, 'static') for n in DENSITIES)} | {' / '.join(c(n, h, 'adaptive') for n in DENSITIES)} | {a['eps_mean']:.3f} ({a['eps_min']:.3f}) |")
    open(os.path.join(TABLES, "density_shift.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
