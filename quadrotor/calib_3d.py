#!/usr/bin/env python3
"""Offline calibration of the 3D functional envelope, on seeds disjoint from the evaluation seeds.

  * snapshots: CAL_SEEDS x PER_SEED, STRIDE steps apart, robot hovering (the obstacle motion does not depend on the robot);
  * proper-training seeds: FPCA basis and GMM; calibration seeds (disjoint): the two conformal quantiles, alpha/2 each, with the
    finite-sample rank;
  * projection slack eps = quantile of sup_x [S - Pi S](x), the side an upper bound on S needs.
`fit_step` is also the fit of the 2D envelopes (planar/calib_2d.py).

  python calib_3d.py --n-obs 50 280 [--p 5 --K 5]      ->  results/quadrotor/envelopes/env_N{n}_p{p}_K{K}.pkl  (+ .json: timing, sizes, coverage)
"""
from __future__ import annotations
import os, sys, json, math, time, pickle, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "results", "quadrotor", "envelopes")
CAL_SEEDS = list(range(1000, 1060))      # evaluation seeds are 20..41
N_TRAIN_SEEDS = 36                       # 36 seeds -> basis + GMM, 24 seeds -> conformal quantiles
PER_SEED, STRIDE = 5, 10
GRID, HORIZON, ALPHA = 40, 12, 0.10


def env_path(n_obs: int, p: int, K: int) -> str:
    return os.path.join(OUT_DIR, f"env_N{n_obs}_p{p}_K{K}.pkl")


def collect_seed(job):
    """Residual fields S = D_pred - D_future of one seed: (PER_SEED, HORIZON, nz, ny, nx)."""
    n_obs, seed = job
    from scipy.spatial import cKDTree
    import benchmark as F
    import sim_func_3d as SF
    env = F.build_env(seed, n_obs); obs = env.reset()
    _, _, _, X, Y, Z = SF.build_grid_3d(env.xlim, env.ylim, env.zlim, GRID, GRID, GRID)
    G = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    field = lambda pts: cKDTree(np.asarray(pts)).query(G)[0].reshape(X.shape)          # noqa: E731  (= distance_field_points_3d)
    out, t0 = [], time.perf_counter()
    for k in range((PER_SEED - 1) * STRIDE + 1):
        if k % STRIDE == 0:
            P, Fu = obs["prediction"], obs["future"]; ids = [i for i in P if i in Fu]
            out.append(np.stack([field([P[i][h] for i in ids]) - field([Fu[i][h] for i in ids]) for h in range(HORIZON)]).astype(np.float32))
        obs = env.step(np.asarray(obs["robot_xyz"], np.float32), (0.0, 0.0, 0.0, 0.0))
    env.close()
    return seed, np.stack(out), time.perf_counter() - t0


def _rank_quantile(v, level):
    """Conformal upper quantile: the ceil((n+1) level)-th smallest value (inf if the rank exceeds n)."""
    k = math.ceil((len(v) + 1) * level)
    return float("inf") if k > len(v) else float(np.sort(v)[k - 1])


def fit_step(Y, train, cal, p, K, t_idx, alpha=ALPHA):
    """Split-conformal envelope parameters of one horizon step. Y: (n, D) residual fields."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from cp.functional_cp import CPStepParameters, _log_norm_const
    pca = PCA(n_components=p, svd_solver="randomized", random_state=0).fit(Y[train])
    xi_tr, xi_ca = pca.transform(Y[train]), pca.transform(Y[cal])
    eps = _rank_quantile((Y[cal] - pca.inverse_transform(xi_ca)).max(axis=1), 1.0 - alpha / 2)       # sup_x [S - Pi S]
    gmm = GaussianMixture(n_components=K, covariance_type="full", random_state=0, reg_covar=1e-6).fit(xi_tr)
    score = np.sort(gmm._estimate_weighted_log_prob(xi_ca).max(axis=1))                             # log max_k pi_k N_k
    log_lam = float(score[max(1, math.floor((len(score) + 1) * alpha / 2)) - 1])
    sig = gmm.covariances_ + 1e-8 * np.eye(p)
    radii = [math.sqrt(max(0.0, -2.0 * (log_lam - math.log(max(float(gmm.weights_[k]), 1e-12)) + _log_norm_const(sig[k], p)))) for k in range(K)]
    return CPStepParameters(t_idx=t_idx, phi_basis=pca.components_.astype(np.float32), mean=pca.mean_.astype(np.float32), epsilon=eps,
                            coeff_upper=np.zeros(p, np.float32), p_eff=p, means=gmm.means_.astype(np.float32), sigmas=sig.astype(np.float32),
                            radii=np.asarray(radii, np.float32), weights=gmm.weights_.astype(np.float32), lam=float(math.exp(log_lam)))


def residuals(n_obs: int, workers: int):
    """All calibration snapshots of one density (cached): fields (n, HORIZON, D), seed of each snapshot, summed collection time."""
    path = os.path.join(OUT_DIR, f"residuals_N{n_obs}.npz")
    if os.path.isfile(path):
        z = np.load(path); return z["R"], z["grp"], float(z["collect_s"])
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        res = sorted(pool.imap_unordered(collect_seed, [(n_obs, s) for s in CAL_SEEDS]), key=lambda r: r[0])
    R = np.concatenate([r[1] for r in res]); grp = np.repeat([r[0] for r in res], PER_SEED); sec = float(sum(r[2] for r in res))
    np.savez(path, R=R, grp=grp, collect_s=sec)
    return R, grp, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-obs", dest="n_obs", type=int, nargs="+", default=[50, 280])
    ap.add_argument("--p", type=int, default=5); ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--force", action="store_true", help="refit an existing envelope")
    a = ap.parse_args(); os.makedirs(OUT_DIR, exist_ok=True)
    from cp.functional_cp import PCAGMMResidualCP
    for n in a.n_obs:
        if os.path.isfile(env_path(n, a.p, a.K)) and not a.force:
            print(f"envelope for N_obs = {n} exists: {env_path(n, a.p, a.K)} (--force refits it)", flush=True); continue
        R, grp, collect_s = residuals(n, a.workers)
        seeds = np.random.default_rng(1).permutation(np.unique(grp)); train = np.isin(grp, seeds[:N_TRAIN_SEEDS]); cal = ~train
        t0 = time.perf_counter()
        params = [fit_step(R[:, t].reshape(len(R), -1), train, cal, a.p, a.K, t) for t in range(HORIZON)]
        U = np.stack([PCAGMMResidualCP.support_envelope_flat(q) for q in params]); fit_s = time.perf_counter() - t0
        with open(env_path(n, a.p, a.K), "wb") as f:
            pickle.dump(params, f)
        size_mb = (sum(q.phi_basis.nbytes + q.mean.nbytes + q.means.nbytes + q.sigmas.nbytes + q.radii.nbytes for q in params) + U.astype(np.float32).nbytes) / 1e6
        info = dict(n_obs=n, p=a.p, K=a.K, alpha=ALPHA, n_snapshots=int(len(R)), n_train=int(train.sum()), n_cal=int(cal.sum()),
                    cal_seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]], collect_s=round(collect_s, 1), fit_s=round(fit_s, 1), cache_mb=round(size_mb, 1),
                    eps=[round(q.epsilon, 3) for q in params], U_median=[round(float(np.median(u)), 3) for u in U],
                    cal_coverage=[round(float(np.mean(np.all(R[cal][:, t].reshape(int(cal.sum()), -1) <= U[t][None], axis=1))), 3) for t in range(HORIZON)])
        json.dump(info, open(env_path(n, a.p, a.K).replace(".pkl", ".json"), "w"), indent=1)
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
