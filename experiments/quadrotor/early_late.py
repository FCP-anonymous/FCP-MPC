#!/usr/bin/env python3
"""Early-to-late stability of the residual field in the 3D benchmark, and what more random obstacle motion does to it.

Stream: one rollout of 600 steps (dt = 0.1 s), obstacles moving under the benchmark's motion model, robot hovering. Two residual targets
per step, S = D_pred - D_target on the 40^3 grid at horizon steps i in {1, 4, 8, 12}:
  oracle    the oracle future the envelope is calibrated on (constant velocity + oracle-future noise + wall reflection)
  realized  the positions the obstacles actually reach (mode switches, process noise)
The basis and envelope (p = 5, K = 5, alpha = 0.1) are fitted on the early half and tested on the late half; random block halves give the
reference without drift. The obstacle process noise (0.22) and the oracle-future noise (0.20) are scaled by s in {0.5, 1, 2, 4}; for
s != 1 the envelope fitted at s = 1 is also applied to the late half at level s (a change of law between calibration and deployment).
Coverage is reported with the slack as fitted by cp/functional_cp.py and with the slack calibrated on the positive projection residual
("eps+", the side an upper bound needs, as in quadrotor/calib_3d.py).

    python early_late.py     # each (N_obs, s) in its own process  -> results/quadrotor/tables/early_late_3d/
"""
from __future__ import annotations
import os, sys, json, time, pickle, argparse, subprocess
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(SRC)); QUAD = os.path.join(ROOT, "quadrotor")
HERE = os.path.join(ROOT, "results", "quadrotor", "tables", "early_late_3d"); os.makedirs(HERE, exist_ok=True)      # outputs
sys.path.insert(0, os.path.dirname(SRC))
import stability as M2                                     # pca, compare, block_halves, KEYS

HS, P_BASE, K_MIX, ALPHA, TEST_SIZE = [0, 3, 7, 11], 5, 5, 0.10, 0.30
T_STREAM, SEED, BLOCK, N_NULL = 600, 20, 24, 10
NOISE_SCALES = [0.5, 1.0, 2.0, 4.0]
LEVELS = [(280, 1.0)] + [(280, s) for s in NOISE_SCALES if s != 1.0] + [(50, 1.0)]   # s = 1 first: it writes the reference
TARGETS = ["oracle", "realized"]
PY = sys.executable


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


class Envelope:                      # U(x; c) = mean + max_k{lin_k + c r_k B_k} + eps, closed-form a_t (coverage_stream convention)
    def __init__(self, p):
        phi = np.asarray(p.phi_basis, np.float64)
        self.mean, self.eps = np.asarray(p.mean, np.float64).reshape(-1), float(p.epsilon)
        means, sig = np.asarray(p.means, np.float64), np.asarray(p.sigmas, np.float64)
        self.lin = means @ phi
        Mq = np.einsum("kpq,qd->kpd", sig, phi)
        self.rB = np.asarray(p.radii, np.float64)[:, None] * np.sqrt(np.clip(np.einsum("pd,kpd->kd", phi, Mq), 0, None))

    def a_min(self, S):
        s = S.reshape(-1) - self.mean - self.eps - self.lin
        with np.errstate(divide="ignore", invalid="ignore"):
            c_k = np.where(s <= 0, 0.0, np.where(self.rB > 0, s / self.rB, np.inf))
        return float(np.max(np.min(c_k, axis=0)))


def coverage(params, X, eps=None):
    """Share of fields S in X with S <= U everywhere. eps overrides the fitted slack (cp/functional_cp.py calibrates epsilon on the
    quantile of sup_x [projection - S]_+, i.e. on the NEGATIVE projection residual; eps_up_of gives the slack calibrated on
    sup_x [S - projection]_+, the side the upper envelope has to cover)."""
    env = Envelope(params)
    if eps is not None:
        env.eps = float(eps)
    k = int(sum(1 for S in X if env.a_min(S) <= 1.0))
    return dict(rate=k / len(X), n=len(X), ci=wilson(k, len(X)))


def eps_up_of(params, A):
    phi = np.asarray(params.phi_basis, np.float64); m = np.asarray(params.mean, np.float64).reshape(-1)
    Xc = A.astype(np.float64) - m
    r = Xc - (Xc @ phi.T) @ phi
    return float(np.quantile(np.max(np.maximum(r, 0), axis=1), 1 - ALPHA / 2))


def fit_envelope(A):                 # A: (N, len(HS), D) -> params per horizon index (t_idx = position in HS)
    from cp.functional_cp import get_envelopes_function
    params = get_envelopes_function(residuals_train=A.astype(np.float32), p_base=P_BASE, K=K_MIX, alpha=ALPHA, test_size=TEST_SIZE,
                                    random_state=0, n_jobs=4, backend="loky")
    return sorted(params, key=lambda p: int(p.t_idx))


def ref_stats(A):                    # what the s = 1 worker stores for the cross-level comparison
    mA, PA, _ = M2.pca(A, P_BASE)
    Xc = A.astype(np.float64) - mA
    r = Xc - (Xc @ PA.T) @ PA
    q = 1 - ALPHA / 2
    return dict(mean=mA, basis=PA, eps=[float(np.quantile(np.max(np.maximum(r, 0), axis=1), q)),
                                        float(np.quantile(np.max(np.maximum(-r, 0), axis=1), q)),
                                        float(np.quantile(np.max(np.abs(r), axis=1), q))])


def compare_ref(ref, B):             # B's variance captured by the reference basis, eps ratio vs the reference early half
    mB, PB, evB = M2.pca(B, P_BASE)
    Bc = B.astype(np.float64) - mB
    ev_cross = float(np.sum((Bc @ ref["basis"].T) ** 2) / np.sum(Bc ** 2))
    Xc = B.astype(np.float64) - ref["mean"]
    r = Xc - (Xc @ ref["basis"].T) @ ref["basis"]
    q = 1 - ALPHA / 2
    eB = [float(np.quantile(np.max(np.maximum(r, 0), axis=1), q)), float(np.quantile(np.max(np.maximum(-r, 0), axis=1), q)),
          float(np.quantile(np.max(np.abs(r), axis=1), q))]
    cos = np.clip(np.linalg.svd(ref["basis"] @ PB.T, compute_uv=False), 0.0, 1.0)
    return dict(capture=ev_cross / evB, eps_up=eB[0] / ref["eps"][0], eps_abs=eB[2] / ref["eps"][2], eps_up_m=eB[0],
                angle=float(np.degrees(np.arccos(cos.min()))), mean_shift=float(np.linalg.norm(ref["mean"] - mB) / np.linalg.norm(B.std(axis=0))))


# ---------------------------------------------------------------- stream
def rollout(n_obs, scale):
    os.chdir(QUAD); sys.path.insert(0, QUAD); sys.path.insert(0, ROOT)
    from benchmark import ENV_KWARGS, EXP_BASE
    from quad_env import QuadWorldEnv3D, build_grid_3d
    kw = dict(ENV_KWARGS, seed=SEED, n_obs=n_obs)
    kw["obs_process_noise"] = ENV_KWARGS["obs_process_noise"] * scale
    kw["gt_future_noise"] = ENV_KWARGS["gt_future_noise"] * scale
    env = QuadWorldEnv3D(**kw)
    xs, ys, zs, X, Y, Z = build_grid_3d(env.xlim, env.ylim, env.zlim, EXP_BASE["nx"], EXP_BASE["ny"], EXP_BASE["nz"])
    grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float64)
    obs = env.reset()
    pids = sorted(obs["prediction"].keys())
    H = max(HS) + 1
    pred_pts, orac_pts, pos = [], [], []
    for t in range(T_STREAM + H):
        pred_pts.append(np.stack([np.stack([obs["prediction"][pid][h] for pid in pids]) for h in HS]))      # (len(HS), M, 3)
        orac_pts.append(np.stack([np.stack([obs["future"][pid][h] for pid in pids]) for h in HS]))
        pos.append(np.stack([{ob.pid: ob.pos.copy() for ob in env.obstacles}[pid] for pid in pids]))        # (M, 3) at step t
        robot = np.asarray(obs["robot_xyz"], np.float32)
        obs = env.step(robot, (0.0, 0.0, 0.0, 0.0))                                                          # robot hovers
    try:
        env.close()
    except Exception:
        pass
    return grid, np.array(pred_pts), np.array(orac_pts), np.array(pos), dict(kw, seed=SEED)


def fields(grid, pred_pts, orac_pts, pos):
    """S_oracle, S_realized: (T_STREAM, len(HS), D) float32; min distance over obstacles via a KD-tree (same quantity as
    quad_env.distance_field_points_3d)."""
    from scipy.spatial import cKDTree
    D = grid.shape[0]
    S_or = np.zeros((T_STREAM, len(HS), D), np.float32); S_re = np.zeros_like(S_or)
    dist = lambda pts: cKDTree(pts).query(grid, k=1)[0].astype(np.float32)                                  # noqa: E731
    for t in range(T_STREAM):
        for j, h in enumerate(HS):
            dp = dist(pred_pts[t, j])
            S_or[t, j] = dp - dist(orac_pts[t, j])
            S_re[t, j] = dp - dist(pos[t + h + 1])                                                           # prediction at step h targets t+h+1
    return S_or, S_re


# ---------------------------------------------------------------- one (n_obs, scale)
def worker(n_obs, scale):
    t0 = time.time()
    grid, pred_pts, orac_pts, pos, kw = rollout(n_obs, scale)
    S_or, S_re = fields(grid, pred_pts, orac_pts, pos)
    print(f"[n_obs={n_obs} s={scale:g}] streams built in {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(0)
    ref_path = os.path.join(HERE, f"ref_3d_n{n_obs}.pkl")
    ref = pickle.load(open(ref_path, "rb")) if (scale != 1.0 and os.path.isfile(ref_path)) else None
    new_ref = {} if scale == 1.0 else None
    out = dict(n_obs=n_obs, scale=scale, N=T_STREAM, env=dict(obs_process_noise=kw["obs_process_noise"], gt_future_noise=kw["gt_future_noise"],
                                                               pred_model_noise=kw["pred_model_noise"]))
    mid = T_STREAM // 2
    params_by = {}
    for name, S in (("oracle", S_or), ("realized", S_re)):
        A_all, B_all = S[:mid], S[mid:]
        params = fit_envelope(A_all); params_by[name] = params
        res = {}
        if new_ref is not None:
            new_ref[name] = {"params": params}
        for j, h in enumerate(HS):
            X = S[:, j]
            temporal = M2.compare(X[:mid], X[mid:])
            null = [M2.compare(X[inA], X[~inA]) for inA in (M2.block_halves(T_STREAM, BLOCK, rng) for _ in range(N_NULL))]
            nul = {k: dict(mean=float(np.mean([r[k] for r in null])), lo=float(np.quantile([r[k] for r in null], 0.05)),
                           hi=float(np.quantile([r[k] for r in null], 0.95))) for k in M2.KEYS}
            cell_r = float(np.corrcoef(X[:mid].mean(axis=0), X[mid:].mean(axis=0))[0, 1])
            A, B = X[:mid], X[mid:]
            e_up = eps_up_of(params[j], A)
            # coverage of the early-half envelope: as fitted by the code (in-sample on the early half, and on the late half) and with the
            # slack re-calibrated on the positive projection residual of the early half (same two test sets)
            cov = dict(code_in=coverage(params[j], A), code=coverage(params[j], B), up_in=coverage(params[j], A, e_up), up=coverage(params[j], B, e_up),
                       eps_code=float(params[j].epsilon), eps_up=e_up)
            row = dict(temporal=temporal, null=nul, cell_r=cell_r, coverage=cov,
                       spread=dict(early=float(A.std()), late=float(B.std()), sup_late=float(np.quantile(np.abs(B).max(axis=1), 0.5))))
            if new_ref is not None:
                new_ref[name][f"i{h + 1}"] = dict(ref_stats(A), eps_up_env=e_up)
            if ref is not None:
                rp, rs = ref[name]["params"][j], ref[name][f"i{h + 1}"]
                row["ref"] = compare_ref(rs, B)
                row["ref"]["coverage"] = coverage(rp, B)
                row["ref"]["coverage_up"] = coverage(rp, B, rs["eps_up_env"])
            if name == "realized":                     # envelope calibrated on the oracle target (as the paper does), tested on what the robot faces
                po = params_by["oracle"][j]
                row["cross"] = dict(code=coverage(po, B), up=coverage(po, B, eps_up_of(po, S_or[:mid, j])))
            res[f"i{h + 1}"] = row
            print(f"   {name:8s} i={h + 1:2d} capture {temporal['capture']:.3f} (null {nul['capture']['mean']:.3f} [{nul['capture']['lo']:.3f}, {nul['capture']['hi']:.3f}]) "
                  f"angle {temporal['angle']:.0f} (null {nul['angle']['mean']:.0f}) eps_up x{temporal['eps_up']:.2f} cell r {cell_r:.3f} "
                  f"eps code/up {cov['eps_code']:.3f}/{e_up:.3f} cov in/late {cov['code_in']['rate']:.3f}/{cov['code']['rate']:.3f} "
                  f"cov[eps+] in/late {cov['up_in']['rate']:.3f}/{cov['up']['rate']:.3f}"
                  + (f" cross(oracle-fit) {row['cross']['code']['rate']:.3f}/{row['cross']['up']['rate']:.3f}" if "cross" in row else "")
                  + (f" | ref: capture {row['ref']['capture']:.3f} eps x{row['ref']['eps_up']:.2f} cov {row['ref']['coverage']['rate']:.3f} "
                     f"cov[eps+] {row['ref']['coverage_up']['rate']:.3f}" if ref else ""), flush=True)
        out[name] = res
    if new_ref is not None:
        pickle.dump(new_ref, open(ref_path, "wb"))
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------- driver, report
def key(n_obs, s):
    return f"n{n_obs}_s{s:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true"); ap.add_argument("--n-obs", dest="n_obs", type=int); ap.add_argument("--scale", type=float)
    ap.add_argument("--plot-only", dest="plot_only", action="store_true")
    a = ap.parse_args()
    if a.worker:
        r = worker(a.n_obs, a.scale)
        json.dump(r, open(os.path.join(HERE, f"_tmp_{key(a.n_obs, a.scale)}.json"), "w")); return
    path = os.path.join(HERE, "early_late_3d.json")
    if a.plot_only:
        return report(json.load(open(path)))
    out = {"settings": dict(grid=40, p=P_BASE, K=K_MIX, alpha=ALPHA, horizons=[h + 1 for h in HS], T=T_STREAM, seed=SEED, block=BLOCK,
                            n_null=N_NULL, noise_scales=NOISE_SCALES, test_size=TEST_SIZE)}
    for n_obs, s in LEVELS:                              # s = 1 first for each n_obs (writes the reference)
        tmp = os.path.join(HERE, f"_tmp_{key(n_obs, s)}.json")
        if not os.path.isfile(tmp):                      # a worker run on its own (--worker) leaves its file and is reused
            r = subprocess.run([PY, os.path.abspath(__file__), "--worker", "--n-obs", str(n_obs), "--scale", str(s)], text=True, capture_output=True)
            print("\n".join(l for l in r.stdout.splitlines() if "capture" in l or "streams built" in l))
            if not os.path.isfile(tmp):
                sys.exit(f"worker failed for n_obs={n_obs} s={s}\n{r.stderr[-4000:]}")
        out[key(n_obs, s)] = json.load(open(tmp))
        json.dump(out, open(path, "w"), indent=1)
    report(out)


def report(out):
    S = out["settings"]
    rows = [k for k in out if k != "settings"]
    md = ["## 3D (quadrotor benchmark): early vs late half of a 600-step stream, two residual targets, noise scale s on the obstacle "
          "process noise (0.22 s) and the oracle-future noise (0.20 s). Coverage = share of fields covered everywhere by the envelope fitted "
          "on the early half: 'as fitted' = cp/functional_cp.py (slack on the negative projection residual), 'eps+' = slack re-calibrated on "
          "the positive residual of the early half; 'cal. x1' = basis / envelope fitted on the s = 1 early half of the same N_obs", "",
          "| N_obs | s | target | i | capture early→late | null [5%, 95%] | angle early→late / null | cell r | eps ratio | eps code / eps+ (m) | "
          "cov as fitted in-sample / early→late | cov eps+ in-sample / early→late | oracle-fitted on realized: as fitted / eps+ | cal. x1: capture | eps ratio | cov as fitted | cov eps+ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    # LaTeX table: coverage only (the captured-variance diagnostics stay in the md table)
    tex = [r"\begin{tabular}{llcc|cc|c|c|c}", r"\hline",
           r"$N_{\mathrm{obs}}$ & Noise & Target & $i$ & \multicolumn{2}{c|}{Coverage, slack as fitted} & Coverage, $\varepsilon^{+}$ & "
           r"Oracle-fitted, $\varepsilon^{+}$ & Calibrated at $\times1$, $\varepsilon^{+}$ \\",
           r" & & & & in-sample & early$\to$late & early$\to$late & on realized & early$\to$late \\", r"\hline"]
    for k in rows:
        o = out[k]
        for tg in TARGETS:
            for h in S["horizons"]:
                r = o[tg][f"i{h}"]; t, n, c = r["temporal"], r["null"], r["coverage"]
                ref = r.get("ref")
                md.append(f"| {o['n_obs']} | {o['scale']:g} | {tg} | {h} | {t['capture']:.3f} | {n['capture']['mean']:.3f} [{n['capture']['lo']:.3f}, {n['capture']['hi']:.3f}] | "
                          f"{t['angle']:.0f}° / {n['angle']['mean']:.0f}° | {r['cell_r']:.3f} | {t['eps_up']:.2f} | {c['eps_code']:.3f} / {c['eps_up']:.3f} | "
                          f"{c['code_in']['rate']:.3f} / {c['code']['rate']:.3f} | {c['up_in']['rate']:.3f} / {c['up']['rate']:.3f} | "
                          + (f"{r['cross']['code']['rate']:.3f} / {r['cross']['up']['rate']:.3f} | " if "cross" in r else "-- | ")
                          + (f"{ref['capture']:.3f} | {ref['eps_up']:.2f} | {ref['coverage']['rate']:.3f} | {ref['coverage_up']['rate']:.3f} |" if ref else "-- | -- | -- | -- |"))
                if h in (1, 12):
                    first = (tg == TARGETS[0] and h == 1)
                    sc = "$\\times" + format(o["scale"], "g") + "$"
                    tex.append(f"{o['n_obs'] if first else ''} & {sc if first else ''} & {tg if h == 1 else ''} & {h} & "
                               f"{c['code_in']['rate']:.3f} & {c['code']['rate']:.3f} & {c['up']['rate']:.3f} & "
                               + (f"{r['cross']['up']['rate']:.3f} & " if "cross" in r else "-- & ")
                               + (f"{ref['coverage_up']['rate']:.3f} \\\\" if ref else "-- \\\\"))
        tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    open(os.path.join(HERE, "early_late_3d.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(HERE, "table_early_late_3d.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(md))

    # ---- figure (N_obs = 280): capture, coverage as fitted, coverage with the slack on the positive residual; both targets, i = 1 and 12
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5, "pdf.fonttype": 42})
    ks = [key(280, s) for s in S["noise_scales"] if key(280, s) in out]
    xs = [out[k]["scale"] for k in ks]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    col = {"oracle": "#2a78d6", "realized": "#e07b00"}
    for tg in TARGETS:
        for h, ls in ((1, "-"), (12, "--")):
            rs = [out[k][tg][f"i{h}"] for k in ks]
            axes[0].plot(xs, [r["temporal"]["capture"] for r in rs], color=col[tg], ls=ls, marker="o", ms=3, label=f"{tg}, $i={h}$")
            axes[0].fill_between(xs, [r["null"]["capture"]["lo"] for r in rs], [r["null"]["capture"]["hi"] for r in rs], color=col[tg], alpha=0.12, lw=0)
            axes[1].plot(xs, [r["coverage"]["code"]["rate"] for r in rs], color=col[tg], ls=ls, marker="o", ms=3)
            axes[1].plot(xs, [r["coverage"]["code_in"]["rate"] for r in rs], color=col[tg], ls=ls, marker="x", ms=3, lw=0.6, alpha=0.6)
            axes[2].plot(xs, [r["coverage"]["up"]["rate"] for r in rs], color=col[tg], ls=ls, marker="o", ms=3)
            axes[2].plot(xs, [r["ref"]["coverage_up"]["rate"] if "ref" in r else r["coverage"]["up"]["rate"] for r in rs], color=col[tg], ls=ls, marker="s", ms=3, lw=0.6, alpha=0.6)
    for ax, ttl in zip(axes, ("captured variance, early $\\to$ late", "coverage, slack as fitted (x: in-sample)", "coverage, slack $\\varepsilon^{+}$ (squares: calibrated at $\\times1$)")):
        ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([f"$\\times{x:g}$" for x in xs]); ax.set_xlabel("noise scale $s$"); ax.set_title(ttl, fontsize=7.5)
    axes[0].set_ylim(0, 1.02); axes[1].set_ylim(0, 1.02); axes[2].set_ylim(0, 1.02)
    for ax in axes[1:]:
        ax.axhline(1 - ALPHA, color="#7a7975", lw=0.8, ls=":")
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_early_late_3d.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
