#!/usr/bin/env python3
"""Online update rules for the envelope multiplier (table and long-run figure of the paper), open loop, horizon step i = 1.

The pedestrians of the recordings do not react to the robot, so the field-coverage event of a step is the same with or without a
controller, and a stream can be as long as the recording. For each scene the envelope (p = 2, K = 3) is fitted on the early half of the
recording (last 12 frames dropped, 24-frame blocks, 70 % basis + GMM / 30 % quantiles) and frozen.
  * required multiplier a_t: the smallest c with S_t <= U(.; c) on the grid, in closed form; a rule errs at step t when a_t > c_t;
  * abrupt shift: the late half of the calibration scene followed by another, harder scene (three pairs). Reported: coverage after the
    switch and the number of steps until the coverage over the last 40 steps is back above 0.85;
  * long run: the multipliers of the zara1 -> eth stream repeated to 25,600 steps, in recorded order or sorted upward within 200-step
    (80 s) blocks, so that the required multiplier rises slowly and resets.
Every rule is the object the closed-loop controller uses (cp/online_rules.py), with the multiplier restricted to [0.05, 20].

    python online_rules.py     -> results/planar/tables/table_online_rules.tex, fig_online_rules_drift.pdf/.png, online_rules.json
"""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, PLANAR, TABLES, SCENES, HORIZON, GRID, P, K, ALPHA, predictions
sys.path[:0] = [ROOT, PLANAR, os.path.join(ROOT, "quadrotor")]
from cp.online_rules import make_rule, ACI                                   # noqa: E402

PAIRS = [("zara1", "eth"), ("hotel", "eth"), ("zara2", "univ")]
N_AFTER, LIM, WIN, T_MAX, BLOCK = 400, (0.05, 20.0), 40, 25600, 200
mk = lambda name, **kw: (lambda: make_rule(name, ALPHA, lim=LIM, **kw))      # noqa: E731
RULES = {"static": lambda: ACI(ALPHA, 0.0, lim=LIM), "ACI-0.05": mk("aci", gamma=0.05), "ACI-0.2": mk("aci", gamma=0.2), "SF-OGD": mk("sf-ogd"),
         "PID": mk("pid"), "DtACI": mk("dtaci"), "window-40": mk("window", window=40)}
ROWS = [("static", "Static"), ("ACI-0.05", r"ACI~\cite{gibbs2021adaptive}, $\gamma=0.05$ (ours)"), ("ACI-0.2", r"ACI~\cite{gibbs2021adaptive}, $\gamma=0.2$"),
        ("SF-OGD", "SF-OGD"), ("PID", r"Conformal PID~\cite{angelopoulos2023pid}"), ("DtACI", r"DtACI~\cite{gibbs2024conformal}"), ("window-40", "Sliding window, $W=40$")]


def stream(ds):
    """Residual fields of horizon step 1 in the order of the recording, (N, GRID^2), on one grid for the whole scene."""
    from utils import build_grid
    from sims.sim_func_cp import _infer_world, build_training_residuals_from_file
    d = predictions(ds)
    pts = np.vstack([a for key in ("prediction", "future") for fr in d[key].values() for a in (np.asarray(tr, np.float32) for tr in fr.values())
                     if a.ndim == 2 and a.shape[1] == 2 and a.shape[0] > 0])
    wc, box, _ = _infer_world(pts, margin=2.0); _, _, Xg, Yg = build_grid(float(box), GRID, GRID)
    res = build_training_residuals_from_file(all_data_dict=d, scene_ids=sorted(d["prediction"]), Xg=Xg, Yg=Yg, world_center=wc, time_horizon=HORIZON)
    keep = np.array([np.any(np.abs(r) > 1e-9) for r in res])
    return res[keep][:, 0].astype(np.float32).reshape(-1, GRID ** 2)


class Envelope:
    """U(x; c) = mean + max_k {lin_k + c r_k B_k} + eps; a_min(S) is the smallest multiplier that covers the field S."""
    def __init__(self, p):
        phi = np.asarray(p.phi_basis, np.float64); self.mean = np.asarray(p.mean, np.float64).reshape(-1); self.eps = float(p.epsilon)
        means, sig = np.asarray(p.means, np.float64), np.asarray(p.sigmas, np.float64)
        self.lin = means @ phi; Mq = np.einsum("kpq,qd->kpd", sig, phi)
        self.rB = np.asarray(p.radii, np.float64)[:, None] * np.sqrt(np.clip(np.einsum("pd,kpd->kd", phi, Mq), 0, None))

    def a_min(self, S):
        s = S.reshape(-1) - self.mean - self.eps - self.lin
        with np.errstate(divide="ignore", invalid="ignore"):
            c_k = np.where(s <= 0, 0.0, np.where(self.rB > 0, s / self.rB, np.inf))
        return float(np.max(np.min(c_k, axis=0)))


def fit(Y):
    from calib_3d import fit_step
    Y = Y[:-12]; b = np.arange(len(Y)) // 24; ids = np.random.default_rng(0).permutation(np.unique(b)); cal = np.isin(b, ids[:int(round(0.3 * len(ids)))])
    return fit_step(Y.astype(np.float64), ~cal, cal, P, K, 0, alpha=ALPHA)


def multipliers():
    """Required multipliers of the three shift streams: (sequence, index of the switch)."""
    S = {d: stream(d) for d in {x for p in PAIRS for x in p}}; out = {}
    for src, tgt in PAIRS:
        E = Envelope(fit(S[src][:len(S[src]) // 2]))
        own = [E.a_min(s) for s in S[src][len(S[src]) // 2:]]; oth = [E.a_min(s) for s in S[tgt][:N_AFTER]]
        out[f"{src}_{tgt}"] = (np.array(own + oth), len(own))
    return out


def replay(rule, a):
    m, e = rule(), np.empty(len(a))
    for t, x in enumerate(a):
        c = m.value(); e[t] = float(x > c); m.update(e[t], x)
    return e


def shift_metrics(e, t0):
    post = e[t0:]; ok = np.flatnonzero(np.convolve(1 - post, np.ones(WIN) / WIN, mode="valid") >= 1 - ALPHA - 0.05)
    return dict(post=float(1 - post.mean()), recover=int(ok[0] + WIN) if ok.size else -1)


def long_run(a):
    rng = np.random.default_rng(0); reps = int(np.ceil(T_MAX / len(a)))
    _ = [rng.permutation(a) for _ in range(reps)]                             # keeps the random stream of the published figure
    drift = np.concatenate([np.sort(b) for p in (rng.permutation(a) for _ in range(reps)) for b in np.array_split(p, len(p) // BLOCK)])
    return {"recorded": np.tile(a, reps)[:T_MAX], "drift": drift[:T_MAX]}


def figure(curves, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = [("static", "Static", "#8a8984", "--", .9), ("ACI-0.05", r"ACI, $\gamma=0.05$ (ours)", "#2a78d6", "-", 1.3), ("DtACI", "DtACI", "#4a3aa7", "-", 1.3), ("window-40", r"Sliding window, $W=40$", "#c0392b", "-", 1.3)]
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(3.5, 2.05)); n = len(curves["static"])
        for r, lab, col, ls, lw in st:
            ax.plot(np.arange(1, n + 1), curves[r], color=col, ls=ls, lw=lw, label=lab)
        ax.axhline(0.9, color="k", lw=0.7, ls=":"); ax.set_xscale("log"); ax.set_xlim(100, n); ax.set_ylim(0.65, 1.0); ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("Stream length $T$ (steps)"); ax.set_ylabel("Long-run coverage")
        ends = sorted(((curves[r][-1], col) for r, _, col, _, _ in st)); y = []
        for v, _ in ends:
            y.append(max(v, y[-1] + 0.03) if y else v)
        for (v, col), yy in zip(ends, y):
            ax.text(n * 1.06, yy, f"{v:.2f}", fontsize=7, ha="left", va="center", color=col, clip_on=False)
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.55, 1.0), columnspacing=1.2, handlelength=2.0, borderaxespad=0, labelspacing=0.3)
        fig.tight_layout(rect=(0, 0, 0.97, 0.86), pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(f"{path}.{ext}", dpi=400)


if __name__ == "__main__":
    A = multipliers(); L = long_run(A["zara1_eth"][0]); out, curves = {}, {}
    for r, _ in ROWS:
        ms = [shift_metrics(replay(RULES[r], a), t0) for a, t0 in A.values()]
        cum = {o: 1.0 - np.cumsum(replay(RULES[r], x)) / np.arange(1, T_MAX + 1) for o, x in L.items()}; curves[r] = cum["drift"]
        out[r] = dict(post=float(np.mean([m["post"] for m in ms])), recover=float(np.mean([m["recover"] for m in ms])), recover_pairs=[m["recover"] for m in ms],
                      recorded=float(cum["recorded"][-1]), drift=float(cum["drift"][-1]))
    bc, br = max(round(m["post"], 3) for m in out.values()), min(round(m["recover"]) for m in out.values())
    T = [r"\begin{tabular}{lcccc}", r"\hline", r" & \multicolumn{2}{c}{Abrupt shift} & \multicolumn{2}{c}{Long run} \\", r"\cline{2-3}\cline{4-5}",
         r"Rule & Cov.\ $\uparrow$ & Recov.\ $\downarrow$ & Recorded & Drift \\", r"\hline"]
    for r, name in ROWS:
        m = out[r]; c, s = f"{m['post']:.3f}", f"{m['recover']:.0f}"
        c = rf"\textbf{{{c}}}" if round(m["post"], 3) == bc else c; s = rf"\textbf{{{s}}}" if round(m["recover"]) == br else s
        lr = ["--", "--"] if r == "PID" else [f"{m['recorded']:.3f}", f"{m['drift']:.3f}"]          # the integrator of this PID implementation is bounded
        T.append(f"{name} & {c} & {s} & {lr[0]} & {lr[1]} \\\\")
    os.makedirs(TABLES, exist_ok=True); open(os.path.join(TABLES, "table_online_rules.tex"), "w").write("\n".join(T + [r"\hline", r"\end{tabular}"]) + "\n")
    json.dump(out, open(os.path.join(TABLES, "online_rules.json"), "w"), indent=1); figure(curves, os.path.join(TABLES, "fig_online_rules_drift")); print("\n".join(T))
