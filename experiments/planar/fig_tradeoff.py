#!/usr/bin/env python3
"""Safety-progress trade-off on the ETH-UCY scenes (figure of the paper): collision rate against the share of runs reaching the goal (top)
and the steps to goal (bottom). FCP-MPC (soft) is swept over its incursion budget, CC-MPC over its risk level and step size; the other
methods are drawn at the setting of the results table. Needs: run_fcp.py, run_fcp.py --budget-sweep, run_baselines.py, run_baselines.py --cc-sweep.

    python fig_tradeoff.py     -> results/planar/tables/fig_tradeoff.pdf/.png, tradeoff.json
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TABLES, SCENES, SEEDS, STEPS, load, first_arrival
from run_fcp import BUDGETS
from run_baselines import EPS, GAMMAS, EPS_GAMMA


def agg(ds, ctrl, tag=""):
    """Mean collision rate, mean steps (timeout = step budget) and share of runs reaching the goal, over 10 seeds x 3 windows."""
    T, C = [], []
    for s in SEEDS:
        d = load(ds, ctrl, s, tag); T.append(first_arrival(ds, ctrl, s, tag) if ctrl == "cc" else d["time"]); C.append(np.mean(d["collision"]))
    T = np.array(T, float)
    return dict(coll=float(np.mean(C)), steps=float(T.mean()), reach=float(np.mean(T < STEPS[ds])))


def points(ds):
    soft = {"0.707": agg(ds, "fcp-soft-nonadaptive"), **{e: agg(ds, "fcp-soft-nonadaptive", f"__eta{e}") for e in BUDGETS}}
    cc = {"5000": [agg(ds, "cc")] + [agg(ds, "cc", f"__eps{e}") for e in EPS]}
    cc.update({g: [agg(ds, "cc", f"__gamma{g}-eps{e}") for e in EPS_GAMMA] for g in GAMMAS})
    return dict(soft=soft, cc=cc, single={k: agg(ds, c) for k, c in (("ecp", "ecp-mpc"), ("acp", "acp-mpc"), ("hard", "fcp-hard-nonadaptive"))})


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    P = {ds: points(ds) for ds in SCENES}; os.makedirs(TABLES, exist_ok=True); json.dump(P, open(os.path.join(TABLES, "tradeoff.json"), "w"), indent=1)
    ETA = ["0.5", "0.707", "1.0", "1.41", "2.0"]; GAM = ["10", "100", "1000", "5000"]
    C = {"ecp": "#1a9850", "acp": "#2c7bb6", "hard": "#000000"}; MK = {"ecp": "^", "acp": "v", "hard": "x"}
    SOFT = dict(zip(ETA, ["#fdd0a2", "#fdae6b", "#f16913", "#d94801", "#8c2d04"])); SOFT_EDGE = "#7f2704"        # light -> dark with the budget
    CCC = dict(zip(GAM, ["#dcd3ee", "#b3a0d9", "#7d5fbc", "#3f1d7c"])); CC_EDGE = "#2d1160"                      # light -> dark with the step size
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(2, 5, figsize=(7.16, 3.25), sharex=True)
        for j, ds in enumerate(SCENES):
            for r, (yf, cap) in enumerate(((lambda a: 100 * a["reach"], 100), (lambda a: a["steps"], STEPS[ds]))):
                ax = axes[r, j]
                for z, g in enumerate(reversed(GAM)):
                    ax.scatter([a["coll"] for a in P[ds]["cc"][g]], [yf(a) for a in P[ds]["cc"][g]], marker="D", s=17, color=CCC[g], edgecolors=CC_EDGE, linewidths=0.35, zorder=3 + 0.1 * z)
                for k, b in P[ds]["single"].items():
                    ax.scatter(b["coll"], yf(b), marker=MK[k], s=30, color=C[k], linewidths=1.3 if MK[k] == "x" else 0, zorder=4)
                for e in ETA:
                    a = P[ds]["soft"][e]; ax.scatter(a["coll"], yf(a), marker="s", s=24, color=SOFT[e], edgecolors=SOFT_EDGE, linewidths=0.4, zorder=6)
                ax.set_xlim(-0.013, 0.485); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4"])
                ax.set_ylim(-0.06 * cap, 1.06 * cap); ax.set_yticks(np.linspace(0, cap, 5) if cap == 100 else np.linspace(0, cap, 4)); ax.tick_params(direction="out", pad=2)
                if r == 0:
                    ax.set_title(ds, pad=4)
                    if j > 0:
                        ax.tick_params(labelleft=False)
        axes[0, 0].set_ylabel("Goal reached (%) $\\uparrow$"); axes[1, 0].set_ylabel("Steps to goal $\\downarrow$")
        mk = lambda m, c, **kw: Line2D([], [], ls="", marker=m, color=c, **kw)                                     # noqa: E731
        h1 = [tuple(mk("s", SOFT[e], ms=5, mec=SOFT_EDGE, mew=0.4) for e in ETA), tuple(mk("D", CCC[g], ms=4.3, mec=CC_EDGE, mew=0.35) for g in GAM)]
        l1 = ["FCP-MPC (soft), $\\bar{\\eta}=0.5,\\,0.71,\\,1,\\,1.41,\\,2$ m", "CC-MPC, $\\gamma_{\\mathrm{CC}}=10,\\,100,\\,1000,\\,5000$ ($\\epsilon$ swept)"]
        fig.legend(h1, l1, frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.5, columnspacing=2.6,
                   borderaxespad=0, handlelength=4.6, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})
        h2 = [mk("x", C["hard"], ms=5, mew=1.3), mk("^", C["ecp"], ms=5.2, mew=0), mk("v", C["acp"], ms=5.2, mew=0)]
        fig.legend(h2, ["FCP-MPC (hard)", "ECP-MPC", "ACP-MPC"], frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.945),
                   handletextpad=0.3, columnspacing=2.6, borderaxespad=0)
        fig.tight_layout(rect=(0, 0.042, 1, 0.895), w_pad=0.5, h_pad=0.7); fig.text(0.5, 0.008, "Collision rate $\\downarrow$", ha="center", va="bottom", fontsize=8.5)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(TABLES, f"fig_tradeoff.{ext}"), dpi=400)
    print("wrote", os.path.join(TABLES, "fig_tradeoff.pdf"))
