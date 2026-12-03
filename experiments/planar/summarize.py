#!/usr/bin/env python3
"""Numbers quoted in the text of the paper, from the stored 2D runs.

    python summarize.py     -> results/planar/tables/summary.md
  * goal reached and goal reached without any collision step, per method (10 seeds x 3 windows per scene);
  * FCP rows with the constraint as stated (nearest grid point, margin delta_d; run_fcp.py --grid-margin) next to the rows of the table;
  * FCP-MPC (hard) with the time-to-goal objective (run_fcp.py --time-cost): share of steps without a feasible plan.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, TABLES, SCENES, SEEDS, BASELINES, FCP, episodes, load

NAMES = {"acp-mpc": "ACP-MPC", "cc": "CC-MPC", "ecp-mpc": "ECP-MPC", "fcp-hard-nonadaptive": "FCP-MPC (hard)", "fcp-soft-nonadaptive": "FCP-MPC (soft)",
         "fcp-hard-adaptive": "FCP-MPC (hard, adaptive)", "fcp-soft-adaptive": "FCP-MPC (soft, adaptive)"}


def row(ctrl, tag=""):
    """Per scene and over all scenes: collision rate (seed mean of the window means), infeasible rate, goal reached %, reached without a collision %."""
    cells, tot = [], []
    for ds in SCENES:
        E = episodes(ds, ctrl, tag); col = np.mean([np.mean([np.nanmean(e["collisions"]) for e in E if e["seed"] == s]) for s in SEEDS])
        inf = np.nanmean([e["infeasible"] for e in E]); reach = 100 * np.mean([e["reached"] for e in E])
        clean = 100 * np.mean([e["reached"] and np.nansum(e["collisions"]) == 0 for e in E]); tot.append((col, inf, reach, clean))
        cells.append(f"{col:.3f} / {'n/a' if np.isnan(inf) else f'{inf:.2f}'} / {reach:.0f} / {clean:.0f}")
    m = np.nanmean(np.array(tot, float), axis=0)
    return " | ".join(cells) + f" | {m[0]:.3f} / {'n/a' if np.isnan(m[1]) else f'{m[1]:.2f}'} / {m[2]:.0f} / {m[3]:.0f} |"


if __name__ == "__main__":
    have = lambda c, tag: os.path.isfile(os.path.join(RUNS, f"eth_{c}{tag}__s0.json"))                 # noqa: E731
    head = ["| row | " + " | ".join(SCENES) + " | mean |", "|---|" + "---|" * (len(SCENES) + 1)]
    L = ["# 2D runs: numbers quoted in the text", "", "Cell = collision rate / infeasible rate / goal reached % / reached without a collision step %.", ""] + head
    L += [f"| {NAMES[c]} | " + row(c) for c in BASELINES + FCP if have(c, "")]
    if have(FCP[0], "__dd"):
        L += ["", "## Constraint evaluated at the nearest grid point with the margin delta_d", ""] + head + [f"| {NAMES[c]} | " + row(c, "__dd") for c in FCP]
    if have("fcp-hard-nonadaptive", "__time"):
        inf = [np.mean([np.nanmean(load(ds, "fcp-hard-nonadaptive", s, "__time")["infeasible"]) for s in SEEDS]) for ds in SCENES]
        L += ["", "## FCP-MPC (hard) with the time-to-goal objective: infeasible rate per scene", "", " | ".join(f"{ds} {v:.2f}" for ds, v in zip(SCENES, inf))]
    os.makedirs(TABLES, exist_ok=True); open(os.path.join(TABLES, "summary.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
