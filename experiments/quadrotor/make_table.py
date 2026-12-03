#!/usr/bin/env python3
"""3D results table (N_obs = 50 and 280) from the runs and the control-time pass of run_table.py.
Steps to goal are averaged over the episodes that reach the goal; control time is the steady-state mean of the sequential pass.

    python make_table.py     -> results/quadrotor/tables/table_3d_results.tex, table_3d.md, control_time.csv
"""
import os, sys, glob, pickle, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, TIMING, TABLES, control_time
from run_table import METHODS, SLUG

CITE = {"ACP-MPC": r"~\cite{dixit2023adaptive}", "CC-MPC": r"~\cite{lekeufack2024decision}", "ECP-MPC": r"~\cite{shin2025egocentric}"}
SOFT = {"CC-MPC", "FCP-MPC (soft)"}


def stats(rs):
    m = [r["metrics"] for r in rs]; st = [x["steps"] for x in m if x["reached_goal"]]
    return dict(n=len(rs), coll=np.mean([x["collision_rate"] for x in m]), coll_sd=np.std([x["collision_rate"] for x in m]),
                infeas=np.mean([x["infeas_rate"] for x in m]), infeas_sd=np.std([x["infeas_rate"] for x in m]),
                steps=(np.mean(st) if st else None), steps_sd=(np.std(st) if st else None), n_reach=len(st), reach=np.mean([x["reached_goal"] for x in m]),
                clean=sum(bool(x["reached_goal"]) and x["collisions"] == 0 for x in m), ends=dict(collections.Counter(r["end"] for r in rs)))


def load(n, lab, tag=""):
    return [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(RUNS, f"{SLUG[lab]}{tag}__N{n}__s*.pkl")))]


if __name__ == "__main__":
    L = [r"\begin{tabular}{llccccc}", r"\hline",
         r"$N_{\mathrm{obs}}$ & Method & Collision rate $\downarrow$ & Infeasible rate $\downarrow$ & Steps to goal $\downarrow$ & Ctrl.\ time (ms) $\downarrow$ & Goal reached $\uparrow$ \\", r"\hline"]
    md = ["| N_obs | method | n | collision | infeasible | steps (reached) | ctrl ms | reached | reached without a collision step | episode ends |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in (50, 280):
        S = {lab: stats(load(n, lab)) for lab in METHODS if load(n, lab)}
        for lab in S:
            S[lab].update(lab=lab, ctrl=control_time(SLUG[lab], n))
        key = {"coll": lambda s: round(s["coll"], 3), "infeas": lambda s: None if s["lab"] in SOFT else round(s["infeas"], 3),
               "steps": lambda s: None if s["steps"] is None else round(s["steps"], 1), "ctrl": lambda s: None if s["ctrl"] is None else round(s["ctrl"], 1),
               "reach": lambda s: -round(100 * s["reach"])}
        best = {}
        for k, f in key.items():        # collision rate and steps: best among the methods that reach the goal on at least half of the seeds
            vals = [f(s) for s in S.values() if f(s) is not None and (k not in ("coll", "steps") or s["reach"] >= 0.5)]
            best[k] = min(vals) if vals and len(set(vals)) > 1 else None
        isb = lambda s, k: best[k] is not None and key[k](s) == best[k] and (k not in ("coll", "steps") or s["reach"] >= 0.5)   # noqa: E731
        for j, lab in enumerate(S):
            s = S[lab]
            coll = (rf"$\mathbf{{{s['coll']:.3f}}}\pm{s['coll_sd']:.3f}$" if isb(s, "coll") else rf"${s['coll']:.3f}\pm{s['coll_sd']:.3f}$")
            infeas = "N/A" if lab in SOFT else (rf"$\mathbf{{{s['infeas']:.3f}}}\pm{s['infeas_sd']:.3f}$" if isb(s, "infeas") else rf"${s['infeas']:.3f}\pm{s['infeas_sd']:.3f}$")
            steps = ("timeout" if 2 * s["ends"].get("timeout", 0) >= s["n"] else "crashed") if s["steps"] is None else \
                (rf"$\mathbf{{{s['steps']:.1f}}}\pm{s['steps_sd']:.1f}$" if isb(s, "steps") else (f"${s['steps']:.1f}$" if s["n_reach"] == 1 else rf"${s['steps']:.1f}\pm{s['steps_sd']:.1f}$"))
            ctrl = "--" if s["ctrl"] is None else (rf"\textbf{{{s['ctrl']:.1f}}}" if isb(s, "ctrl") else f"{s['ctrl']:.1f}")
            reach = f"{100 * s['reach']:.0f}\\%"; reach = rf"\textbf{{{reach}}}" if isb(s, "reach") else reach
            L.append(f"{n if j == 0 else ''} & {lab}{CITE.get(lab, '')} & {coll} & {infeas} & {steps} & {ctrl} & {reach} \\\\")
            md.append(f"| {n} | {lab} | {s['n']} | {s['coll']:.3f} ± {s['coll_sd']:.3f} | {'N/A' if lab in SOFT else format(s['infeas'], '.3f')} | "
                      f"{'--' if s['steps'] is None else format(s['steps'], '.1f') + ' ± ' + format(s['steps_sd'], '.1f')} | "
                      f"{'--' if s['ctrl'] is None else format(s['ctrl'], '.1f')} | {100 * s['reach']:.0f}% | {s['clean']} of {s['n']} | {s['ends']} |")
        for lab in METHODS:              # the same controllers with the simulation waiting for the planner, if run
            rs = load(n, lab, "-paused")
            if rs:
                s = stats(rs); md.append(f"| {n} | {lab}, simulation paused while planning | {s['n']} | {s['coll']:.3f} ± {s['coll_sd']:.3f} | {s['infeas']:.3f} | "
                                         f"{'--' if s['steps'] is None else format(s['steps'], '.1f') + ' ± ' + format(s['steps_sd'], '.1f')} | -- | {100 * s['reach']:.0f}% | {s['clean']} of {s['n']} | {s['ends']} |")
        L.append(r"\hline")
    os.makedirs(TABLES, exist_ok=True)
    open(os.path.join(TABLES, "table_3d_results.tex"), "w").write("\n".join(L + [r"\end{tabular}"]) + "\n")
    open(os.path.join(TABLES, "table_3d.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))
    ns = sorted({int(os.path.basename(f).split("__N")[1].split("__")[0]) for f in glob.glob(os.path.join(TIMING, "*.json"))})
    rows = ["n_obs," + ",".join(METHODS)] + [f"{n}," + ",".join("" if control_time(SLUG[m], n) is None else f"{control_time(SLUG[m], n):.2f}" for m in METHODS) for n in ns]
    open(os.path.join(TABLES, "control_time.csv"), "w").write("\n".join(rows) + "\n")       # mean control time against the number of obstacles
