#!/usr/bin/env python3
"""2D tables of the paper from the stored runs: main results, online-adaptation ablation, and the full-episode against feasible-step
collision rate of FCP-MPC (hard).

Collision rate, infeasible rate and steps to goal: for each sampler seed the mean over the scene's three evaluation windows, then
mean +- std (ddof 1) over the 10 seeds. A timeout counts as the step budget. CC-MPC's simulator keeps running after the goal is reached,
so its steps to goal are the first arrival recomputed from the saved trajectory. Control time: the sequential seed-0 runs of
run_timing.py, mean +- std over the three windows.

    python make_tables.py     -> results/planar/tables/table_2d_{results,ablation,feasible_step}.tex
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, TIMING, TABLES, SCENES, SEEDS, STEPS, load, first_arrival

MAIN = [("acp-mpc", r"ACP-MPC~\cite{dixit2023adaptive}"), ("cc", r"CC-MPC~\cite{lekeufack2024decision}"), ("ecp-mpc", r"ECP-MPC~\cite{shin2025egocentric}"),
        ("fcp-hard-nonadaptive", "FCP-MPC (hard)"), ("fcp-soft-nonadaptive", "FCP-MPC (soft)")]
ABL = [("fcp-hard-nonadaptive", "Hard", "No"), ("fcp-hard-adaptive", "Hard", "Yes"), ("fcp-soft-nonadaptive", "Soft", "No"), ("fcp-soft-adaptive", "Soft", "Yes")]
NO_INFEASIBLE = {"cc", "fcp-soft-adaptive", "fcp-soft-nonadaptive"}          # penalty methods have no infeasible steps


def window_stats(d, ds):
    mask = [isinstance(t, dict) for t in (d.get("timing_ctrl_ms") or [])]
    sel = lambda k: [v for v, m in zip(d.get(k, []), mask) if m]                       # noqa: E731
    return dict(collision=float(np.nanmean(sel("collision"))), infeasible=float(np.nanmean(sel("infeasible"))),
                steps=float(np.mean(sel("time"))), timeout_frac=float(np.mean([t >= STEPS[ds] - 0.5 for t in sel("time")])))


def stats(ds, ctrl):
    rows = []
    for s in SEEDS:
        d = load(ds, ctrl, s)
        if ctrl == "cc":
            d["time"] = first_arrival(ds, ctrl, s)
        rows.append(window_stats(d, ds))
    out = {}
    for k in ("collision", "infeasible", "steps", "timeout_frac"):
        a = np.array([r[k] for r in rows]); out[k] = float(a.mean()); out[k + "_std"] = float(a.std(ddof=1))
    ms = np.array([t["mean"] for t in load(ds, ctrl, 0, folder=TIMING)["timing_ctrl_ms"] if isinstance(t, dict)])
    out["ctrl_ms"], out["ctrl_ms_std"] = float(ms.mean()), float(ms.std(ddof=1))
    return out


def pm(m, s, nd, best=False):
    ms = f"{m:.{nd}f}"; ms = r"\mathbf{" + ms + "}" if best else ms
    return f"${ms}\\pm{s:.{nd}f}$"


def at_budget(r, ds):
    return r["steps"] >= STEPS[ds] - 0.5                                               # no run reached the goal


def steps_cell(r, best=False, best_reach=False):
    reach = f"{100 * (1 - r['timeout_frac']):.0f}\\%"
    return pm(r["steps"], r["steps_std"], 1, best), (r"\textbf{" + reach + "}" if best_reach else reach)


def cells(k, r, group, ds):
    """Table cells of one row; `group`: the rows it is compared with (bold = best of the group)."""
    eq = lambda a, b: abs(a - b) < 1e-9                                                # noqa: E731
    bc = min(x["collision"] for _, x in group); bt = min(x["ctrl_ms"] for _, x in group); br = min(x["timeout_frac"] for _, x in group)
    st = [x["steps"] for _, x in group if not at_budget(x, ds)]; bs = min(st) if st else None
    inf = [x["infeasible"] for kk, x in group if kk not in NO_INFEASIBLE]
    c = pm(r["collision"], r["collision_std"], 3, eq(r["collision"], bc))
    i = "N/A" if k in NO_INFEASIBLE else pm(r["infeasible"], r["infeasible_std"], 3, eq(r["infeasible"], min(inf)))
    s, g = steps_cell(r, bs is not None and eq(r["steps"], bs), eq(r["timeout_frac"], br))
    return c, i, s, pm(r["ctrl_ms"], r["ctrl_ms_std"], 2, eq(r["ctrl_ms"], bt)), g


def table_main(st):
    L = [r"\begin{tabular}{llccccc}", r"\hline", r"Dataset & Method & Collision rate $\downarrow$ & Infeasible rate $\downarrow$ & Steps to goal $\downarrow$ & Ctrl.\ time (ms) $\downarrow$ & Goal reached $\uparrow$ \\", r"\hline"]
    for ds in SCENES:
        group = [(k, st[ds][k]) for k, _ in MAIN]
        for j, (k, name) in enumerate(MAIN):
            c, i, s, t, g = cells(k, st[ds][k], group, ds)
            L.append(f"{ds if j == 0 else ''} & {name} & {c} & {i} & {s} & {t} & {g} \\\\")
        L.append(r"\hline")
    return "\n".join(L + [r"\end{tabular}"])


def table_ablation(st):
    L = [r"\begin{tabular}{lllccccc}", r"\hline", r"Dataset & Constraint & Online adapt. & Collision rate $\downarrow$ & Infeasible rate $\downarrow$ & Steps to goal $\downarrow$ & Ctrl.\ time (ms) $\downarrow$ & Goal reached $\uparrow$ \\", r"\hline"]
    for ds in SCENES:
        for j, (k, mode, ad) in enumerate(ABL):
            c, i, s, t, g = cells(k, st[ds][k], [(kk, st[ds][kk]) for kk, m, _ in ABL if m == mode], ds)
            L.append(f"{ds if j == 0 else ''} & {mode} & {ad} & {c} & {i} & {s} & {t} & {g} \\\\")
        L.append(r"\hline")
    return "\n".join(L + [r"\end{tabular}"])


def table_feasible_step(ctrl="fcp-hard-nonadaptive"):
    """Collision rate over all steps against the steps on which the filter returned a plan (per window, then windows, then seeds)."""
    L = [r"\begin{tabular}{lcc}", r"\hline", r"Scene & Coll. (full-episode) $\downarrow$ & Coll. (feasible-step) $\downarrow$ \\", r"\hline"]
    cell = lambda v, best: rf"\textbf{{{v:.3f}}}" if best else f"{v:.3f}"                # noqa: E731
    for ds in SCENES:
        full, feas = [], []
        for s in SEEDS:
            f_, a_ = [], []
            for sc in load(ds, ctrl, s)["per_step"]:
                c = np.asarray(sc["collisions"], float); inf = np.asarray(sc["infeasible"], float); f_.append(c.mean())
                if (inf == 0).any():
                    a_.append(c[inf == 0].mean())
            full.append(np.mean(f_)); feas.append(np.mean(a_))
        f, a = float(np.mean(full)), float(np.mean(feas))
        L.append(rf"\texttt{{{ds}}} & {cell(f, f < a)} & {cell(a, a <= f)} \\")
    return "\n".join(L + [r"\hline", r"\end{tabular}"])


if __name__ == "__main__":
    os.makedirs(TABLES, exist_ok=True)
    st = {ds: {k: stats(ds, k) for k in {k for k, _ in MAIN} | {k for k, _, _ in ABL}} for ds in SCENES}
    for name, tex in (("table_2d_results.tex", table_main(st)), ("table_2d_ablation.tex", table_ablation(st)), ("table_2d_feasible_step.tex", table_feasible_step())):
        open(os.path.join(TABLES, name), "w").write(tex + "\n")
    json.dump(st, open(os.path.join(TABLES, "table_2d.json"), "w"), indent=1)
    print("wrote", TABLES)
