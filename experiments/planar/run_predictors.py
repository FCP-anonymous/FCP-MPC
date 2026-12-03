#!/usr/bin/env python3
"""FCP-MPC with other trajectory predictors: AgentFormer and MoFlow in place of Trajectron++, the envelope recalibrated on each predictor's
residuals, everything else as in the results table (no online update). The forecasts are stored in planar/predictions/{agentformer,moflow}/.

    python run_predictors.py     -> results/planar/runs/{scene}_{controller}__{predictor}__s{seed}.json, results/planar/tables/predictors.md
"""
import os, sys, itertools, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, PLANAR, RUNS, TABLES, SCENES, SEEDS, WINDOWS, STEPS, HORIZON, P, K, ALPHA, run_all, window_grid, predictions, load

PREDICTORS = ["agentformer", "moflow"]; CTRLS = ["fcp-hard-nonadaptive", "fcp-soft-nonadaptive"]


def envelope(job):
    pr, ds, b = job; sys.path[:0] = [ROOT, PLANAR]
    import calib_2d as C
    data = predictions(ds, pr); X, Y, c = window_grid(ds, b, data)
    C.calibrate(data, f"{ds}-{pr}", b, STEPS[ds], X, Y, c, HORIZON, P, K, ALPHA)          # cache keyed by scene and predictor, as in the simulator
    return job


if __name__ == "__main__":
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as ex:
        list(ex.map(envelope, [(pr, d, b) for pr in PREDICTORS for d in SCENES for b in WINDOWS[d]]))
    os.makedirs(RUNS, exist_ok=True)
    run_all(dict(ds=d, ctrl=c, seed=s, tag=f"__{pr}", extra=("--predictor", pr)) for pr, d, c, s in itertools.product(PREDICTORS, SCENES, CTRLS, SEEDS))
    L = ["# FCP-MPC with three predictors: collision rate / goal reached %", "", "| scene | variant | Trajectron++ | AgentFormer | MoFlow |", "|---|---|---|---|---|"]
    mean = {}
    for ds, c in itertools.product(SCENES, CTRLS):
        cells = []
        for tag in ("", "__agentformer", "__moflow"):
            D = [load(ds, c, s, tag) for s in SEEDS]; col = np.mean([np.mean(d["collision"]) for d in D]); reach = 100 * np.mean([t < STEPS[ds] for d in D for t in d["time"]])
            cells.append(f"{col:.3f} / {reach:.0f}"); mean.setdefault((c, tag), []).append((col, reach))
        L.append(f"| {ds} | {c.split('-')[1]} | " + " | ".join(cells) + " |")
    for c in CTRLS:
        L.append(f"| mean | {c.split('-')[1]} | " + " | ".join("{:.3f} / {:.0f}".format(*np.mean(mean[c, t], axis=0)) for t in ("", "__agentformer", "__moflow")) + " |")
    os.makedirs(TABLES, exist_ok=True); open(os.path.join(TABLES, "predictors.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
