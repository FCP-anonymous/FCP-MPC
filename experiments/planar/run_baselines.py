#!/usr/bin/env python3
"""Baselines on ETH-UCY under the protocol of the FCP rows: ACP-MPC, CC-MPC and ECP-MPC, same planner, 10 sampler seeds, every method
starting at step 0 of each evaluation window.

    python run_baselines.py              # 150 runs                                   -> results/planar/runs/{scene}_{controller}__s{seed}.json
    python run_baselines.py --cc-sweep   # CC-MPC over its risk level and step size (trade-off figure)
                                         #   -> ...cc__eps{e}__s{seed}.json (step size 5000), ...cc__gamma{g}-eps{e}__s{seed}.json
"""
import os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, SCENES, SEEDS, BASELINES, run_all

EPS = ["-3.0", "-2.5", "-1.5", "-1.0", "-0.5"]                  # risk level at step size 5000 (-2.0 is the main run)
GAMMAS, EPS_GAMMA = ["1000", "100", "10"], ["-3.0", "-2.0", "-1.0"]

if __name__ == "__main__":
    os.makedirs(RUNS, exist_ok=True)
    if "--cc-sweep" in sys.argv:
        jobs = [dict(ds=d, ctrl="cc", seed=s, tag=f"__eps{e}", extra=("--cc-eps", e)) for d, e, s in itertools.product(SCENES, EPS, SEEDS)]
        jobs += [dict(ds=d, ctrl="cc", seed=s, tag=f"__gamma{g}-eps{e}", extra=("--cc-eta", g, "--cc-eps", e))
                 for d, g, e, s in itertools.product(SCENES, GAMMAS, EPS_GAMMA, SEEDS)]
    else:
        jobs = [dict(ds=d, ctrl=c, seed=s) for d, c, s in itertools.product(SCENES, BASELINES, SEEDS)]
    run_all(jobs)
