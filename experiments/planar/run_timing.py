#!/usr/bin/env python3
"""Control time of the seven 2D controllers: seed 0, one process at a time, in one session (run on an otherwise idle machine).
The 10-seed runs are executed in parallel, so their timings are not comparable.

    python run_timing.py        -> results/planar/timing/{scene}_{controller}__s0.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TIMING, SCENES, BASELINES, FCP, runner

if __name__ == "__main__":
    os.makedirs(TIMING, exist_ok=True)
    runner("eth", "cc", 0, tag="__warmup", out=os.path.join(TIMING, "discard"))        # the first run of a session is not used
    for ds in SCENES:
        for c in BASELINES + FCP:
            print(ds, c, "ok" if runner(ds, c, 0, out=TIMING) == 0 else "FAILED", flush=True)
