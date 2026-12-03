#!/usr/bin/env bash
# Safety-progress trade-off figure: FCP-MPC (soft) over the violation budget, CC-MPC over its risk level and step size.
#   Needs the runs of 2d_main.sh; adds 200 + 700 runs.   -> results/planar/tables/fig_tradeoff.pdf, tradeoff.json
source "$(dirname "$0")/_env.sh"
run "$PYTHON" $P2D/run_fcp.py --budget-sweep
run "$PYTHON" $P2D/run_baselines.py --cc-sweep
run "$PYTHON" $P2D/fig_tradeoff.py
