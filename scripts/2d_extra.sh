#!/usr/bin/env bash
# Numbers quoted in the text of the 2D section. Needs the runs of 2d_main.sh.
#   * constraint evaluated at the nearest grid point with the margin delta_d (200 runs)
#   * FCP-MPC (hard) with the time-to-goal objective (50 runs)
#   * share of runs that reach the goal without a collision step             -> results/planar/tables/summary.md
#   * AgentFormer and MoFlow forecasts in place of Trajectron++ (200 runs)   -> results/planar/tables/predictors.md
source "$(dirname "$0")/_env.sh"
run "$PYTHON" $P2D/run_fcp.py --grid-margin
run "$PYTHON" $P2D/run_fcp.py --time-cost
run "$PYTHON" $P2D/summarize.py
run "$PYTHON" $P2D/run_predictors.py
