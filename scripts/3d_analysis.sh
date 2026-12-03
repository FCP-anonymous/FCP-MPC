#!/usr/bin/env bash
# Analyses in the 3D benchmark. Needs the envelopes and the FCP-MPC runs of 3d_main.sh. Outputs in results/quadrotor/tables/.
#   density_shift.py   field coverage when the obstacle density changes at deployment   -> table_density_shift.tex
#   local_coverage.py  coverage of the applied-step envelope near the robot              -> local_coverage.md
#   slack_update.py    FCP-MPC with the projection slack updated online (N_obs = 280)    -> slack_update.md
#   early_late.py      early-to-late stability of the residual field, noise x0.5 to x4   -> early_late_3d/
source "$(dirname "$0")/_env.sh"
run "$PYTHON" $P3D/density_shift.py
run "$PYTHON" $P3D/local_coverage.py
run "$PYTHON" $P3D/slack_update.py
run "$PYTHON" $P3D/slack_update.py --summary
run "$PYTHON" $P3D/slack_update.py --timing
run "$PYTHON" $P3D/early_late.py
