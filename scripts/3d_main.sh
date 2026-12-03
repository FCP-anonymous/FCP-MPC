#!/usr/bin/env bash
# 3D quadrotor benchmark: results table at N_obs = 50 and 280 (5 controllers x 17 seeds x 2 densities = 170 episodes).
#   -> results/quadrotor/tables/table_3d_results.tex, table_3d.md
# The runs are in real time: the number of planning periods a solve occupies comes from the control-time pass, so the rows of
# ECP-MPC and ACP-MPC depend on the machine. To use the control times measured for the paper instead of measuring them here:
#     REFERENCE_TIMING=1 scripts/3d_main.sh
source "$(dirname "$0")/_env.sh"
run "$PYTHON" quadrotor/calib_3d.py --n-obs 50 280                      # offline envelopes (60 calibration episodes per density)
if [ "${REFERENCE_TIMING:-0}" = "1" ]; then
  mkdir -p results/quadrotor/timing && cp reference/quadrotor/timing/*.json results/quadrotor/timing/
else
  run "$PYTHON" $P3D/run_table.py --timing                              # sequential, one BLAS thread (run on an otherwise idle machine)
fi
run "$PYTHON" $P3D/run_table.py
run "$PYTHON" $P3D/make_table.py
