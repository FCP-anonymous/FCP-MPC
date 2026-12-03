#!/usr/bin/env bash
# 2D (ETH-UCY) closed-loop results: main results table, online-adaptation ablation, feasible-step table.
#   350 runs (7 controllers x 5 scenes x 10 seeds, 3 evaluation windows each) + the sequential control-time pass.
#   -> results/planar/tables/table_2d_{results,ablation,feasible_step}.tex
source "$(dirname "$0")/_env.sh"
run "$PYTHON" $P2D/run_fcp.py            # held-out envelopes (15 windows) + the four FCP-MPC variants
run "$PYTHON" $P2D/run_baselines.py      # ACP-MPC, CC-MPC, ECP-MPC
run "$PYTHON" $P2D/run_timing.py         # control time: seed 0, one process at a time (run on an otherwise idle machine)
run "$PYTHON" $P2D/make_tables.py
