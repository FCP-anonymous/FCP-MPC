#!/usr/bin/env bash
# Open-loop analyses on ETH-UCY (no closed-loop runs needed).
#   field_coverage.py  held-out field coverage of the offline envelope   -> table_field_coverage.tex, table_field_coverage_horizon.tex
#   online_rules.py    online update rules, shift and drift streams      -> table_online_rules.tex, fig_online_rules_drift.pdf
#   early_late.py      early-to-late transfer of envelope and basis      -> early_late.md
# All outputs in results/planar/tables/.
source "$(dirname "$0")/_env.sh"
run "$PYTHON" $P2D/field_coverage.py
run "$PYTHON" $P2D/online_rules.py
run "$PYTHON" $P2D/early_late.py
