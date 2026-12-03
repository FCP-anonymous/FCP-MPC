#!/usr/bin/env bash
# Everything, in dependency order. Finished runs are skipped, so the script can be restarted.
D="$(dirname "$0")"
bash "$D/2d_main.sh" && bash "$D/2d_tradeoff.sh" && bash "$D/2d_extra.sh" && bash "$D/2d_analysis.sh" && bash "$D/3d_main.sh" && bash "$D/3d_analysis.sh"
