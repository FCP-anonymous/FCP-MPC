#!/usr/bin/env bash
# One FCP-MPC calibration session, end to end:
#   park + collect pedestrians  ->  extract the scenarios into the pool  ->
#   record the session in the good-sessions manifest  ->  (optionally) drop the log.
#
# PREREQS you keep up yourself (launch once, they stay up across sessions):
#   * conda env active (py39) with PYTHONPATH including the repo root
#   * a localization node running, matched to POSE_MODE below:
#       FASTLIO: roslaunch launch/hw_localization_fastlio.launch
#                + ./scripts/run_fastlio_localization.sh <site.pcd>  (own pane)
#       AMCL:  roslaunch launch/hw_localization.launch map:=<site.yaml>
#              + set the initial pose in RViz (2D Pose Estimate)
#       DLIO:  roslaunch direct_lidar_inertial_odometry dlio.launch
#   * run this INSIDE tmux so an SSH drop can't kill it:  tmux new -s exp
#
# Config via env vars (all optional):
#   POSE_MODE=fastlio|amcl|dlio  default fastlio (3D scan-to-map localization)
#   FRAMES=<n>             teleop-max-frames, default 18000 (~1 h at 5 Hz)
#   HORIZON=<n>            default 12
#   PREDICTOR=mlp|linear   predictor whose predictions are logged (and hence
#                          calibrated); default mlp, the run_fcp_experiment.sh
#                          default since 2026-11-14. Deploy the cache with the
#                          same PREDICTOR -- the runner refuses a mismatch.
#   MANIFEST=<path>        default fcp/ped_scenarios/good_sessions.txt (linear)
#                          / good_sessions_mlp.txt (mlp): one predictor per pool
#   KEEP_LOG=1             keep the raw data.pkl (default: delete it after extract)
#
# Usage:  ./scripts/collect_session.sh        (Ctrl-C to stop the drive early)

set -u
cd "$(dirname "$(readlink -f "$0")")/.."   # repo root (works from either checkout)

POSE_MODE="${POSE_MODE:-fastlio}"
FRAMES="${FRAMES:-18000}"
HORIZON="${HORIZON:-12}"
PREDICTOR="${PREDICTOR:-mlp}"
case "$PREDICTOR" in
  linear) MANIFEST="${MANIFEST:-fcp/ped_scenarios/good_sessions.txt}" ;;
  mlp)    MANIFEST="${MANIFEST:-fcp/ped_scenarios/good_sessions_mlp.txt}" ;;
  *) echo "PREDICTOR must be mlp or linear (got '$PREDICTOR')"; exit 1 ;;
esac
KEEP_LOG="${KEEP_LOG:-0}"

case "$POSE_MODE" in
  fastlio|amcl|dlio) POSE_ARGS="--localization $POSE_MODE" ;;
  *) echo "POSE_MODE must be fastlio, amcl or dlio (got '$POSE_MODE')"; exit 1 ;;
esac

echo "== FCP collection session =="
echo "   pose=$POSE_MODE  frames=$FRAMES  horizon=$HORIZON  predictor=$PREDICTOR"
echo "   manifest=$MANIFEST  keep_log=$KEEP_LOG"

# Pre-flight (map-based modes): the collector reads the map->base_link tf, so if
# the localizer is not up/seeded it would just hang at 'Waiting for tf'. Fail
# fast instead of wasting a whole parked session.
if [ "$POSE_MODE" = "amcl" ] || [ "$POSE_MODE" = "fastlio" ]; then
  echo "-- checking tf map->base_link (up to 5 s)..."
  if timeout 5 rosrun tf tf_echo map base_link 2>/dev/null | grep -q "Translation"; then
    echo "   tf ok."
  else
    echo "!! no map->base_link tf. Is the localizer up and seeded? (AMCL: set the"
    echo "   initial pose in RViz; 3D: check /fastlio_localization/status.)"
    echo "   Aborting (no session wasted)."
    exit 1
  fi
fi

# Remember the newest existing session log so we can tell which one is ours.
PREV="$(ls -td outputs/*/data.pkl 2>/dev/null | grep -v _mapping | head -1)"

echo "-- collecting. Park where people pass through; Ctrl-C to stop early."
echo "   (lean logging: empty corridor time is cheap; pedestrian-only sanity build at the end.)"
# NO_FRUSTUM=1: legacy camera localization (depth median) instead of the
# default frustum mode -- collection must match how the cache will be deployed.
EXTRA=""
[ "${NO_FRUSTUM:-0}" = "1" ] && EXTRA="--no-frustum-camera"
python fcp/tools/collect_hw_cp_cache.py --teleop --no-drive \
    --prediction-len "$HORIZON" --teleop-max-frames "$FRAMES" --pedestrian-only \
    --predictor "$PREDICTOR" $POSE_ARGS $EXTRA

# Identify the log this session just wrote.
LOG="$(ls -td outputs/*/data.pkl 2>/dev/null | grep -v _mapping | head -1)"
if [ -z "$LOG" ] || [ "$LOG" = "$PREV" ]; then
  echo "!! no new log was saved -- nothing to extract (did the collector start?)."
  exit 1
fi
TS="$(basename "$(dirname "$LOG")")"
echo "-- session log: $LOG  (ts=$TS)"

# Extract the pedestrian scenarios into the pool + record the session.
SCEN="fcp/ped_scenarios/scen_${TS}.pkl"
python fcp/tools/pedestrian_scenarios.py extract \
    --logs "$LOG" --horizon "$HORIZON" --predictor "$PREDICTOR" \
    --out "$SCEN" --append-to "$MANIFEST"

if [ "$KEEP_LOG" != "1" ]; then
  rm -f "$LOG"
  echo "-- removed the raw log to reclaim disk (scenarios kept in $SCEN)."
fi

N_SESS="$(grep -c '[^[:space:]]' "$MANIFEST" 2>/dev/null || echo 0)"
echo "== done. $N_SESS session(s) now pooled in $MANIFEST."
echo "   Build the cache when you have enough:  PREDICTOR=$PREDICTOR ./scripts/build_cache.sh"
