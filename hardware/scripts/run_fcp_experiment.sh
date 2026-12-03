#!/usr/bin/env bash
# Run ONE FCP-MPC navigation experiment on the Jackal.
# Replaces the long python invocation, e.g.:
#   python fcp/run_fcp_mpc.py --goal_x -7 --goal_y 0 \
#       --pose-msg tf --odom-topic /jackal_velocity_controller/odom
#
# PREREQS (launch once; they stay up across runs; run this INSIDE tmux):
#   * conda env (py39) active, PYTHONPATH includes the repo root
#   * a localization node matched to POSE_MODE below:
#       FASTLIO: roslaunch launch/hw_localization_fastlio.launch
#                + ./scripts/run_fastlio_localization.sh <site.pcd>   (own pane)
#                3D scan-to-map matching; the default for the corridor site,
#                where a 2D scan match is degenerate along the corridor.
#       AMCL:  roslaunch launch/hw_localization.launch map:=<site.yaml>
#              + set the initial pose in RViz (2D Pose Estimate)
#       DLIO:  roslaunch direct_lidar_inertial_odometry dlio.launch
#   * the deployment cache exists (auto-detected: the newest pedestrian-only cache of the
#     chosen predictor, e.g. fcp/cp_cache/site_pedonly_mlp.pkl for mlp)
#
# Usage:
#   ./scripts/run_fcp_experiment.sh <goal_x> <goal_y>   # e.g. ./scripts/run_fcp_experiment.sh -7 0
#   GOAL_X=-7 GOAL_Y=0 ./scripts/run_fcp_experiment.sh
#   ./scripts/run_fcp_experiment.sh                     # NO goal = RViz mode: goals come
#                                                       # from '2D Nav Goal' clicks (map
#                                                       # frame); re-click mid-run to
#                                                       # retarget, Ctrl-C ends the run
#
# Config via env vars (all optional):
#   POSE_MODE=fastlio|amcl|dlio  default fastlio (3D scan-to-map localization;
#                          fastlio and amcl both read the pose from tf, since
#                          both publish map->odom and wheel odom fills in
#                          between corrections)
#   CONSTRAINT=soft|hard   default soft  (paper's practical variant; hard = A/B baseline)
#   AFCP=legacy|field      default legacy
#   W_SAFETY=<n>           soft penalty weight (soft only; default 100 in code)
#   STATIC_MARGIN=<m>      extra wall clearance for the static check: around the Jackal
#                          rectangle (rect, default 0.15) or added to robot_rad (radius,
#                          default 0.1). LOWER it (e.g. 0.05) if the robot is boxed-in /
#                          "no safe path" in a narrow (~2 m) corridor.
#   ROBOT_RAD=<m>          robot bounding radius (default 0.4; Jackal circumscribed ~0.333,
#                          so 0.35 is a sane floor for tight corridors).
#   NO_ESCAPE=1            disable the boxed-in recovery creep (<= 0.15 m/s). It fires on
#                          ANY infeasible frame with an occupied cell (walls, and
#                          pedestrians, which are in the occupancy map too) within
#                          robot_rad + static_margin + 0.05 m. With CONSTRAINT=soft only
#                          the static filter can make a frame infeasible; with
#                          CONSTRAINT=hard a frame made infeasible by the CP constraint
#                          alone also creeps instead of stopping.
#   NO_CP=1                no-CP ablation: same pipeline with the conformal envelope off
#                          (raw predicted distance). NOT the SQP nominal (separate runner).
#   CACHE=<pkl>            explicit --cp-cache (default: auto-detect, see above)
#   NO_STATIC_MAP=1        map online only (skip the static-map prior)
#   MAX_LIN_ACC=<m/s^2>    linear acceleration cap on the commanded velocity
#                          (default 0.5 in the runner; 0 = unlimited/legacy).
#                          Abrupt velocity steps destabilise wheel odometry and
#                          the Jackal's velocity PID, so the MPC samples only
#                          rate-feasible control sequences.
#   MAX_ANG_ACC=<rad/s^2>  angular acceleration cap (default 1.0; 0 = unlimited).
#   TUNED_TRACKER=1        --tuned-tracker: Kalman tracker with the true loop dt (0.2 s)
#                          and a 0.15 m centroid std. With the legacy default a
#                          lidar-only pedestrian (no camera 'person' label) is
#                          essentially never classified dynamic, so the CP constraint
#                          never sees it.
#                          Collect any hardware CP cache with the same setting.
#   ROBUST_TRACKER=1       --robust-tracker: Huber-weighted Kalman update (use with
#                          TUNED_TRACKER=1). Opt-in; no measured effect on the
#                          11-09 logs.
#   ROUTE_ON_PRIOR=1       --route-on-prior: score rollouts by the static map's
#                          geodesic cost-to-go to the goal instead of straight-
#                          line distance (needs a static map; rebuilt on every
#                          RViz goal). Works with CONSTRAINT=soft and hard
#                          since 2026-11-14.
#   PREDICTOR=mlp|linear   --predictor. DEFAULT mlp since 2026-11-14 (the
#                          learned RegressionPredictor; site cache
#                          fcp/cp_cache/site_pedonly_mlp.pkl).
#                          PREDICTOR=linear = the paper's LinearPredictor -- use
#                          it with any linear cache (hallway_pedonly, hw_H*,
#                          site_pedonly) and for the paper baseline.
#                          The CP cache MUST be built with the same predictor;
#                          the runner now refuses a mismatch (override:
#                          ALLOW_PREDICTOR_MISMATCH=1).
#   ICS_BRAKE=1            inevitable-collision-state guard: every plan must be able
#                          to brake to rest (at the caps) without hitting the static
#                          map; Delta_i re-derived for the angular-acceleration cap.
#   STATIC_FOOTPRINT=radius  legacy static check (square filter of robot_rad +
#                          static margin); default rect = Jackal rectangle +
#                          static margin at each pose's heading
#   SOFT_PRIOR=1           --soft-prior: live lidar free space may release static-prior
#                          cells within the run (a prior wall the scan sees through,
#                          i.e. misplaced by localization error, stops blocking the
#                          planner); the map file is never changed.
#   STATIC_MAP=<pkl|yaml>  static-map prior (planner walls + detection background
#                          mask). Default maps/site_clean_ped_edit.yaml -- the cleaned
#                          corridor-site map in the SAME frame as the 3D localizer and
#                          the site_pedonly cache. It must be in the localizer's
#                          frame: the raw maps/map.yaml (= the raw scan map, a different
#                          frame) silently disabled the background mask on 2026-08-25,
#                          so every wall segment became a lidar detection.
#                          Overrides the cache-embedded map; STATIC_MAP="" restores that.

set -u
cd "$(dirname "$(readlink -f "$0")")/.."   # repo root (works from either checkout)

GOAL_X="${1:-${GOAL_X:-}}"
GOAL_Y="${2:-${GOAL_Y:-}}"
if [ -z "$GOAL_X" ] || [ -z "$GOAL_Y" ]; then
  # No goal given -> take goals from RViz's '2D Nav Goal' tool: the runner
  # waits for the first click, re-clicks retarget mid-run, and reaching a
  # goal holds for the next click (Ctrl-C ends the run).
  GOAL_ARGS="--goal-from-rviz"
  GOAL_DESC="RViz 2D Nav Goal (click in RViz; fixed frame must be 'map')"
else
  GOAL_ARGS="--goal_x $GOAL_X --goal_y $GOAL_Y"
  GOAL_DESC="($GOAL_X, $GOAL_Y)"
fi

POSE_MODE="${POSE_MODE:-fastlio}"
CONSTRAINT="${CONSTRAINT:-soft}"
AFCP="${AFCP:-legacy}"

case "$POSE_MODE" in
  fastlio|amcl|dlio) POSE_ARGS="--localization $POSE_MODE" ;;
  *) echo "POSE_MODE must be fastlio, amcl or dlio (got '$POSE_MODE')"; exit 1 ;;
esac

EXTRA=""
[ -n "${CACHE:-}" ]        && EXTRA="$EXTRA --cp-cache $CACHE"
STATIC_MAP="${STATIC_MAP-maps/site_clean_ped_edit.yaml}"
if [ -n "$STATIC_MAP" ]; then
  if [ ! -f "$STATIC_MAP" ]; then
    echo "!! STATIC_MAP '$STATIC_MAP' not found (cwd $(pwd)). Aborting."; exit 1
  fi
  EXTRA="$EXTRA --static-map $STATIC_MAP"
fi
[ -n "${STATIC_MARGIN:-}" ] && EXTRA="$EXTRA --static-margin $STATIC_MARGIN"
[ -n "${ROBOT_RAD:-}" ]    && EXTRA="$EXTRA --robot-rad $ROBOT_RAD"
[ "${NO_ESCAPE:-0}" = "1" ] && EXTRA="$EXTRA --no-escape"
[ "${NO_CP:-0}" = "1" ]    && EXTRA="$EXTRA --no-cp"
[ -n "${W_SAFETY:-}" ]     && EXTRA="$EXTRA --w_safety $W_SAFETY"
[ "${NO_STATIC_MAP:-0}" = "1" ] && EXTRA="$EXTRA --no-static-map"
[ -n "${MAX_LIN_ACC:-}" ]  && EXTRA="$EXTRA --max-lin-acc $MAX_LIN_ACC"
[ -n "${MAX_ANG_ACC:-}" ]  && EXTRA="$EXTRA --max-ang-acc $MAX_ANG_ACC"
[ "${ICS_BRAKE:-0}" = "1" ] && EXTRA="$EXTRA --ics-brake"
[ "${TUNED_TRACKER:-0}" = "1" ] && EXTRA="$EXTRA --tuned-tracker"
[ "${ROBUST_TRACKER:-0}" = "1" ] && EXTRA="$EXTRA --robust-tracker"
[ "${ROUTE_ON_PRIOR:-0}" = "1" ] && EXTRA="$EXTRA --route-on-prior"
PREDICTOR="${PREDICTOR:-mlp}"
EXTRA="$EXTRA --predictor $PREDICTOR"
[ "${ALLOW_PREDICTOR_MISMATCH:-0}" = "1" ] && EXTRA="$EXTRA --allow-predictor-mismatch"
[ "${SOFT_PRIOR:-0}" = "1" ] && EXTRA="$EXTRA --soft-prior"
[ -n "${STATIC_FOOTPRINT:-}" ] && EXTRA="$EXTRA --static-footprint $STATIC_FOOTPRINT"
# Legacy camera localization (depth median) instead of the default frustum
# mode -- for deploying caches calibrated before the 2026-08-24 change.
[ "${NO_FRUSTUM:-0}" = "1" ] && EXTRA="$EXTRA --no-frustum-camera"
# YOLO_BACKEND=trt (env, read by CameraDetector): TensorRT server, see
# scripts/run_yolo_trt.sh.

# Pre-flight for the map-based modes: the tf pose source needs map->base_link,
# so if the localizer is not up/seeded the runner would hang at 'Waiting for
# tf'. Fail fast instead.
if [ "$POSE_MODE" = "amcl" ] || [ "$POSE_MODE" = "fastlio" ]; then
  echo "-- checking tf map->base_link (up to 5 s)..."
  if timeout 5 rosrun tf tf_echo map base_link 2>/dev/null | grep -q "Translation"; then
    echo "   tf ok."
  elif [ "$POSE_MODE" = "fastlio" ]; then
    echo "!! no map->base_link tf. Is run_fastlio_localization.sh running and"
    echo "   seeded? Check its ~status topic:"
    echo "     rostopic echo -n1 /fastlio_localization/status"
    echo "   and that /Odometry (FAST-LIO2) is publishing. Aborting."
    exit 1
  else
    echo "!! no map->base_link tf. Is AMCL localized? Set the initial pose in RViz"
    echo "   (2D Pose Estimate) and check 'rostopic hz /scan'. Aborting."
    exit 1
  fi
  # A localizer that is up but has never matched publishes an odometry-only
  # transform; say so rather than letting a silently drifting run start.
  if [ "$POSE_MODE" = "fastlio" ]; then
    STATUS="$(timeout 3 rostopic echo -n1 -p /fastlio_localization/status 2>/dev/null | tail -1)"
    [ -n "$STATUS" ] && echo "   localizer: $STATUS"
    case "$STATUS" in
      *"last fix never"*) echo "!! the 3D localizer has never accepted a match"
                          echo "   (pose is FAST-LIO2 odometry only). Seed it with RViz"
                          echo "   '2D Pose Estimate' or restart it with INIT=\"x y yaw\"."
                          exit 1 ;;
    esac
  fi
fi

echo "== FCP-MPC experiment =="
echo "   goal=$GOAL_DESC  pose=$POSE_MODE  constraint=$CONSTRAINT  afcp=$AFCP"
echo "   cache=${CACHE:-auto (pedonly, $PREDICTOR)}   static_map=$([ "${NO_STATIC_MAP:-0}" = 1 ] && echo off || echo "${STATIC_MAP:-cache-embedded}")"
echo "   tracker: $([ "${TUNED_TRACKER:-0}" = 1 ] && echo 'tuned (TUNED_TRACKER=1)' || echo 'legacy (TUNED_TRACKER=1 to tune)')$([ "${ROBUST_TRACKER:-0}" = 1 ] && echo ' + robust update')  predictor: $PREDICTOR"
echo "   accel limits: lin=${MAX_LIN_ACC:-0.5 (default)} m/s^2  ang=${MAX_ANG_ACC:-1.0 (default)} rad/s^2  ics_brake=$([ "${ICS_BRAKE:-0}" = 1 ] && echo on || echo off)  route_on_prior=$([ "${ROUTE_ON_PRIOR:-0}" = 1 ] && echo on || echo off)"

set -x
exec python fcp/run_fcp_mpc.py \
    $GOAL_ARGS \
    --constraint "$CONSTRAINT" --afcp "$AFCP" \
    $POSE_ARGS $EXTRA --no_visualize
