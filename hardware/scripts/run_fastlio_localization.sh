#!/usr/bin/env bash
# Start the 3D scan-to-map localizer (map -> odom, the AMCL replacement).
#
# PREREQS (run this INSIDE tmux, in the py39 conda env with the repo on
# PYTHONPATH):
#   * roslaunch launch/hw_localization_fastlio.launch    (FAST-LIO2 + RViz)
#   * the site's 3D map on the robot, e.g. ~/FCP-MPC/maps/site.pcd
#
# Usage:
#   ./scripts/run_fastlio_localization.sh [<map.pcd>]
#   MAP=~/FCP-MPC/maps/site.pcd INIT="3.2 -1.4 1.57" ./scripts/run_fastlio_localization.sh
#
# Config via env vars (all optional):
#   MAP=<pcd>          3D prior map (default: first arg, else newest fcp/maps/*.pcd)
#   INIT="x y yaw"     start pose in the map frame. Omit if the robot is parked
#                      where the mapping run started (the map origin).
#   GLOBAL_INIT=1      sweep headings for the first fix (unknown heading)
#   INIT_RADIUS=<m>    multi-start init: INIT is only accurate to within this
#                      many metres (marked spot, no physical marker). Searches
#                      an xy grid x headings and accepts only an unambiguous
#                      winner.
#   INIT_YAW_SPAN=<rad> limit that heading sweep to +-this around INIT's yaw
#                      (e.g. 0.8 when the parking direction is roughly known:
#                      several times faster, and far-away basins never enter
#                      the comparison).
#   RELOC_AFTER=<s>    auto-re-localize (multi-start around the current
#                      estimate) after this many seconds without an accepted
#                      match (default off)
#   ICP_RATE=<hz>      scan-to-map matches per second (default 2)
#   VOXEL=<m>          match resolution (default 0.25; 0.4 on a loaded CPU)
#   BODY="x y z yaw"   FAST-LIO body (IMU) frame in base_link
#                      (default "0.155 0 0.398 0" = this Jackal's Ouster mount)
#   PUBLISH_BASE_TF=1  publish map->base_link instead of map->odom (only when
#                      nothing else owns base_link)
#   EXTRA="..."        any further flags passed straight through

set -u
cd "$(dirname "$(readlink -f "$0")")/.."   # repo root

MAP="${1:-${MAP:-}}"
if [ -z "$MAP" ]; then
  MAP=$(ls -t fcp/maps/*.pcd 2>/dev/null | head -1)
fi
if [ -z "$MAP" ] || [ ! -f "$MAP" ]; then
  echo "no 3D map found. Pass one: $0 <map.pcd>   (or set MAP=...)"
  echo "Build one with launch/hw_mapping_fastlio.launch + fcp.run_joystick_mapping."
  exit 1
fi

BODY="${BODY:-0.155 0 0.398 0}"
read -r BX BY BZ BYAW <<< "$BODY"

ARGS="--map $MAP --body-x $BX --body-y $BY --body-z $BZ --body-yaw $BYAW"
[ -n "${INIT:-}" ]        && ARGS="$ARGS --init-pose $INIT"
[ "${GLOBAL_INIT:-0}" = "1" ] && ARGS="$ARGS --global-init"
[ -n "${INIT_RADIUS:-}" ] && ARGS="$ARGS --init-search-radius $INIT_RADIUS"
[ -n "${INIT_YAW_SPAN:-}" ] && ARGS="$ARGS --init-yaw-span $INIT_YAW_SPAN"
[ -n "${RELOC_AFTER:-}" ] && ARGS="$ARGS --relocalize-after $RELOC_AFTER"
[ -n "${ICP_RATE:-}" ]    && ARGS="$ARGS --icp-rate $ICP_RATE"
[ -n "${VOXEL:-}" ]       && ARGS="$ARGS --voxel $VOXEL"
[ "${PUBLISH_BASE_TF:-0}" = "1" ] && ARGS="$ARGS --publish-base-tf"
ARGS="$ARGS ${EXTRA:-}"

# Pre-flight: FAST-LIO2 must be publishing, or the node would sit waiting.
echo "-- checking FAST-LIO2 odometry (up to 5 s)..."
if timeout 5 rostopic echo -n1 /Odometry >/dev/null 2>&1; then
  echo "   /Odometry ok."
else
  echo "!! nothing on /Odometry. Is launch/hw_localization_fastlio.launch up,"
  echo "   and are /ouster/points and /ouster/imu publishing? Aborting."
  exit 1
fi

echo "== 3D localization =="
echo "   map=$MAP  init=${INIT:-map origin}  icp_rate=${ICP_RATE:-2} Hz"
set -x
exec python -m fcp.localization.fastlio_localization_node $ARGS
