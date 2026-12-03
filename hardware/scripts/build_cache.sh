#!/usr/bin/env bash
# Build the pooled pedestrian-only CP cache from the good-sessions manifest.
# Run this once you have accumulated enough sessions with collect_session.sh
# (the build prints the pooled scenario count and whether the envelope grows
# with the horizon -- a healthy cache grows; too few scenarios shrink/warn).
#
# Config via env vars (all optional):
#   HORIZON=<n>        default 12  (must match how the sessions were extracted)
#   PREDICTOR=mlp|linear  default mlp (as collect_session.sh); picks the default
#                      MANIFEST/OUT below and makes the build refuse sessions
#                      collected with the other predictor.
#   MANIFEST=<path>    default fcp/ped_scenarios/good_sessions.txt (linear)
#                      / good_sessions_mlp.txt (mlp)
#   STATIC_MAP=<map>   default = the ROS map AMCL localizes against: newest maps/*.yaml
#                      (map_server .yaml + .pgm), else newest fcp/maps/*.pkl. Embedding the
#                      SAME map AMCL uses makes the planner's static prior byte-aligned with
#                      AMCL (avoids the "no safe path" boxing-in). Accepts .yaml or .pkl.
#   OUT=<pkl>          default fcp/cp_cache/hallway_pedonly.pkl (linear)
#                      / hallway_pedonly_mlp.pkl (mlp)
#   MAX_SAMPLES=<n>    default 0 = use ALL pooled (sanity-passing) scenarios, no
#                      random subsampling. Set a positive n only to cap the fit
#                      for a quick build (larger pools -> more RAM/time: the
#                      residual tensor is ~0.79 MB per scenario).
#
# Usage:  ./scripts/build_cache.sh

set -u
cd "$(dirname "$(readlink -f "$0")")/.."   # repo root

HORIZON="${HORIZON:-12}"
PREDICTOR="${PREDICTOR:-mlp}"
case "$PREDICTOR" in
  linear) MANIFEST="${MANIFEST:-fcp/ped_scenarios/good_sessions.txt}"
          OUT="${OUT:-fcp/cp_cache/hallway_pedonly.pkl}" ;;
  mlp)    MANIFEST="${MANIFEST:-fcp/ped_scenarios/good_sessions_mlp.txt}"
          OUT="${OUT:-fcp/cp_cache/hallway_pedonly_mlp.pkl}" ;;
  *) echo "PREDICTOR must be mlp or linear (got '$PREDICTOR')"; exit 1 ;;
esac
# default to the ROS map AMCL uses (maps/*.yaml) so the embedded prior is byte-identical to
# AMCL's map; else the newest fcp/maps/*.pkl. (fcp/maps/*.pkl may be a stale older map!)
if [ -z "${STATIC_MAP:-}" ]; then
  STATIC_MAP="$(ls -t maps/*.yaml 2>/dev/null | head -1)"
  [ -z "$STATIC_MAP" ] && STATIC_MAP="$(ls -t fcp/maps/*.pkl 2>/dev/null | head -1)"
fi
MAX_SAMPLES="${MAX_SAMPLES:-0}"   # 0 = use every sanity-passing scenario (no subsample)

[ -f "$MANIFEST" ] || { echo "no manifest at $MANIFEST -- run a session first"; exit 1; }

SM_ARG=""
if [ -n "$STATIC_MAP" ] && [ -f "$STATIC_MAP" ]; then
  SM_ARG="--static-map $STATIC_MAP"
  echo "-- embedding static map: $STATIC_MAP  (must match the AMCL pgm/yaml's mapping run)"
else
  echo "(no static map found in fcp/maps/ -- building WITHOUT an embedded prior; the planner"
  echo " will map online, or pass STATIC_MAP=<pkl>)"
fi

echo "== building pooled $PREDICTOR cache from $MANIFEST -> $OUT"
python fcp/tools/pedestrian_scenarios.py build \
    --manifest "$MANIFEST" --horizon "$HORIZON" --predictor "$PREDICTOR" \
    --max-calibration-samples "$MAX_SAMPLES" $SM_ARG --out-cache "$OUT"
