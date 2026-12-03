#!/usr/bin/env bash
# Quick check of the installation (a few minutes): the seven 2D controllers on one scene with one seed, and one 3D episode.
# Outputs go to results/smoke/. The envelopes it fits are cached under results/ and reused by the other scripts.
source "$(dirname "$0")/_env.sh"
OUT="$PWD/results/smoke"; mkdir -p "$OUT"
for c in acp-mpc cc ecp-mpc fcp-hard-nonadaptive fcp-soft-nonadaptive fcp-hard-adaptive fcp-soft-adaptive; do
  (cd planar && run "$PYTHON" runner_2d.py --dataset eth --controller "$c" --seed 0 --out-suffix __s0 --out-dir "$OUT" --traj-dir "$OUT/traj" > /dev/null)
done
run "$PYTHON" quadrotor/calib_3d.py --n-obs 50 > /dev/null
(cd quadrotor && run "$PYTHON" - <<'PY'
import benchmark as B
r = B.run_episode("FCP-MPC (soft)", 20, 50)
print("3D episode:", {k: r["metrics"][k] for k in ("steps", "reached_goal", "collision_rate")})
PY
)
"$PYTHON" - "$OUT" <<'PY'
import sys, json, glob, os
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    d = json.load(open(f)); print(f"{d['controller']:22s} steps per window {d['time']}  collision rate {[round(c, 3) for c in d['collision']]}")
PY
