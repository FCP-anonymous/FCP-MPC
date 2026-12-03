# Sourced by the other scripts: run from the repository root with the interpreter given in $PYTHON (default: python).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
P2D="experiments/planar"
P3D="experiments/quadrotor"
run() { echo "+ $*" >&2; "$@"; }
