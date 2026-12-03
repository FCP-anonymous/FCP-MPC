#!/usr/bin/env bash
# Start the TensorRT YOLOv8 person-detection server on the Jackal (Xavier).
#
# Runs under the *system* python3.6 (JetPack's TensorRT bindings), NOT the
# py39 runner env.  The runners then use it with YOLO_BACKEND=trt, e.g.
#   YOLO_BACKEND=trt ./scripts/run_fcp_experiment.sh
# Engine build (once per Xavier, ~5 min):
#   /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --fp16 --workspace=1024 \
#       --saveEngine=yolov8n_fp16.engine
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
ENGINE="${ENGINE:-$HOME/yolo_trt/yolov8n_fp16.engine}"
SOCK="${YOLO_TRT_SOCKET:-/tmp/yolo_trt.sock}"
CONF="${YOLO_CONF:-0.5}"
[ -f "$ENGINE" ] || { echo "engine not found: $ENGINE (set ENGINE=...)"; exit 1; }
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}
# pip's aarch64 numpy (OpenBLAS) dies with 'Illegal instruction' on the
# Xavier's Carmel cores unless the core type is pinned.
export OPENBLAS_CORETYPE=ARMV8
if [ "${1:-}" = "--benchmark" ]; then
  exec /usr/bin/python3 fcp/detection/trt_yolo_server.py --engine "$ENGINE" --conf "$CONF" --benchmark "${@:2}"
fi
echo "== TRT YOLO server: engine=$ENGINE socket=$SOCK conf=$CONF"
exec /usr/bin/python3 fcp/detection/trt_yolo_server.py --engine "$ENGINE" --socket "$SOCK" --conf "$CONF"
