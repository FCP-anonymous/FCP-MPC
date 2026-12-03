#!/usr/bin/env python3
"""TensorRT YOLOv8 person-detection server for the Jetson (system python3.6).

Why this exists: the runner env (py39) has a CPU-only torch -- there is no
CUDA torch for Python 3.9 on JetPack 4.4 (CUDA 10.2), so ``ultralytics``
runs yolov8n on the CPU at ~600 ms/frame.  JetPack ships TensorRT 7.1 with
python3.6 bindings, so the network is exported to ONNX (opset 11, 480x640)
on a workstation, built into an FP16 engine on the Xavier with ``trtexec``,
and served from this process over a UNIX socket.  ``CameraDetector`` in the
runner talks to it through ``trt_yolo_client.TRTYoloClient``
(``--yolo-backend trt``); the rest of the perception pipeline is untouched.

Dependencies: ``tensorrt`` (JetPack), ``numpy``, ``libcudart`` via ctypes
(no pycuda -- the root filesystem is full and pycuda needs a build).

Protocol (little-endian, one request per connection message):
  request : uint32 H, uint32 W, uint32 C, then H*W*C uint8 BGR pixels
  reply   : uint32 N, then N x float32[6] = x1, y1, x2, y2, conf, cls
Person only (COCO class 0) after confidence threshold + NMS, in the
*original* image's pixel coordinates.

    python3 fcp/detection/trt_yolo_server.py \
        --engine ~/yolo_trt/yolov8n_fp16.engine \
        --socket /tmp/yolo_trt.sock [--conf 0.5 --iou 0.7 --benchmark]
"""
import argparse
import ctypes
import os
import socket
import struct
import sys
import time

import numpy as np

# ── CUDA runtime via ctypes ─────────────────────────────────────────────

_CUDART = None


def cudart():
    global _CUDART
    if _CUDART is None:
        for name in ('libcudart.so.10.2', 'libcudart.so'):
            try:
                _CUDART = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if _CUDART is None:
            raise RuntimeError('libcudart not found')
        _CUDART.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                       ctypes.c_size_t]
        _CUDART.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.c_int]
        _CUDART.cudaFree.argtypes = [ctypes.c_void_p]
    return _CUDART


H2D, D2H = 1, 2


def _check(err, what):
    if err != 0:
        raise RuntimeError('%s failed: cudaError %d' % (what, err))


def cuda_malloc(nbytes):
    p = ctypes.c_void_p()
    _check(cudart().cudaMalloc(ctypes.byref(p), nbytes), 'cudaMalloc')
    return p


def cuda_memcpy(dst, src, nbytes, kind):
    _check(cudart().cudaMemcpy(dst, src, nbytes, kind), 'cudaMemcpy')


# ── engine ──────────────────────────────────────────────────────────────

class TRTYolo:
    def __init__(self, engine_path, conf=0.5, iou=0.7, person_class=0):
        import tensorrt as trt
        self.trt = trt
        self.conf, self.iou, self.person_class = conf, iou, person_class
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.in_idx = [i for i in range(self.engine.num_bindings)
                       if self.engine.binding_is_input(i)][0]
        self.out_idx = [i for i in range(self.engine.num_bindings)
                        if not self.engine.binding_is_input(i)][0]
        self.in_shape = tuple(self.engine.get_binding_shape(self.in_idx))
        self.out_shape = tuple(self.engine.get_binding_shape(self.out_idx))
        self.in_h, self.in_w = self.in_shape[2], self.in_shape[3]
        self.h_in = np.empty(self.in_shape, np.float32)
        self.h_out = np.empty(self.out_shape, np.float32)
        self.d_in = cuda_malloc(self.h_in.nbytes)
        self.d_out = cuda_malloc(self.h_out.nbytes)
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.in_idx] = self.d_in.value
        self.bindings[self.out_idx] = self.d_out.value

    def preprocess(self, bgr):
        """Letterbox (top-left anchored, gray pad) BGR uint8 -> NCHW float."""
        h, w = bgr.shape[:2]
        s = min(self.in_h / h, self.in_w / w)
        nh, nw = int(round(h * s)), int(round(w * s))
        if (nh, nw) != (h, w):
            import cv2
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
        canvas[:nh, :nw] = bgr
        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        self.h_in[0] = rgb.transpose(2, 0, 1)
        return s

    def infer(self, bgr):
        s = self.preprocess(bgr)
        cuda_memcpy(self.d_in, self.h_in.ctypes.data, self.h_in.nbytes, H2D)
        self.ctx.execute_v2(self.bindings)
        cuda_memcpy(self.h_out.ctypes.data, self.d_out, self.h_out.nbytes, D2H)
        return self.postprocess(self.h_out[0], s, bgr.shape[:2])

    def postprocess(self, out, scale, hw):
        """(84, N): cx, cy, w, h, 80 class scores -> person boxes (M, 6)."""
        scores = out[4 + self.person_class]
        keep = scores >= self.conf
        if not keep.any():
            return np.empty((0, 6), np.float32)
        box = out[:4, keep].T
        sc = scores[keep]
        xyxy = np.column_stack([box[:, 0] - box[:, 2] / 2, box[:, 1] - box[:, 3] / 2,
                                box[:, 0] + box[:, 2] / 2, box[:, 1] + box[:, 3] / 2])
        xyxy /= scale
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, hw[1])
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, hw[0])
        order = nms(xyxy, sc, self.iou)
        return np.column_stack([xyxy[order], sc[order],
                                np.full(len(order), self.person_class,
                                        np.float32)]).astype(np.float32)


def nms(boxes, scores, iou_thr):
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (a + b - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.array(keep, int)


# ── socket server ───────────────────────────────────────────────────────

def _recvall(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def serve(model, path):
    if os.path.exists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    os.chmod(path, 0o666)
    srv.listen(2)
    print('[trt_yolo_server] serving on %s (input %dx%d)'
          % (path, self_w(model), model.in_h))
    sys.stdout.flush()
    while True:
        conn, _ = srv.accept()
        try:
            while True:
                hdr = _recvall(conn, 12)
                if hdr is None:
                    break
                h, w, c = struct.unpack('<III', hdr)
                raw = _recvall(conn, h * w * c)
                if raw is None:
                    break
                img = np.frombuffer(raw, np.uint8).reshape(h, w, c)
                t0 = time.time()
                det = model.infer(img)
                dt = (time.time() - t0) * 1000.0
                conn.sendall(struct.pack('<If', len(det), dt)
                             + det.astype('<f4').tobytes())
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            conn.close()


def self_w(model):
    return model.in_w


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--engine', required=True)
    ap.add_argument('--socket', default='/tmp/yolo_trt.sock')
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--iou', type=float, default=0.7)
    ap.add_argument('--benchmark', action='store_true',
                    help='time N inferences on a synthetic frame and exit')
    ap.add_argument('--image', default=None, help='with --benchmark: a jpg/png to run')
    a = ap.parse_args()
    model = TRTYolo(a.engine, conf=a.conf, iou=a.iou)
    if a.benchmark:
        if a.image:
            import cv2
            img = cv2.imread(a.image)
        else:
            img = np.random.randint(0, 255, (480, 640, 3), np.uint8)
        for _ in range(5):
            model.infer(img)
        n = 50
        t = time.time()
        for _ in range(n):
            det = model.infer(img)
        print('TRT %s %dx%d: %.1f ms/frame end-to-end (pre+infer+post); '
              'last frame %d persons' % (os.path.basename(a.engine), model.in_w,
                                          model.in_h, (time.time() - t) / n * 1000,
                                          len(det)))
        for d in det[:5]:
            print('  ', np.round(d, 2))
        return
    serve(model, a.socket)


if __name__ == '__main__':
    main()
