"""Client side of ``trt_yolo_server`` (py39 runner env, no torch needed).

``TRTYoloClient(socket_path)(bgr) -> (xyxy (N, 4) float, conf (N,), cls (N,))``
in the image's pixel coordinates -- the same triple ``CameraDetector``
extracts from an ``ultralytics`` result.  Reconnects lazily; a server that
is down raises ``ConnectionError`` on the call so the caller can fall back.
"""
import socket
import struct

import numpy as np


class TRTYoloClient:
    def __init__(self, socket_path='/tmp/yolo_trt.sock', timeout=2.0):
        self.path = socket_path
        self.timeout = timeout
        self.sock = None
        self.last_infer_ms = None

    def _connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.path)
        self.sock = s

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _recvall(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError('trt_yolo_server closed the connection')
            buf.extend(chunk)
        return bytes(buf)

    def __call__(self, bgr):
        img = np.ascontiguousarray(bgr, dtype=np.uint8)
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        try:
            if self.sock is None:
                self._connect()
            self.sock.sendall(struct.pack('<III', h, w, c) + img.tobytes())
            n, ms = struct.unpack('<If', self._recvall(8))
            det = np.frombuffer(self._recvall(n * 24), '<f4').reshape(n, 6)
        except (OSError, ConnectionError) as e:
            self.close()
            raise ConnectionError('trt_yolo_server unavailable at %s: %s'
                                  % (self.path, e))
        self.last_infer_ms = float(ms)
        return det[:, :4].copy(), det[:, 4].copy(), det[:, 5].astype(int)
