"""
Asynchronous wrapper for CameraDetector.

Runs YOLO inference in a background thread so the main control loop
is not blocked by the ~1 s camera detection latency.  The main loop
calls :meth:`submit` each frame with the latest sensor data, and
:meth:`get_result` to retrieve the most recent detection output.
"""

import threading
import copy
import time
import numpy as np

from fcp.detection.detection_utils import DetectionResult


class AsyncCameraDetector:
    """Run a ``CameraDetector`` in a dedicated background thread.

    Parameters
    ----------
    camera_detector : CameraDetector
        The (synchronous) camera detector to wrap.
    """

    def __init__(self, camera_detector):
        self._detector = camera_detector

        # Latest result produced by the background thread.
        self._result: DetectionResult = DetectionResult.empty()
        self._new_result: bool = False
        self._result_lock = threading.Lock()

        # Input data submitted by the main loop.
        self._input: dict | None = None
        self._input_lock = threading.Lock()
        self._has_input = threading.Event()

        self._running = False
        self._thread: threading.Thread | None = None
        # Profiling (read by the runners' per-frame timing log): wall time
        # of the last detector call and the submit time of the frame the
        # current result was computed from.
        self.last_infer_ms: float | None = None
        # a detector exception must not kill the thread silently: the
        # runner would then quietly degrade to lidar-only detection
        # (2026-08-26: every 2026-08-26 run did exactly that).
        self.error_count = 0
        self.last_error: str | None = None
        self._result_submit_time: float | None = None

    # ── lifecycle ─────────────────────────────────────────────────────

    def start(self):
        """Start the background detection thread."""
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Signal the background thread to stop and wait for it."""
        self._running = False
        self._has_input.set()  # unblock the thread if waiting
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    # ── main-loop interface ───────────────────────────────────────────

    def submit(self, rgb_image, depth_image, intrinsics, extrinsics,
               transformation=None, effective_range=float('inf'),
               lidar_points=None):
        """Provide the latest sensor data (non-blocking).

        The background thread will pick up the most recent submission
        when it finishes its current inference cycle.  Data is deep-copied
        so the caller can safely mutate its buffers afterwards.

        ``lidar_points`` ((N, 3) sensor-frame, from
        ``FrustumLocalizer.preprocess_cloud``) travels with the frame so
        that frustum localization uses the *capture-time* cloud and pose —
        image, depth, pose and points then all refer to the same instant
        regardless of the ~1 s inference latency.
        """
        data = {
            'rgb_image': rgb_image.copy() if rgb_image is not None else None,
            'depth_image': depth_image.copy() if depth_image is not None else None,
            'intrinsics': intrinsics,
            'extrinsics': extrinsics,
            'transformation': copy.deepcopy(transformation),
            'effective_range': effective_range,
            'lidar_points': (np.asarray(lidar_points).copy()
                             if lidar_points is not None else None),
            'submit_time': time.time(),
        }
        with self._input_lock:
            self._input = data
        self._has_input.set()

    def get_result(self):
        """Return ``(result, is_new)`` — the latest detection and whether
        it has been updated since the last call to :meth:`get_result`.
        """
        with self._result_lock:
            result = self._result
            is_new = self._new_result
            self._new_result = False
        return result, is_new

    def result_age(self):
        """Seconds since the frame behind the current result was submitted
        (None before the first result) -- the staleness of the boxes the
        control loop is about to use."""
        with self._result_lock:
            t = self._result_submit_time
        return None if t is None else time.time() - t

    # ── background thread ─────────────────────────────────────────────

    def _loop(self):
        while self._running:
            self._has_input.wait()
            if not self._running:
                break
            self._has_input.clear()

            with self._input_lock:
                data = self._input

            if data is None:
                continue

            t0 = time.perf_counter()
            try:
                result = self._detector(
                    rgb_image=data['rgb_image'],
                    depth_image=data['depth_image'],
                    intrinsics=data['intrinsics'],
                    extrinsics=data['extrinsics'],
                    transformation=data['transformation'],
                    effective_range=data['effective_range'],
                    lidar_points=data.get('lidar_points'),
                )
            except Exception:                      # noqa: BLE001
                import traceback
                self.error_count += 1
                self.last_error = traceback.format_exc()
                if self.error_count <= 3 or self.error_count % 50 == 0:
                    print('[AsyncCameraDetector] camera detector FAILED '
                          '(%d so far) -- running LIDAR-ONLY until it '
                          'recovers:\n%s' % (self.error_count, self.last_error),
                          flush=True)
                continue
            infer_ms = (time.perf_counter() - t0) * 1000.0

            with self._result_lock:
                self._result = result
                self._new_result = True
                self.last_infer_ms = infer_ms
                self._result_submit_time = data.get('submit_time')
