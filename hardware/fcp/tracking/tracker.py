from collections import deque
from typing import Any, Dict, List, NewType
import numpy as np
from scipy.optimize import linear_sum_assignment
from fcp.detection.detection_utils import DetectionResult

ObjectID = NewType('TrackingID', int)  # type alias for object id

_DYNAMIC_LABELS = {'person', 'pedestrian', 'bicycle', 'dog'}

# --robust-tracker threshold on the normalised innovation (KalmanTracker.huber_c).
# c = 1..3 all measured the same on the 11-09 logs (snaps are rare there):
# the development notes (not included).
ROBUST_HUBER_C = 2.0

def is_dynamic(track, vel_threshold=0.3, cov_threshold=0.5, min_age=3,
               max_extent=1.2):
    """
    Classify a tracked object as dynamic or static based on its
    Kalman-filtered velocity, covariance, and camera-derived semantic label.

    - Camera-confirmed dynamic labels (e.g. 'person') are trusted as
      dynamic if they show any non-trivial motion.
    - Lidar-only detections (label=None) require confident velocity
      evidence to avoid false positives from noisy static clusters.
    - Size gate: the dynamic classes here are pedestrian-sized, so a track
      whose recent detection boxes exceed ``max_extent`` [m] can only be
      structure (wall / shelf arc) or a cluster merged with structure —
      static regardless of apparent velocity or label.  This complements
      the static-map background mask, which cannot see unmapped structure.
    """
    traj = track.trajectory
    if len(traj) < 2:
        return False

    extents = getattr(track, 'extents', None)
    if extents and max(extents) > max_extent:
        return False

    # Use the Kalman filter's velocity estimate (ego-motion invariant,
    # filtered) instead of raw trajectory differences which are noisy
    # due to localization jitter.
    kalman_speed = np.linalg.norm(track.x[2:4])

    # Velocity covariance trace — high values mean we are uncertain
    # about the velocity estimate, so we should NOT trust it as dynamic.
    cov_trace = np.trace(track.P[2:4, 2:4])

    has_dynamic_label = (track.label is not None
                         and track.label.lower() in _DYNAMIC_LABELS)

    if has_dynamic_label:
        # Camera confirmed — use a relaxed velocity gate
        return kalman_speed >= 0.1

    # Lidar-only — require both confident AND fast to classify as dynamic.
    # Young tracks with high covariance default to static.
    if len(traj) < min_age:
        return False
    if cov_trace > cov_threshold:
        return False
    return kalman_speed >= vel_threshold

def cv_process_noise(dt, accel_std):
    """Piecewise-white-noise process noise for a constant-velocity model.

    The standard discretization of an unknown acceleration of std
    ``accel_std`` held over one step, for state [x, y, vx, vy]:

        Q = accel_std^2 * [[dt^4/4,      0, dt^3/2,      0],
                           [     0, dt^4/4,      0, dt^3/2],
                           [dt^3/2,      0,   dt^2,      0],
                           [     0, dt^3/2,      0,   dt^2]]

    The legacy ``Q = I * 0.01`` is isotropic in position and velocity,
    which both over-trusts position and starves the velocity state.
    """
    q = np.zeros((4, 4))
    for i in (0, 1):
        q[i, i] = dt ** 4 / 4.0
        q[i, i + 2] = q[i + 2, i] = dt ** 3 / 2.0
        q[i + 2, i + 2] = dt ** 2
    return q * float(accel_std) ** 2


# KalmanTracker: SORT-style individual track
class KalmanTracker:
    def __init__(self, initial_position, dt=0.1, label=None,
                 meas_std=None, accel_std=1.0, p0=10.0, huber_c=None):
        """
        huber_c : float, optional
            Robust update (2026-11-10, ``--robust-tracker``).  When the
            normalised innovation d = sqrt(y^T S^-1 y) exceeds ``huber_c``,
            the measurement covariance is inflated by d / huber_c before the
            gain is computed -- the Huber weight on a Gaussian update.  A
            single 0.3-0.7 m centroid snap (cluster merging with a wall,
            partial view) then moves the state by a bounded amount instead
            of rotating the velocity; a sustained change still gets through
            within a few updates.  ``None`` = the plain Kalman update
            (bit-identical).
        meas_std : float, optional
            Std [m] of the detection centroid.  ``None`` keeps the legacy
            ``R = I * 1.0`` -- a **1 m** std on a lidar cluster centroid,
            which leaves the velocity covariance permanently above
            ``is_dynamic``'s ``cov_threshold`` (measured median
            tr(P_vv) = 1.67 vs a 0.5 gate), so lidar-only tracks can
            essentially never be classified dynamic.  Passing a realistic
            value also switches Q to :func:`cv_process_noise`.
        accel_std : float
            Pedestrian acceleration std [m/s^2] for that Q.  Ignored while
            ``meas_std`` is None.
        """
        self.dt = dt
        self.huber_c = None if huber_c is None else float(huber_c)
        self.x = np.array([initial_position[0], initial_position[1], 0, 0], dtype=float)
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
        self.P = np.eye(4) * float(p0)
        if meas_std is None:                       # legacy, bit-identical
            self.Q = np.eye(4) * 0.01
            self.R = np.eye(2) * 1.0
        else:
            self.Q = cv_process_noise(dt, accel_std)
            self.R = np.eye(2) * float(meas_std) ** 2
        self.time_since_update = 0
        self.id = None
        self.trajectory = [np.array(initial_position, dtype=float)]
        self.label = label  # camera-derived semantic label (e.g. 'person')
        # max(w, h) of the last few matched detection boxes (size gate input)
        self.extents = deque(maxlen=5)

    def note_extent(self, extent):
        if extent is not None and extent > 0:
            self.extents.append(float(extent))

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.time_since_update += 1
        pred = self.x[:2].copy()
        self.trajectory.append(pred)
        return pred

    def update(self, measurement):
        z = np.array(measurement, dtype=float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        if self.huber_c is not None:
            d = float(np.sqrt(max(y @ np.linalg.solve(S, y), 0.0)))
            if d > self.huber_c:
                S = self.H @ self.P @ self.H.T + self.R * (d / self.huber_c)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P
        self.time_since_update = 0
        self.trajectory[-1] = self.x[:2].copy()


class Tracker:
    """
    SORT-style Kalman-filter-based multi-object tracker.

    Accepts a DetectionResult, returns (trajectories, object_types).
    """

    def __init__(self, max_age=3, dist_threshold=1.0, dt=0.1,
                 meas_std=None, accel_std=1.0, huber_c=None):
        """``dt`` MUST be the control-loop period.  The 0.1 default is the
        legacy value and is wrong for the 0.2 s hardware/sim loop -- passing
        the true dt alone recovers 16.5 points of dynamic recall.  See
        ``KalmanTracker`` for ``meas_std`` / ``accel_std`` / ``huber_c``."""
        self.max_age = max_age
        self.dist_threshold = dist_threshold
        self.dt = dt
        self.meas_std = meas_std
        self.accel_std = accel_std
        self.huber_c = huber_c
        self.tracks: List[KalmanTracker] = []
        self.next_id = 0

    def __call__(self, detection_result: DetectionResult):
        det_positions = detection_result.positions   # (N, 2) ndarray
        det_labels = detection_result.labels         # list of str|None
        det_extents = [max(d.box.w, d.box.h) if getattr(d, 'box', None)
                       is not None else None
                       for d in detection_result.detections]

        if len(det_positions) == 0:
            for track in self.tracks:
                track.predict()
            trajectories = {track.id: np.array(track.trajectory) for track in self.tracks}
            object_types = {track.id: ('dynamic' if is_dynamic(track) else 'static') for track in self.tracks}
            return trajectories, object_types

        # Predict all existing tracks
        predicted_positions = []
        for track in self.tracks:
            pred = track.predict()
            predicted_positions.append(pred)
        if len(predicted_positions) > 0:
            predicted_positions = np.array(predicted_positions)  # (num_tracks, 2)
        else:
            predicted_positions = np.empty((0, 2))

        # Cost matrix: Euclidean distance between predicted positions and detections
        if predicted_positions.shape[0] > 0:
            cost_matrix = np.linalg.norm(predicted_positions[:, None, :] - det_positions[None, :, :], axis=2)
        else:
            cost_matrix = np.empty((0, det_positions.shape[0]))

        # Hungarian assignment
        if cost_matrix.size > 0:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        else:
            row_ind, col_ind = np.array([]), np.array([])

        assigned_tracks = set()
        assigned_detections = set()
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] > self.dist_threshold:
                continue
            self.tracks[r].update(det_positions[c])
            self.tracks[r].note_extent(det_extents[c])
            # Update label if camera provides one (keep last known label otherwise)
            if det_labels[c] is not None:
                self.tracks[r].label = det_labels[c]
            assigned_tracks.add(r)
            assigned_detections.add(c)

        # Unassigned detections: create new tracks
        for i in range(det_positions.shape[0]):
            if i not in assigned_detections:
                new_track = KalmanTracker(det_positions[i], dt=self.dt,
                                          label=det_labels[i],
                                          meas_std=self.meas_std,
                                          accel_std=self.accel_std,
                                          huber_c=self.huber_c)
                new_track.note_extent(det_extents[i])
                new_track.id = self.next_id
                self.next_id += 1
                self.tracks.append(new_track)

        # Remove stale tracks
        self.tracks = [track for track in self.tracks if track.time_since_update <= self.max_age]

        trajectories = {track.id: np.array(track.trajectory) for track in self.tracks}
        object_types = {track.id: ('dynamic' if is_dynamic(track) else 'static') for track in self.tracks}
        return trajectories, object_types
