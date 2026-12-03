"""
Detection data structures for the ECP-MPC perception pipeline.

Provides:
  Box             – minimal rotated bounding rectangle
  Detection       – single detected entity (position, box, cluster, label)
  DetectionResult – batch of detections from one sensor frame
  points2box      – fit a Box to a 2D point cloud via OpenCV minAreaRect
"""

from __future__ import annotations

import numpy as np
import cv2
from dataclasses import dataclass
from typing import Callable, List, Optional


# ═══════════════════════════════════════════════════════════════════════
#  Box
# ═══════════════════════════════════════════════════════════════════════

# Height band of lidar points used by the lidar detector, the local occupancy
# map and the camera ranging, in the **sensor (os_sensor) frame** [m].  The
# sensor sits ~0.444 m above the floor (plane fit on 12 bags, 2026-10-05), so
# this keeps 0.14 m .. 2.44 m above the floor.  Until 2026-10-05 the lower
# edge was +0.1 (0.54 m above the floor): anything shorter was invisible to
# the detector *and* the map.  -0.3 leaves a 0.14 m margin to the floor; on
# the recorded bags the floor entered the band in 0.5 % of scans (see
# the development notes (not included)).  There is no ground estimation:
# on a ramp or with the robot pitched > ~1 deg the far floor will show up.
LIDAR_Z_MIN, LIDAR_Z_MAX = -0.3, 2.0

# Robot footprint in the sensor frame, as (x_min, x_max, y_half) [m]: lidar
# points whose xy falls inside it are self-returns and are dropped.  Jackal
# outline 0.508 m x 0.430 m centred on base_link, which is 0.155 m behind
# os_sensor (tf_static), grown by FOOTPRINT_MARGIN on every side.
# The box contains the sensor origin, so it also removes the driver's
# no-return points: the Ouster publishes every beam and a beam with no return
# is the point (0, 0, 0) -- 25-41 % of each sweep.  With z >= -0.3 those pass
# the height band and would mark the robot's own occupancy cell every sweep.
# On the recorded bags one genuine return in 1 539 sweeps fell inside the box.
FOOTPRINT_MARGIN = 0.05
ROBOT_FOOTPRINT = (-0.155 - 0.254 - FOOTPRINT_MARGIN,
                   -0.155 + 0.254 + FOOTPRINT_MARGIN,
                   0.215 + FOOTPRINT_MARGIN)


def lidar_gate(points3d, effective_range=float('inf')):
    """Boolean mask of sensor-frame (N, 3) points that pass the height band,
    lie outside the robot footprint and pass the planar ``effective_range``
    gate."""
    x, y, z = points3d[:, 0], points3d[:, 1], points3d[:, 2]
    x0, x1, yh = ROBOT_FOOTPRINT
    inside = (x >= x0) & (x <= x1) & (np.abs(y) <= yh)
    mask = (z >= LIDAR_Z_MIN) & (z <= LIDAR_Z_MAX) & ~inside
    if effective_range < float('inf'):
        mask &= x ** 2 + y ** 2 <= effective_range ** 2
    return mask


@dataclass
class Box:
    """Minimum enclosing rotated rectangle of a 2D point set.

    Stores the five intrinsic parameters; every other quantity
    (degree-angle, area, pos array, …) is derived.
    """
    x: float            # centre x  (metres, world frame)
    y: float            # centre y
    w: float            # width
    h: float            # height
    angle_rad: float    # rotation angle in radians

    # ── derived properties (backward-compatible names) ──

    @property
    def deg(self) -> float:
        return float(np.rad2deg(self.angle_rad))

    @property
    def rad(self) -> float:
        return self.angle_rad

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def pos(self) -> np.ndarray:
        """(2,) centre position as an array."""
        return np.array([self.x, self.y])

    @property
    def size(self) -> np.ndarray:
        """(2,) [width, height] as an array."""
        return np.array([self.w, self.h])


# ═══════════════════════════════════════════════════════════════════════
#  Detection
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Detection:
    """A single detected entity in world frame."""
    position: np.ndarray            # (2,)  centre [x, y]
    box: Box                        # bounding box
    cluster: np.ndarray             # (N, 2)  point cluster
    label: Optional[str] = None     # e.g. 'person'
    confidence: float = 1.0
    image_bbox: Optional[np.ndarray] = None  # (4,) pixel coords [x1, y1, x2, y2]
    # Camera-localization provenance (2026-08-25, visualization only):
    # optical-axis range [m] the box was placed at and where it came from
    # ('lidar' = frustum foreground component, 'depth' = truncated depth
    # median, 'depth-legacy' = full-interval depth median; 2026-11-08:
    # 'lidar-foot' = lidar component chosen by the foot-point gate,
    # 'foot' = flat-floor foot-point range alone).  None for
    # lidar-cluster detections.
    range_m: Optional[float] = None
    range_source: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════
#  DetectionResult
# ═══════════════════════════════════════════════════════════════════════

class DetectionResult:
    """Batch of detections from a single sensor frame.

    Iterable and subscriptable::

        for det in result: ...
        result[0].position
        len(result)

    Use :meth:`filter` or :meth:`filter_by_size` to obtain subsets
    (e.g. only pedestrian-sized clusters).
    """

    __slots__ = ('detections', 'raw_points', 'byproducts')

    def __init__(self, detections: List[Detection], raw_points: np.ndarray,
                 byproducts: Optional[dict] = None):
        self.detections: List[Detection] = list(detections)
        self.raw_points: np.ndarray = raw_points
        # Intermediate products of the stage that built this result, kept
        # ONLY for offline visualization (an offline renderer, not included); no
        # consumer in the control path reads them.  Contents by producer:
        #   Detector       {'walls': [(M,2)], 'background': [{'points','box'}]}
        #   CameraDetector {'depth_points', 'cam_xy', 'cam_yaw', 'fx', 'cx',
        #                   'depth_trunc', 'image_size', 'unranged_bboxes'}
        #   FusedDetector  {'lidar': DetectionResult, 'camera': DetectionResult,
        #                   'matches': [(li, ci, dist)]}
        # Logs predating this field unpickle without the slot; read it with
        # ``getattr(result, 'byproducts', None)``.
        self.byproducts: Optional[dict] = byproducts

    # ── container protocol ────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.detections)

    def __getitem__(self, idx) -> Detection:
        return self.detections[idx]

    def __iter__(self):
        return iter(self.detections)

    def __bool__(self) -> bool:
        return len(self.detections) > 0

    # ── bulk accessors ────────────────────────────────────────────────

    @property
    def positions(self) -> np.ndarray:
        """(K, 2) array of detection centre positions."""
        if not self.detections:
            return np.empty((0, 2))
        return np.array([d.position for d in self.detections])

    @property
    def boxes(self) -> List[Box]:
        return [d.box for d in self.detections]

    @property
    def clusters(self) -> List[np.ndarray]:
        return [d.cluster for d in self.detections]

    @property
    def labels(self) -> List[Optional[str]]:
        return [d.label for d in self.detections]

    # ── filtering ─────────────────────────────────────────────────────

    def filter(self, predicate: Callable[[Detection], bool]) -> DetectionResult:
        """Return a new DetectionResult keeping only detections
        where *predicate* returns True."""
        return DetectionResult(
            detections=[d for d in self.detections if predicate(d)],
            raw_points=self.raw_points,
        )

    def filter_by_size(
        self,
        max_width: float = float('inf'),
        max_height: float = float('inf'),
    ) -> DetectionResult:
        """Keep only detections whose bounding box fits within the given limits."""
        return self.filter(
            lambda d: d.box.w < max_width and d.box.h < max_height
        )

    # ── factory ───────────────────────────────────────────────────────

    @staticmethod
    def empty() -> DetectionResult:
        return DetectionResult(detections=[], raw_points=np.empty((0, 2)))

    # ── backward-compatible getters ───────────────────────────────────
    # These return data for ALL detections in this result (no
    # object/surrounding split).  Historical code that relied on the
    # old size-threshold filtering should call filter_by_size() first.

    def get_points(self) -> np.ndarray:
        return self.raw_points

    def get_objects(self) -> List[int]:
        return list(range(len(self.detections)))

    def get_object_positions(self) -> List[np.ndarray]:
        return [d.position for d in self.detections]

    def get_object_boxes(self) -> List[Box]:
        return [d.box for d in self.detections]

    def get_object_points(self) -> List[np.ndarray]:
        return [d.cluster for d in self.detections]

    def get_object_position(self, idx: int) -> np.ndarray:
        return self.detections[idx].position

    def get_object_box(self, idx: int) -> Box:
        return self.detections[idx].box

    def get_object_point(self, idx: int) -> np.ndarray:
        return self.detections[idx].cluster

    def get_object_classes(self) -> Optional[List[Optional[str]]]:
        labs = [d.label for d in self.detections]
        if all(l is None for l in labs):
            return None
        return labs

    def get_image_bboxes(self) -> List[Optional[np.ndarray]]:
        """Return per-detection image bounding boxes (None for LiDAR-only)."""
        return [d.image_bbox for d in self.detections]

    def get_surrounding_boxes(self) -> List[Box]:
        return []

    def get_surrounding_points(self) -> List[np.ndarray]:
        return []


# ═══════════════════════════════════════════════════════════════════════
#  Utility
# ═══════════════════════════════════════════════════════════════════════

def points2box(points: np.ndarray) -> Box:
    """Compute the minimum enclosing rotated rectangle of a 2D point set.

    Parameters
    ----------
    points : (N, 2) ndarray

    Returns
    -------
    Box
    """
    RESOLUTION = 0.001
    points_as_int = (points / RESOLUTION).astype(int)
    rect = cv2.minAreaRect(points_as_int)
    center, size, angle = rect

    x = RESOLUTION * center[0]
    y = RESOLUTION * center[1]
    w = RESOLUTION * size[0]
    h = RESOLUTION * size[1]
    angle_rad = np.deg2rad(angle)

    return Box(x=x, y=y, w=w, h=h, angle_rad=angle_rad)


# ═══════════════════════════════════════════════════════════════════════
#  Rotated-rectangle membership tests
# ═══════════════════════════════════════════════════════════════════════

def points_inside_box_mask(
    points: np.ndarray, box: Box, margin: float = 0.0
) -> np.ndarray:
    """Boolean mask of points that lie inside *box* (optionally inflated).

    Uses the same world->local convention as
    :func:`detector.Detector.extract_clusters`: ``local = (p - c) @ R`` with
    ``R = [[cos θ, -sin θ], [sin θ, cos θ]]``.

    Parameters
    ----------
    points : (N, 2) world-frame points
    box    : rotated rectangle in world frame
    margin : extra padding applied to all sides (metres)
    """
    if points.shape[0] == 0:
        return np.zeros(0, dtype=bool)

    cs, sn = np.cos(box.angle_rad), np.sin(box.angle_rad)
    R = np.array([[cs, -sn], [sn, cs]])
    local = (points - box.pos) @ R

    half_w = 0.5 * box.w + margin
    half_h = 0.5 * box.h + margin
    return (np.abs(local[:, 0]) <= half_w) & (np.abs(local[:, 1]) <= half_h)


def points_inside_any_box_mask(
    points: np.ndarray, boxes: List[Box], margin: float = 0.0
) -> np.ndarray:
    """Union of :func:`points_inside_box_mask` over *boxes*."""
    if points.shape[0] == 0 or not boxes:
        return np.zeros(points.shape[0], dtype=bool)

    mask = np.zeros(points.shape[0], dtype=bool)
    for b in boxes:
        mask |= points_inside_box_mask(points, b, margin=margin)
    return mask


def build_dynamic_boxes(
    dynamic_obs: dict,
    detection_result: 'DetectionResult',
    fallback_radius: float = 0.5,
    match_threshold: float = 1.0,
) -> List[Box]:
    """Compute world-frame bounding boxes for tracked dynamic agents.

    For each entry in *dynamic_obs* (track_id -> trajectory), greedily match
    the track's latest position to the nearest unused detection in
    *detection_result* and reuse that detection's rotated bounding box.
    If no detection is within *match_threshold* metres (e.g. the track is
    in predict-only mode this frame) fall back to an axis-aligned square
    box of side ``2 * fallback_radius`` centred on the track position.

    Parameters
    ----------
    dynamic_obs : {track_id: (T, 2+) trajectory}
        Latest position is taken from ``traj[-1, :2]``.
    detection_result : DetectionResult
        Current-frame detections (post-fusion).
    fallback_radius : float
        Half-side of the fallback square box.
    match_threshold : float
        Maximum distance (m) for matching a track to a detection.
    """
    boxes: List[Box] = []
    if not dynamic_obs:
        return boxes

    det_positions = (
        detection_result.positions
        if detection_result is not None
        else np.empty((0, 2))
    )
    det_boxes = (
        detection_result.boxes
        if detection_result is not None
        else []
    )
    used = set()

    for traj in dynamic_obs.values():
        track_pos = np.asarray(traj[-1, :2], dtype=float)

        matched_box = None
        if det_positions.shape[0] > 0:
            dists = np.linalg.norm(det_positions - track_pos, axis=-1)
            for u in used:
                dists[u] = np.inf
            nearest = int(np.argmin(dists))
            if dists[nearest] <= match_threshold:
                matched_box = det_boxes[nearest]
                used.add(nearest)

        if matched_box is not None:
            boxes.append(matched_box)
        else:
            boxes.append(Box(
                x=float(track_pos[0]), y=float(track_pos[1]),
                w=2.0 * fallback_radius, h=2.0 * fallback_radius,
                angle_rad=0.0,
            ))

    return boxes
