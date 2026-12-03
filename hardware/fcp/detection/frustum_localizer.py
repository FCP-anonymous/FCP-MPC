"""Frustum localization of camera detections: lidar ranging + truncated depth.

Frustum localization (opt-in via ``--frustum-camera``).  A YOLO box is excellent *bearing*
evidence (error ~ z * sigma_px / f, centimetres at corridor ranges) but the
RGB-D range is disparity-limited and quadratic in z: sigma_z(z) = z^2
sigma_d / (fB) with fB ~ 19 px*m for the D435i, i.e. 0.3--0.7 m at 8 m.
So instead of the depth-image median over the full [0.3, 8.0] m interval:

- the depth image is trusted only on a truncated interval
  [depth_min, depth_trunc] (default 2.0 m, where sigma_z is 1.7--4.2 cm,
  below the occupancy cell size), and
- range beyond that comes from the lidar points falling inside the
  detection's frustum, selected on the **foreground** component: the
  frustum is a pencil of rays and contains everything behind the person
  too, so an unguarded median would range a pedestrian standing in front
  of a wall at the wall.  In-frustum camera depths are split into
  connected components at gaps > ``gap`` and the nearest component with
  support >= ``min_support`` wins; a valid truncated-depth median
  arbitrates when several components straddle the box.

A camera detection with neither a truncated-depth range nor lidar support
in its frustum is *dropped* rather than mislocalized -- this closes the
phantom-dynamic-obstacle path (depth jitter at long range mimicking
motion under the relaxed person velocity gate).

Staleness is handled by construction, not by dilation: the runner submits
the *capture-time* preprocessed cloud together with the RGB/depth frame
(``AsyncCameraDetector.submit(..., lidar_points=...)``), so image, depth,
pose and lidar points all refer to the same instant regardless of the
~1 s YOLO latency.  ``margin_px`` only absorbs calibration error.

Frame conventions match the rest of the pipeline: lidar points are in the
sensor (os_sensor) frame that the detector treats as the body frame, and
``extrinsics`` is the camera->body transform from
``fcp.utils.detection_camera_model`` (p_body = R p_cam + t), so points
project via p_cam = R^T (p_body - t).

Foot-point ranging (2026-11-08, ``foot_ranging=True``): on a flat floor the
bottom edge of a person box is where the feet touch the floor, so the ray
through the bottom-centre pixel meets the plane z = -ground_z (sensor frame)
at the pedestrian's range.  The camera is only ~0.28 m above the floor, so
that ray grazes the floor and the range error grows as (h^2 + r^2)/h per
radian (0.25 m/deg at 2 m, 2.2 m/deg at 6 m).  It is therefore used
(1) to *choose* between lidar components when the nearest one is
inconsistent with the feet and the foot range is precise enough
(sigma <= ``foot_gate_max_sigma``, ~7 m) -- a nearer occluder at the frustum edge otherwise
wins -- unless lidar points of a nearer component sit on the box's lower
centre (the feet may be hidden, so the bottom edge is not the feet), and
(2) as a last-resort range when neither lidar nor depth exists, only up to
``foot_max_range``.  Needs the mount pitch in ``camera.yaml`` and
``extrinsics['ground_z']``.  Measurement and rationale:
the development notes (not included).

ROS-free; Open3D is imported only inside :meth:`preprocess_cloud`.
"""

import numpy as np

from fcp.detection.detection_utils import lidar_gate


class FrustumLocalizer:
    """Range camera boxes on the foreground lidar component in their frustum.

    Parameters
    ----------
    depth_trunc : float
        Upper end of the trusted depth-image interval [m].  Beyond this the
        camera contributes bearing only and all range comes from the lidar.
    gap : float
        Camera-depth gap [m] that separates two components inside a
        frustum (foreground/background split along the ray bundle).
    min_support : int
        Minimum number of lidar points for a component to be rangeable.
    margin_px : float
        Box dilation [px] for point collection (calibration slack only;
        capture-time submission removes the staleness dilation).
    range_min : float
        Minimum camera-frame depth [m] for lidar points (chassis returns).
    depth_consistency : float
        When a truncated-depth median exists, a lidar component whose
        median is within this distance [m] of it is preferred over the
        plain nearest component (arbitration).
    foot_ranging : bool
        Use the foot point (flat-floor assumption) as a gate between lidar
        components and as a near-field fallback.  False = the 2026-08-24
        behaviour exactly.
    foot_sigma_px, foot_sigma_pitch : float
        Box-bottom pixel noise [px] and camera/robot pitch uncertainty [rad]
        that set the foot-range sigma.
    foot_k : float
        A lidar component is foot-consistent within ``foot_k`` sigma.
    foot_gate_max_sigma : float
        The gate is applied only when the foot range's sigma [m] is at most
        this (~ r_f <= 7 m).  Beyond it the window admits the background
        and the closest-to-foot choice moved correctly ranged far
        pedestrians onto the wall behind them (bag check 2026-11-08).
    foot_max_range : float
        Largest horizontal range [m] at which the foot point alone may range
        a box (sigma <= ~1 m there).
    foot_edge_px : int
        A box whose bottom is this close to the image bottom is cut off by
        the frame; its bottom edge is not the feet.
    """

    def __init__(self, depth_trunc=2.0, gap=0.5, min_support=8,
                 margin_px=8.0, range_min=0.3, depth_consistency=0.75,
                 foot_ranging=True, foot_sigma_px=3.0,
                 foot_sigma_pitch=np.radians(1.0), foot_k=2.0,
                 foot_gate_max_sigma=3.5, foot_max_range=4.0,
                 foot_edge_px=4):
        self.depth_trunc = float(depth_trunc)
        self.gap = float(gap)
        self.min_support = int(min_support)
        self.margin_px = float(margin_px)
        self.range_min = float(range_min)
        self.depth_consistency = float(depth_consistency)
        self.foot_ranging = bool(foot_ranging)
        self.foot_sigma_px = float(foot_sigma_px)
        self.foot_sigma_pitch = float(foot_sigma_pitch)
        self.foot_k = float(foot_k)
        self.foot_gate_max_sigma = float(foot_gate_max_sigma)
        self.foot_max_range = float(foot_max_range)
        self.foot_edge_px = int(foot_edge_px)

    # -- per-frame preprocessing (runner side, before submit) -------------

    @staticmethod
    def preprocess_cloud(pcd, effective_range=15.0):
        """Sensor-frame (N, 3) points for frustum ranging.

        Same gates as ``Detector.extract_clusters`` (voxel 0.05 m, z in
        [LIDAR_Z_MIN, LIDAR_Z_MAX], robot-footprint exclusion, planar range
        gate) but *without* the world transform:
        the async detector pairs these points with the pose captured at
        submission, so they must stay in the sensor frame.
        """
        import open3d  # noqa: F401  (runners already depend on it)
        pcd = pcd.voxel_down_sample(voxel_size=0.05)
        points3d = np.asarray(pcd.points)
        if points3d.size == 0:
            return np.empty((0, 3))
        return points3d[lidar_gate(points3d, effective_range)]

    # -- per-result projection (async thread, once per YOLO result) -------

    def project(self, points_body, intrinsics, extrinsics):
        """Project body-frame points into the image.

        Returns ``(u, v, z_cam)`` arrays over the points in front of the
        camera and beyond ``range_min`` (an empty triple if none).
        """
        if points_body is None or len(points_body) == 0:
            e = np.empty(0)
            return e, e, e
        R = np.asarray(extrinsics['R'])
        t = np.asarray(extrinsics['t']).reshape(1, 3)
        p_cam = (np.asarray(points_body) - t) @ R  # rows: R^T (p - t)
        z_cam = p_cam[:, 2]
        keep = z_cam >= self.range_min
        p_cam, z_cam = p_cam[keep], z_cam[keep]
        u = intrinsics['fx'] * p_cam[:, 0] / z_cam + intrinsics['cx']
        v = intrinsics['fy'] * p_cam[:, 1] / z_cam + intrinsics['cy']
        return u, v, z_cam

    # -- per-box ranging ---------------------------------------------------

    def foot_hint(self, box_xyxy, intrinsics, extrinsics, image_h):
        """Flat-floor range of one box from its bottom-centre pixel.

        Returns None when the feet cannot be the box bottom (box cut by the
        image bottom, ray at or above the horizon, no ``ground_z``), else a
        dict: ``z`` / ``sigma`` -- camera depth of the *box centre* ray at
        the foot range and its 1-sigma (the units ``range_box`` compares
        lidar components in), ``range`` / ``range_sigma`` -- horizontal
        distance from the camera [m].
        """
        ground_z = extrinsics.get('ground_z')
        if ground_z is None:
            return None
        x1, y1, x2, y2 = (float(a) for a in box_xyxy)
        if y2 >= image_h - self.foot_edge_px:
            return None
        R = np.asarray(extrinsics['R'], float)
        t = np.asarray(extrinsics['t'], float).reshape(3)
        fx, fy = intrinsics['fx'], intrinsics['fy']
        cx, cy = intrinsics['cx'], intrinsics['cy']
        u = 0.5 * (x1 + x2)
        d = R @ np.array([(u - cx) / fx, (y2 - cy) / fy, 1.0])
        h = float(ground_z) + t[2]                # camera above the floor
        horiz = float(np.hypot(d[0], d[1]))
        if h <= 0 or d[2] >= -1e-3 * horiz:       # at/above the horizon
            return None
        r = horiz * h / -d[2]                     # horizontal foot range
        sig_r = ((h * h + r * r) / h
                 * np.hypot(self.foot_sigma_px / fy, self.foot_sigma_pitch))
        c = R @ np.array([(u - cx) / fx, (0.5 * (y1 + y2) - cy) / fy, 1.0])
        c_xy = float(np.hypot(c[0], c[1]))       # horizontal per unit Z_c
        return {'z': r / c_xy, 'sigma': sig_r / c_xy,
                'range': r, 'range_sigma': sig_r}

    def range_box(self, box_xyxy, u, v, z_cam, depth_hint=None, foot=None):
        """Foreground-component camera-frame range for one image box.

        Parameters
        ----------
        box_xyxy : (4,) pixel box [x1, y1, x2, y2].
        u, v, z_cam : projections from :meth:`project`.
        depth_hint : float or None
            Median of the *truncated* depth image over the box ROI, when
            valid; arbitrates between components.
        foot : dict or None
            :meth:`foot_hint` of the box; gates between components when the
            depth image does not.

        Returns the median camera depth of the selected component [m], or
        ``None`` if no component reaches ``min_support``.
        """
        return self._range_box(box_xyxy, u, v, z_cam, depth_hint, foot)[0]

    def _range_box(self, box_xyxy, u, v, z_cam, depth_hint, foot):
        """``range_box`` plus the rule that decided: 'none', 'depth',
        'nearest', 'foot-gated' or 'feet-occluded'."""
        if len(z_cam) == 0:
            return None, 'none'
        x1, y1, x2, y2 = box_xyxy
        m = self.margin_px
        inside = np.flatnonzero((u >= x1 - m) & (u <= x2 + m) &
                                (v >= y1 - m) & (v <= y2 + m))
        if inside.size < self.min_support:
            return None, 'none'
        idx = inside[np.argsort(z_cam[inside], kind='stable')]
        depths = z_cam[idx]

        # Connected components along the ray bundle: split sorted camera
        # depths wherever consecutive values gap by more than ``gap``.
        splits = np.flatnonzero(np.diff(depths) > self.gap) + 1
        medians = [float(np.median(c)) for c in np.split(depths, splits)
                   if c.size >= self.min_support]
        if not medians:
            return None, 'none'

        if depth_hint is not None:
            consistent = [z for z in medians
                          if abs(z - depth_hint) <= self.depth_consistency]
            if consistent:
                return min(consistent,
                           key=lambda z: abs(z - depth_hint)), 'depth'
        nearest = min(medians)  # nearest = foreground
        if foot is None or foot['range_sigma'] > self.foot_gate_max_sigma:
            return nearest, 'nearest'
        tol = self.foot_k * foot['sigma']
        consistent = [z for z in medians if abs(z - foot['z']) <= tol]
        if not consistent:
            return nearest, 'nearest'
        best = min(consistent, key=lambda z: abs(z - foot['z']))
        if best == nearest:
            return nearest, 'nearest'
        # Overruling a nearer component is only safe if it does not hide the
        # feet: lidar points nearer than ``best`` on the lower centre of the
        # box mean the bottom edge may be an occluder's top, not the feet.
        bw, bh = x2 - x1, y2 - y1
        low = ((u >= x1 + bw / 4) & (u <= x2 - bw / 4) &
               (v >= y2 - bh / 4) & (v <= y2 + m) &
               (z_cam < best - self.gap))
        if np.count_nonzero(low) >= max(3, self.min_support // 2):
            return nearest, 'feet-occluded'
        return best, 'foot-gated'

    def localize_box(self, box_xyxy, u, v, z_cam, depth_hint, intrinsics,
                     extrinsics, image_h):
        """Full camera-box ranging: lidar (depth- or foot-arbitrated), else
        truncated depth, else the foot point within ``foot_max_range``.

        Returns ``(z, source, info)``: camera depth of the box centre [m]
        (None = drop the box), source in {'lidar', 'lidar-foot', 'depth',
        'foot', None} and ``info`` = {'foot': foot_hint or None, 'rule'}.
        """
        foot = (self.foot_hint(box_xyxy, intrinsics, extrinsics, image_h)
                if self.foot_ranging else None)
        z, rule = self._range_box(box_xyxy, u, v, z_cam, depth_hint, foot)
        info = {'foot': foot, 'rule': rule}
        if z is not None:
            return z, ('lidar-foot' if rule == 'foot-gated' else 'lidar'), info
        if depth_hint is not None:
            return float(depth_hint), 'depth', info
        if foot is not None and foot['range'] <= self.foot_max_range:
            return foot['z'], 'foot', info
        return None, None, info
