import os
import time
import numpy as np
from typing import List

from fcp.detection.detection_utils import Box, Detection, DetectionResult, points2box


class CameraDetector:
    """
    RGBD camera-based detector using YOLOv8 for person detection
    and depth backprojection for 3D localization.
    """

    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.5,
                 person_class_id=0, depth_min=0.3, depth_max=8.0,
                 cluster_radius=0.3, device='cpu', frustum_localizer=None,
                 depth_cloud_stride=8, backend=None):
        """``backend``: ``'ultralytics'`` (default; YOLO via torch in this
        process -- CPU-only on the Jackal, ~600 ms/frame) or ``'trt'``
        (TensorRT engine served by ``trt_yolo_server.py`` from the Jetson's
        python3.6 over a UNIX socket, ~tens of ms).  ``None`` reads the
        ``YOLO_BACKEND`` environment variable (so every runner and the
        launch scripts switch without a flag); the socket path comes from
        ``YOLO_TRT_SOCKET`` (default ``/tmp/yolo_trt.sock``)."""
        self.confidence_threshold = confidence_threshold
        # Visualization byproduct: every ``depth_cloud_stride``-th pixel of
        # the *trusted* depth interval is backprojected to world xy and
        # stored on the result (``byproducts['depth_points']``); 0 disables.
        self.depth_cloud_stride = int(depth_cloud_stride)
        self.person_class_id = person_class_id
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.cluster_radius = cluster_radius
        # Opt-in frustum localization (--frustum-camera): the depth image is
        # trusted only up to localizer.depth_trunc, and range beyond that
        # comes from the lidar points inside the box's frustum (foreground
        # component).  None (default) keeps the legacy depth-median path
        # bit-identical.  See fcp/detection/frustum_localizer.py.
        self.frustum_localizer = frustum_localizer

        self.backend = (backend or os.environ.get('YOLO_BACKEND')
                        or 'ultralytics').lower()
        self.last_infer_ms = None      # wall time of the last _infer call
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        if self.backend == 'trt':
            from fcp.detection.trt_yolo_client import TRTYoloClient
            self.model = None
            self.client = TRTYoloClient(
                os.environ.get('YOLO_TRT_SOCKET', '/tmp/yolo_trt.sock'))
            self._infer(dummy)         # fails loudly if the server is down
            print('[CameraDetector] backend=trt (%s), warm-up %.1f ms'
                  % (self.client.path, self.last_infer_ms))
        elif self.backend == 'ultralytics':
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.model.to(device)
            self._infer(dummy)         # warmup forward pass (first-call latency)
        else:
            raise ValueError("backend must be 'ultralytics' or 'trt', got %r"
                             % self.backend)

    def _infer(self, rgb_image):
        """-> (xyxy (N, 4) float, conf (N,), cls (N,) int) in pixels."""
        t0 = time.perf_counter()
        if self.backend == 'trt':
            out = self.client(rgb_image)
        else:
            results = self.model(rgb_image, verbose=False)
            if len(results) == 0 or results[0].boxes is None:
                out = (np.empty((0, 4)), np.empty(0), np.empty(0, int))
            else:
                b = results[0].boxes
                out = (b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                       b.cls.cpu().numpy().astype(int))
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def __call__(self, rgb_image, depth_image, intrinsics, extrinsics,
                 transformation=None, effective_range=float('inf'),
                 lidar_points=None) -> DetectionResult:
        """
        Run person detection on an RGB image and backproject to world coordinates.

        Args:
            rgb_image: (H, W, 3) BGR uint8 image
            depth_image: (H, W) float32 depth in meters
            intrinsics: dict with keys 'fx', 'fy', 'cx', 'cy'
            extrinsics: dict with keys 'R' (3x3 rotation), 't' (3x1 translation)
                        representing camera-to-robot transform
            transformation: dict with 'position_x', 'position_y', 'orientation_z'
                            for robot-to-world transform (same as detector.py)
            effective_range: max distance from robot to keep detections
            lidar_points: (N, 3) sensor-frame preprocessed lidar points
                          captured with this frame
                          (FrustumLocalizer.preprocess_cloud); used only when
                          a frustum_localizer is configured.

        Returns:
            DetectionResult with label='person' on each detection.
        """
        if rgb_image is None or depth_image is None:
            return DetectionResult.empty()

        # Run YOLOv8 inference (ultralytics in-process or the TRT server)
        xyxy_all, conf_all, cls_all = self._infer(rgb_image)

        fx, fy = intrinsics['fx'], intrinsics['fy']
        cx, cy = intrinsics['cx'], intrinsics['cy']
        R_cam2robot = extrinsics['R']
        t_cam2robot = extrinsics['t']

        loc = self.frustum_localizer
        if loc is not None:
            # One projection of the capture-time lidar points serves every box.
            u_lid, v_lid, z_lid = loc.project(lidar_points, intrinsics,
                                              extrinsics)
            depth_cap = min(self.depth_max, loc.depth_trunc)
        else:
            depth_cap = self.depth_max

        byproducts = self._byproducts(depth_image, intrinsics, extrinsics,
                                      transformation, depth_cap)
        all_detections: List[Detection] = []

        for i in range(len(conf_all)):
            cls_id = int(cls_all[i])
            conf = float(conf_all[i])

            if cls_id != self.person_class_id or conf < self.confidence_threshold:
                continue

            # Bounding box in pixel coordinates
            x1, y1, x2, y2 = np.asarray(xyxy_all[i]).astype(int)

            # Sample depth from central 50% ROI of the bbox
            bw, bh = x2 - x1, y2 - y1
            roi_x1 = x1 + bw // 4
            roi_x2 = x2 - bw // 4
            roi_y1 = y1 + bh // 4
            roi_y2 = y2 - bh // 4

            # Clamp to image bounds
            h_img, w_img = depth_image.shape[:2]
            roi_x1 = max(0, roi_x1)
            roi_x2 = min(w_img, roi_x2)
            roi_y1 = max(0, roi_y1)
            roi_y2 = min(h_img, roi_y2)

            depth_roi = depth_image[roi_y1:roi_y2, roi_x1:roi_x2]
            valid_mask = (depth_roi >= self.depth_min) & (depth_roi <= depth_cap)
            z_depth = (np.median(depth_roi[valid_mask])
                       if np.sum(valid_mask) >= 5 else None)

            if loc is None:
                # Legacy path: depth-image median over [depth_min, depth_max].
                if z_depth is None:
                    byproducts['unranged_bboxes'].append(
                        (np.array([x1, y1, x2, y2]), conf))
                    continue
                z, source = z_depth, 'depth-legacy'
            else:
                # Frustum path: lidar foreground component ranges the box
                # (truncated depth arbitrates); the truncated depth alone
                # covers the near field when the frustum holds no lidar
                # support; with neither, the detection is dropped rather
                # than mislocalized (the phantom-dynamic-obstacle source).
                # Foot-point ranging (flat floor) gates between lidar
                # components and, within foot_max_range, ranges a box that
                # has neither (frustum_localizer.localize_box).
                z, source, _ = loc.localize_box(
                    (x1, y1, x2, y2), u_lid, v_lid, z_lid, z_depth,
                    intrinsics, extrinsics, h_img)
                if z is None:
                    byproducts['unranged_bboxes'].append(
                        (np.array([x1, y1, x2, y2]), conf))
                    continue

            # Backproject pixel center to 3D camera frame
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0
            X_c = (u - cx) * z / fx
            Y_c = (v - cy) * z / fy
            Z_c = z

            # Camera -> robot frame
            point_cam = np.array([X_c, Y_c, Z_c])
            point_robot = R_cam2robot @ point_cam + t_cam2robot.flatten()

            # Robot -> world frame (same transform as detector.py:60)
            point_robot_xy = point_robot[:2]
            if transformation is not None:
                x_r = transformation['position_x']
                y_r = transformation['position_y']
                yaw = transformation['orientation_z']
                cos, sin = np.cos(yaw), np.sin(yaw)
                point_world_xy = np.array([x_r, y_r]) + point_robot_xy @ np.array([[cos, sin], [-sin, cos]])
            else:
                point_world_xy = point_robot_xy

            # Effective range filter (distance from robot)
            if effective_range < float('inf'):
                dist_sq = np.sum(point_robot_xy ** 2)
                if dist_sq > effective_range ** 2:
                    continue

            # Generate synthetic circular cluster (20 points) for points2box
            angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
            cluster = point_world_xy + self.cluster_radius * np.column_stack([np.cos(angles), np.sin(angles)])

            box = points2box(cluster)
            all_detections.append(Detection(
                position=point_world_xy.copy(),
                box=box,
                cluster=cluster,
                label='person',
                confidence=conf,
                image_bbox=np.array([x1, y1, x2, y2]),
                range_m=float(z),
                range_source=source,
            ))

        if not all_detections:
            return DetectionResult(detections=[], raw_points=np.empty((0, 2)),
                                   byproducts=byproducts)

        raw_points = np.concatenate([d.cluster for d in all_detections], axis=0)
        return DetectionResult(detections=all_detections, raw_points=raw_points,
                               byproducts=byproducts)

    # ── visualization byproducts ─────────────────────────────────────────

    def _byproducts(self, depth_image, intrinsics, extrinsics,
                    transformation, depth_cap):
        """Camera geometry + truncated depth cloud in the world frame.

        Everything the BEV renderer needs to draw the YOLO frustums and the
        depth cloud at the *capture-time* pose (this result is consumed up
        to ~1 s later, so the pose is resolved here, not in the renderer):
        ``cam_xy``/``cam_yaw`` world pose of the optical centre, ``fx``/``cx``
        for pixel->bearing, ``depth_trunc`` the trusted depth interval's end,
        ``depth_points`` (N, 2) world xy of the trusted-depth pixels
        (subsampled, gated to the lidar z window), ``depth_points3d`` the
        same points in the body frame (x fwd / y left / z above ground,
        origin os_sensor -- the ``sensor3d`` panel's input), ``unranged_bboxes``
        the YOLO boxes dropped for lack of range.
        """
        R = np.asarray(extrinsics['R'])
        t = np.asarray(extrinsics['t']).reshape(3)
        if transformation is not None:
            x_r = transformation['position_x']
            y_r = transformation['position_y']
            yaw = float(transformation['orientation_z'])
        else:
            x_r, y_r, yaw = 0.0, 0.0, 0.0
        c, s = np.cos(yaw), np.sin(yaw)
        R_wb = np.array([[c, -s], [s, c]])          # body -> world (2D)
        cam_xy = np.array([x_r, y_r]) + R_wb @ t[:2]
        fwd = R[:, 2]                                # optical z axis in body
        cam_yaw = yaw + float(np.arctan2(fwd[1], fwd[0]))
        out = {
            'cam_xy': cam_xy, 'cam_yaw': cam_yaw,
            'fx': float(intrinsics['fx']), 'cx': float(intrinsics['cx']),
            'depth_min': float(self.depth_min), 'depth_trunc': float(depth_cap),
            'image_size': (int(depth_image.shape[1]), int(depth_image.shape[0])),
            'depth_points': np.empty((0, 2), np.float32),
            'depth_points3d': np.empty((0, 3), np.float32),
            'unranged_bboxes': [],
        }
        k = self.depth_cloud_stride
        if k <= 0:
            return out
        d = np.asarray(depth_image[::k, ::k], np.float32)
        vv, uu = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        valid = np.isfinite(d) & (d >= self.depth_min) & (d <= depth_cap)
        if not valid.any():
            return out
        z = d[valid]
        u = (uu[valid] * k - intrinsics['cx']) * z / intrinsics['fx']
        v = (vv[valid] * k - intrinsics['cy']) * z / intrinsics['fy']
        p_body = np.column_stack([u, v, z]) @ R.T + t     # (N, 3) body frame
        # t is in the os_sensor frame (detection_camera_model); these points
        # are documented and consumed as heights above the ground
        p_body[:, 2] += float(extrinsics.get('ground_z', 0.0))
        keep = (p_body[:, 2] >= 0.1) & (p_body[:, 2] <= 2.0)
        p_world = np.array([x_r, y_r]) + p_body[keep, :2] @ R_wb.T
        out['depth_points'] = p_world.astype(np.float32)
        out['depth_points3d'] = p_body[keep].astype(np.float32)
        return out
