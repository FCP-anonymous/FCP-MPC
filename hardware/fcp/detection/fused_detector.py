import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from fcp.detection.detection_utils import Detection, DetectionResult


class FusedDetector:
    """
    Late fusion detector: runs LiDAR and camera detection independently,
    then matches detections by spatial proximity using the Hungarian algorithm.
    """

    def __init__(self, lidar_detector, camera_detector,
                 fusion_distance_threshold=1.0):
        self.lidar_detector = lidar_detector
        self.camera_detector = camera_detector
        self.fusion_distance_threshold = fusion_distance_threshold

    def __call__(self, pcd, rgb_image=None, depth_image=None,
                 camera_intrinsics=None, camera_extrinsics=None,
                 obstacles=[], transformation=None,
                 effective_range=float('inf'),
                 camera_result=None, background_mask=None,
                 split_merged=False, split_seed=0) -> DetectionResult:
        """
        Fuse LiDAR and camera detections.

        Falls back to pure LiDAR if camera data is unavailable.

        Parameters
        ----------
        camera_result : DetectionResult, optional
            Pre-computed camera detection result (e.g. from an async
            detector).  When provided, the internal camera detector is
            **not** called and this result is used for fusion instead.
        background_mask : StaticBackgroundMask, optional
            Prebuilt-static-map background filter.  Lidar clusters hugging
            the map's occupancy are dropped before fusion; camera
            detections placed on static occupancy (e.g. YOLO firing on
            shelf poster art) are dropped by position.
        split_merged : bool
            Peel vertical planes off oversized lidar clusters and
            re-cluster, so a pedestrian merged into the wall behind them is
            recovered instead of discarded whole (see
            ``fcp/detection/cluster_split.py``).
        """
        # Always run LiDAR detector.  ``byproducts`` keeps both pre-fusion
        # results (and the match list) on the returned result for the BEV
        # renderer (not included); nothing downstream reads it.
        lidar_result = self.lidar_detector(
            pcd,
            obstacles=obstacles,
            transformation=transformation,
            effective_range=effective_range,
            background_mask=background_mask,
            split_merged=split_merged,
            split_seed=split_seed
        )

        byproducts = {'lidar': lidar_result, 'camera': None, 'matches': []}
        lidar_result.byproducts = dict(lidar_result.byproducts or {},
                                       **byproducts)

        if camera_result is None:
            # If no camera data, return LiDAR-only result (graceful degradation)
            if (rgb_image is None or depth_image is None or
                    camera_intrinsics is None or camera_extrinsics is None):
                return lidar_result

            # Run camera detector synchronously
            camera_result = self.camera_detector(
                rgb_image=rgb_image,
                depth_image=depth_image,
                intrinsics=camera_intrinsics,
                extrinsics=camera_extrinsics,
                transformation=transformation,
                effective_range=effective_range
            )

        if background_mask is not None and len(camera_result) > 0:
            keep = [d for d in camera_result
                    if not background_mask.point_is_background(
                        np.asarray(d.position).reshape(1, 2))[0]]
            if len(keep) < len(camera_result):
                pts = (np.concatenate([d.cluster for d in keep], axis=0)
                       if keep else np.empty((0, 2)))
                camera_result = DetectionResult(detections=keep,
                                                raw_points=pts)

        n_lidar = len(lidar_result)
        n_camera = len(camera_result)
        lidar_result.byproducts['camera'] = camera_result
        byproducts = lidar_result.byproducts

        # If either has no detections, handle simply
        if n_lidar == 0 and n_camera == 0:
            return lidar_result
        if n_camera == 0:
            return lidar_result
        if n_lidar == 0:
            # A fresh wrapper: ``camera_result`` is the async detector's
            # shared object and is reused until the next YOLO result.
            return DetectionResult(detections=camera_result.detections,
                                   raw_points=camera_result.raw_points,
                                   byproducts=byproducts)

        # Build Euclidean distance cost matrix (n_lidar x n_camera)
        lidar_pos = lidar_result.positions     # (N, 2)
        camera_pos = camera_result.positions   # (M, 2)
        cost_matrix = np.linalg.norm(
            lidar_pos[:, np.newaxis, :] - camera_pos[np.newaxis, :, :],
            axis=-1
        )

        # Hungarian algorithm for optimal matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Track which detections are matched
        matched_lidar = set()
        matched_camera = set()
        fused_detections: list[Detection] = []

        for li, ci in zip(row_ind, col_ind):
            if cost_matrix[li, ci] <= self.fusion_distance_threshold:
                # Matched: use LiDAR geometry, camera class label
                matched_lidar.add(li)
                matched_camera.add(ci)
                byproducts['matches'].append(
                    (int(li), int(ci), float(cost_matrix[li, ci])))
                lidar_det = lidar_result[li]
                camera_det = camera_result[ci]
                fused_detections.append(Detection(
                    position=lidar_det.position,
                    box=lidar_det.box,
                    cluster=lidar_det.cluster,
                    label=camera_det.label,
                    confidence=max(lidar_det.confidence, camera_det.confidence),
                    image_bbox=camera_det.image_bbox,
                ))

        # Unmatched LiDAR detections (may be outside camera FOV)
        for i in range(n_lidar):
            if i not in matched_lidar:
                fused_detections.append(lidar_result[i])

        # Unmatched camera detections (may have too few LiDAR returns)
        for i in range(n_camera):
            if i not in matched_camera:
                fused_detections.append(camera_result[i])

        # Build fused raw points
        if fused_detections:
            fused_points = np.concatenate(
                [d.cluster for d in fused_detections], axis=0)
        else:
            fused_points = np.empty((0, 2))

        return DetectionResult(detections=fused_detections,
                               raw_points=fused_points, byproducts=byproducts)
