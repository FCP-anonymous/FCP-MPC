import math
import numpy as np
from typing import List, Tuple
import open3d as o3d

from fcp.detection.detection_utils import (Box, Detection, DetectionResult,
                                           points2box, lidar_gate)


class Detector:
    def __init__(self):
        return

    def __call__(self,
                 pcd,
                 obstacles=[],
                 transformation=None,
                 effective_range=math.inf,
                 background_mask=None,
                 split_merged=False,
                 split_seed=0
                 ) -> DetectionResult:

        # Visualization byproducts (an offline renderer, not included): the vertical
        # planes peeled off merged clusters and the clusters the static-map
        # mask discarded.  Never read by the control path.
        byproducts = {'walls': [], 'background': []}
        clusters, points_xy = self.extract_clusters(
            pcd, obstacles, transformation, effective_range,
            split_merged=split_merged, split_seed=split_seed,
            walls=byproducts['walls'])

        # Static-map background subtraction: drop clusters that hug the
        # prebuilt map's occupancy (walls/shelves whose partially visible
        # L/arc segments would otherwise track as moving objects).
        if background_mask is not None:
            kept = []
            for c in clusters:
                if background_mask.cluster_is_background(c):
                    byproducts['background'].append(
                        {'points': c, 'box': points2box(c)})
                else:
                    kept.append(c)
            clusters = kept

        boxes: List[Box] = [points2box(c) for c in clusters]
        detections = [
            Detection(position=b.pos, box=b, cluster=c)
            for c, b in zip(clusters, boxes)
        ]
        return DetectionResult(detections=detections, raw_points=points_xy,
                               byproducts=byproducts)

    @staticmethod
    def get_world_points(pcd, transformation, effective_range=math.inf,
                         voxel_size=0.1, return_z=False):
        """
        Return all 2D world-frame points from the point cloud.
        Used for local map building (no obstacle filtering or clustering).

        Parameters
        ----------
        pcd : open3d.geometry.PointCloud
        transformation : dict with 'position_x', 'position_y', 'orientation_z'
        effective_range : float – max sensor range to keep
        voxel_size : float – downsampling voxel size (coarser than detection)
        return_z : bool – also return the sensor-frame height, i.e. (N, 3)
            with world xy and the untransformed z.  The runners log this so
            that 3D remedies (wall/pedestrian separation, ground handling)
            can be scored offline; `[:, :2]` of it is bit-identical to the
            2D return, so callers that want the map input just slice.

        Returns
        -------
        (N, 2) ndarray of world-frame 2D points, or (N, 3) if ``return_z``.
        """
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        points3d = np.asarray(pcd.points)

        # height band, robot-footprint exclusion (self-returns and the
        # no-return points the driver publishes at the origin) and range
        # gate: detection_utils.lidar_gate
        mask = lidar_gate(points3d, effective_range)

        points_xy = points3d[mask, :2]

        if transformation is not None:
            x = transformation['position_x']
            y = transformation['position_y']
            yaw = transformation['orientation_z']
            cos, sin = np.cos(yaw), np.sin(yaw)
            points_xy = np.array([x, y]) + points_xy @ np.array([[cos, sin], [-sin, cos]])

        if return_z:
            return np.column_stack([points_xy, points3d[mask, 2]])
        return points_xy

    @staticmethod
    def extract_clusters(
            pcd,
            obstacles,
            transformation=None,
            effective_range=math.inf,
            split_merged=False,
            split_seed=0,
            walls=None
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Clustering of a single frame via DBSCAN.

        ``walls`` (optional list) receives the world-frame (M, 2) xy of every
        vertical plane peeled off by ``split_merged`` -- a visualization
        byproduct, see ``fcp/detection/cluster_split.py``.

        ``split_merged`` peels vertical planes (walls) off oversized
        clusters and re-clusters the remainder, so a pedestrian merged into
        the wall behind them survives as their own cluster instead of being
        discarded whole by the background mask or the size gate.  See
        ``fcp/detection/cluster_split.py``.  Default False leaves this
        function bit-identical to the legacy behaviour.
        """
        pcd = pcd.voxel_down_sample(voxel_size=0.05)
        points3d = np.asarray(pcd.points)
        # remove the ceiling, the floor and everything inside the robot
        # footprint, which includes the no-return points at the sensor
        # origin (detection_utils.lidar_gate)
        mask = lidar_gate(points3d, effective_range)

        points3d = points3d[mask]
        points_xy = points3d[:, :2]
        if transformation is not None:
            # to world frame
            x = transformation['position_x']
            y = transformation['position_y']
            yaw = transformation['orientation_z']
            cos, sin = np.cos(yaw), np.sin(yaw)
            points_xy = np.array([x, y]) + points_xy @ np.array([[cos, sin], [-sin, cos]])
        mask = np.ones(points3d.shape[0], dtype=bool)
        for o in obstacles:
            # pose of obstacles in world frame
            center = o.pos
            sz = np.array([o.w, o.h])
            box_th = o.rad
            c, s = np.cos(box_th), np.sin(box_th)
            R = np.array([[c, -s], [s, c]])  # rotate by -th w.r.t. the origin
            lb, ub = -.5 * sz, .5 * sz
            # robot's current coordinate frame -> rectangle's coordinate frame
            xy_tf = (points_xy - center) @ R  # first state: observed from the system
            # boolean array of shape (# paths, # steps)
            # True = collision
            mask *= np.logical_or(np.any(xy_tf > ub, axis=-1), np.any(xy_tf < lb, axis=-1))
        points3d = points3d[mask]
        points3d[:, :2] = points_xy[mask]

        pcd.points = o3d.utility.Vector3dVector(points3d)

        # preprocessing: down-sampling + outlier removal
        pcd, ind = pcd.remove_radius_outlier(nb_points=3, radius=0.12)

        labels = np.array(pcd.cluster_dbscan(eps=0.3, min_points=10, print_progress=False))

        points = np.asarray(pcd.points)[:, :2]  # project onto xy-plane
        # An empty cloud (lidar dropout, or every point removed by the z/range/
        # outlier steps) yields no labels; labels.max() would then crash with
        # "zero-size array to reduction maximum". Treat the frame as having no
        # obstacles so a transient empty scan can never kill a long collection.
        if labels.size == 0:
            return [], points_xy
        max_label = labels.max()  # labels: 0, ..., max_label
        if not split_merged:
            # No size filter: DBSCAN only opens a cluster at a core point
            # (>= min_points neighbours), so tiny clusters do not occur.  The
            # former `size > 4` gate never fired on 14 272 recorded clusters
            # (removed 2026-10-05).
            clusters = [points[labels == i] for i in range(max_label + 1)]
            return clusters, points_xy

        # Wall/pedestrian separation needs the z coordinate the projection
        # above throws away, so split while the cloud is still 3D and only
        # then project.
        from fcp.detection.cluster_split import split_clusters
        pts3d = np.asarray(pcd.points)
        clusters3d = [pts3d[labels == i] for i in range(max_label + 1)]

        def recluster(sub):
            """Re-run the same DBSCAN on a cluster's leftover points."""
            if len(sub) < 3:
                return []
            p = o3d.geometry.PointCloud()
            p.points = o3d.utility.Vector3dVector(sub)
            lab = np.array(p.cluster_dbscan(eps=0.3, min_points=10,
                                            print_progress=False))
            if lab.size == 0 or lab.max() < 0:
                return []
            return [sub[lab == i] for i in range(lab.max() + 1)]

        walls3d = [] if walls is not None else None
        clusters3d, _ = split_clusters(clusters3d, recluster, seed=split_seed,
                                       walls=walls3d)
        if walls is not None:
            walls.extend(w[:, :2] for w in walls3d)
        clusters = [c[:, :2] for c in clusters3d]
        return clusters, points_xy
