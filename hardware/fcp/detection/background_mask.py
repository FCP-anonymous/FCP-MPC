"""Static-map background subtraction for lidar clusters.

Partially observed walls / shelves / pillars produce DBSCAN clusters whose
centroid slides with the robot's viewpoint (the visible L- or arc-shaped
segment moves), which the tracker's Kalman velocity gate then misreads as a
dynamic obstacle.  The field-standard fix is to classify clusters against
the prebuilt static map *before* tracking: a cluster whose points lie on
(or within a small margin of) the map's occupied cells is background and is
dropped from the detection stream.

Pedestrians walk in free space, so their clusters are unaffected; genuinely
new static obstacles (moved furniture, unmapped areas) are NOT masked and
keep flowing to the tracker, whose velocity gate settles them as static.
Static safety is unaffected either way: the planners' hard occupancy filter
works on the raw occupancy grid, not on detections.
"""

import numpy as np


class StaticBackgroundMask:
    """Point/cluster membership test against a prebuilt static map.

    Parameters
    ----------
    static_map : dict
        As loaded by ``fcp.tools.static_map.load_static_map_any``: keys
        ``prob`` (H, W with [x_idx, y_idx] indexing), ``origin``,
        ``resolution``, ``occupied_threshold``, and optionally ``sdf``
        (signed EDT, positive in free space).  ``sdf`` is used when
        present; otherwise a distance-to-occupied field is computed once
        here from ``prob``.
    margin : float
        Distance [m] within which a point counts as background.  Covers
        localization error plus map discretization (default 0.35 m ≈
        3.5 cells at 0.1 m).
    bg_fraction : float
        A cluster is background when at least this fraction of its points
        lies within ``margin`` of static occupancy.
    """

    def __init__(self, static_map, margin=0.35, bg_fraction=0.6):
        self.margin = float(margin)
        self.bg_fraction = float(bg_fraction)
        self.origin = np.asarray(static_map['origin'], np.float64).reshape(2)
        self.res = float(static_map['resolution'])

        sdf = static_map.get('sdf')
        if sdf is not None:
            # signed EDT: positive = distance to occupied, negative inside
            dist = np.maximum(np.asarray(sdf, np.float32), 0.0)
        else:
            from scipy.ndimage import distance_transform_edt
            prob = np.asarray(static_map['prob'], np.float32)
            thr = float(static_map.get('occupied_threshold', 0.5))
            occ = prob >= thr
            dist = (distance_transform_edt(~occ) * self.res).astype(np.float32)
        self.dist = dist  # (H, W), distance [m] to nearest static-occupied cell

    def distances(self, pts_xy):
        """Distance [m] of each point to the static map's occupancy.

        Points outside the map return +inf (unmapped terrain is never
        background — a wall there is a genuinely new obstacle).
        """
        pts = np.asarray(pts_xy, np.float64).reshape(-1, 2)
        idx = np.floor((pts - self.origin) / self.res).astype(int)
        inside = ((idx[:, 0] >= 0) & (idx[:, 0] < self.dist.shape[0])
                  & (idx[:, 1] >= 0) & (idx[:, 1] < self.dist.shape[1]))
        out = np.full(len(pts), np.inf, np.float64)
        out[inside] = self.dist[idx[inside, 0], idx[inside, 1]]
        return out

    def point_is_background(self, pts_xy):
        """Boolean mask: True where a point is on/near static occupancy."""
        return self.distances(pts_xy) < self.margin

    def cluster_is_background(self, cluster_pts):
        """True when >= ``bg_fraction`` of the cluster hugs the static map."""
        if len(cluster_pts) == 0:
            return False
        return (self.point_is_background(cluster_pts).mean()
                >= self.bg_fraction)
