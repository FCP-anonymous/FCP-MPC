"""Streaming 3D map accumulation from world-frame scans (ROS-free core).

The 3D counterpart of ``fcp.tools.static_map.StaticMapFuser``: the mapping run
feeds it every deskewed scan the odometry node has already registered into the
world frame (FAST-LIO2's ``/cloud_registered``), and it maintains a
voxel-hashed point map that can be saved to ``.pcd`` at any time.

Why accumulate here instead of asking the SLAM node to dump its map?

  * It is backend-agnostic.  DLIO exports through a ``save_pcd`` service,
    FAST-LIO2 only writes ``PCD/scans.pcd`` when the process *exits* with
    ``pcd_save_en: true`` (and then only the full-resolution cloud).  A
    subscriber works with either, and with anything else that publishes a
    world-frame cloud.
  * It gives the same atomic incremental saves the 2D map already has: the
    map on disk is always complete, even if the run is killed.
  * The voxel grid bounds memory: at 0.1 m an indoor corridor site settles
    around a few million voxels regardless of how long the run lasts, because
    re-observing the same wall does not add points.

Memory guard: ``max_voxels`` caps the map (default 8e6 voxels ≈ 200 MB of
int64 keys + float32 centroids); once hit, new voxels are dropped and
``n_dropped`` counts them, but existing ones keep updating — a mapping run
degrades instead of OOM-ing the robot.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from fcp.mapping.pcd_io import write_pcd


class CloudAccumulator:
    """Voxel-hashed accumulation of world-frame points.

    Each occupied voxel stores the running mean of the points that fell into
    it (a centroid is a better map sample than an arbitrary hit, and it
    averages out sensor noise over repeat observations).
    """

    def __init__(self, voxel: float = 0.1, max_voxels: int = 8_000_000,
                 z_min: Optional[float] = None, z_max: Optional[float] = None):
        self.voxel = float(voxel)
        self.max_voxels = int(max_voxels)
        self.z_min = z_min
        self.z_max = z_max
        # key (int64 triple, packed) -> row index into _sums / _counts
        self._index = {}
        self._sums = np.zeros((0, 3), dtype=np.float64)
        self._counts = np.zeros((0,), dtype=np.int64)
        self.n_points = 0        # points fused (before voxelization)
        self.n_frames = 0
        self.n_dropped = 0       # points that hit the max_voxels ceiling

    # -- fusion ------------------------------------------------------------ #
    def add_points(self, points: np.ndarray) -> int:
        """Fuse an (N, 3) world-frame scan.  Returns the number of points used."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if pts.size == 0:
            return 0
        finite = np.isfinite(pts).all(axis=1)
        if self.z_min is not None:
            finite &= pts[:, 2] >= self.z_min
        if self.z_max is not None:
            finite &= pts[:, 2] <= self.z_max
        pts = pts[finite]
        if pts.shape[0] == 0:
            self.n_frames += 1
            return 0

        keys = np.floor(pts / self.voxel).astype(np.int64)
        # Collapse duplicates inside this scan first: one dict lookup per
        # distinct voxel instead of per point (a 32-beam scan has ~10x more
        # points than voxels).
        uniq, inverse, counts = np.unique(keys, axis=0, return_inverse=True,
                                          return_counts=True)
        sums = np.zeros((uniq.shape[0], 3), dtype=np.float64)
        np.add.at(sums, inverse, pts)

        n_existing = self._counts.shape[0]
        rows = np.empty(uniq.shape[0], dtype=np.int64)
        new_sums = []
        new_counts = []
        n_new = 0
        dropped = 0
        for i, key in enumerate(map(tuple, uniq)):
            row = self._index.get(key)
            if row is None:
                if n_existing + n_new >= self.max_voxels:
                    rows[i] = -1
                    dropped += int(counts[i])
                    continue
                row = n_existing + n_new
                self._index[key] = row
                new_sums.append(sums[i])
                new_counts.append(counts[i])
                n_new += 1
                rows[i] = -1  # already accounted for in the new arrays
            else:
                rows[i] = row

        keep = rows >= 0
        if keep.any():
            np.add.at(self._sums, rows[keep], sums[keep])
            np.add.at(self._counts, rows[keep], counts[keep])
        if n_new:
            self._sums = np.concatenate(
                [self._sums, np.asarray(new_sums, dtype=np.float64)], axis=0)
            self._counts = np.concatenate(
                [self._counts, np.asarray(new_counts, dtype=np.int64)], axis=0)

        used = int(pts.shape[0] - dropped)
        self.n_points += used
        self.n_dropped += dropped
        self.n_frames += 1
        return used

    # -- output ------------------------------------------------------------ #
    @property
    def n_voxels(self) -> int:
        return int(self._counts.shape[0])

    def points(self) -> np.ndarray:
        """(M, 3) float32 voxel centroids — the current 3D map."""
        if self._counts.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return (self._sums / self._counts[:, None]).astype(np.float32)

    def save(self, path: str, min_hits: int = 1) -> str:
        """Write the map to ``path`` (.pcd, atomic).

        ``min_hits`` drops voxels seen fewer than that many times — the cheap
        way to keep a moving pedestrian out of a *static* 3D map, exactly like
        ``min_vote_frac`` does in 2D.  Use 1 while mapping quickly, 2-3 for a
        slow survey drive."""
        pts = self.points()
        if min_hits > 1 and self._counts.shape[0]:
            pts = pts[self._counts >= int(min_hits)]
        return write_pcd(path, pts, binary=True)

    def summary(self) -> str:
        return ("%d voxels @ %.2f m from %d frames / %d points%s"
                % (self.n_voxels, self.voxel, self.n_frames, self.n_points,
                   "" if not self.n_dropped
                   else " (%d points dropped: max_voxels reached)" % self.n_dropped))
