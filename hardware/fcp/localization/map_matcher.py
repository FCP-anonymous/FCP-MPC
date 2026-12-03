"""Scan-to-map registration against a prebuilt 3D point-cloud map (ROS-free).

The core of the 3D localization node: given a live scan already registered
into the odometry frame and a guess for ``map <- odom``, refine that guess by
ICP against the map built during the mapping run.

Design points that matter for a **long corridor** — the case 2D AMCL handles
badly and this module exists for:

* **Point-to-plane ICP on a 3D map.**  A 2D scan matcher in a corridor sees
  two parallel lines and nothing else: the likelihood field is flat along the
  corridor, so AMCL's particles drift with the odometry and only snap back at
  a door or a junction.  The 3D map keeps the structure a horizontal slice
  throws away — door recesses, ceiling beams, wall fixtures, the floor's own
  slope — and those constrain the along-corridor direction.

* **Explicit degeneracy handling.**  Even in 3D some directions can stay
  unobservable (a perfectly featureless tube).  The correspondence normals are
  accumulated into ``N = Σ n nᵀ`` and eigen-decomposed; each eigenvalue's
  share of the trace is the fraction of observed surface normal "energy" that
  constrains that direction (the shares sum to 1 and, unlike a ratio to the
  largest eigenvalue, do not change when one surface family simply has more
  points).  The translation correction along direction *i* is then shrunk by
  ``e_i / (e_i + deg_lambda)``: well-observed directions pass through almost
  untouched, and a direction nobody observes is frozen at the odometry's
  value instead of sliding.  Shrinkage rather than a hard cut-off, so a
  weakly-observed direction still converges over successive updates (the
  correction is re-applied every match) with no threshold cliff.  This is the
  standard "solution remapping" idea for degenerate registration, damped.

* **Gated updates.**  A match is accepted only if the inlier fitness and RMSE
  pass, and if the jump from the previous estimate is below a limit.  A
  rejected match changes nothing — the node keeps publishing the last good
  transform, so localization degrades to pure odometry rather than teleporting
  the robot.

Open3D is imported lazily so this module can be imported (and its geometry
helpers used/tested) in environments without it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


def _o3d():
    import open3d as o3d  # noqa: WPS433 (deliberate lazy import)
    return o3d


# --------------------------------------------------------------------------- #
# small SE(3) helpers (numpy, no scipy/tf dependency)
# --------------------------------------------------------------------------- #
def yaw_matrix(yaw: float) -> np.ndarray:
    """4x4 rotation about +z."""
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    T = np.eye(4)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    return T


def make_transform(x: float, y: float, yaw: float, z: float = 0.0) -> np.ndarray:
    T = yaw_matrix(yaw)
    T[0, 3], T[1, 3], T[2, 3] = float(x), float(y), float(z)
    return T


def transform_to_xyyaw(T: np.ndarray) -> Tuple[float, float, float]:
    """(x, y, yaw) of a 4x4 transform (yaw = rotation about +z)."""
    T = np.asarray(T, dtype=np.float64)
    return float(T[0, 3]), float(T[1, 3]), float(math.atan2(T[1, 0], T[0, 0]))


def quat_from_matrix(T: np.ndarray) -> Tuple[float, float, float, float]:
    """(x, y, z, w) quaternion of a 4x4 transform's rotation block."""
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    trace = float(np.trace(R))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    return x / n, y / n, z / n, w / n


def matrix_from_quat(x: float, y: float, z: float, w: float) -> np.ndarray:
    """4x4 transform from a (x, y, z, w) quaternion (translation zero)."""
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return T


def flatten_to_planar(T: np.ndarray) -> np.ndarray:
    """Drop roll/pitch/z from a transform, keeping x, y and yaw.

    Used for the published ``map -> odom`` correction: the planner is planar,
    and letting a 6-DoF ICP correction tilt the odom frame would rotate the
    robot's own (already gravity-aligned) attitude estimate."""
    x, y, yaw = transform_to_xyyaw(T)
    return make_transform(x, y, yaw, z=0.0)


def angle_diff(a: float, b: float) -> float:
    """Signed smallest difference a - b, wrapped to (-pi, pi]."""
    d = (float(a) - float(b) + math.pi) % (2.0 * math.pi) - math.pi
    return d


# --------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------- #
@dataclass
class AlignResult:
    T: np.ndarray                    # refined map <- scan-frame transform
    fitness: float = 0.0             # inlier ratio (Open3D convention)
    inlier_rmse: float = float("inf")
    n_scan_points: int = 0
    n_map_points: int = 0
    ok: bool = False                 # passed the acceptance gates
    reason: str = ""
    degenerate: Tuple[bool, bool, bool] = (False, False, False)
    # per-eigendirection share of the surface-normal energy (sums to 1) and the
    # shrinkage actually applied to the translation correction along it
    energy: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    shrink: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    eig_dirs: np.ndarray = field(default_factory=lambda: np.eye(3))

    @property
    def xyyaw(self) -> Tuple[float, float, float]:
        return transform_to_xyyaw(self.T)


# --------------------------------------------------------------------------- #
# matcher
# --------------------------------------------------------------------------- #
class MapMatcher:
    """ICP registration of live scans against a prebuilt 3D map.

    Parameters
    ----------
    map_points : (N, 3) array
        The prior map, in the map frame (a mapping run's ``.pcd``).
    voxel : float
        Map/scan downsample size (m).  0.2-0.3 keeps corridors well
        constrained at a fraction of the cost of the raw cloud.
    crop_radius : float
        Only map points within this radius of the current estimate take part
        in a match — an indoor site's map is far bigger than one scan's reach.
    max_corr_dist : float
        ICP correspondence cutoff (m).  Must exceed the localization error you
        expect to correct, so start generous (1.0) and lower it if the match
        latches onto the wrong wall.
    min_fitness, max_rmse : float
        Acceptance gates on the ICP result.
    max_jump_xy, max_jump_yaw : float
        Reject a correction that moves the estimate more than this in one
        update (m / rad); a scan that matched the wrong corridor branch fails
        here rather than teleporting the robot.
    deg_lambda : float
        Degeneracy damping (see the module docstring): the translation
        correction along an eigendirection carrying a fraction ``e`` of the
        surface-normal energy is scaled by ``e / (e + deg_lambda)``.  The
        default 0.005 leaves a direction seen by even ~1% of the surfaces
        largely intact while freezing one seen by 0.01% of them.  Set 0 to
        disable degeneracy handling entirely.
    planar : bool
        Constrain corrections to x, y, yaw (recommended: FAST-LIO2's own
        attitude is gravity-aligned and better than ICP's).
    """

    def __init__(
        self,
        map_points: np.ndarray,
        voxel: float = 0.25,
        crop_radius: float = 40.0,
        max_corr_dist: float = 1.0,
        min_fitness: float = 0.45,
        max_rmse: float = 0.5,
        max_jump_xy: float = 2.0,
        max_jump_yaw: float = 0.5,
        deg_lambda: float = 0.005,
        planar: bool = True,
        normal_radius: Optional[float] = None,
        max_iterations: int = 30,
        cell_size: float = 10.0,
    ):
        o3d = _o3d()
        pts = np.asarray(map_points, dtype=np.float64).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if pts.shape[0] < 100:
            raise ValueError("prior map has only %d points -- is the .pcd right?"
                             % pts.shape[0])
        self.voxel = float(voxel)
        self.crop_radius = float(crop_radius)
        self.max_corr_dist = float(max_corr_dist)
        self.min_fitness = float(min_fitness)
        self.max_rmse = float(max_rmse)
        self.max_jump_xy = float(max_jump_xy)
        self.max_jump_yaw = float(max_jump_yaw)
        self.deg_lambda = float(deg_lambda)
        self.planar = bool(planar)
        self.max_iterations = int(max_iterations)

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(pts)
        cloud = cloud.voxel_down_sample(self.voxel)
        nr = float(normal_radius if normal_radius else max(3.0 * self.voxel, 0.3))
        cloud.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=nr, max_nn=20))
        self.map_pts = np.asarray(cloud.points, dtype=np.float64)
        self.map_normals = np.asarray(cloud.normals, dtype=np.float64)

        # Coarse 2D cell index for cropping (a full KD-tree query per update
        # would rebuild the same neighbourhood every time).
        self.cell_size = float(cell_size)
        keys = np.floor(self.map_pts[:, :2] / self.cell_size).astype(np.int64)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        self._sorted_idx = order
        sorted_keys = keys[order]
        uniq, starts = np.unique(sorted_keys, axis=0, return_index=True)
        ends = np.append(starts[1:], sorted_keys.shape[0])
        self._cells = {tuple(int(v) for v in k): (int(s), int(e))
                       for k, s, e in zip(uniq, starts, ends)}
        self._crop_cache_key = None
        self._crop_cache = None
        self._tgt_cache_key = None
        self._tgt_cache = None

    # -- map access -------------------------------------------------------- #
    def crop(self, center_xy) -> Tuple[np.ndarray, np.ndarray]:
        """Map points + normals within ``crop_radius`` of ``center_xy``.

        Cached per index cell, so consecutive updates a few centimetres apart
        reuse the same crop."""
        cx, cy = float(center_xy[0]), float(center_xy[1])
        key = (int(math.floor(cx / self.cell_size)),
               int(math.floor(cy / self.cell_size)))
        if key == self._crop_cache_key and self._crop_cache is not None:
            return self._crop_cache
        reach = int(math.ceil((self.crop_radius + self.cell_size) / self.cell_size))
        idx_parts = []
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                span = self._cells.get((key[0] + dx, key[1] + dy))
                if span is not None:
                    idx_parts.append(self._sorted_idx[span[0]:span[1]])
        if not idx_parts:
            empty = (np.zeros((0, 3)), np.zeros((0, 3)))
            self._crop_cache_key, self._crop_cache = key, empty
            return empty
        idx = np.concatenate(idx_parts)
        pts = self.map_pts[idx]
        keep = ((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) <= self.crop_radius ** 2
        out = (pts[keep], self.map_normals[idx][keep])
        self._crop_cache_key, self._crop_cache = key, out
        return out

    def _target(self, map_pts: np.ndarray, map_norms: np.ndarray):
        """Open3D target cloud + KD-tree for the current crop.

        Rebuilt only when the crop cell changes: while the robot stays within
        one index cell (and during a yaw-search's hypotheses) every ``align``
        reuses the same tree, which is the expensive part of a match on a slow
        CPU.  The cached cloud is never mutated — ICP and the degeneracy probe
        only read it."""
        if (self._tgt_cache_key == self._crop_cache_key
                and self._tgt_cache is not None):
            return self._tgt_cache
        o3d = _o3d()
        tgt = o3d.geometry.PointCloud()
        tgt.points = o3d.utility.Vector3dVector(map_pts)
        tgt.normals = o3d.utility.Vector3dVector(map_norms)
        tree = o3d.geometry.KDTreeFlann(tgt)
        self._tgt_cache_key = self._crop_cache_key
        self._tgt_cache = (tgt, tree)
        return self._tgt_cache

    # -- degeneracy -------------------------------------------------------- #
    def observability(self, normals: np.ndarray):
        """Eigen-decomposition of ``Σ n nᵀ`` over the given normals.

        Returns ``(energy, dirs)`` sorted descending: ``dirs[:, i]`` is a
        translation direction and ``energy[i]`` the fraction of the surface
        normals' energy constraining it (the three shares sum to 1, so this is
        comparable across scans and independent of point count)."""
        if normals.shape[0] == 0:
            return np.array([1.0, 0.0, 0.0]), np.eye(3)
        N = normals.T @ normals
        evals, evecs = np.linalg.eigh(N)
        order = np.argsort(evals)[::-1]
        evals, evecs = np.clip(evals[order], 0.0, None), evecs[:, order]
        total = float(evals.sum()) or 1.0
        return evals / total, evecs

    def _damp_degenerate(self, T_new: np.ndarray, T_init: np.ndarray,
                         normals: np.ndarray):
        """Shrink the translation correction along poorly observed directions.

        Returns ``(T, degenerate_flags, energy, shrink, dirs)``."""
        energy, dirs = self.observability(normals)
        # No correspondences to judge observability with (the gates will reject
        # this match anyway): pass the transform through rather than damping it
        # against a made-up eigenbasis.
        if self.deg_lambda <= 0.0 or normals.shape[0] == 0:
            ones = (1.0, 1.0, 1.0)
            return (T_new, (False, False, False),
                    tuple(float(e) for e in energy), ones, dirs)
        shrink = energy / (energy + self.deg_lambda)
        degenerate = tuple(bool(s < 0.5) for s in shrink)
        delta = T_new[:3, 3] - T_init[:3, 3]
        comps = (dirs.T @ delta) * shrink           # correction in eigenbasis
        T_out = T_new.copy()
        T_out[:3, 3] = T_init[:3, 3] + dirs @ comps
        return (T_out, degenerate, tuple(float(e) for e in energy),
                tuple(float(s) for s in shrink), dirs)

    # -- registration ------------------------------------------------------ #
    def align(self, scan_points: np.ndarray, T_init: np.ndarray,
              max_corr_dist: Optional[float] = None,
              apply_gates: bool = True) -> AlignResult:
        """Refine ``T_init`` (map <- scan frame) by ICP against the prior map.

        ``scan_points`` are in the *scan* frame that ``T_init`` maps into the
        map frame — i.e. feed the odometry-frame registered cloud together
        with the current ``map <- odom`` estimate.
        """
        o3d = _o3d()
        T_init = np.asarray(T_init, dtype=np.float64).reshape(4, 4)
        scan = np.asarray(scan_points, dtype=np.float64).reshape(-1, 3)
        scan = scan[np.isfinite(scan).all(axis=1)]
        if scan.shape[0] < 50:
            return AlignResult(T=T_init.copy(), n_scan_points=int(scan.shape[0]),
                               reason="scan too small")

        src = o3d.geometry.PointCloud()
        src.points = o3d.utility.Vector3dVector(scan)
        src = src.voxel_down_sample(self.voxel)

        center = (T_init[:3, :3] @ np.median(scan, axis=0) + T_init[:3, 3])
        map_pts, map_norms = self.crop(center[:2])
        if map_pts.shape[0] < 100:
            return AlignResult(T=T_init.copy(), n_scan_points=len(src.points),
                               n_map_points=int(map_pts.shape[0]),
                               reason="no prior map near the estimate")
        tgt, tgt_tree = self._target(map_pts, map_norms)

        dist = float(max_corr_dist if max_corr_dist else self.max_corr_dist)
        reg = o3d.pipelines.registration.registration_icp(
            src, tgt, dist, T_init,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=self.max_iterations),
        )
        T_new = np.asarray(reg.transformation, dtype=np.float64)
        if self.planar:
            T_new = flatten_to_planar(T_new)

        # Degeneracy is judged on the normals of the map points the scan
        # actually reached (crop + correspondence distance), not the whole map.
        src_in_map = np.asarray(src.points) @ T_new[:3, :3].T + T_new[:3, 3]
        if src_in_map.shape[0] and map_pts.shape[0]:
            picked = []
            step = max(1, src_in_map.shape[0] // 2000)   # ~2k probes is plenty
            for p in src_in_map[::step]:
                k, idx, d2 = tgt_tree.search_knn_vector_3d(p, 1)
                if k and d2[0] <= dist * dist:
                    picked.append(idx[0])
            corr_normals = map_norms[np.asarray(picked, dtype=np.int64)] \
                if picked else np.zeros((0, 3))
        else:
            corr_normals = np.zeros((0, 3))

        T_new, degenerate, energy, shrink, dirs = self._damp_degenerate(
            T_new, T_init, corr_normals)

        res = AlignResult(
            T=T_new, fitness=float(reg.fitness),
            inlier_rmse=float(reg.inlier_rmse),
            n_scan_points=len(src.points), n_map_points=int(map_pts.shape[0]),
            degenerate=degenerate, energy=energy, shrink=shrink, eig_dirs=dirs,
        )
        if not apply_gates:
            res.ok = True
            return res

        x0, y0, yaw0 = transform_to_xyyaw(T_init)
        x1, y1, yaw1 = transform_to_xyyaw(T_new)
        jump = math.hypot(x1 - x0, y1 - y0)
        dyaw = abs(angle_diff(yaw1, yaw0))
        if reg.fitness < self.min_fitness:
            res.reason = "fitness %.2f < %.2f" % (reg.fitness, self.min_fitness)
        elif reg.inlier_rmse > self.max_rmse:
            res.reason = "rmse %.2f > %.2f" % (reg.inlier_rmse, self.max_rmse)
        elif jump > self.max_jump_xy:
            res.reason = "xy jump %.2f m > %.2f" % (jump, self.max_jump_xy)
        elif dyaw > self.max_jump_yaw:
            res.reason = "yaw jump %.2f rad > %.2f" % (dyaw, self.max_jump_yaw)
        else:
            res.ok = True
        return res

    # -- initialization ---------------------------------------------------- #
    def multi_start(self, scan_points: np.ndarray, T_init: np.ndarray,
                    radius: float = 3.0, xy_step: float = 1.5,
                    n_yaw: int = 12, yaw_span: Optional[float] = None,
                    top_k: int = 8,
                    min_margin: float = 0.08,
                    min_score: float = 0.5,
                    score_dist: float = 0.3,
                    coarse_voxel: Optional[float] = None,
                    coarse_dist: float = 0.5,
                    coarse_max_points: int = 400,
                    cluster_xy: float = 0.5,
                    cluster_yaw: float = 0.26) -> AlignResult:
        """Initialization/re-localization when the position guess itself may be
        off by up to ``radius`` metres (a marked-but-unmeasured start spot, or
        a lost filter): seed a grid of poses around ``T_init`` and keep the
        best ICP result **only if it is unambiguous**.

        Two stages keep it fast enough for a robot CPU: every seed (xy grid
        within ``radius``, ``n_yaw`` headings each) is first scored by a
        single correspondence pass on a small subsampled scan, then only the
        ``top_k`` seeds get the full ICP refinement.

        Candidates are compared by their **tight-inlier score** -- the
        fraction of scan points within ``score_dist`` (0.3 m) of the map at
        the refined pose -- NOT by ICP's own fitness at the wide basin
        distance: with a 2 m correspondence cutoff every pose in a corridor
        "matches" something and all fitness values saturate at 1.0 (measured
        on the 2026-08-07 corridor bag), while at 0.3 m a correct pose scores
        ~0.7 and a wrong-branch or flipped pose far less.  Refined poses are
        clustered (within ``cluster_xy`` m / ``cluster_yaw`` rad is the same
        solution -- different seeds converging to one basin must not count as
        agreement); the winner is accepted only if its score passes
        ``min_score`` AND beats the best *distinct* runner-up by
        ``min_margin``.  In a self-similar corridor stretch the margin
        collapses and the search reports failure instead of guessing --
        ``reason`` then names both candidates so the operator can pick.

        ``yaw_span`` limits the heading sweep to ± that many radians around
        the guess (None = full circle).  Use it when the heading is roughly
        known (a marked start spot implies an approximate parking
        direction): it cuts the search several-fold and removes the far-away
        basins from the comparison entirely.  Cautionary tale from the
        2026-08-07 corridor bag: a whole-run swath aligned by a *single* ICP
        descent landed in a look-alike basin ~163 deg / 3 m off, and its
        per-scan residuals looked healthy -- only the tight-score comparison
        across yaw hypotheses exposed it.  Never trust one descent's result
        in this site; that is exactly what this sweep-and-compare exists
        for.  For mid-run re-localization, match an accumulated multi-scan
        submap rather than one scan (the node's ``--relocalize-window``) --
        more geometry per decision is the cheapest ambiguity killer.

        The returned ``fitness``/``inlier_rmse`` are the tight-score values.
        The usual jump gates deliberately do not apply: this is a reseed, the
        whole point is that the estimate may be far off.
        """
        o3d = _o3d()
        T_init = np.asarray(T_init, dtype=np.float64).reshape(4, 4)
        scan = np.asarray(scan_points, dtype=np.float64).reshape(-1, 3)
        scan = scan[np.isfinite(scan).all(axis=1)]
        if scan.shape[0] < 50:
            return AlignResult(T=T_init.copy(),
                               n_scan_points=int(scan.shape[0]),
                               reason="scan too small")
        x0, y0, yaw0 = transform_to_xyyaw(T_init)

        # seed grid: xy offsets within the radius x evenly spaced headings
        n_step = int(math.ceil(radius / max(xy_step, 1e-3)))
        offsets = [(dx * xy_step, dy * xy_step)
                   for dx in range(-n_step, n_step + 1)
                   for dy in range(-n_step, n_step + 1)
                   if (dx * xy_step) ** 2 + (dy * xy_step) ** 2
                   <= radius ** 2 + 1e-9]
        if yaw_span is not None and yaw_span < math.pi:
            k = max(1, int(math.ceil(2.0 * float(yaw_span)
                                     / (2.0 * math.pi / max(1, int(n_yaw))))))
            yaws = [yaw0 + float(yaw_span) * (2.0 * i / k - 1.0)
                    for i in range(k + 1)]
        else:
            yaws = [yaw0 + 2.0 * math.pi * i / max(1, int(n_yaw))
                    for i in range(max(1, int(n_yaw)))]

        # stage 1: cheap scoring -- one correspondence pass per seed on a
        # coarse scan against the (cached) crop around the guess
        src = o3d.geometry.PointCloud()
        src.points = o3d.utility.Vector3dVector(scan)
        coarse = src.voxel_down_sample(
            float(coarse_voxel if coarse_voxel else max(2.0 * self.voxel, 0.5)))
        c_pts = np.asarray(coarse.points)
        if c_pts.shape[0] > int(coarse_max_points):
            sel = np.linspace(0, c_pts.shape[0] - 1, int(coarse_max_points),
                              dtype=np.int64)
            coarse = o3d.geometry.PointCloud()
            coarse.points = o3d.utility.Vector3dVector(c_pts[sel])
        # the fine cloud scores the refined candidates at score_dist
        fine = src.voxel_down_sample(self.voxel)
        center = (T_init[:3, :3] @ np.median(scan, axis=0) + T_init[:3, 3])
        map_pts, map_norms = self.crop(center[:2])
        if map_pts.shape[0] < 100:
            return AlignResult(T=T_init.copy(), n_scan_points=len(src.points),
                               n_map_points=int(map_pts.shape[0]),
                               reason="no prior map near the estimate")
        tgt, _tree = self._target(map_pts, map_norms)
        scored = []
        for ox, oy in offsets:
            for yaw in yaws:
                guess = make_transform(x0 + ox, y0 + oy, yaw)
                ev = o3d.pipelines.registration.evaluate_registration(
                    coarse, tgt, float(coarse_dist), guess)
                scored.append((float(ev.fitness), guess))
        scored.sort(key=lambda s: -s[0])

        # stage 2: full ICP on the best seeds, each refined pose then scored
        # by its tight-inlier fraction (see the docstring: ICP's own fitness
        # at the wide basin distance saturates and cannot rank candidates)
        dist = max(self.max_corr_dist, 2.0)
        refined = []
        for _fit, guess in scored[:max(1, int(top_k))]:
            res = self.align(scan, guess, max_corr_dist=dist,
                             apply_gates=False)
            ev = o3d.pipelines.registration.evaluate_registration(
                fine, tgt, float(score_dist), res.T)
            res.fitness = float(ev.fitness)
            res.inlier_rmse = float(ev.inlier_rmse)
            refined.append(res)
        refined.sort(key=lambda r: (-r.fitness, r.inlier_rmse))
        clusters = []                      # list of best-member AlignResults
        for res in refined:
            rx, ry, ryaw = res.xyyaw
            for rep in clusters:
                px, py, pyaw = rep.xyyaw
                if (math.hypot(rx - px, ry - py) <= cluster_xy
                        and abs(angle_diff(ryaw, pyaw)) <= cluster_yaw):
                    break
            else:
                clusters.append(res)

        best = clusters[0]
        margin = (best.fitness - clusters[1].fitness
                  if len(clusters) > 1 else float("inf"))
        n_seeds = len(offsets) * len(yaws)
        if best.fitness < min_score:
            best.ok = False
            best.reason = ("multi-start (%d seeds): best score %.2f < %.2f "
                           "(inliers at %.2f m)"
                           % (n_seeds, best.fitness, min_score, score_dist))
        elif margin < min_margin:
            bx, by, byaw = best.xyyaw
            rx, ry, ryaw = clusters[1].xyyaw
            best.ok = False
            best.reason = ("multi-start (%d seeds): AMBIGUOUS -- "
                           "(%.2f, %.2f, %.2f) score %.2f vs "
                           "(%.2f, %.2f, %.2f) score %.2f (margin %.3f < %.3f)"
                           % (n_seeds, bx, by, byaw, best.fitness,
                              rx, ry, ryaw, clusters[1].fitness,
                              margin, min_margin))
        else:
            best.ok = True
            best.reason = ("multi-start (%d seeds, %d distinct solutions): "
                           "score %.2f, margin %s"
                           % (n_seeds, len(clusters), best.fitness,
                              ("%.3f" % margin) if math.isfinite(margin)
                              else "unopposed"))
        return best

    def yaw_search(self, scan_points: np.ndarray, T_init: np.ndarray,
                   n_yaw: int = 12, max_corr_dist: Optional[float] = None,
                   xy_offsets=((0.0, 0.0),)) -> AlignResult:
        """Coarse initialization: try ``n_yaw`` headings (and optional xy
        offsets) around ``T_init`` and keep the best-fitting ICP result.

        Used when seeding the filter from a rough guess — a hand-typed start
        pose or RViz's 2D Pose Estimate.  ICP alone has a basin of maybe
        ±30 deg; a corridor's two look-alike directions need the sweep."""
        best: Optional[AlignResult] = None
        dist = float(max_corr_dist if max_corr_dist else max(self.max_corr_dist, 2.0))
        x0, y0, yaw0 = transform_to_xyyaw(np.asarray(T_init, dtype=np.float64))
        for i in range(max(1, int(n_yaw))):
            dyaw = 2.0 * math.pi * i / max(1, int(n_yaw))
            for ox, oy in xy_offsets:
                guess = make_transform(x0 + ox, y0 + oy, yaw0 + dyaw)
                res = self.align(scan_points, guess, max_corr_dist=dist,
                                 apply_gates=False)
                # Fitness first, RMSE as the tie-break: a wrong-branch match in
                # a symmetric corridor can have a low RMSE over few inliers.
                if best is None or (res.fitness, -res.inlier_rmse) > \
                        (best.fitness, -best.inlier_rmse):
                    best = res
        assert best is not None
        best.ok = (best.fitness >= self.min_fitness
                   and best.inlier_rmse <= self.max_rmse)
        if not best.ok:
            best.reason = ("best of %d yaw hypotheses: fitness %.2f, rmse %.2f"
                           % (n_yaw, best.fitness, best.inlier_rmse))
        return best
