"""Split pedestrian-plus-wall clusters using the scan's 3D structure.

DBSCAN merges a pedestrian's returns with the wall they walk past, and the
deployed pipeline then discards the merged cluster whole -- either because
it hugs the static map (background mask) or because its 2D footprint
exceeds the pedestrian size gate.  Both defences take the pedestrian with
the wall; see the development notes (not included) for the
measurements.

The discriminator this module adds is the one 2D cannot express: **a wall
is a vertical plane, a person is not**.  A vertical plane is

    {p : n . pi_xy(p) = c},   n in R^2, ||n|| = 1

i.e. a *line in the xy projection*, so the fit itself is a 2-point RANSAC
over the projected points.  The 3D information enters the **acceptance
test** rather than the fit: a genuine wall's inliers span a tall,
continuously occupied height range, whereas a chance line through a row of
legs does not.  That test is why this needs the z coordinate that
``Detector.extract_clusters`` otherwise drops.

Deterministic by construction: the RANSAC uses a seeded ``default_rng`` and
never touches Open3D's unseeded ``segment_plane``.  Map-free, so it applies
unchanged when no prior map exists.
"""
from __future__ import annotations

import numpy as np

# Defaults tuned for a 2-3 m indoor corridor observed by a 3D lidar with
# the detector's z window of [0.1, 2.0] m.
SPLIT_EXTENT = 1.2      # tau   [m]  only clusters wider than this are split
                        #            (matches the tracker's max_extent gate)
PLANE_TOL = 0.10        # delta [m]  inlier band half-width
MIN_SUPPORT = 0.30      # rho_min    inliers / cluster points
MIN_RUN = 1.0           # L_min [m]  inlier extent along the plane
MIN_HEIGHT = 0.8        # H_min [m]  inlier vertical extent
MIN_Z_FILL = 0.6        # kappa      occupied fraction of the z bins spanned
Z_BINS = 8
N_ITER = 120
MAX_SPLITS = 3          # K


def _extent_xy(pts):
    """max(w, h) of the axis-aligned 2D bounding box -- the size-gate metric."""
    if len(pts) == 0:
        return 0.0
    xy = pts[:, :2]
    return float(np.max(xy.max(axis=0) - xy.min(axis=0)))


def _wall_like(inl, direction, min_run, min_height, min_z_fill, z_bins):
    """The 3D acceptance test: is this inlier set a tall, continuous slab?"""
    if len(inl) < 3:
        return False
    proj = inl[:, :2] @ direction
    if float(proj.max() - proj.min()) < min_run:
        return False
    z = inl[:, 2]
    dz = float(z.max() - z.min())
    if dz < min_height:
        return False
    # vertical continuity: a wall fills the height band it spans; a row of
    # legs, or a bench, leaves most of it empty.
    hist, _ = np.histogram(z, bins=z_bins, range=(z.min(), z.max()))
    return float((hist > 0).mean()) >= min_z_fill


def _fit_vertical_plane(pts, rng, tol, n_iter):
    """Seeded 2-point RANSAC for a vertical plane -> (inlier mask, direction).

    Returns the largest inlier set found, or (None, None) if the cluster is
    too small to sample.
    """
    n = len(pts)
    if n < 2:
        return None, None
    xy = pts[:, :2]
    best_mask, best_dir, best_n = None, None, 0
    ia = rng.integers(0, n, size=n_iter)
    ib = rng.integers(0, n, size=n_iter)
    for a, b in zip(ia, ib):
        d = xy[b] - xy[a]
        L = float(np.hypot(*d))
        if L < 1e-6:
            continue
        d = d / L
        nrm = np.array([-d[1], d[0]])       # unit normal of the vertical plane
        resid = np.abs((xy - xy[a]) @ nrm)
        mask = resid <= tol
        k = int(mask.sum())
        if k > best_n:
            best_mask, best_dir, best_n = mask, d, k
    return best_mask, best_dir


def split_cluster(pts, recluster, rng,
                  split_extent=SPLIT_EXTENT, plane_tol=PLANE_TOL,
                  min_support=MIN_SUPPORT, min_run=MIN_RUN,
                  min_height=MIN_HEIGHT, min_z_fill=MIN_Z_FILL,
                  z_bins=Z_BINS, n_iter=N_ITER, max_splits=MAX_SPLITS,
                  walls=None):
    """Peel vertical planes off one (N, 3) cluster; -> list of (M, 3) arrays.

    ``recluster(pts) -> list of arrays`` re-runs the caller's DBSCAN on the
    leftover points, so this module stays independent of Open3D.
    ``walls`` (optional list) collects the (M, 3) inlier set of every plane
    that passed the wall test -- the peeled-off byproduct, for
    visualization only; the split itself is unchanged.
    """
    out, work = [], [np.asarray(pts, float)]
    for _ in range(max_splits):
        nxt = []
        for c in work:
            if len(c) < 3 or _extent_xy(c) <= split_extent:
                out.append(c)                       # small enough: keep as is
                continue
            mask, direction = _fit_vertical_plane(c, rng, plane_tol, n_iter)
            if mask is None or mask.sum() < max(3, int(min_support * len(c))):
                out.append(c)                       # no plane worth removing
                continue
            if not _wall_like(c[mask], direction, min_run, min_height,
                              min_z_fill, z_bins):
                out.append(c)                       # a line, but not a wall
                continue
            if walls is not None:
                walls.append(c[mask])
            rest = c[~mask]
            if len(rest) < 3:
                continue                            # the cluster *was* a wall
            nxt.extend(recluster(rest))
        if not nxt:
            break
        work = nxt
    else:
        out.extend(work)                            # ran out of split budget
    return [c for c in out if len(c)]


def split_clusters(clusters, recluster, seed=0, walls=None, **kw):
    """Apply :func:`split_cluster` to every cluster.  -> (clusters, n_split).

    ``n_split`` counts clusters that came back as more than one piece, for
    logging.  A fresh seeded rng per call keeps a run reproducible.
    ``walls`` is forwarded to :func:`split_cluster`.
    """
    rng = np.random.default_rng(seed)
    out, n_split = [], 0
    for c in clusters:
        pieces = split_cluster(c, recluster, rng, walls=walls, **kw)
        if len(pieces) != 1:
            n_split += 1
        out.extend(pieces)
    return out, n_split
