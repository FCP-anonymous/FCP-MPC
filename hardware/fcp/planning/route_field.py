"""Geodesic cost-to-go on the prebuilt static map ("route on the prior").

Global guidance belongs on the *prebuilt* map: people -- moving or standing
-- are transient at route timescales, and letting live perception into the
router is what produced the fallback-straight -> infeasible-NLP cascades in
the Gazebo evaluations.  This module provides that guidance for the sampling
MPC: a Dijkstra cost-to-go field d(x) from the goal over the inflated free
space of the static map.  ``FunctionalCPMPC.score_paths`` consumes it in
place of the Euclidean distance-to-goal, so rollouts are scored by *actual
route progress* (around shelves and corners) while every obstacle --
static occupancy, dynamic CP constraints -- keeps being enforced on live
perception exactly as before.

ROS-free; built once per (map, goal) at startup (~0.1 s for a 384x384 map).
"""

import heapq

import numpy as np


class RouteField:
    """Dijkstra cost-to-go [m] to ``goal`` over the static map's free space.

    Parameters
    ----------
    static_map : dict
        As loaded by ``fcp.tools.static_map.load_static_map_any`` (keys
        ``prob`` with [x_idx, y_idx] indexing, ``origin``, ``resolution``,
        ``occupied_threshold``).
    goal : (2,) world xy
    inflate_radius : float
        Free space is eroded by this radius [m] before routing (robot
        radius + margin), so routes keep the same clearance the planners
        enforce.
    """

    def __init__(self, static_map, goal, inflate_radius=0.45):
        self.goal = np.asarray(goal, np.float64).reshape(2)
        self.origin = np.asarray(static_map['origin'], np.float64).reshape(2)
        self.res = float(static_map['resolution'])
        prob = np.asarray(static_map['prob'], np.float32)
        thr = float(static_map.get('occupied_threshold', 0.5))

        occ = prob >= thr
        from scipy.ndimage import distance_transform_edt
        clearance = distance_transform_edt(~occ) * self.res
        free = clearance > inflate_radius   # unknown cells route like free:
        # the prebuilt maps mark unreachable outside/holes occupied or the
        # EDT of nearby walls excludes them; treating mid-floor unknowns as
        # blocked would sever routes through poorly-scanned patches.

        self.d = self._dijkstra(free, self._cell(self.goal))
        finite = np.isfinite(self.d)
        self.reached = bool(finite.any())
        self.d_max = float(self.d[finite].max()) if self.reached else 0.0

    def _cell(self, xy):
        c = np.floor((np.asarray(xy) - self.origin) / self.res).astype(int)
        return int(c[0]), int(c[1])

    def _dijkstra(self, free, goal_cell):
        H, W = free.shape
        d = np.full((H, W), np.inf, np.float64)
        gx, gy = goal_cell
        if not (0 <= gx < H and 0 <= gy < W):
            return d
        if not free[gx, gy]:
            # goal sits inside the inflation ring (e.g. against a shelf):
            # snap to the nearest free cell so the field still exists.
            fx, fy = np.nonzero(free)
            if len(fx) == 0:
                return d
            k = np.argmin((fx - gx) ** 2 + (fy - gy) ** 2)
            gx, gy = int(fx[k]), int(fy[k])
        steps = [(dx, dy, self.res * np.hypot(dx, dy))
                 for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                 if (dx, dy) != (0, 0)]
        d[gx, gy] = 0.0
        pq = [(0.0, gx, gy)]
        while pq:
            dist, x, y = heapq.heappop(pq)
            if dist > d[x, y]:
                continue
            for dx, dy, w in steps:
                nx, ny = x + dx, y + dy
                if 0 <= nx < H and 0 <= ny < W and free[nx, ny]:
                    nd = dist + w
                    if nd < d[nx, ny]:
                        d[nx, ny] = nd
                        heapq.heappush(pq, (nd, nx, ny))
        return d

    def query(self, pts_xy):
        """Route distance [m] for (N, 2) world points.

        Points off the field (outside the map, inside inflation, or in a
        pocket unreachable from the goal) fall back to
        ``d_max + euclidean-to-goal`` -- strictly worse than any on-route
        point but still sloped toward the goal, so scoring keeps a
        gradient even for stray rollout samples.
        """
        pts = np.asarray(pts_xy, np.float64).reshape(-1, 2)
        idx = np.floor((pts - self.origin) / self.res).astype(int)
        H, W = self.d.shape
        inside = ((idx[:, 0] >= 0) & (idx[:, 0] < H)
                  & (idx[:, 1] >= 0) & (idx[:, 1] < W))
        out = np.empty(len(pts), np.float64)
        out[inside] = self.d[idx[inside, 0], idx[inside, 1]]
        out[~inside] = np.inf
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = self.d_max + np.linalg.norm(pts[bad] - self.goal,
                                                   axis=1)
        return out
