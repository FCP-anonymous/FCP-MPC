"""
Goal-biased frontier-exploration planner.

Runs at a *lower rate* than the MPC.  Each invocation:

1. Builds a traversable mask (known-free, obstacle-inflated) from the
   :class:`~fcp.detection.local_map.LocalOccupancyMap`.
2. If the final goal already lies in known-free space and is reachable,
   plans an A* path straight to it (``status='direct'``).
3. Otherwise detects frontiers (free/unknown boundaries) and picks the one
   minimising ``path_cost(robot, frontier) + goal_bias * dist(frontier, goal)``
   -- i.e. exploration biased toward the goal -- then A*-plans to it
   (``status='frontier'``).
4. Resamples the resulting polyline by arc length into ``n_steps`` waypoints
   spaced ``v_ref * dt`` apart, giving a velocity-consistent reference the MPC
   can actually track (one waypoint per horizon stage).

If no path is found (no frontiers, or A* fails / is capped), it falls back to a
straight-line reference toward the goal (``status='fallback_straight'``); the
MPC's SDF constraints still keep that motion collision-free, and the next
replan will exploit the freshly grown map.

The planner never mutates the map and holds no ROS dependency, so it is unit-
testable in isolation.
"""

import heapq

import numpy as np

_SQRT2 = np.sqrt(2.0)
# 8-connected neighbourhood: (di, dj, step_cost)
_NEIGHBORS = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, _SQRT2), (-1, 1, _SQRT2), (1, -1, _SQRT2), (1, 1, _SQRT2),
)


class FrontierPlanner:
    """Low-rate global planner producing an MPC reference trajectory.

    Parameters
    ----------
    n_steps : int
        Reference length = MPC horizon length.
    dt : float
        MPC timestep (s).  Reference waypoint spacing is ``v_ref * dt``.
    v_ref : float
        Nominal reference speed (m/s); should be <= the MPC's ``max_linear_x``.
    inflate_radius : float
        Obstacle inflation (m) used when building the planning mask.  Use the
        robot radius (+ margin) so planned paths keep clearance.
    goal_bias : float
        Weight on ``dist(frontier, goal)`` in frontier scoring.  0 → nearest-
        frontier exploration; large → strongly head toward the goal.
    frontier_min_cluster : int
        Minimum frontier-cluster size (cells) to consider.
    frontier_clearance : float
        Drop frontiers within this distance (m) of an obstacle.
    max_frontier_range : float or None
        Only consider frontiers within this range (m) of the robot.
    max_candidates : int
        Cap on how many ranked frontiers to attempt A* to per replan.
    max_expansions : int
        Safety cap on A* node expansions (per planning call).
    explore : bool
        Enable the frontier-exploration stage (default True, legacy
        behaviour).  Set False when a trusted global map is loaded
        (``fcp_with_map`` / layered-map runs): with the environment known,
        frontier chasing is useless at best -- and when the goal path is
        only *transiently* severed (e.g. a pedestrian's inflated disc), it
        actively drags the robot toward unknown-space boundaries instead of
        letting the straight-line fallback hold course until the blockage
        clears.
    """

    def __init__(
        self,
        n_steps=12,
        dt=0.2,
        v_ref=0.6,
        inflate_radius=0.45,
        goal_bias=2.0,
        frontier_min_cluster=5,
        frontier_clearance=0.0,
        max_frontier_range=None,
        max_candidates=5,
        max_expansions=200_000,
        explore=True,
    ):
        self.n_steps = n_steps
        self.dt = dt
        self.v_ref = v_ref
        self.inflate_radius = inflate_radius
        self.goal_bias = goal_bias
        self.frontier_min_cluster = frontier_min_cluster
        self.frontier_clearance = frontier_clearance
        self.max_frontier_range = max_frontier_range
        self.max_candidates = max_candidates
        self.max_expansions = max_expansions
        self.explore = bool(explore)

    # ================================================================== #
    #  Public interface                                                   #
    # ================================================================== #

    def plan(self, robot_xy, goal, local_map):
        """Compute a reference trajectory.

        Returns a dict with keys:
            'reference' : (n_steps, 2) world waypoints  -- always present
            'path'      : (P, 2) world polyline or None
            'frontier'  : (2,) chosen frontier (world) or None
            'frontiers' : (M, 2) all candidate frontiers (world), for viz
            'status'    : 'direct' | 'frontier' | 'fallback_straight' | 'blocked'
        """
        robot_xy = np.asarray(robot_xy, dtype=float)
        goal = np.asarray(goal, dtype=float)

        trav = local_map.get_traversable_mask(self.inflate_radius)
        start = self._world_cell(local_map, robot_xy)
        # The robot is physically in free space: force a small disk around it
        # traversable so A* can always start (handles inflation overlapping the
        # robot when it hugs a wall).
        self._clear_disk(trav, start, self.inflate_radius, local_map.resolution)

        frontiers = np.empty((0, 2))

        # ---- (1) try a direct path to the goal --------------------------
        goal_cell = self._world_cell(local_map, goal)
        if self._in_bounds(trav, goal_cell) and trav[goal_cell]:
            cells = self._astar(trav, start, goal_cell)
            if cells is not None:
                return self._finish(local_map, robot_xy, goal, cells,
                                    frontier=None, frontiers=frontiers,
                                    status='direct')

        # ---- (2) goal-biased frontier selection (skipped when the global
        #      map is trusted: explore=False) -----------------------------
        if not self.explore:
            return {
                'reference': self._straight_reference(robot_xy, goal),
                'path': None,
                'frontier': None,
                'frontiers': frontiers,
                'status': 'fallback_straight',
            }

        frontiers, _sizes = local_map.get_frontiers(
            min_cluster_cells=self.frontier_min_cluster,
            robot_xy=robot_xy,
            max_range=self.max_frontier_range,
            obstacle_clearance=self.frontier_clearance,
        )

        if frontiers.shape[0] > 0:
            # rank by exploration-cost + goal bias (cheap straight-line proxy)
            d_robot = np.linalg.norm(frontiers - robot_xy, axis=-1)
            d_goal = np.linalg.norm(frontiers - goal, axis=-1)
            order = np.argsort(d_robot + self.goal_bias * d_goal)

            for idx in order[: self.max_candidates]:
                f_xy = frontiers[idx]
                f_cell = self._nearest_traversable(
                    trav, self._world_cell(local_map, f_xy), max_r=8
                )
                if f_cell is None:
                    continue
                cells = self._astar(trav, start, f_cell)
                if cells is not None:
                    return self._finish(local_map, robot_xy, goal, cells,
                                        frontier=f_xy, frontiers=frontiers,
                                        status='frontier')

        # ---- (3) fallback: straight line toward the goal ----------------
        status = 'fallback_straight' if frontiers.shape[0] else 'blocked'
        return {
            'reference': self._straight_reference(robot_xy, goal),
            'path': None,
            'frontier': None,
            'frontiers': frontiers,
            'status': status,
        }

    # ================================================================== #
    #  Reference construction                                             #
    # ================================================================== #

    def _finish(self, local_map, robot_xy, goal, cells, frontier, frontiers, status):
        path_world = local_map.grid_to_world(np.asarray(cells, dtype=float))
        # Prepend the true robot position so the reference starts exactly there.
        path_world = np.vstack([robot_xy[None, :], path_world])
        reference = self._resample(path_world)
        return {
            'reference': reference,
            'path': path_world,
            'frontier': frontier,
            'frontiers': frontiers,
            'status': status,
        }

    def _resample(self, polyline):
        """Arc-length resample *polyline* into ``n_steps`` waypoints.

        Waypoint k (0-indexed) sits at arc-length ``(k + 1) * v_ref * dt`` from
        the start, so it aligns with the MPC state at time ``(k + 1) * dt``.
        Past the end of the path, waypoints clamp to the final point.
        """
        N = self.n_steps
        spacing = self.v_ref * self.dt
        targets = np.arange(1, N + 1) * spacing

        polyline = np.asarray(polyline, dtype=float)
        if polyline.shape[0] == 1:
            return np.repeat(polyline, N, axis=0)

        seg = np.diff(polyline, axis=0)
        seg_len = np.linalg.norm(seg, axis=-1)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        total = cum[-1]
        if total <= 1e-9:
            return np.repeat(polyline[:1], N, axis=0)

        ref = np.empty((N, 2))
        for k, d in enumerate(targets):
            if d >= total:
                ref[k] = polyline[-1]
                continue
            j = np.searchsorted(cum, d) - 1
            j = min(max(j, 0), len(seg_len) - 1)
            local = (d - cum[j]) / max(seg_len[j], 1e-9)
            ref[k] = polyline[j] + local * seg[j]
        return ref

    def _straight_reference(self, robot_xy, goal):
        """Reference along the straight robot→goal segment (no global path)."""
        return self._resample(np.vstack([robot_xy, goal]))

    def reference_along(self, path, robot_xy):
        """Per-tick reference extraction from a cached global path (cheap).

        Projects the robot onto the (low-rate) planned polyline, then arc-length
        resamples ``n_steps`` waypoints forward from that projection.  This lets
        :meth:`plan` (with its A* search) run at a low rate while the reference
        handed to the MPC stays anchored at the *current* robot pose every
        control tick -- so the leading waypoints never lag behind the robot.
        """
        path = np.asarray(path, dtype=float)
        robot_xy = np.asarray(robot_xy, dtype=float)
        if path.shape[0] <= 1:
            return np.repeat(path.reshape(1, 2), self.n_steps, axis=0)

        proj_pt, seg_idx, _ = self._project_to_polyline(path, robot_xy)
        forward = np.vstack([proj_pt[None, :], path[seg_idx + 1:]])
        return self._resample(forward)

    @staticmethod
    def _project_to_polyline(path, p):
        """Nearest point on *path* to *p*.  Returns (point, segment_idx, t)."""
        a, b = path[:-1], path[1:]
        ab = b - a
        ab2 = np.sum(ab * ab, axis=1)
        ap = p[None, :] - a
        t = np.where(ab2 > 1e-12, np.sum(ap * ab, axis=1) / np.maximum(ab2, 1e-12), 0.0)
        t = np.clip(t, 0.0, 1.0)
        proj = a + t[:, None] * ab
        i = int(np.argmin(np.sum((proj - p[None, :]) ** 2, axis=1)))
        return proj[i], i, t[i]

    # ================================================================== #
    #  Grid helpers                                                       #
    # ================================================================== #

    @staticmethod
    def _world_cell(local_map, xy):
        ij = local_map.world_to_grid(np.asarray(xy, dtype=float).reshape(1, 2))[0]
        return (int(ij[0]), int(ij[1]))

    @staticmethod
    def _in_bounds(mask, cell):
        n0, n1 = mask.shape
        return 0 <= cell[0] < n0 and 0 <= cell[1] < n1

    @staticmethod
    def _clear_disk(mask, center, radius_m, resolution):
        r = max(int(np.ceil(radius_m / resolution)), 0)
        n0, n1 = mask.shape
        ci, cj = center
        i0, i1 = max(ci - r, 0), min(ci + r + 1, n0)
        j0, j1 = max(cj - r, 0), min(cj + r + 1, n1)
        if i0 < i1 and j0 < j1:
            mask[i0:i1, j0:j1] = True

    def _nearest_traversable(self, mask, cell, max_r=8):
        """Return *cell* if traversable, else the closest traversable cell
        within Chebyshev radius ``max_r`` (None if none)."""
        if self._in_bounds(mask, cell) and mask[cell]:
            return cell
        n0, n1 = mask.shape
        ci, cj = cell
        for r in range(1, max_r + 1):
            i0, i1 = max(ci - r, 0), min(ci + r + 1, n0)
            j0, j1 = max(cj - r, 0), min(cj + r + 1, n1)
            window = mask[i0:i1, j0:j1]
            if window.any():
                local = np.argwhere(window)
                cands = local + [i0, j0]
                d = np.abs(cands - np.array([ci, cj])).max(axis=1)
                return tuple(cands[int(np.argmin(d))])
        return None

    # ================================================================== #
    #  A*  (8-connected, no diagonal corner-cutting)                      #
    # ================================================================== #

    def _astar(self, trav, start, goal):
        """A* over traversable cells.  Returns list of (i, j) or None."""
        if not (self._in_bounds(trav, start) and trav[start]):
            return None
        if not (self._in_bounds(trav, goal) and trav[goal]):
            return None
        if start == goal:
            return [start]

        n0, n1 = trav.shape
        gi, gj = goal

        def h(i, j):
            return np.hypot(i - gi, j - gj)

        open_heap = [(h(*start), 0.0, start)]
        g_cost = {start: 0.0}
        came = {}
        closed = set()
        expansions = 0

        while open_heap:
            _, gc, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == goal:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                path.reverse()
                return path
            closed.add(cur)

            expansions += 1
            if expansions > self.max_expansions:
                return None

            ci, cj = cur
            for di, dj, step in _NEIGHBORS:
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < n0 and 0 <= nj < n1):
                    continue
                if not trav[ni, nj]:
                    continue
                # forbid cutting diagonally between two blocked orthogonals
                if di != 0 and dj != 0:
                    if not (trav[ci + di, cj] and trav[ci, cj + dj]):
                        continue
                nb = (ni, nj)
                if nb in closed:
                    continue
                ng = gc + step
                if ng < g_cost.get(nb, np.inf):
                    g_cost[nb] = ng
                    came[nb] = cur
                    heapq.heappush(open_heap, (ng + h(ni, nj), ng, nb))
        return None
