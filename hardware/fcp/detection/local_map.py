"""
Local 2D occupancy grid map built online from LiDAR observations.

Uses log-odds Bayesian update with Bresenham raycasting for free-space
marking. The grid automatically re-centers as the robot moves.
"""

import numpy as np


class LocalOccupancyMap:
    def __init__(
        self,
        resolution=0.1,
        map_size=30.0,
        log_odds_hit=0.7,
        log_odds_miss=-0.4,
        log_odds_max=5.0,
        log_odds_min=-2.0,
        occupied_threshold=0.6,
        decay_factor=0.97,
        max_ray_samples=300,
        layered=False,
        confirm_hits=3,
        dedupe_radius=0.15,
        dynamic_mask_radius=0.7,
        soft_prior=False,
        prior_release_count=3.0,
        prior_release_decay=0.85,
        prior_release_range=5.0,
        prior_release_clearance=0.1,
    ):
        """
        Parameters
        ----------
        resolution : float
            Meters per grid cell.
        map_size : float
            Side length of the square map in meters.
        log_odds_hit : float
            Log-odds increment when a cell is observed occupied.
        log_odds_miss : float
            Log-odds decrement when a ray passes through a cell (free).
        log_odds_max, log_odds_min : float
            Clamping bounds for log-odds values.
        occupied_threshold : float
            Probability above which a cell is considered occupied.
        decay_factor : float
            Per-frame multiplicative decay applied to the entire grid.
            Causes unobserved cells to fade toward unknown over time.
        max_ray_samples : int
            Max number of rays cast per update (subsampled for speed).
        layered : bool
            Opt-in layered-costmap semantics (2026-07-16; default False keeps
            the legacy behaviour bit-for-bit).  When True and a persistent
            static prior is loaded:
              * the prior's FREE cells are marked ``observed`` (the mapped
                area is traversable to the global planner from t=0 and does
                not spawn frontier lures);
              * online endpoint marking skips points within ``dedupe_radius``
                of prior-occupied cells (no wall re-thickening/speckle) and
                points inside registered dynamic-track masks (no pedestrian
                trails) -- free-space carving is unaffected;
              * online occupied cells are exposed to consumers only after
                being hit in >= ``confirm_hits`` frames (single-frame noise
                never reaches the planner or the SDF);
              * :meth:`get_fused_sdf` returns min(static signed EDT computed
                once from the prior at its native resolution, signed EDT of
                the curated online-only cells) for the MPC.
        confirm_hits : int
            Layered mode: frames a non-prior cell must be hit before it is
            exposed as occupied (new *static* obstacles appear after
            ``confirm_hits`` frames; tracked dynamic obstacles are constrained
            analytically by the controller, not through this grid).
        dedupe_radius : float
            Layered mode: online points within this distance (m) of a
            prior-occupied cell are treated as re-observations of the static
            map and not re-marked.
        dynamic_mask_radius : float
            Layered mode: default mask radius (m) around dynamic-track
            positions registered via :meth:`set_dynamic_masks`.
        soft_prior : bool
            Opt-in (2026-11-09; default False keeps the authoritative
            persistent prior bit-for-bit).  With a persistent prior loaded,
            live free-space evidence may override it *within the run*: each
            prior cell keeps a decaying count of the scans whose rays passed
            through it (ray ended beyond it, cell not hit), and a cell whose
            count reaches ``prior_release_count`` is *released* -- no longer
            re-stamped, its log-odds capped at 0 (unknown), so ordinary
            carving clears it.  A hit resets the count; the count decays by
            ``prior_release_decay`` per update, so a released cell returns
            once it stops being contradicted.  Only cells within
            ``prior_release_range`` (m) of the ray origin are counted.  Cells
            never seen through (behind the robot, occluded, behind a real
            wall) keep the prior at full weight.  The stored prior is never
            modified.  Motivation: AMCL places the prior 0.4-0.8 m off the
            live scan (2026-11-09 runs), and a misplaced
            prior wall then blocks the planner indefinitely.  Caveat: glass
            and obstacles outside the lidar band (0.14-2.44 m above the
            floor) are seen through and would be released too.
        prior_release_count, prior_release_decay, prior_release_range : float
            Soft-prior parameters (see ``soft_prior``).
        prior_release_clearance : float
            Soft prior: cells within this distance (m) of any return of the
            current scan are not counted as seen-through (and their count is
            reset).  Rays grazing a real wall at a shallow angle pass through
            the wall's own neighbouring cells; without this guard they release
            correct prior walls.
        """
        self.resolution = resolution
        self.map_size = map_size
        self.n_cells = int(map_size / resolution)

        self.log_odds_hit = log_odds_hit
        self.log_odds_miss = log_odds_miss
        self.log_odds_max = log_odds_max
        self.log_odds_min = log_odds_min
        self.occupied_threshold = occupied_threshold
        self.decay_factor = decay_factor
        self.max_ray_samples = max_ray_samples

        self.grid = np.zeros((self.n_cells, self.n_cells), dtype=np.float32)
        # Latched "ever-observed" mask, decoupled from the decaying log-odds
        # grid.  A cell is observed once a ray has hit it (occupied) or passed
        # through it (free).  Used for frontier detection: unknown == never
        # observed, so temporal decay of `grid` does NOT resurrect frontiers
        # behind the robot.
        self.observed = np.zeros((self.n_cells, self.n_cells), dtype=bool)
        self.origin = np.array([0.0, 0.0])
        self._initialized = False

        # Persistent static prior (localization-only mode): world xy of the
        # prebuilt map's occupied cell centres, re-applied after every update
        # so temporal decay / free-carving never erases known static structure.
        self._static_prior_world = None   # (M, 2) float64 or None
        self._static_prior_log_odds = None

        # Cached inflated probability maps (cleared each update)
        self._inflated_cache = {}

        # ---- layered mode state (all None/zero when layered=False) ------
        self.layered = bool(layered)
        self.confirm_hits = int(confirm_hits)
        self.dedupe_radius = float(dedupe_radius)
        self.dynamic_mask_radius = float(dynamic_mask_radius)
        # per-cell count of frames in which the cell received an (accepted)
        # online hit; reset when the cell's log-odds decays back to ~unknown
        self._hit_frames = np.zeros((self.n_cells, self.n_cells), dtype=np.uint16)
        self._dyn_mask_centers = None      # (K, 2) world xy or None
        self._dyn_mask_radius_now = self.dynamic_mask_radius
        self._static_free_world = None     # (F, 2) world xy of prior FREE cells
        self._prior_cell_mask = None       # bool (n, n): prior-occupied cells
        self._prior_dilated_mask = None    # bool (n, n): dilated by dedupe_radius
        self._static_sdf = None            # full-res signed EDT of the prior
        self._static_sdf_origin = None
        self._static_sdf_res = None
        self._fused_static_win = None      # cached static-SDF window
        self._fused_static_origin = None

        # ---- soft prior state (unused when soft_prior=False) -------------
        self.soft_prior = bool(soft_prior)
        self.prior_release_count = float(prior_release_count)
        self.prior_release_decay = float(prior_release_decay)
        self.prior_release_range = float(prior_release_range)
        self.prior_release_clearance = float(prior_release_clearance)
        # per-cell decaying count of scans that saw through the cell
        self._prior_contra = np.zeros((self.n_cells, self.n_cells), dtype=np.float32)

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------

    def world_to_grid(self, points_xy):
        """(N, 2) world coords -> (N, 2) integer grid indices."""
        return ((points_xy - self.origin) / self.resolution).astype(int)

    def grid_to_world(self, grid_ij):
        """(N, 2) grid indices -> (N, 2) world coords (cell centres)."""
        return grid_ij.astype(float) * self.resolution + self.origin + self.resolution / 2

    def _in_bounds(self, grid_ij):
        """(N, 2) -> (N,) boolean mask."""
        return np.all((grid_ij >= 0) & (grid_ij < self.n_cells), axis=-1)

    # ------------------------------------------------------------------
    # Static-map seeding (prebuilt map prior)
    # ------------------------------------------------------------------

    def load_static(self, static_map, robot_xy=None, occupied_log_odds=None,
                    persistent=False):
        """Seed the live grid from a prebuilt STATIC occupancy map.

        A deployment run can load a cached static map (built offline by
        ``fcp/tools/static_map.py`` from mapping logs) so it starts from a known
        environment prior instead of an empty grid.  Only the *static* structure
        (walls, doorframes) is seeded; dynamic obstacles are still integrated
        online by :meth:`update`, and the conformal margin is applied only to the
        dynamic distance field -- the static map is never conformalized.

        The static map is stored in an absolute world frame, so seeding is done
        by converting its occupied cells to world coordinates and back into the
        live grid via :meth:`world_to_grid`.  This stays correct regardless of
        where the live grid is currently centred, and survives later re-centring
        for cells that remain in bounds.

        Parameters
        ----------
        static_map : dict
            Keys ``prob`` (Hs, Ws) occupancy in [0,1], ``origin`` (2,) world xy
            of cell [0,0], ``resolution`` (m), ``occupied_threshold`` (cells with
            ``prob > occupied_threshold`` are seeded occupied).
        robot_xy : (2,) array-like or None
            If given and the grid is not yet initialised, centre it on the robot
            first (mirrors :meth:`initialize`).  If None and uninitialised, the
            grid is centred on the static map's own centre.
        occupied_log_odds : float or None
            Log-odds value written to seeded occupied cells.  Defaults to
            ``log_odds_max`` (a confident prior).
        persistent : bool
            If True, the prior is treated as authoritative static structure
            (localization-only mode): the occupied cells are stored and
            re-applied after every :meth:`update`, so neither temporal decay
            nor free-space carving can erase them, and they survive grid
            re-centring even after leaving and re-entering the local window.
            If False (default), the prior is written once and then subject to
            the normal decay dynamics (legacy behaviour).

        Returns
        -------
        int : number of grid cells seeded occupied.
        """
        if static_map is None:
            return 0
        prob = np.asarray(static_map.get("prob"), dtype=np.float32)
        if prob.ndim != 2 or prob.size == 0:
            return 0
        s_origin = np.asarray(static_map.get("origin"), dtype=np.float64).reshape(2)
        s_res = float(static_map.get("resolution", self.resolution))
        thr = float(static_map.get("occupied_threshold", self.occupied_threshold))

        if not self._initialized:
            if robot_xy is not None:
                self.initialize(float(robot_xy[0]), float(robot_xy[1]))
            else:
                center = s_origin + np.array(prob.shape, dtype=np.float64) * s_res * 0.5
                self.initialize(float(center[0]), float(center[1]))

        occ_ij = np.argwhere(prob > thr)
        if occ_ij.shape[0] == 0:
            return 0
        # cell centres -> world (the prior lives in the absolute world frame)
        world = occ_ij.astype(np.float64) * s_res + s_origin + s_res / 2.0

        lo = self.log_odds_max if occupied_log_odds is None else float(occupied_log_odds)
        if persistent:
            # Keep ALL occupied world cells (not only currently in-bounds ones)
            # so structure outside the current window reappears on re-centring.
            self._static_prior_world = world
            self._static_prior_log_odds = lo

        if self.layered:
            # Static signed EDT, computed ONCE at the prior's native
            # resolution (index convention matches this class: axis 0 = x).
            from scipy.ndimage import distance_transform_edt
            s_occ = prob > thr
            s_free_dist = distance_transform_edt(~s_occ, sampling=s_res)
            s_occ_dist = distance_transform_edt(s_occ, sampling=s_res)
            self._static_sdf = (s_free_dist - s_occ_dist).astype(np.float32)
            self._static_sdf_origin = s_origin
            self._static_sdf_res = s_res
            self._fused_static_win = None

            # Prior FREE cells (observed & not occupied in the offline map):
            # mark them `observed` so the mapped area is traversable to the
            # global planner immediately and does not generate frontier lures.
            s_observed = static_map.get("observed")
            if s_observed is None:
                # ros_map-style conversions encode free as prob ~ 0; treat
                # confidently-free cells as observed-free.
                s_observed = (prob < 0.25) | s_occ
            free_ij = np.argwhere(np.asarray(s_observed, dtype=bool) & ~s_occ)
            if free_ij.shape[0] > 0:
                self._static_free_world = (
                    free_ij.astype(np.float64) * s_res + s_origin + s_res / 2.0
                )
                self._apply_static_observed()
            self._rebuild_prior_masks()

        return self._apply_static_prior(world, lo)

    # ------------------------------------------------------------------
    # Layered-mode helpers
    # ------------------------------------------------------------------

    def _apply_static_observed(self):
        """Layered mode: stamp `observed` for the prior's FREE cells that are
        inside the current window (called at load and after re-centring;
        `observed` is latched, so no per-frame re-application is needed)."""
        if self._static_free_world is None:
            return
        gi = np.floor((self._static_free_world - self.origin) / self.resolution).astype(int)
        gi = gi[self._in_bounds(gi)]
        if gi.shape[0] > 0:
            self.observed[gi[:, 0], gi[:, 1]] = True

    def _rebuild_prior_masks(self):
        """Layered mode: boolean grids of prior-occupied cells and their
        dedupe-dilation, in the current window (rebuilt on load/re-centre)."""
        self._prior_cell_mask = np.zeros((self.n_cells, self.n_cells), dtype=bool)
        if self._static_prior_world is not None and self._static_prior_world.shape[0] > 0:
            gi = np.floor(
                (self._static_prior_world - self.origin) / self.resolution
            ).astype(int)
            gi = gi[self._in_bounds(gi)]
            if gi.shape[0] > 0:
                self._prior_cell_mask[gi[:, 0], gi[:, 1]] = True
        if np.any(self._prior_cell_mask) and self.dedupe_radius > 0:
            from scipy.ndimage import binary_dilation
            iters = max(1, int(np.ceil(self.dedupe_radius / self.resolution)))
            self._prior_dilated_mask = binary_dilation(
                self._prior_cell_mask, structure=np.ones((3, 3), dtype=bool),
                iterations=iters)
        else:
            self._prior_dilated_mask = self._prior_cell_mask

    def set_dynamic_masks(self, centers_xy, radius=None):
        """Layered mode: register current dynamic-track positions.  Online
        endpoint marking inside these discs is skipped on the NEXT update
        (tracked dynamic obstacles are constrained analytically by the
        controller; keeping them out of the grid prevents decaying trails
        in the 'static' field).  Pass None/empty to clear."""
        if centers_xy is None or len(centers_xy) == 0:
            self._dyn_mask_centers = None
        else:
            self._dyn_mask_centers = np.asarray(centers_xy, dtype=float).reshape(-1, 2)
        self._dyn_mask_radius_now = self.dynamic_mask_radius if radius is None else float(radius)

    def _apply_static_prior(self, world=None, log_odds=None):
        """Stamp static-prior occupied cells into the live grid (in-bounds
        subset only).  With no arguments, re-applies the stored persistent
        prior; a no-op when none is loaded."""
        restamp = world is None
        if world is None:
            world = self._static_prior_world
            log_odds = self._static_prior_log_odds
        if world is None or world.shape[0] == 0:
            return 0
        # floor (not world_to_grid's int-truncation): points up to one cell
        # BELOW the origin would otherwise truncate to index 0 and stamp a
        # phantom occupied line on the low border every frame.
        gi = np.floor((world - self.origin) / self.resolution).astype(int)
        inb = self._in_bounds(gi)
        gi = gi[inb]
        if gi.shape[0] == 0:
            return 0
        if restamp and self.soft_prior:
            rel = self._prior_contra[gi[:, 0], gi[:, 1]] >= self.prior_release_count
            if np.any(rel):
                ri, rj = gi[rel, 0], gi[rel, 1]
                # released: drop the prior's contribution (unknown at most);
                # carving and fresh hits take it from there
                self.grid[ri, rj] = np.minimum(self.grid[ri, rj], 0.0)
                gi = gi[~rel]
            if gi.shape[0] == 0:
                self._inflated_cache.clear()
                return 0
        self.grid[gi[:, 0], gi[:, 1]] = np.maximum(
            self.grid[gi[:, 0], gi[:, 1]], float(log_odds)
        )
        self.observed[gi[:, 0], gi[:, 1]] = True
        self._inflated_cache.clear()
        return int(gi.shape[0])

    # ------------------------------------------------------------------
    # Map update
    # ------------------------------------------------------------------

    def initialize(self, robot_x, robot_y):
        self.origin = np.array([
            robot_x - self.map_size / 2,
            robot_y - self.map_size / 2,
        ])
        self._initialized = True

    def update(self, robot_xy, points_xy):
        """
        Integrate a new LiDAR scan into the map.

        Parameters
        ----------
        robot_xy : (2,) ndarray - robot position in world frame.
        points_xy : (N, 2) ndarray - observed 2-D points in world frame.
        """
        if not self._initialized:
            self.initialize(robot_xy[0], robot_xy[1])

        self._recenter_if_needed(robot_xy)

        # Temporal decay – unobserved cells fade toward zero (unknown)
        self.grid *= self.decay_factor

        # Invalidate cached inflated maps
        self._inflated_cache.clear()

        if self.soft_prior:
            self._prior_contra *= self.prior_release_decay

        if points_xy.shape[0] == 0:
            # Still restore the persistent static prior after the decay above.
            self._apply_static_prior()
            return

        robot_grid = self.world_to_grid(robot_xy.reshape(1, 2))[0]
        point_grids = self.world_to_grid(points_xy)
        valid = self._in_bounds(point_grids)
        point_grids_valid = point_grids[valid]

        # Layered mode: curate which endpoints get MARKED (raycast carving
        # below still uses the full point set, so free space and the
        # carve-protection of walls/pedestrians are unchanged).
        mark_grids = point_grids_valid
        if self.layered and point_grids_valid.shape[0] > 0:
            keep = np.ones(point_grids_valid.shape[0], dtype=bool)
            # (a) points explained by the static prior: re-observations of
            # mapped walls; do not re-mark (prevents thickening/speckle).
            if self._prior_dilated_mask is not None:
                keep &= ~self._prior_dilated_mask[
                    point_grids_valid[:, 0], point_grids_valid[:, 1]]
            # (b) points inside dynamic-track masks: handled analytically by
            # the controller; do not write trails into the grid.
            if self._dyn_mask_centers is not None:
                pts_w = points_xy[valid]
                r2 = self._dyn_mask_radius_now ** 2
                for c in self._dyn_mask_centers:
                    keep &= ((pts_w[:, 0] - c[0]) ** 2
                             + (pts_w[:, 1] - c[1]) ** 2) > r2
            mark_grids = point_grids_valid[keep]

        # Mark occupied cells (vectorised; handles duplicate indices correctly)
        if mark_grids.shape[0] > 0:
            np.add.at(
                self.grid,
                (mark_grids[:, 0], mark_grids[:, 1]),
                self.log_odds_hit,
            )
            self.observed[mark_grids[:, 0], mark_grids[:, 1]] = True
            if self.layered:
                # once per cell per frame, saturating
                flat = np.unique(mark_grids[:, 0].astype(np.int64) * self.n_cells
                                 + mark_grids[:, 1].astype(np.int64))
                hi, hj = flat // self.n_cells, flat % self.n_cells
                cnt = self._hit_frames[hi, hj]
                self._hit_frames[hi, hj] = np.minimum(cnt + 1, 60000)

        # Free-space raycasting -- but NEVER carve cells that are occupied
        # returns this frame. In a 2D map built from a 3D LiDAR, beams that pass
        # over/around a short, free-standing obstacle (e.g. an island pillar) and
        # hit background would otherwise free-carve straight through the
        # obstacle's footprint, canceling its hit (0.7 - 0.4 = 0.3 -> p=0.57 < 0.6)
        # and erasing it. Walls block their beams, so they survive -- which is why
        # pillars get hit but walls usually don't.
        free_i, free_j = self._raycast_free(robot_grid, point_grids_valid)
        if free_i.size > 0:
            if point_grids_valid.shape[0] > 0:
                free_flat = free_i.astype(np.int64) * self.n_cells + free_j.astype(np.int64)
                occ_flat = (point_grids_valid[:, 0].astype(np.int64) * self.n_cells
                            + point_grids_valid[:, 1].astype(np.int64))
                keep = ~np.isin(free_flat, occ_flat)
                free_i, free_j = free_i[keep], free_j[keep]
            if free_i.size > 0:
                np.add.at(self.grid, (free_i, free_j), self.log_odds_miss)

        if self.soft_prior:
            self._count_prior_contradictions(robot_grid, point_grids_valid,
                                             free_i, free_j)

        # Clamp
        np.clip(self.grid, self.log_odds_min, self.log_odds_max, out=self.grid)

        if self.layered:
            # A cell whose evidence has decayed back to ~unknown (and that is
            # not being hit right now) loses its confirmation count:
            # re-appearing noise must re-confirm.  Cells hit this frame keep
            # counting even while climbing out of accumulated free evidence.
            fade = self.grid < 0.05
            if mark_grids.shape[0] > 0:
                fade[mark_grids[:, 0], mark_grids[:, 1]] = False
            self._hit_frames[fade] = 0

        # Localization-only mode: the prebuilt static map is authoritative, so
        # restore its cells after decay/carving (no-op if no persistent prior).
        self._apply_static_prior()

    # ------------------------------------------------------------------
    # Soft prior
    # ------------------------------------------------------------------

    def _count_prior_contradictions(self, robot_grid, point_grids, free_i, free_j):
        """Soft prior: +1 (once per scan) for every cell a ray passed through
        within ``prior_release_range`` of the ray origin; 0 for every cell
        within ``prior_release_clearance`` of a return of this scan.  ``free_i/free_j`` are the carved cells (endpoints of
        this scan already removed)."""
        if free_i.size > 0:
            flat = np.unique(free_i.astype(np.int64) * self.n_cells
                             + free_j.astype(np.int64))
            fi, fj = flat // self.n_cells, flat % self.n_cells
            r_cells = self.prior_release_range / self.resolution
            near = ((fi - int(robot_grid[0])) ** 2
                    + (fj - int(robot_grid[1])) ** 2) <= r_cells ** 2
            self._prior_contra[fi[near], fj[near]] += 1.0
        if point_grids.shape[0] > 0:
            hit = np.zeros((self.n_cells, self.n_cells), dtype=bool)
            hit[point_grids[:, 0], point_grids[:, 1]] = True
            r = int(np.ceil(self.prior_release_clearance / self.resolution - 1e-9))
            if r > 0:
                from scipy.ndimage import binary_dilation
                yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
                hit = binary_dilation(hit, structure=(xx ** 2 + yy ** 2) <= r * r)
            self._prior_contra[hit] = 0.0

    def released_prior_mask(self):
        """bool (n, n): persistent-prior cells currently released by the soft
        prior (in the current window); all False when soft_prior is off."""
        out = np.zeros((self.n_cells, self.n_cells), dtype=bool)
        if not self.soft_prior or self._static_prior_world is None:
            return out
        gi = np.floor((self._static_prior_world - self.origin)
                      / self.resolution).astype(int)
        gi = gi[self._in_bounds(gi)]
        if gi.shape[0]:
            rel = self._prior_contra[gi[:, 0], gi[:, 1]] >= self.prior_release_count
            out[gi[rel, 0], gi[rel, 1]] = True
        return out

    # ------------------------------------------------------------------
    # Raycasting (Bresenham)
    # ------------------------------------------------------------------

    def _raycast_free(self, robot_grid, point_grids):
        """Return (free_i, free_j) cell indices traversed by robot->point rays
        (excluding endpoints). Caller applies the free decrement after removing
        any cells that are occupied this frame."""
        n = len(point_grids)
        if n == 0:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)

        if n > self.max_ray_samples:
            idx = np.random.choice(n, self.max_ray_samples, replace=False)
            point_grids = point_grids[idx]

        rx, ry = int(robot_grid[0]), int(robot_grid[1])
        nc = self.n_cells
        free_i = []
        free_j = []

        for k in range(len(point_grids)):
            px, py = int(point_grids[k, 0]), int(point_grids[k, 1])
            dx = abs(px - rx)
            dy = abs(py - ry)
            sx = 1 if rx < px else -1
            sy = 1 if ry < py else -1
            err = dx - dy
            cx, cy = rx, ry

            while not (cx == px and cy == py):
                if 0 <= cx < nc and 0 <= cy < nc:
                    free_i.append(cx)
                    free_j.append(cy)
                e2 = 2 * err
                if e2 > -dy:
                    err -= dy
                    cx += sx
                if e2 < dx:
                    err += dx
                    cy += sy

        if not free_i:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        return np.asarray(free_i, dtype=int), np.asarray(free_j, dtype=int)

    # ------------------------------------------------------------------
    # Re-centering
    # ------------------------------------------------------------------

    def _recenter_if_needed(self, robot_xy, margin_ratio=0.25):
        robot_grid = self.world_to_grid(robot_xy.reshape(1, 2))[0]
        margin = int(self.n_cells * margin_ratio)

        if not (
            robot_grid[0] < margin
            or robot_grid[0] > self.n_cells - margin
            or robot_grid[1] < margin
            or robot_grid[1] > self.n_cells - margin
        ):
            return

        new_origin = np.array([
            robot_xy[0] - self.map_size / 2,
            robot_xy[1] - self.map_size / 2,
        ])
        shift = ((new_origin - self.origin) / self.resolution).astype(int)

        new_grid = np.zeros_like(self.grid)
        new_observed = np.zeros_like(self.observed)
        src_start = np.maximum(shift, 0)
        src_end = np.minimum(self.n_cells + shift, self.n_cells)
        dst_start = np.maximum(-shift, 0)
        dst_end = dst_start + (src_end - src_start)

        new_hits = np.zeros_like(self._hit_frames)
        new_contra = np.zeros_like(self._prior_contra)
        if np.all(src_end > src_start):
            ss0, ss1, se0, se1 = src_start[0], src_start[1], src_end[0], src_end[1]
            ds0, ds1, de0, de1 = dst_start[0], dst_start[1], dst_end[0], dst_end[1]
            new_grid[ds0:de0, ds1:de1] = self.grid[ss0:se0, ss1:se1]
            new_observed[ds0:de0, ds1:de1] = self.observed[ss0:se0, ss1:se1]
            new_hits[ds0:de0, ds1:de1] = self._hit_frames[ss0:se0, ss1:se1]
            new_contra[ds0:de0, ds1:de1] = self._prior_contra[ss0:se0, ss1:se1]

        self.grid = new_grid
        self.observed = new_observed
        self._hit_frames = new_hits
        self._prior_contra = new_contra
        self.origin = new_origin

        if self.layered:
            # Window moved: re-stamp prior-free observation, rebuild the
            # prior cell masks, and invalidate the cached static-SDF window.
            self._apply_static_observed()
            self._rebuild_prior_masks()
            self._fused_static_win = None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def _get_occupancy_prob(self):
        prob = 1.0 / (1.0 + np.exp(-self.grid))
        if self.layered and self._prior_cell_mask is not None:
            # Suppress UNCONFIRMED online occupancy: a non-prior cell must
            # have been hit in >= confirm_hits frames to be exposed as
            # occupied.  Capped just below the threshold (not to 'free') so
            # suspicion is preserved without blocking planners/SDF.
            sup = ((prob > self.occupied_threshold)
                   & ~self._prior_cell_mask
                   & (self._hit_frames < self.confirm_hits))
            if np.any(sup):
                prob[sup] = self.occupied_threshold - 0.05
        return prob

    def get_fused_sdf(self, trunc):
        """Layered mode: truncated signed distance field for the MPC.

        min( static signed EDT -- computed once from the prior at its native
        resolution, sampled onto the live window;  signed EDT of the curated
        ONLINE-only occupied cells at live resolution ).

        The min of two distance fields is the distance field of the union of
        their obstacle sets, so this equals the legacy per-tick EDT except
        that (a) the static part is noise-free and full-resolution, and
        (b) the online part contains only confirmed, non-prior, non-dynamic
        cells.  Returns None when layered mode is off (callers fall back to
        the legacy occupancy->EDT path), or when the map is uninitialised.
        Grid layout/indexing matches ``grid`` ([x, y], ``origin``,
        ``resolution``).
        """
        if not self.layered or not self._initialized:
            return None
        from scipy.ndimage import distance_transform_edt, map_coordinates

        n = self.n_cells
        res = self.resolution
        trunc = float(trunc)

        # ---- static layer: sample the full-res prior EDT onto the window ----
        if self._static_sdf is not None:
            if (self._fused_static_win is None
                    or self._fused_static_origin is None
                    or not np.array_equal(self._fused_static_origin, self.origin)):
                idx = np.arange(n, dtype=np.float64)
                cx = self.origin[0] + (idx + 0.5) * res
                cy = self.origin[1] + (idx + 0.5) * res
                gi = (cx - self._static_sdf_origin[0]) / self._static_sdf_res - 0.5
                gj = (cy - self._static_sdf_origin[1]) / self._static_sdf_res - 0.5
                GI, GJ = np.meshgrid(gi, gj, indexing='ij')
                win = map_coordinates(self._static_sdf, [GI, GJ], order=1,
                                      mode='constant', cval=trunc)
                self._fused_static_win = win.astype(np.float32)
                self._fused_static_origin = self.origin.copy()
            fused = self._fused_static_win.copy()
        else:
            fused = np.full((n, n), trunc, dtype=np.float32)

        # ---- online layer: EDT of curated online-only cells ----
        prob = self._get_occupancy_prob()
        occ_online = (prob > self.occupied_threshold)
        if self._prior_cell_mask is not None:
            occ_online &= ~self._prior_cell_mask
        if np.any(occ_online):
            free_d = distance_transform_edt(~occ_online, sampling=res)
            occ_d = distance_transform_edt(occ_online, sampling=res)
            online_sdf = (free_d - occ_d).astype(np.float32)
            np.minimum(fused, online_sdf, out=fused)

        np.clip(fused, -trunc, trunc, out=fused)
        return fused

    def _get_inflated_prob(self, inflate_radius):
        if inflate_radius in self._inflated_cache:
            return self._inflated_cache[inflate_radius]

        prob = self._get_occupancy_prob()

        if inflate_radius > 0:
            from scipy.ndimage import maximum_filter
            inflate_cells = int(np.ceil(inflate_radius / self.resolution))
            kernel_size = 2 * inflate_cells + 1
            prob = maximum_filter(prob, size=kernel_size)

        self._inflated_cache[inflate_radius] = prob
        return prob

    # -- oriented-rectangle footprint check (2026-11-10) -------------------
    _FP_KERNELS = {}

    @staticmethod
    def footprint_kernel(half_extents, margin, resolution, n_bins, b,
                         sub=9):
        """Boolean kernel (2R+1, 2R+1), indexed [di + R, dj + R] (i = x,
        j = y): offset (di, dj) cells is set if the occupied cell's centre at
        that offset lies inside the robot rectangle ``half_extents`` + ``margin``
        (robot frame, x forward) at ANY heading of bin ``b`` -- bin b covers
        yaw in [b - 1/2, b + 1/2] * pi / n_bins (mod pi: the rectangle is
        point-symmetric).  ``sub`` headings are sampled across the bin plus a
        sliver of slack, so the kernel over-covers its bin instead of
        under-covering it.  Centre-to-centre in cells, the same convention as
        the square filter of :meth:`_get_inflated_prob`."""
        key = (float(half_extents[0]), float(half_extents[1]), float(margin),
               float(resolution), int(n_bins), int(b), int(sub))
        cache = LocalOccupancyMap._FP_KERNELS
        if key in cache:
            return cache[key]
        hl = float(half_extents[0]) + float(margin)
        hw = float(half_extents[1]) + float(margin)
        R = int(np.ceil(np.hypot(hl, hw) / resolution))
        d = np.arange(-R, R + 1) * resolution
        dx, dy = np.meshgrid(d, d, indexing='ij')
        width = np.pi / n_bins
        k = np.zeros(dx.shape, bool)
        for a in np.linspace(-0.5, 0.5, sub) * width * 1.02 + b * width:
            c, s = np.cos(a), np.sin(a)
            u = dx * c + dy * s            # offset in the robot frame
            v = -dx * s + dy * c
            k |= (np.abs(u) <= hl + 1e-9) & (np.abs(v) <= hw + 1e-9)
        cache[key] = k
        return k

    @staticmethod
    def yaw_bin(yaw, n_bins):
        """Heading -> bin index (bins centred at b * pi / n_bins, mod pi)."""
        w = np.pi / n_bins
        return (np.floor(np.mod(np.asarray(yaw, float), np.pi) / w + 0.5)
                .astype(np.int64) % n_bins)

    def _get_footprint_blocked(self, half_extents, margin, n_bins, b,
                               window=None):
        """bool array of robot centre cells where the rectangle at heading
        bin ``b`` covers an occupied cell (p > occupied_threshold).

        ``window`` = (i0, i1, j0, j1) restricts the result to those centre
        cells (the dilation reads the occupancy up to the kernel radius
        beyond it, so the values are exact); None = the whole grid.  Cached
        per map update with the inflated maps."""
        n = self.n_cells
        if window is None:
            window = (0, n, 0, n)
        key = ('fp', float(half_extents[0]), float(half_extents[1]),
               float(margin), int(n_bins), int(b), tuple(window))
        if key in self._inflated_cache:
            return self._inflated_cache[key]
        if 'occ_u8' not in self._inflated_cache:
            self._inflated_cache['occ_u8'] = (
                self._get_occupancy_prob() > self.occupied_threshold
            ).astype(np.uint8)
        occ = self._inflated_cache['occ_u8']
        k = self.footprint_kernel(half_extents, margin, self.resolution,
                                  n_bins, b)
        R = k.shape[0] // 2
        i0, i1, j0, j1 = window
        # padded source window; outside the grid counts as free
        src = np.zeros((i1 - i0 + 2 * R, j1 - j0 + 2 * R), np.uint8)
        a0, a1 = max(i0 - R, 0), min(i1 + R, n)
        c0, c1 = max(j0 - R, 0), min(j1 + R, n)
        src[a0 - (i0 - R):a1 - (i0 - R), c0 - (j0 - R):c1 - (j0 - R)] = \
            occ[a0:a1, c0:c1]
        try:
            import cv2
            dil = cv2.dilate(src, k.astype(np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
        except ImportError:
            from scipy.ndimage import binary_dilation
            dil = binary_dilation(src.astype(bool), structure=k)
        blocked = dil[R:R + (i1 - i0), R:R + (j1 - j0)].astype(bool)
        self._inflated_cache[key] = blocked
        return blocked

    def check_paths_footprint(self, paths, yaws, half_extents, margin,
                              n_bins=32):
        """Oriented-rectangle version of :meth:`check_paths_collision`.

        paths : (n_paths, n_steps, 2) world positions of the robot centre.
        yaws  : (n_paths, n_steps) headings at those positions.
        half_extents : (half length, half width) of the robot body (m).
        margin : clearance added on every side (m).

        Returns (n_paths,) bool, True where some pose's rectangle covers an
        occupied cell.  Out-of-grid points never collide (as the legacy
        check).
        """
        n_paths, n_steps, _ = paths.shape
        flat = paths.reshape(-1, 2)
        gc = self.world_to_grid(flat)
        ok = self._in_bounds(gc)
        bins = self.yaw_bin(np.asarray(yaws).reshape(-1), n_bins)
        hit = np.zeros(flat.shape[0], bool)
        if ok.any():
            g = gc[ok]
            # window over the queried centre cells, rounded out to 16 cells
            # so nearby calls in one update share the cache entry
            lo = (g.min(axis=0) // 16) * 16
            hi = np.minimum(((g.max(axis=0) // 16) + 1) * 16, self.n_cells)
            window = (int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]))
            used = np.unique(bins[ok])
            stack = np.stack([self._get_footprint_blocked(
                half_extents, margin, n_bins, b, window) for b in used])
            slot = np.searchsorted(used, bins[ok])
            hit[ok] = stack[slot, g[:, 0] - lo[0], g[:, 1] - lo[1]]
        return np.any(hit.reshape(n_paths, n_steps), axis=-1)

    def footprint_cells(self, x, y, yaw, half_extents, margin):
        """(i, j) indices of the occupied cells the rectangle at pose
        (x, y, yaw) covers -- exact heading, same centre-to-centre rule."""
        occ = self._get_occupancy_prob() > self.occupied_threshold
        hl = float(half_extents[0]) + float(margin)
        hw = float(half_extents[1]) + float(margin)
        R = int(np.ceil(np.hypot(hl, hw) / self.resolution))
        ri, rj = self.world_to_grid(np.array([[x, y]], float))[0]
        n0, n1 = occ.shape
        i0, i1 = max(ri - R, 0), min(ri + R + 1, n0)
        j0, j1 = max(rj - R, 0), min(rj + R + 1, n1)
        if i0 >= i1 or j0 >= j1:
            return np.empty(0, int), np.empty(0, int)
        oi, oj = np.nonzero(occ[i0:i1, j0:j1])
        oi, oj = oi + i0, oj + j0
        dx = (oi - ri) * self.resolution
        dy = (oj - rj) * self.resolution
        c, s = np.cos(yaw), np.sin(yaw)
        inside = ((np.abs(dx * c + dy * s) <= hl + 1e-9)
                  & (np.abs(-dx * s + dy * c) <= hw + 1e-9))
        return oi[inside], oj[inside]

    def check_paths_collision(self, paths, robot_rad=0.0):
        """
        Check candidate MPC paths against the occupancy grid.

        Parameters
        ----------
        paths : (n_paths, n_steps, 2) world coordinates.
        robot_rad : float - inflate obstacles by the robot radius.

        Returns
        -------
        (n_paths,) boolean ndarray - True where a path collides.
        """
        prob = self._get_inflated_prob(robot_rad)

        n_paths, n_steps, _ = paths.shape
        flat_points = paths.reshape(-1, 2)
        grid_coords = self.world_to_grid(flat_points)

        in_bounds = self._in_bounds(grid_coords)
        collisions = np.zeros(flat_points.shape[0], dtype=bool)

        valid_gc = grid_coords[in_bounds]
        if valid_gc.shape[0] > 0:
            collisions[in_bounds] = (
                prob[valid_gc[:, 0], valid_gc[:, 1]] > self.occupied_threshold
            )

        return np.any(collisions.reshape(n_paths, n_steps), axis=-1)

    def get_occupied_points(self, center=None, radius=None):
        """Return world-frame (N, 2) positions of occupied cells."""
        prob = self._get_occupancy_prob()
        occupied_ij = np.argwhere(prob > self.occupied_threshold)

        if occupied_ij.shape[0] == 0:
            return np.empty((0, 2))

        points = self.grid_to_world(occupied_ij)

        if center is not None and radius is not None:
            dists = np.linalg.norm(points - center, axis=-1)
            points = points[dists <= radius]

        return points

    # ------------------------------------------------------------------
    # Exploration: traversable mask + frontier detection
    # ------------------------------------------------------------------

    def get_traversable_mask(self, inflate_radius=0.0):
        """Boolean (n, n) grid of cells safe to plan through.

        A cell is traversable iff it has been observed AND it is not occupied
        (after inflating obstacles by ``inflate_radius`` metres).  Never-observed
        (unknown) cells are *not* traversable -- a global path is planned only
        through known free space; unknown space is the destination, reached by
        heading to a frontier on its boundary.
        """
        prob = self._get_inflated_prob(inflate_radius)
        occupied = prob > self.occupied_threshold
        return self.observed & ~occupied

    def get_frontiers(self, min_cluster_cells=5, robot_xy=None, max_range=None,
                      obstacle_clearance=0.0):
        """Detect frontiers: boundaries between known-free and unknown space.

        A frontier cell is a known-free cell with at least one never-observed
        (unknown) 8-neighbour.  Connected frontier cells are clustered and each
        cluster is reduced to its centroid.

        Parameters
        ----------
        min_cluster_cells : int
            Discard frontier clusters smaller than this (noise rejection).
        robot_xy : (2,) array-like or None
            If given together with ``max_range``, keep only frontiers within
            ``max_range`` metres of the robot.
        max_range : float or None
            Range gate (metres) -- see ``robot_xy``.
        obstacle_clearance : float
            Drop frontier cells within this many metres of an obstacle, so the
            planner is not sent to targets hugging a wall.

        Returns
        -------
        centroids_world : (M, 2) ndarray   -- frontier-cluster centroids (world)
        sizes : (M,) int ndarray           -- cell count per cluster
        """
        from scipy.ndimage import binary_dilation, label, center_of_mass

        prob = self._get_occupancy_prob()
        occupied = prob > self.occupied_threshold
        unknown = ~self.observed
        free = self.observed & ~occupied

        struct = np.ones((3, 3), dtype=bool)        # 8-connectivity
        frontier_mask = free & binary_dilation(unknown, structure=struct)

        if obstacle_clearance > 0:
            iters = int(np.ceil(obstacle_clearance / self.resolution))
            occ_infl = binary_dilation(occupied, structure=struct, iterations=iters)
            frontier_mask &= ~occ_infl

        empty = (np.empty((0, 2)), np.empty((0,), dtype=int))
        if not np.any(frontier_mask):
            return empty

        labels, n = label(frontier_mask, structure=struct)
        if n == 0:
            return empty

        sizes = np.bincount(labels.ravel())[1:]            # per-label counts
        coms = np.array(center_of_mass(frontier_mask, labels, range(1, n + 1)))

        keep = sizes >= min_cluster_cells
        coms, sizes = coms[keep], sizes[keep]
        if coms.shape[0] == 0:
            return empty

        centroids_world = self.grid_to_world(coms)

        if robot_xy is not None and max_range is not None:
            d = np.linalg.norm(centroids_world - np.asarray(robot_xy, dtype=float), axis=-1)
            in_range = d <= max_range
            centroids_world, sizes = centroids_world[in_range], sizes[in_range]

        return centroids_world, sizes.astype(int)
