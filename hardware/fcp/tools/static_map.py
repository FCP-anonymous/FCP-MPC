"""Build a cached STATIC occupancy map from hardware mapping logs.

Point (1) of the FCP-MPC hardware experiment is to *separate the static
environment* (corridor walls, doorframes) from *dynamic obstacles*, and to
cache the static half so a deployment run can load a prebuilt map instead of
re-mapping the workspace from scratch.

The dynamic conformal-prediction cache (``fcp/cp_cache/*.pkl`` built by
``collect_hw_cp_cache.py``) intentionally holds ONLY the dynamic residual field
(``calibration_source='dynamic_sdf'``).  This tool produces the complementary
static half and can either

  * save it standalone (``--out static_map.pkl``), or
  * inject it into an existing cp_cache under a new ``'static_map'`` key
    (``--into-cache <cp_cache.pkl> --out <cp_cache_withstatic.pkl>``),

so the deployed runner loads one bundle carrying both the static map and the
dynamic CP envelope.

Fusion across frames is done in *world coordinates* by **occupancy voting**: a
world cell is declared static only if it is occupied in at least
``min_vote_frac`` of the frames that observe it.  A transient pedestrian
occupies any given cell in only a handful of frames, so voting filters them out
-- which is exactly the static/dynamic separation point (1) asks for.  Walls and
doorframes are persistently occupied and survive.

This module is ROS-free (it reads saved ``data.pkl`` logs via the stub loader),
so it runs and is testable off-robot.

Example
-------
    python -m fcp.tools.static_map \
        --logs outputs/*/data.pkl \
        --into-cache fcp/cp_cache/hw_H12_G128x128_a0.100_p6_k7_2026-06-16-14-58-53.pkl \
        --out fcp/cp_cache/hw_H12_G128x128_a0.100_p6_k7_withstatic.pkl \
        --min-vote-frac 0.3 --plot
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fcp.tools._ros_pickle import load_log


# --------------------------------------------------------------------------- #
# Frame extraction
# --------------------------------------------------------------------------- #
def _iter_occupancy_frames(
    log_paths: List[str],
) -> List[Tuple[np.ndarray, np.ndarray, float, float]]:
    """Return per-frame (prob, origin, resolution, occupied_threshold) tuples.

    ``prob`` is the (Hf, Wf) occupancy probability grid indexed ``[x_idx, y_idx]``
    (the ``LocalOccupancyMap`` convention), ``origin`` is the world xy of cell
    ``[0, 0]``.
    """
    frames: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
    for path in log_paths:
        data = load_log(path)
        occ_list = data.get("occupancy_map", []) or []
        for occ in occ_list:
            if not isinstance(occ, dict) or "prob" not in occ or "origin" not in occ:
                continue
            prob = np.asarray(occ["prob"], dtype=np.float32)
            if prob.ndim != 2 or prob.size == 0:
                continue
            origin = np.asarray(occ["origin"], dtype=np.float64).reshape(2)
            res = float(occ.get("resolution", 0.1))
            thr = float(occ.get("occupied_threshold", 0.6))
            frames.append((prob, origin, res, thr))
    return frames


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def build_static_map_from_logs(
    log_paths: List[str],
    min_vote_frac: float = 0.3,
    occupied_threshold: Optional[float] = None,
    resolution: Optional[float] = None,
    build_sdf: bool = True,
    min_observations: int = 1,
    min_component_cells: int = 0,
) -> Dict[str, object]:
    """Fuse per-frame occupancy grids into one voted static map (world frame).

    Parameters
    ----------
    log_paths : list of str
        Hardware ``data.pkl`` logs to fuse.  Use recordings of the *same* scene.
    min_vote_frac : float
        A world cell is static iff it is occupied in >= this fraction of the
        frames that observe it.  Filters out transient (dynamic) obstacles.
    occupied_threshold : float or None
        Per-frame occupancy probability above which a cell counts as occupied.
        ``None`` uses each frame's own ``occupied_threshold`` (typically 0.6).
    resolution : float or None
        Output cell size (m).  ``None`` inherits the frames' resolution.
    build_sdf : bool
        Also precompute the signed EDT so the runner can skip per-step EDT.

    Returns
    -------
    static_map : dict
        Keys ``prob`` (occupancy *frequency* in [0,1]), ``sdf`` (signed EDT, m,
        positive in free space; ``None`` if ``build_sdf`` is False), ``origin``,
        ``resolution``, ``occupied_threshold`` (= ``min_vote_frac`` so that
        ``prob >= occupied_threshold`` reproduces the static mask), ``n_cells``,
        ``source_frames``, ``min_vote_frac``, ``observed`` (bool mask of cells
        seen by at least one frame -- distinguishes free from unknown space in
        the :func:`export_map_server` AMCL export).
    """
    frames = _iter_occupancy_frames(log_paths)
    if not frames:
        raise RuntimeError(
            "No usable occupancy_map frames found in the provided logs. "
            "Ensure the logs were recorded with LocalOccupancyMap enabled."
        )

    res = float(resolution) if resolution else float(np.median([f[2] for f in frames]))

    # Union axis-aligned bounding box over every frame footprint (world frame).
    lowers = np.stack([f[1] for f in frames], axis=0)
    uppers = np.stack(
        [f[1] + np.array(f[0].shape, dtype=np.float64) * f[2] for f in frames], axis=0
    )
    lower = lowers.min(axis=0)
    upper = uppers.max(axis=0)
    Hs = int(np.ceil((upper[0] - lower[0]) / res))
    Ws = int(np.ceil((upper[1] - lower[1]) / res))
    Hs = max(Hs, 1)
    Ws = max(Ws, 1)

    count = np.zeros((Hs, Ws), dtype=np.int32)   # times each cell voted occupied
    denom = np.zeros((Hs, Ws), dtype=np.int32)   # times each cell was observed

    n_frames = len(frames)
    for prob, origin, fres, fthr in frames:
        thr = fthr if occupied_threshold is None else float(occupied_threshold)

        # Every cell inside this frame's footprint is "observed" this frame.
        f_lo = np.floor((origin - lower) / res).astype(int)
        f_hi = f_lo + np.array(prob.shape, dtype=int)
        d0, d1 = max(f_lo[0], 0), max(f_lo[1], 0)
        e0, e1 = min(f_hi[0], Hs), min(f_hi[1], Ws)
        if e0 > d0 and e1 > d1:
            denom[d0:e0, d1:e1] += 1

        occ_ij = np.argwhere(prob > thr)
        if occ_ij.shape[0] == 0:
            continue
        world = occ_ij.astype(np.float64) * fres + origin + fres / 2.0
        gi = np.floor((world - lower) / res).astype(int)
        inb = (
            (gi[:, 0] >= 0) & (gi[:, 0] < Hs) & (gi[:, 1] >= 0) & (gi[:, 1] < Ws)
        )
        gi = gi[inb]
        if gi.shape[0] > 0:
            np.add.at(count, (gi[:, 0], gi[:, 1]), 1)

    freq = np.where(denom > 0, count / np.maximum(denom, 1), 0.0).astype(np.float32)
    static_mask = (denom >= max(1, int(min_observations))) & (freq >= float(min_vote_frac))
    # Optional speckle cleanup (defaults keep the raw voting rule; the live
    # mapping node uses min_observations=5 / min_component_cells=3).
    if min_component_cells > 1 and static_mask.any():
        from scipy.ndimage import label

        lab, _ = label(static_mask, structure=np.ones((3, 3), dtype=bool))
        comp_sizes = np.bincount(lab.ravel())
        comp_sizes[0] = 0
        static_mask &= comp_sizes[lab] >= int(min_component_cells)
    if min_observations > 1 or min_component_cells > 1:
        freq = np.where(static_mask, freq, 0.0).astype(np.float32)

    sdf = None
    if build_sdf:
        from scipy.ndimage import distance_transform_edt

        occ = static_mask
        free = ~occ
        # distance (in cells) to the nearest cell of the opposite class.
        dist_out = distance_transform_edt(free)  # >0 in free, 0 on occupied
        dist_in = distance_transform_edt(occ)    # >0 in occupied, 0 on free
        sdf = ((dist_out - dist_in) * res).astype(np.float32)

    static_map: Dict[str, object] = {
        "prob": freq,
        "sdf": sdf,
        "origin": lower.astype(np.float32),
        "resolution": float(res),
        "occupied_threshold": float(min_vote_frac),
        "n_cells": (int(Hs), int(Ws)),
        "source_frames": int(n_frames),
        "min_vote_frac": float(min_vote_frac),
        "n_static_cells": int(static_mask.sum()),
        "observed": denom > 0,
    }
    return static_map


# --------------------------------------------------------------------------- #
# Streaming fusion (online mapping runs)
# --------------------------------------------------------------------------- #
class StaticMapFuser:
    """Streaming occupancy-vote fuser for ONLINE mapping runs.

    Same voting rule as :func:`build_static_map_from_logs` -- a world cell is
    static iff it is occupied in >= ``min_vote_frac`` of the frames that
    observe it -- but frames are added one at a time (bounded memory), so a
    live mapping node (``fcp/run_joystick_mapping.py``) can fuse while the
    operator drives.  The world bounding box grows on demand; existing votes
    are preserved by integer-cell padding, so the voting lattice never shifts.

    Kept separate from the offline batch path on purpose: the deployed
    ``build_static_map_from_logs`` stays byte-identical (add-only convention).
    """

    def __init__(
        self,
        resolution: Optional[float] = None,
        min_vote_frac: float = 0.3,
        occupied_threshold: Optional[float] = None,
        max_cells: int = 4096,
    ):
        self.res = None if resolution is None else float(resolution)
        self.min_vote_frac = float(min_vote_frac)
        self.occupied_threshold = occupied_threshold  # None -> per-frame value
        # Per-axis cap on the voting grid (4096 cells = 409.6 m at 0.1 m):
        # a one-frame localization glitch must not np.pad the arrays to the
        # bogus union box and OOM the mapping node.
        self.max_cells = int(max_cells)
        self.lower: Optional[np.ndarray] = None  # world xy of cell [0, 0]
        self.count: Optional[np.ndarray] = None  # frames voting "occupied"
        self.denom: Optional[np.ndarray] = None  # frames observing the cell
        self.n_frames = 0
        self.n_skipped = 0

    def _ensure_capacity(self, f_lower: np.ndarray, f_upper: np.ndarray) -> bool:
        """Grow (count, denom) to cover the world box [f_lower, f_upper].
        Returns False (without growing) if that would exceed ``max_cells``."""
        res = self.res
        if self.lower is None:
            shape = np.maximum(np.ceil((f_upper - f_lower) / res).astype(int), 1)
            if np.any(shape > self.max_cells):
                return False
            self.lower = f_lower.astype(np.float64).copy()
            self.count = np.zeros((shape[0], shape[1]), dtype=np.int32)
            self.denom = np.zeros((shape[0], shape[1]), dtype=np.int32)
            return True
        cur_shape = np.array(self.count.shape, dtype=int)
        # Integer-cell padding keeps every existing cell on the same lattice.
        pad_lo = np.maximum(np.ceil((self.lower - f_lower) / res), 0).astype(int)
        cur_upper = self.lower + cur_shape * res
        pad_hi = np.maximum(np.ceil((f_upper - cur_upper) / res), 0).astype(int)
        if not (np.any(pad_lo > 0) or np.any(pad_hi > 0)):
            return True
        if np.any(cur_shape + pad_lo + pad_hi > self.max_cells):
            return False
        pad = ((pad_lo[0], pad_hi[0]), (pad_lo[1], pad_hi[1]))
        self.count = np.pad(self.count, pad)
        self.denom = np.pad(self.denom, pad)
        self.lower = self.lower - pad_lo * res
        return True

    def add_frame(
        self,
        prob: np.ndarray,
        origin,
        resolution: float,
        occupied_threshold: float = 0.6,
        robot_xy=None,
        observe_radius: Optional[float] = None,
    ) -> bool:
        """Vote one occupancy snapshot (``LocalOccupancyMap`` convention:
        ``prob[x_idx, y_idx]``, ``origin`` = world xy of cell [0, 0]).

        If ``robot_xy`` and ``observe_radius`` are given, only cells within
        that radius of the robot count as observed (and vote occupied).  A
        live mapping run dwells in one spot for minutes; without the gate,
        structure inside the 30 m window but far beyond lidar range keeps
        collecting denominator votes while its decayed occupancy stops
        contributing, diluting real walls below ``min_vote_frac``.

        Returns True if the frame was fused, False if it was skipped.
        """
        prob = np.asarray(prob, dtype=np.float32)
        if prob.ndim != 2 or prob.size == 0:
            return False
        origin = np.asarray(origin, dtype=np.float64).reshape(2)
        if not np.all(np.isfinite(origin)):
            self.n_skipped += 1
            return False
        fres = float(resolution)
        thr = (
            float(occupied_threshold)
            if self.occupied_threshold is None
            else float(self.occupied_threshold)
        )

        if self.res is None:
            self.res = fres
        res = self.res

        f_upper = origin + np.array(prob.shape, dtype=np.float64) * fres
        if not self._ensure_capacity(origin, f_upper):
            self.n_skipped += 1
            if self.n_skipped <= 5:
                print(
                    "StaticMapFuser: frame at origin %s would grow the vote "
                    "grid beyond max_cells=%d; skipping (localization glitch?)."
                    % (origin.tolist(), self.max_cells)
                )
            return False

        gate = (
            robot_xy is not None
            and observe_radius is not None
            and float(observe_radius) > 0.0
        )
        if gate:
            rx, ry = float(robot_xy[0]), float(robot_xy[1])
            r2 = float(observe_radius) ** 2

        Hs, Ws = self.count.shape
        # Cells inside this frame's footprint (and lidar range, if gated)
        # are "observed" this frame.
        f_lo = np.floor((origin - self.lower) / res).astype(int)
        f_hi = np.ceil((f_upper - self.lower) / res).astype(int)
        d0, d1 = max(f_lo[0], 0), max(f_lo[1], 0)
        e0, e1 = min(f_hi[0], Hs), min(f_hi[1], Ws)
        if e0 > d0 and e1 > d1:
            if gate:
                cx = self.lower[0] + (np.arange(d0, e0) + 0.5) * res
                cy = self.lower[1] + (np.arange(d1, e1) + 0.5) * res
                mask = ((cx - rx) ** 2)[:, None] + ((cy - ry) ** 2)[None, :] <= r2
                self.denom[d0:e0, d1:e1] += mask.astype(np.int32)
            else:
                self.denom[d0:e0, d1:e1] += 1

        occ_ij = np.argwhere(prob > thr)
        if occ_ij.shape[0] > 0:
            world = occ_ij.astype(np.float64) * fres + origin + fres / 2.0
            if gate:
                keep = (world[:, 0] - rx) ** 2 + (world[:, 1] - ry) ** 2 <= r2
                world = world[keep]
            gi = np.floor((world - self.lower) / res).astype(int)
            inb = (
                (gi[:, 0] >= 0) & (gi[:, 0] < Hs) & (gi[:, 1] >= 0) & (gi[:, 1] < Ws)
            )
            gi = gi[inb]
            if gi.shape[0] > 0:
                np.add.at(self.count, (gi[:, 0], gi[:, 1]), 1)

        self.n_frames += 1
        return True

    def finalize(
        self,
        build_sdf: bool = True,
        min_vote_frac: Optional[float] = None,
        min_observations: int = 5,
        min_component_cells: int = 3,
    ) -> Dict[str, object]:
        """Produce the static_map dict (same schema as the offline tool).

        ``min_observations``: a cell needs at least this many observed frames
        before it can be voted static -- cells seen only 1-3 times (range
        edge, occlusion boundaries) would otherwise reach ``min_vote_frac``
        from a couple of chance hits and litter the map with speckles.
        ``min_component_cells``: drop 8-connected static blobs smaller than
        this (walls are long; isolated 1-2 cell blobs are noise).  Set both
        to 0/1 to reproduce the raw voting rule.
        """
        if self.n_frames == 0 or self.count is None:
            raise RuntimeError(
                "StaticMapFuser.finalize() called before any frame was added."
            )
        vote = self.min_vote_frac if min_vote_frac is None else float(min_vote_frac)
        denom = self.denom
        freq = np.where(denom > 0, self.count / np.maximum(denom, 1), 0.0).astype(
            np.float32
        )
        static_mask = (denom >= max(1, int(min_observations))) & (freq >= vote)
        if min_component_cells > 1 and static_mask.any():
            from scipy.ndimage import label

            lab, _ = label(static_mask, structure=np.ones((3, 3), dtype=bool))
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            static_mask &= sizes[lab] >= int(min_component_cells)
        # Report freq only where the mask survived, so consumers that
        # re-threshold with `prob >= occupied_threshold` (load_static,
        # analyze tools) see exactly this filtered mask.
        freq = np.where(static_mask, freq, 0.0).astype(np.float32)

        sdf = None
        if build_sdf:
            from scipy.ndimage import distance_transform_edt

            occ = static_mask
            free = ~occ
            dist_out = distance_transform_edt(free)
            dist_in = distance_transform_edt(occ)
            sdf = ((dist_out - dist_in) * self.res).astype(np.float32)

        Hs, Ws = self.count.shape
        return {
            "prob": freq,
            "sdf": sdf,
            "origin": self.lower.astype(np.float32),
            "resolution": float(self.res),
            "occupied_threshold": float(vote),
            "n_cells": (int(Hs), int(Ws)),
            "source_frames": int(self.n_frames),
            "min_vote_frac": float(vote),
            "n_static_cells": int(static_mask.sum()),
            "observed": denom > 0,
        }


# --------------------------------------------------------------------------- #
# Deployment-side loading helpers
# --------------------------------------------------------------------------- #
# Canonical directory where mapping runs save static maps and where the
# experiment runners auto-detect them (anchored at the fcp package, not CWD).
DEFAULT_MAPS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "maps"
)


def _read_pgm_p5(path: str):
    """Minimal binary PGM (P5) reader -> (uint8 image [rows=height, cols=width], w, h).
    Tolerates comment lines and arbitrary header whitespace (map_saver / gmapping output)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"P5":
        raise ValueError("%s is not a binary (P5) PGM" % path)
    pos = 2

    def _tok(pos):
        while pos < len(data):
            c = data[pos:pos + 1]
            if c in b" \t\r\n":
                pos += 1
            elif c == b"#":
                while pos < len(data) and data[pos:pos + 1] not in (b"\n", b"\r"):
                    pos += 1
            else:
                break
        s = pos
        while pos < len(data) and data[pos:pos + 1] not in b" \t\r\n":
            pos += 1
        return data[s:pos], pos

    w_t, pos = _tok(pos)
    h_t, pos = _tok(pos)
    _m_t, pos = _tok(pos)
    width, height = int(w_t), int(h_t)
    pos += 1  # single whitespace separator before the pixel block
    img = np.frombuffer(data[pos:pos + width * height], dtype=np.uint8)
    if img.size != width * height:
        raise ValueError("PGM %s pixel block is truncated" % path)
    return img.reshape(height, width), width, height


def _parse_map_yaml(path: str) -> Dict[str, object]:
    info: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
    image = info["image"]
    if not os.path.isabs(image):
        image = os.path.join(os.path.dirname(os.path.abspath(path)), image)
    origin = [float(x) for x in info["origin"].strip("[] ").split(",")]
    return {
        "image": image,
        "resolution": float(info["resolution"]),
        "origin": origin,
        "negate": int(info.get("negate", 0)),
        "occupied_thresh": float(info.get("occupied_thresh", 0.65)),
        "free_thresh": float(info.get("free_thresh", 0.196)),
    }


def load_static_map_from_map_server(yaml_path: str) -> Dict[str, object]:
    """Load a ROS ``map_server`` map (``.yaml`` + its ``.pgm``) into our static-map
    dict, so the planner's static prior can be the EXACT map AMCL localizes against.

    Inverse of :func:`export_map_server` (round-trips our own exports; also reads
    map_saver / gmapping output). Grid is ``prob[x_idx, y_idx]`` with cell [0, 0] at
    ``origin`` (lower-left), matching the fuser's convention, so the loaded prior
    lands in the same world frame as AMCL poses."""
    m = _parse_map_yaml(yaml_path)
    if len(m["origin"]) >= 3 and abs(m["origin"][2]) > 1e-3:
        print("[map_server] warning: nonzero map yaw (%.3f rad) ignored; grid is axis-aligned."
              % m["origin"][2])
    pgm, _, _ = _read_pgm_p5(m["image"])                # rows = y (top->bottom), cols = x
    grid = np.flipud(pgm).T.astype(np.float32)          # -> [x_idx, y_idx], [0,0] = origin
    occ_prob = grid / 255.0 if m["negate"] else (255.0 - grid) / 255.0  # dark = occupied
    occ = occ_prob > m["occupied_thresh"]
    observed = (occ_prob > m["occupied_thresh"]) | (occ_prob < m["free_thresh"])
    sm: Dict[str, object] = {
        "prob": occ_prob.astype(np.float32),
        "origin": np.asarray(m["origin"][:2], dtype=np.float32),
        "resolution": float(m["resolution"]),
        "occupied_threshold": float(m["occupied_thresh"]),
        "observed": observed,
        "n_cells": tuple(occ.shape),
        "source": "map_server:%s" % os.path.basename(yaml_path),
    }
    try:
        from scipy.ndimage import distance_transform_edt
        sdf = (distance_transform_edt(~occ) - distance_transform_edt(occ)) * m["resolution"]
        sm["sdf"] = sdf.astype(np.float32)
    except Exception:
        pass
    return sm


def load_static_map_any(path: str) -> Optional[Dict[str, object]]:
    """Load a static map from a standalone pickle, a cp_cache pickle that carries a
    ``'static_map'`` key, OR a ROS ``map_server`` ``.yaml`` (+ its ``.pgm``).  Returns
    None if the file is missing, unreadable, or no shape matches -- it never raises, so
    the runners' auto-detect path can always fall back to online mapping."""
    if path.lower().endswith((".yaml", ".yml")):
        try:
            return load_static_map_from_map_server(path)
        except Exception:
            return None
    try:
        obj = load_log(path)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    if "prob" in obj and "origin" in obj:
        return obj
    inner = obj.get("static_map")
    if isinstance(inner, dict) and "prob" in inner and "origin" in inner:
        return inner
    return None


def find_latest_static_map(maps_dir: Optional[str] = None) -> Optional[str]:
    """Newest ``*.pkl`` under the maps directory (by mtime), or None."""
    maps_dir = maps_dir or DEFAULT_MAPS_DIR
    if not os.path.isdir(maps_dir):
        return None
    candidates = [
        os.path.join(maps_dir, name)
        for name in os.listdir(maps_dir)
        if name.endswith(".pkl")
    ]
    if not candidates:
        return None

    def _mtime(p):
        try:
            return os.path.getmtime(p)
        except OSError:
            return 0.0

    return max(candidates, key=_mtime)


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def save_static_map(static_map: Dict[str, object], out_path: str) -> None:
    """Atomic save (tmp + rename): autosaves from a live mapping run can never
    leave a half-written pickle behind, even if the process dies mid-write."""
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(static_map, f)
    os.replace(tmp_path, out_path)


def static_map_to_trinary_image(static_map: Dict[str, object]) -> np.ndarray:
    """uint8 image of the static map in the ROS ``map_server`` trinary pixel
    convention: 0 = occupied (the static mask, ``prob >= occupied_threshold``),
    254 = free (observed, not occupied), 205 = unknown (never seen by a scan;
    maps without an ``observed`` key degrade to all-free).  Our grid is
    ``prob[x_idx, y_idx]``, a PGM stores row 0 at the TOP (max y), so the
    image is the transposed grid flipped vertically.  Shared by
    :func:`export_map_server` and ``fcp.tools.check_amcl_map``."""
    prob = np.asarray(static_map["prob"], dtype=np.float32)
    thr = float(static_map.get("occupied_threshold", 0.5))
    occ = prob >= max(thr, 1e-6)
    observed = static_map.get("observed")
    if observed is None:
        observed = np.ones_like(occ)
    else:
        observed = np.asarray(observed, dtype=bool)
    img = np.full(occ.shape, 205, dtype=np.uint8)
    img[observed & ~occ] = 254
    img[occ] = 0
    return img.T[::-1, :]  # [x_idx, y_idx] -> rows = y (top = max), cols = x


def export_map_server(static_map: Dict[str, object], out_base: str):
    """Export the static map as ``<out_base>.pgm`` + ``<out_base>.yaml`` in the
    ROS ``map_server`` format, i.e. the map AMCL / move_base localize against.

    Pixel convention (trinary): 0 = occupied, 254 = free, 205 = unknown.
    Occupied is exactly the static mask (``prob >= occupied_threshold``); free
    is every other cell the mapping run actually observed (``observed`` mask);
    cells never seen by any scan stay unknown, so AMCL's global initialization
    does not scatter particles over unexplored space.  Maps saved before the
    ``observed`` key existed degrade gracefully: all non-static cells become
    free.

    The YAML ``origin`` is the world xy of cell [0, 0] (lower-left pixel), so
    the ``map`` frame served from this file coincides with the mapping run's
    world frame (DLIO odom start) -- AMCL poses come out directly in the frame
    the planner's static-map prior and CP envelope grid live in.  Our grid is
    ``prob[x_idx, y_idx]``; a PGM stores row 0 at the TOP (max y), so the
    image is the transposed grid flipped vertically.

    Both files are written atomically (tmp + rename), so the autosave loop of
    the live mapping node can never leave a torn map behind.  Returns
    ``(pgm_path, yaml_path)``.
    """
    origin = np.asarray(static_map["origin"], dtype=np.float64).reshape(2)
    res = float(static_map["resolution"])
    img = static_map_to_trinary_image(static_map)
    height, width = img.shape

    out_dir = os.path.dirname(out_base)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    pgm_path = out_base + ".pgm"
    yaml_path = out_base + ".yaml"

    tmp = pgm_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (width, height))
        f.write(img.tobytes())
    os.replace(tmp, pgm_path)

    # Thresholds follow the standard trinary convention: pixel 0 -> occupancy
    # 1.0 > 0.65 (occupied), 254 -> 0.004 < 0.196 (free), 205 -> 0.19608
    # (between the two -> unknown).
    yaml_text = (
        "image: %s\n"
        "resolution: %.6f\n"
        "origin: [%.6f, %.6f, 0.000000]\n"
        "negate: 0\n"
        "occupied_thresh: 0.65\n"
        "free_thresh: 0.196\n"
        % (os.path.basename(pgm_path), res, origin[0], origin[1])
    )
    tmp = yaml_path + ".tmp"
    with open(tmp, "w") as f:
        f.write(yaml_text)
    os.replace(tmp, yaml_path)
    return pgm_path, yaml_path


def inject_static_map_into_cache(
    cache_path: str, static_map: Dict[str, object], out_path: str
) -> None:
    """Add/overwrite the ``static_map`` key of an existing cp_cache pickle.

    Reads the cp_cache off-robot (via the ROS-stub loader), inserts the fused
    static map, and writes the merged bundle to ``out_path``.  All original keys
    are preserved, so old readers that ignore ``static_map`` still work.
    """
    cache_obj = load_log(cache_path)  # cp_cache is a plain dict too
    cache_obj = dict(cache_obj)
    cache_obj["static_map"] = static_map
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(cache_obj, f)


def plot_static_map(static_map: Dict[str, object], out_path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prob = np.asarray(static_map["prob"], dtype=np.float32)
    origin = np.asarray(static_map["origin"], dtype=np.float64)
    res = float(static_map["resolution"])
    Hs, Ws = prob.shape
    extent = [origin[0], origin[0] + Hs * res, origin[1], origin[1] + Ws * res]

    sdf = static_map.get("sdf")
    ncol = 2 if sdf is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 5.0))
    axes = np.atleast_1d(axes)

    # imshow needs axis0=rows(y). Our grid is [x_idx, y_idx] -> transpose.
    im0 = axes[0].imshow(
        prob.T, extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=1
    )
    axes[0].set_title(
        "fused static occupancy (%d frames, vote>=%.2f)"
        % (static_map.get("source_frames", 0), static_map.get("min_vote_frac", 0.0))
    )
    axes[0].set_xlabel("world x [m]")
    axes[0].set_ylabel("world y [m]")
    fig.colorbar(im0, ax=axes[0], shrink=0.8, label="occupancy frequency")

    if sdf is not None:
        sdf = np.asarray(sdf, dtype=np.float32)
        v = float(np.nanmax(np.abs(sdf))) or 1.0
        im1 = axes[1].imshow(
            sdf.T, extent=extent, origin="lower", cmap="RdBu", vmin=-v, vmax=v
        )
        axes[1].contour(
            sdf.T, levels=[0.0], extent=extent, origin="lower", colors="k", linewidths=0.8
        )
        axes[1].set_title("static signed distance field [m]")
        axes[1].set_xlabel("world x [m]")
        fig.colorbar(im1, ax=axes[1], shrink=0.8, label="signed distance [m]")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--logs", nargs="+", default=None,
                    help="Mapping logs. Default: outputs/*/data.pkl")
    ap.add_argument("--min-vote-frac", type=float, default=0.3,
                    help="Cell is static iff occupied in >= this fraction of observing frames.")
    ap.add_argument("--occupied-threshold", type=float, default=None,
                    help="Per-frame occupancy-prob threshold. Default: each frame's own value.")
    ap.add_argument("--min-obs", type=int, default=1,
                    help="Cell needs >= this many observed frames to be voted static "
                         "(default 1 = legacy; the live mapping node uses 5).")
    ap.add_argument("--min-component-cells", type=int, default=0,
                    help="Drop static blobs smaller than this many cells "
                         "(default 0 = legacy; the live mapping node uses 3).")
    ap.add_argument("--resolution", type=float, default=None,
                    help="Output cell size (m). Default: inherit from frames.")
    ap.add_argument("--no-sdf", action="store_true", help="Skip signed-EDT precompute.")
    ap.add_argument("--into-cache", default=None,
                    help="Existing cp_cache pickle to inject the static_map into.")
    ap.add_argument("--out", default=None,
                    help="Output path. With --into-cache: the merged cache. "
                         "Otherwise: a standalone static_map pickle.")
    ap.add_argument("--plot", action="store_true", help="Also save a PNG preview next to --out.")
    ap.add_argument("--ros-map", action="store_true",
                    help="Also export <out>.pgm/.yaml in the ROS map_server "
                         "format (what AMCL loads).")
    args = ap.parse_args()

    logs = args.logs or sorted(glob.glob(os.path.join("outputs", "*", "data.pkl")))
    if not logs:
        raise SystemExit("No logs found. Pass --logs or place logs under outputs/*/data.pkl")

    print("Fusing static map from %d log(s): %s" % (len(logs), ", ".join(logs)))
    static_map = build_static_map_from_logs(
        logs,
        min_vote_frac=args.min_vote_frac,
        occupied_threshold=args.occupied_threshold,
        resolution=args.resolution,
        build_sdf=not args.no_sdf,
        min_observations=args.min_obs,
        min_component_cells=args.min_component_cells,
    )
    Hs, Ws = static_map["n_cells"]
    print(
        "Fused static map: %dx%d @ %.3f m, origin=%s, %d static cells from %d frames."
        % (Hs, Ws, static_map["resolution"], np.asarray(static_map["origin"]).tolist(),
           static_map["n_static_cells"], static_map["source_frames"])
    )

    if args.into_cache:
        out = args.out or (os.path.splitext(args.into_cache)[0] + "_withstatic.pkl")
        inject_static_map_into_cache(args.into_cache, static_map, out)
        print("Injected static_map into cache -> %s" % out)
    else:
        out = args.out or os.path.join("fcp", "cp_cache", "static_map.pkl")
        save_static_map(static_map, out)
        print("Saved standalone static map -> %s" % out)

    if args.ros_map:
        pgm, yml = export_map_server(static_map, os.path.splitext(out)[0])
        print("Exported map_server (AMCL) map -> %s + %s" % (pgm, yml))

    if args.plot:
        png = os.path.splitext(out)[0] + "_static_map.png"
        plot_static_map(static_map, png)
        print("Saved preview -> %s" % png)


if __name__ == "__main__":
    main()
