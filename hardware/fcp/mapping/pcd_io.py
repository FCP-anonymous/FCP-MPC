"""Minimal PCD reader/writer (numpy only, no PCL, no Open3D, no ROS).

Why not just use Open3D?  The 3D map produced by a FAST-LIO2 mapping run has
to be read by tools that run *off* the robot (``fcp.tools.pcd_to_map``, map
inspection, unit checks) and, on the robot, inside the py39 conda env before
Open3D is necessarily importable.  A PCD is a trivial container; parsing it
directly keeps the map pipeline dependency-light and makes it testable
anywhere.  Open3D is still used where it earns its keep — ICP in
``fcp.localization.map_matcher``.

Supported: ``DATA ascii``, ``DATA binary`` and ``DATA binary_compressed``
(the three PCL writes; FAST-LIO2's ``pcd_save_en`` uses ``writeBinary``).
Fields beyond xyz (intensity, curvature, ring, time) are parsed and returned
on request but the map pipeline only ever needs xyz.

    from fcp.mapping.pcd_io import read_pcd_xyz, write_pcd
    pts = read_pcd_xyz('scans.pcd')      # (N, 3) float32, NaN rows dropped
    write_pcd('out.pcd', pts)            # binary, xyz only
"""
from __future__ import annotations

import os
import struct
from typing import Dict, Optional, Tuple

import numpy as np

_TYPE_MAP = {
    ("I", 1): np.int8, ("I", 2): np.int16, ("I", 4): np.int32, ("I", 8): np.int64,
    ("U", 1): np.uint8, ("U", 2): np.uint16, ("U", 4): np.uint32, ("U", 8): np.uint64,
    ("F", 4): np.float32, ("F", 8): np.float64,
}


# --------------------------------------------------------------------------- #
# header
# --------------------------------------------------------------------------- #
def _parse_header(f) -> Tuple[Dict[str, object], int]:
    """Read the text header off an open binary file handle.

    Returns (header dict, byte offset of the data block)."""
    header: Dict[str, object] = {}
    while True:
        line = f.readline()
        if not line:
            raise ValueError("PCD header ended without a DATA line")
        try:
            text = line.decode("utf-8", "replace").strip()
        except AttributeError:  # already str
            text = line.strip()
        if not text or text.startswith("#"):
            continue
        key, _, value = text.partition(" ")
        key = key.upper()
        header[key] = value.strip()
        if key == "DATA":
            break
    for key in ("FIELDS", "SIZE", "TYPE", "COUNT", "POINTS", "WIDTH", "HEIGHT", "DATA"):
        if key not in header and key not in ("COUNT", "POINTS"):
            raise ValueError("PCD header is missing %s" % key)
    return header, f.tell()


def _dtype_from_header(header: Dict[str, object]) -> np.dtype:
    names = str(header["FIELDS"]).split()
    sizes = [int(s) for s in str(header["SIZE"]).split()]
    types = str(header["TYPE"]).split()
    counts = ([int(c) for c in str(header["COUNT"]).split()]
              if "COUNT" in header else [1] * len(names))
    fields = []
    seen: Dict[str, int] = {}
    for name, size, typ, count in zip(names, sizes, types, counts):
        np_type = _TYPE_MAP.get((typ.upper(), size))
        if np_type is None:
            raise ValueError("unsupported PCD field type %s%d" % (typ, size))
        # PCL pads unused fields as '_'; keep them distinct so the record
        # stride stays right.
        if name in seen:
            seen[name] += 1
            name = "%s_%d" % (name, seen[name])
        else:
            seen[name] = 0
        fields.append((name, np_type, (count,)) if count > 1 else (name, np_type))
    return np.dtype(fields)


# --------------------------------------------------------------------------- #
# LZF (the compression PCL uses for DATA binary_compressed)
# --------------------------------------------------------------------------- #
def lzf_decompress(data: bytes, expected_len: int) -> bytes:
    """Pure-python LZF decompression (liblzf, the variant PCL embeds).

    Slower than the C version but only ever runs once per map load, and it
    removes a compiled dependency (``python-lzf`` is not installable on the
    robot without sudo)."""
    out = bytearray(expected_len)
    in_len, out_len = len(data), 0
    i = 0
    while i < in_len:
        ctrl = data[i]
        i += 1
        if ctrl < 32:                      # literal run of ctrl + 1 bytes
            n = ctrl + 1
            out[out_len:out_len + n] = data[i:i + n]
            i += n
            out_len += n
        else:                              # back reference
            length = ctrl >> 5
            ref = out_len - ((ctrl & 0x1F) << 8) - 1
            if length == 7:
                length += data[i]
                i += 1
            ref -= data[i]
            i += 1
            if ref < 0:
                raise ValueError("corrupt LZF stream (negative back reference)")
            # Overlapping copies are legal and common: copy byte by byte.
            for _ in range(length + 2):
                out[out_len] = out[ref]
                out_len += 1
                ref += 1
    return bytes(out[:out_len])


# --------------------------------------------------------------------------- #
# read
# --------------------------------------------------------------------------- #
def read_pcd(path: str) -> Tuple[np.ndarray, Dict[str, object]]:
    """Read a .pcd into a structured numpy array + its header dict."""
    with open(path, "rb") as f:
        header, offset = _parse_header(f)
        dtype = _dtype_from_header(header)
        n_points = int(header.get("POINTS",
                                  int(header["WIDTH"]) * int(header["HEIGHT"])))
        data_kind = str(header["DATA"]).lower()
        if data_kind == "ascii":
            arr = np.loadtxt(f, dtype=dtype, ndmin=1)
        elif data_kind == "binary":
            raw = f.read(n_points * dtype.itemsize)
            arr = np.frombuffer(raw, dtype=dtype, count=n_points)
        elif data_kind == "binary_compressed":
            comp_size, uncomp_size = struct.unpack("II", f.read(8))
            blob = lzf_decompress(f.read(comp_size), uncomp_size)
            # binary_compressed is stored field-by-field (struct of arrays).
            arr = np.zeros(n_points, dtype=dtype)
            pos = 0
            for name in dtype.names:
                sub = dtype[name]
                nbytes = sub.itemsize * n_points
                arr[name] = np.frombuffer(
                    blob[pos:pos + nbytes], dtype=sub, count=n_points)
                pos += nbytes
        else:
            raise ValueError("unsupported PCD DATA mode %r" % data_kind)
    return arr, header


def read_pcd_xyz(path: str, max_points: Optional[int] = None,
                 seed: int = 0) -> np.ndarray:
    """(N, 3) float32 xyz from a .pcd, with non-finite rows dropped.

    ``max_points`` uniformly subsamples (deterministically) — a 30-minute
    mapping run can leave tens of millions of points and only the map builder
    needs them all."""
    arr, _ = read_pcd(path)
    missing = [c for c in ("x", "y", "z") if c not in (arr.dtype.names or ())]
    if missing:
        raise ValueError("%s has no %s field(s)" % (path, ", ".join(missing)))
    pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if max_points is not None and pts.shape[0] > int(max_points):
        rng = np.random.default_rng(seed)
        idx = rng.choice(pts.shape[0], int(max_points), replace=False)
        pts = pts[np.sort(idx)]
    return pts


# --------------------------------------------------------------------------- #
# write
# --------------------------------------------------------------------------- #
def write_pcd(path: str, points: np.ndarray, binary: bool = True) -> str:
    """Write (N, 3) xyz points as a PCD.  Atomic (tmp + rename), so a map save
    interrupted mid-write can never leave a torn .pcd behind."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "WIDTH %d\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        "POINTS %d\n"
        "DATA %s\n" % (pts.shape[0], pts.shape[0], "binary" if binary else "ascii")
    )
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header.encode("ascii"))
        if binary:
            f.write(np.ascontiguousarray(pts).tobytes())
        else:
            np.savetxt(f, pts, fmt="%.6f")
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- #
# downsampling
# --------------------------------------------------------------------------- #
def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Keep one point per ``voxel``-sized cube (the cube's centroid).

    numpy-only equivalent of ``open3d.geometry.PointCloud.voxel_down_sample``,
    so map building never needs Open3D.  Deterministic."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0 or voxel <= 0:
        return pts.astype(np.float32)
    keys = np.floor(pts / float(voxel)).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True,
                                   return_counts=True)
    sums = np.zeros((counts.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inverse, pts)
    return (sums / counts[:, None]).astype(np.float32)
