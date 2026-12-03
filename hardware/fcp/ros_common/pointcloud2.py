"""sensor_msgs/PointCloud2 -> numpy, without ros_numpy or PCL.

``fcp/robot.py`` converts clouds through ``ros_numpy`` (installed on the
robot); the localization node deliberately does not depend on it, so a
missing/incompatible ros_numpy can never take localization down.  The parser
only needs the message's own field description, so it works on any object with
the PointCloud2 attribute layout (including logged/replayed stubs).
"""
from __future__ import annotations

import numpy as np

# sensor_msgs/PointField datatype enum -> numpy dtype
_PF_TO_NP = {
    1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16,
    5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64,
}


def pointcloud2_to_xyz(msg, skip_nans: bool = True) -> np.ndarray:
    """(N, 3) float32 xyz from a sensor_msgs/PointCloud2."""
    fields = {f.name: f for f in msg.fields}
    for name in ("x", "y", "z"):
        if name not in fields:
            raise ValueError("PointCloud2 has no '%s' field" % name)

    # Build a record dtype covering the whole point stride so offsets land
    # right regardless of padding or extra channels (intensity, ring, time).
    names, formats, offsets = [], [], []
    for i, f in enumerate(sorted(msg.fields, key=lambda f: f.offset)):
        np_type = _PF_TO_NP.get(f.datatype)
        if np_type is None:
            continue
        count = max(int(getattr(f, "count", 1) or 1), 1)
        name = f.name if f.name not in names else "%s_%d" % (f.name, i)
        names.append(name)
        formats.append((np_type, (count,)) if count > 1 else np_type)
        offsets.append(int(f.offset))
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets,
                      "itemsize": int(msg.point_step)})

    n_points = int(msg.width) * int(msg.height)
    arr = np.frombuffer(msg.data, dtype=dtype, count=n_points)
    pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    if skip_nans:
        pts = pts[np.isfinite(pts).all(axis=1)]
    return pts
