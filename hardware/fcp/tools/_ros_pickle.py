"""Shared helpers to load ROS-pickled hardware logs off-robot.

Hardware logs (``outputs/*/data.pkl``) store rospy timestamps
(``genpy.Time`` / ``genpy.Duration``).  On a machine without ROS those classes
are missing and unpickling fails.  We install minimal stubs *only* if the real
package is unavailable, so this is a no-op on the robot itself.

Every offline tool (``static_map.py``, ...) loads logs through this module, so
they all do it the same way.
"""
from __future__ import annotations

import os
import pickle
import sys
import types
from typing import Any, Dict


def install_ros_stubs() -> None:
    """Install minimal genpy stubs if ROS is unavailable (else no-op)."""
    try:  # real ROS present (with the rostime submodule the logs need) -> use it
        import genpy.rostime  # noqa: F401
        return
    except Exception:
        pass

    genpy = types.ModuleType("genpy")
    rostime = types.ModuleType("genpy.rostime")

    class _TVal:
        __slots__ = ("secs", "nsecs")

        def __init__(self, secs: int = 0, nsecs: int = 0) -> None:
            self.secs = secs
            self.nsecs = nsecs

        def __setstate__(self, state) -> None:
            if isinstance(state, (tuple, list)) and len(state) >= 2:
                self.secs, self.nsecs = state[0], state[1]
            elif isinstance(state, dict):
                self.secs = state.get("secs", 0)
                self.nsecs = state.get("nsecs", 0)
            else:
                self.secs = 0
                self.nsecs = 0

        def to_sec(self) -> float:
            return self.secs + self.nsecs * 1e-9

        def __repr__(self) -> str:
            return "T(%s,%s)" % (self.secs, self.nsecs)

    class Time(_TVal):
        pass

    class Duration(_TVal):
        pass

    for cls in (_TVal, Time, Duration):
        setattr(rostime, "TVal" if cls is _TVal else cls.__name__, cls)
        setattr(genpy, "TVal" if cls is _TVal else cls.__name__, cls)
    genpy.rostime = rostime
    sys.modules["genpy"] = genpy
    sys.modules["genpy.rostime"] = rostime


def ensure_repo_on_path() -> None:
    """Put the repo root on sys.path so pickled ``fcp.*`` classes import."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.append(root)


def load_log(path: str) -> Dict[str, Any]:
    """Load a hardware ``data.pkl`` off-robot, returning its dict."""
    install_ros_stubs()
    ensure_repo_on_path()
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise ValueError("%s does not contain a dictionary log." % path)
    return data


def timestamp_to_sec(ts: Any) -> float:
    """Best-effort conversion of a logged timestamp to float seconds."""
    if ts is None:
        return float("nan")
    to_sec = getattr(ts, "to_sec", None)
    if callable(to_sec):
        try:
            return float(to_sec())
        except Exception:
            pass
    secs = getattr(ts, "secs", None)
    if secs is not None:
        return float(secs) + float(getattr(ts, "nsecs", 0)) * 1e-9
    try:
        return float(ts)
    except Exception:
        return float("nan")
