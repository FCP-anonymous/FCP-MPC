"""Global planning utilities for FCP-MPC.

Currently exposes :class:`FrontierPlanner`, a low-rate, goal-biased
frontier-exploration planner whose output is an arc-length-resampled
reference trajectory consumed by the MPC.
"""

from fcp.planning.frontier_planner import FrontierPlanner

__all__ = ["FrontierPlanner"]
