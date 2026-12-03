"""Minimum-time objective (runner_2d.py --cost time): J(z) = dt * tau if the rollout enters the goal ball
at step tau <= N, else dt * N + (||p_N - g|| - r_goal) / v_max. Replaces the tracking objective only; the safety terms are unchanged."""
import numpy as np


def min_time_cost(paths, goal, dt, v_max, goal_tol=0.6):
    """paths: (P, N+1, 2) rollouts including the current position; returns (P,) costs in seconds."""
    d = np.linalg.norm(np.asarray(paths)[:, 1:, :] - np.asarray(goal)[None, None, :], axis=-1)   # (P, N)
    N = d.shape[1]
    inside = d <= goal_tol
    hit = inside.any(axis=1)
    tau = np.where(hit, inside.argmax(axis=1) + 1, N)
    to_go = np.where(hit, 0.0, np.maximum(d[:, -1] - goal_tol, 0.0) / max(float(v_max), 1e-9))
    return dt * tau + to_go


def score_paths_time(paths, vels, goal, dt, v_max, extra_cost=None):
    """Drop-in for the baselines' score_paths: returns (best path, its controls, its cost)."""
    total = min_time_cost(paths, goal, dt, v_max)
    k = int(np.argmin(total if extra_cost is None else total + extra_cost))
    return paths[k], vels[k], total[k]
