#!/usr/bin/env python3
"""ECP-MPC in the 3D field in real time: the world keeps running while a plan is computed.

The standard loops (sim_*_3d.py) pause the simulation while a controller plans. Here a solve started at period k occupies
plan_periods[k] planning periods (ceil(control time / dt), control time of step k from the sequential timing pass), and:

  * observations and forecasts are stored in EVERY period (they arrive at 10 Hz whether or not a plan is ready); an i-step forecast is
    scored against the observation i periods later, and the ACI level of horizon i is updated in the periods in which a solve was
    started i periods earlier. The method itself is unchanged: until 13 observations are stored it uses its own fixed bound;
  * one solve at a time. The periods during a solve are skipped: the next solve starts with the newest observation;
  * while a solve runs, the robot keeps executing the plan it has. Step 1 of a plan is commanded as in the standard loop. Later steps,
    which the standard loop never executes, are commanded as displacements from the current position, limited to the velocity bounds
    (the shared sampler limits its velocities but not its positions). After the last step of the plan, or with an infeasible plan,
    the robot hovers at its current position: the fallback of the standard loop;
  * a solve plans from the position the robot will have when the solve ends, by these displacements. The obstacle observation and
    forecast are those of period k and are not shifted.

With one period per solve this is the standard loop (checked: identical trajectories).
Returned extras: `solves`, `infeasible_solves` (the infeasible rate is per solve), `periods_used`.
"""
from __future__ import annotations
from typing import Optional
import numpy as np

from quad_env import QuadWorldEnv3D
from controllers.ecp_mpc_3d import (EgocentricCPMPC3D, MPC3DWeights, process_obs_3d, to_numpy_3d, compute_pairwise_distances_3d,
                                    DISTANCE_BOUND)
from sim_ecp_3d import (ROBOT_RAD, OBSTACLE_RAD, MAX_LINEAR_VEL, MAX_VZ, MIN_ANGULAR_Z, MAX_ANGULAR_Z, stack_pred3d_from_p_dict,
                        _get_obs_positions_from_history, _min_dist_robot_to_points, _make_wall_boxes)


def periods_at(plan_periods, k):
    """Periods of the solve started at period k: an int, or a per-step list whose last entry holds for all later steps."""
    if np.isscalar(plan_periods):
        return max(1, int(plan_periods))
    return max(1, int(plan_periods[min(int(k), len(plan_periods) - 1)]))


def limit_step(d, dt):
    """Displacement of one period within the velocity bounds."""
    d = np.asarray(d, np.float32).copy(); h = float(np.hypot(d[0], d[1]))
    if h > MAX_LINEAR_VEL * dt:
        d[:2] *= MAX_LINEAR_VEL * dt / h
    d[2] = np.clip(d[2], -MAX_VZ * dt, MAX_VZ * dt)
    return d


def realtime_loop(env, ctrl, T, max_steps, goal_finish_dist, break_on_collision, plan_periods, clip, observe, solve, store_pred):
    """Shared by ECP-MPC and ACP-MPC. observe(obs, k): bookkeeping of period k; solve(obs, k, start_pos, robot_vel, goal) -> (path, vels)
    or (None, None); store_pred(obs): called after the solve slot of each period."""
    safe_rad = float(ROBOT_RAD + OBSTACLE_RAD); dt = float(env.dt); zero = np.zeros(3, np.float32)
    obs = env.reset(); goal = np.asarray(obs.get("goal_xyz", [0, 0, 0]), np.float32).reshape(3)
    n_collisions = n_infeasible = n_solves = steps = 0
    reached_goal = False; robot_traj, used = [], []
    active = None          # (a0, path (T+1,3) or None, vels (T,3)): plan executed since period a0 (None path: infeasible solve)
    pending = None         # (arrival, path or None, vels): a solve in progress
    next_free = 0          # first period in which the planner can start a new solve

    def move(period):
        """Displacement and velocity command of `period` under the active plan (zero: hover)."""
        if active is None or active[1] is None:
            return zero, zero
        j = period - active[0] + 1
        if j < 1 or j > T:
            return zero, zero
        d = active[1][j] - active[1][j - 1]
        return (d if j == 1 else limit_step(d, dt)), (clip(active[2][j]) if j <= T - 1 else zero)

    for k in range(int(max_steps)):
        robot = np.asarray(obs["robot_xyz"], np.float32).reshape(3)
        robot_vel = np.asarray(obs.get("robot_vel", np.zeros(3)), np.float32).reshape(3)
        robot_traj.append(robot.copy())
        if float(np.linalg.norm(robot - goal)) <= float(goal_finish_dist):
            reached_goal = True
            break
        if break_on_collision and robot[2] <= env.zlim[0] + ROBOT_RAD:
            break
        obs_now = _get_obs_positions_from_history(obs)
        if (_min_dist_robot_to_points(robot, obs_now) if obs_now.size else float("inf")) < safe_rad:
            n_collisions += 1
        observe(obs, k)
        if k >= next_free:                                   # planner idle: start a solve with the current observation
            n = periods_at(plan_periods, k); arrival = k + n - 1
            start_pos = robot + sum((move(p)[0] for p in range(k, arrival)), zero)
            start_cmd = move(arrival - 1)[1] if (active is not None and arrival - 1 >= active[0]) else zero
            ctrl._prev_cmd = np.asarray(start_cmd, np.float32).copy()
            path, vels = solve(obs, k, start_pos.astype(np.float32), robot_vel, goal); used.append(n)
            n_solves += 1; n_infeasible += int(path is None)
            pending = (arrival, path, vels); next_free = k + n
        store_pred(obs)
        if pending is not None and k >= pending[0]:          # the solve has finished: its plan replaces the one being executed
            active = (k, pending[1], pending[2]); pending = None
        d, vel = move(k); target = robot + d
        obs = env.step(np.asarray(target, np.float32).reshape(3), (float(vel[0]), float(vel[1]), float(vel[2]), 0.0))
        steps += 1
    return {"reached_goal": bool(reached_goal), "steps": int(steps), "collisions": int(n_collisions),
            "infeasible_steps": int(round(steps * n_infeasible / max(n_solves, 1))),      # per-solve rate expressed over the episode length
            "solves": int(n_solves), "infeasible_solves": int(n_infeasible), "periods_used": used,
            "ctrl_times_ms": [], "loop_times_ms": [], "robot_traj": np.asarray(robot_traj, np.float32).reshape(-1, 3).tolist()}


class _RealTimeECP(EgocentricCPMPC3D):
    """ECP-MPC with its queues filled once per period. `solves`: period -> (candidate paths, quantiles) of the solve started there."""

    def observe(self, obs_history, k, solves):
        obs = process_obs_3d(obs_history) if obs_history else {}
        for i in ([i for i in range(1, min(self.n_steps + 1, k)) if (k - i) in solves] if obs else []):
            paths, q = solves[k - i]; pred = self._prediction_queue[-i]; common = list(set(obs) & set(pred))
            if common:
                x = paths[:, i, :]
                d_obs = np.min(compute_pairwise_distances_3d(x, to_numpy_3d(obs, common)), -1).astype(np.float32)
                d_pred = np.min(compute_pairwise_distances_3d(x, np.stack([np.asarray(pred[p][i - 1], np.float32) for p in common])), -1).astype(np.float32)
            else:
                d_obs = d_pred = np.full(self.n_paths, DISTANCE_BOUND, np.float32)
            err = (q[:, i - 1] < (d_pred - d_obs)).astype(np.float32)
            self.alpha_t[i - 1:i] += self._gamma * (self._miscoverage_level - err[:, None].mean(axis=0))
            self.err_sum[i - 1] += err.mean(); self.err_n[i - 1] += 1
        self._track_queue.append(obs)


def run_one_episode_ecp_3d_delay(
    env: QuadWorldEnv3D,
    *,
    time_horizon: int = 12,
    n_skip: int = 4,
    n_paths: int = 2000,
    seed: int = 0,
    calibration_set_size: int = 15,
    miscoverage_level: float = 0.10,
    step_size: float = 0.05,
    weights: Optional[MPC3DWeights] = None,
    inf_bound_speed: float = 0.5,
    max_steps: int = 250,
    goal_finish_dist: float = 0.3,
    break_on_collision: bool = False,
    plan_periods=1,
    **_ignore,
):
    weights = weights or MPC3DWeights(w_terminal=10.0, w_intermediate=1.0, w_control=0.001)
    ctrl = _RealTimeECP(
        n_steps=int(time_horizon), dt=float(env.dt), n_skip=int(n_skip), robot_rad=float(ROBOT_RAD), obstacle_rad=float(OBSTACLE_RAD),
        v_lim=(-MAX_LINEAR_VEL, MAX_LINEAR_VEL), vz_lim=(-MAX_VZ, MAX_VZ), yaw_rate_lim=(MIN_ANGULAR_Z, MAX_ANGULAR_Z),
        v_points=(-1.0, 0.0, 1.0), w_points=(-1.0, 0.0, 1.0), vz_points=(-1.0, 0.0, 1.0),
        n_paths=int(n_paths), seed=int(seed), calibration_set_size=int(calibration_set_size),
        miscoverage_level=float(miscoverage_level), step_size=float(step_size), weights=weights, inf_bound_speed=float(inf_bound_speed))
    wall_boxes = _make_wall_boxes(env.xlim, env.ylim, env.zlim); solves = {}
    clip = lambda v: np.array([np.clip(v[0], ctrl.vmin, ctrl.vmax), np.clip(v[1], ctrl.vmin, ctrl.vmax), np.clip(v[2], ctrl.vzmin, ctrl.vzmax)], np.float32)   # noqa: E731

    def solve(obs, k, start_pos, robot_vel, goal):
        pred_xyz, pred_mask = stack_pred3d_from_p_dict(obs.get("prediction", {}), horizon=ctrl.n_steps)
        act, info = ctrl(robot_xyz=start_pos, robot_yaw=float(obs["robot_yaw"]), goal_xyz=goal, pred_xyz=pred_xyz, pred_mask=pred_mask,
                         boxes_3d=wall_boxes, robot_vel=robot_vel)
        solves[k] = (ctrl.path_history[-1], ctrl.quantile_history[-1])
        if bool(info.get("feasible", False)) and act is not None:
            return np.asarray(info["final_path"], np.float32), np.asarray(ctrl.last_best_vels, np.float32)
        return None, None

    return realtime_loop(env, ctrl, int(time_horizon), max_steps, goal_finish_dist, break_on_collision, plan_periods, clip,
                         lambda obs, k: ctrl.observe(obs.get("history", {}), k, solves), solve,
                         lambda obs: ctrl.update_predictions(obs.get("prediction", {})))
