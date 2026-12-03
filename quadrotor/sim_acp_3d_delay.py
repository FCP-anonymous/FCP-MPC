#!/usr/bin/env python3
"""ACP-MPC in the 3D field in real time: the loop of sim_ecp_3d_delay.py (see there) for ACP-MPC.
The scores and radii are updated in every period, so an i-step forecast is scored against the observation i periods later.
With one period per solve this is the standard loop of sim_acp_3d.py (checked: identical trajectories)."""
from __future__ import annotations
import numpy as np

from sim_func_3d import stack_pred3d_from_p_dict
from sim_acp_3d import ROBOT_RAD, OBSTACLE_RAD, MAX_LINEAR_VEL, MAX_VZ, MIN_ANGULAR_Z, MAX_ANGULAR_Z
from sim_ecp_3d_delay import realtime_loop
from controllers.acp_3d_mpc import AdaptiveCPMPC3D


def run_one_episode_acp_3d_delay(
    env,
    *,
    time_horizon: int = 12,
    n_skip: int = 4,
    n_paths: int = 2000,
    max_steps: int = 2500,
    goal_finish_dist: float = 0.8,
    target_miscoverage_level: float = 0.10,
    step_size: float = 0.05,
    seed: int = 0,
    break_on_collision: bool = False,
    radius_bound_speed: float = None,
    plan_periods=1,
    **_ignore,
):
    ctrl = AdaptiveCPMPC3D(
        n_steps=time_horizon, dt=env.dt, v_lim=(-MAX_LINEAR_VEL, MAX_LINEAR_VEL), vz_lim=(-MAX_VZ, MAX_VZ),
        yaw_rate_lim=(MIN_ANGULAR_Z, MAX_ANGULAR_Z), n_skip=n_skip, robot_rad=ROBOT_RAD, obstacle_rad=OBSTACLE_RAD, n_paths=n_paths, seed=seed,
        target_miscoverage_level=target_miscoverage_level, step_size=step_size, radius_bound_speed=radius_bound_speed)
    cur = {}

    def observe(obs, k):
        cur["intervals"] = ctrl.update_cp(obs.get("history", {}), obs.get("prediction", {}))[0]

    def solve(obs, k, start_pos, robot_vel, goal):
        pred, pred_mask, _ = stack_pred3d_from_p_dict(obs.get("prediction", {}), horizon=time_horizon)
        act, info = ctrl(robot_xyz=start_pos, goal_xyz=goal, pred_xyz=pred, pred_mask=pred_mask, intervals=cur["intervals"])
        if bool(info.get("feasible", False)) and act is not None:
            return np.asarray(info["final_path"], np.float32), np.asarray(info["final_vels"], np.float32)
        return None, None

    return realtime_loop(env, ctrl, int(time_horizon), max_steps, goal_finish_dist, break_on_collision, plan_periods,
                         lambda v: np.asarray(v, np.float32)[:3].copy(), observe, solve, lambda obs: None)
