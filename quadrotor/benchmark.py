"""3D quadrotor benchmark: environment, shared planner settings, the five controllers, and one closed-loop episode.

Workspace [-3, 7] x [-3, 7] x [0, 8] m with N_obs spherical obstacles (radius 0.2 m) that switch at random between constant-velocity,
turning, wandering and stop-and-go motion; half of them cross the workspace toward goals. Planning period 0.1 s, horizon 12 steps,
2000 candidate trajectories from the goal-anchored sampler shared by all controllers, constant-velocity forecasts with noise.
"""
from __future__ import annotations
import os, sys, time, inspect
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ENV_KWARGS = dict(
    dt=0.1, horizon=20, world_bounds_xyz=((-3, 7), (-3, 7), (0, 8)),
    pred_model_noise=0.20, obs_process_noise=0.22, gt_future_noise=0.20,
    mode_switch_p=0.95, mode_min_ttl=1, mode_max_ttl=6, turn_rate_std=3.0, stop_go_p=0.6, gui=False,
    goal_directed_frac=0.5,
)
EPISODE_ENV = dict(start_z=1.0, obstacle_physics=False)      # closed-loop episodes: start altitude 1 m; collisions are counted geometrically
EXP_BASE = dict(nx=40, ny=40, nz=40, time_horizon=12, n_skip=4, n_paths=2000, max_steps=250, n_calib_samples=20,
                goal_finish_dist=0.8, backend="loky", visualize=False, save_rrd=False, n_jobs=1)
METHODS = ["ACP-MPC", "CC-MPC", "ECP-MPC", "FCP-MPC (hard)", "FCP-MPC (soft)"]
SLUG = {"ACP-MPC": "acp", "CC-MPC": "cc", "ECP-MPC": "ecp", "FCP-MPC (hard)": "fcp-hard", "FCP-MPC (soft)": "fcp-soft"}
SEEDS = [20, 21, 22, 23, 24, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]
P_MODES, K_MIX = 5, 5                                         # FPCA modes and GMM components of the 3D envelope


def build_env(seed: int, n_obs: int, **override):
    from quad_env import QuadWorldEnv3D
    return QuadWorldEnv3D(**{**ENV_KWARGS, **override, "seed": seed, "n_obs": n_obs})


def methods(n_obs: int, plan_periods: dict | None = None) -> dict:
    """label -> (episode function, its arguments).

    ACP-MPC and ECP-MPC bound their conformal quantity by 1.5 m/s * dt * i. FCP-MPC uses the envelope fitted offline by calib_3d.py; the
    soft variant evaluates the bound at the nearest grid point with the margin delta_d and sets its weight from the budget eta_bar = 0.2 m,
    the hard variant evaluates it at the candidate points. `plan_periods` (label -> planning periods per solve) switches ACP-MPC and
    ECP-MPC to the real-time loop, in which a plan is applied when its computation ends; without it the simulation waits for the planner."""
    from sim_cp_3d import run_one_episode_rerun_simple as run_cc
    from sim_ecp_3d import run_one_episode_ecp_3d_rerun as run_ecp
    from sim_acp_3d import run_one_episode_acp_3d as run_acp
    from sim_func_3d import run_one_episode_visual_3d as run_fcp
    from calib_3d import env_path
    fcp = {"CP": True, "alpha": 0.10, "break_on_collision": True, "cp_params_path": env_path(n_obs, P_MODES, K_MIX)}
    M = {"CC-MPC": (run_cc, {"break_on_collision": True}),
         "ECP-MPC": (run_ecp, {"miscoverage_level": 0.10, "step_size": 0.05, "break_on_collision": True, "inf_bound_speed": 1.5}),
         "ACP-MPC": (run_acp, {"target_miscoverage_level": 0.10, "step_size": 0.05, "break_on_collision": True, "radius_bound_speed": 1.5}),
         "FCP-MPC (hard)": (run_fcp, {**fcp, "safety_mode": "hard"}),
         "FCP-MPC (soft)": (run_fcp, {**fcp, "safety_mode": "soft", "w_rule": "theorem", "w_delta": 0.2, "grid_eval": True, "grid_margin": True})}
    for label, periods in (plan_periods or {}).items():
        if label == "ECP-MPC":
            from sim_ecp_3d_delay import run_one_episode_ecp_3d_delay as fn
        elif label == "ACP-MPC":
            from sim_acp_3d_delay import run_one_episode_acp_3d_delay as fn
        else:
            raise ValueError(f"no real-time loop for {label}")
        M[label] = (fn, {**M[label][1], "plan_periods": periods})
    return M


def _stats_ms(xs):
    if not xs:
        nan = float("nan"); return dict(mean=nan, p50=nan, p90=nan, p99=nan, max=nan)
    a = np.sort(np.asarray(xs, dtype=np.float64)); n = a.size
    q = lambda p: float(a[min(n - 1, max(0, int(np.ceil(p * n)) - 1))])            # noqa: E731
    return dict(mean=float(a.mean()), p50=q(0.5), p90=q(0.9), p99=q(0.99), max=float(a[-1]))


def compute_metrics(result, dt, max_steps):
    steps = int(result.get("steps", 0)); reached = bool(result.get("reached_goal", False))
    coll = int(result.get("collisions", 0)); infeas = int(result.get("infeasible_steps", 0))
    cs = _stats_ms(list(result.get("ctrl_times_ms", [])))
    status = "collision" if coll > 0 else ("success" if reached else ("timeout" if steps >= max_steps else "crash"))
    return dict(status=status, reached_goal=int(reached), steps=steps, collisions=coll, collision_rate=(coll / steps if steps else 0.0),
                infeasible_steps=infeas, infeas_rate=(infeas / steps if steps else 0.0), ctrl_mean_ms=cs["mean"], ctrl_p99_ms=cs["p99"])


def run_episode(label, seed, n_obs, plan_periods=None, max_steps=250, **override):
    """One closed-loop episode. Returns the trajectory, start, goal, initial obstacle positions and the metrics."""
    run_fn, extras = methods(n_obs, plan_periods)[label]
    env = build_env(seed, n_obs, **EPISODE_ENV)
    start = np.asarray(env.start_xyz_yaw[:3], dtype=np.float32); goal = np.asarray(env.goal_xyz, dtype=np.float32)
    obs0 = np.array([ob.pos for ob in env.obstacles], dtype=np.float32) if getattr(env, "obstacles", None) else np.zeros((0, 3), np.float32)
    exp = {**EXP_BASE, **extras, "max_steps": int(max_steps), **override}
    exp = {k: v for k, v in exp.items() if k in set(inspect.signature(run_fn).parameters)}
    t0 = time.perf_counter(); result = run_fn(env, **exp); elapsed = time.perf_counter() - t0
    traj = np.asarray(result["robot_traj"], dtype=np.float32).reshape(-1, 3)
    return dict(label=label, seed=int(seed), n_obs=int(n_obs), traj=traj, start=start, goal=goal, obs=obs0, elapsed=elapsed, result=result,
                metrics=compute_metrics(result, ENV_KWARGS["dt"], int(exp.get("max_steps", len(traj)))))
