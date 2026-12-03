import os
import argparse
import numpy as np
import pickle
import json

from sims.sim_acp_mpc import run_acp_mpc
from sims.sim_cc import run_cc
from sims.sim_ecp_mpc import run_ecp_mpc
from sims.sim_func_cp import run_fcp_mpc
import csv

seed = 0
np.random.seed(seed)

parser = argparse.ArgumentParser(description="Closed-loop 2D navigation on one ETH-UCY scene (three evaluation windows).")
parser.add_argument("--dataset", type=str, required=True, help="eth | hotel | univ | zara1 | zara2")
parser.add_argument("--controller", type=str, required=True,
                    help="acp-mpc | cc | ecp-mpc | fcp-hard-nonadaptive | fcp-soft-nonadaptive | fcp-hard-adaptive | fcp-soft-adaptive")
parser.add_argument("--seed", type=int, default=0, help="seed of the trajectory sampler")
parser.add_argument("--predictor", type=str, default="tpp",
                    help="'tpp' = Trajectron++ forecasts (predictions/<dataset>.pkl); NAME = predictions/NAME/<dataset>.pkl "
                         "(agentformer, moflow)")
parser.add_argument("--out-dir", dest="out_dir", type=str, default="", help="folder of the metric JSON (default: planar/metric)")
parser.add_argument("--traj-dir", dest="traj_dir", type=str, default="", help="folder of the trajectories (default: planar/traj)")
parser.add_argument("--out-suffix", dest="out_suffix", type=str, default="", help="appended to the output file names, e.g. __s3")
parser.add_argument("--gap-policy", dest="gap_policy", choices=["break", "skip"], default="skip",
                    help="FCP-MPC: frames without forecasts are skipped, as in the baseline simulators ('break' ends the episode)")
parser.add_argument("--online-rule", dest="online_rule", type=str, default="aci",
                    help="adaptive FCP variants: update rule of the radius multiplier (aci, sf-ogd, pid, dtaci, window; cp/online_rules.py)")
parser.add_argument("--online-gamma", dest="online_gamma", type=float, default=None, help="step size of the online rule (aci: 0.05)")
parser.add_argument("--online-window", dest="online_window", type=int, default=None, help="window of the 'window' / 'pid' rules")
parser.add_argument("--cost", choices=["tracking", "time"], default="tracking",
                    help="planning objective: goal tracking, or the time to reach the goal (controllers/time_cost.py)")
parser.add_argument("--w-rule", dest="w_rule", choices=["fixed", "theorem"], default=None,
                    help="FCP-MPC (soft): 'theorem' = per-step weight w_t from the incursion budget (default), 'fixed' = constant weight")
parser.add_argument("--w-delta", dest="w_delta", type=float, default=None, help="incursion budget eta_bar in metres (default 0.707)")
parser.add_argument("--w-safety", dest="w_safety", type=float, default=None, help="FCP-MPC (soft): constant penalty weight (implies --w-rule fixed)")
parser.add_argument("--cc-eps", dest="cc_eps", type=float, default=None, help="CC-MPC: risk level (default -2 m)")
parser.add_argument("--cc-eta", dest="cc_eta", type=float, default=None, help="CC-MPC: step size (default 5000)")
args = parser.parse_args()


def load_prediction_results(dataset, predictor="tpp"):
    sub = () if predictor == "tpp" else (predictor,)
    path = os.path.join(os.path.dirname(__file__), "predictions", *sub, f"{dataset}.pkl")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def to_json_safe(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.int32, np.int64)):
        return int(x)
    return x


def stats_ms(arr):
    """Return JSON-safe timing stats from a list/np array in ms."""
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return None
    return {
        "mean": float(np.mean(a)),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
        "n": int(a.size),
    }


if __name__ == "__main__":

    # simulation step
    dt = 0.4

    # robot parameters
    robot_rad = 0.4
    obstacle_rad = 1. / np.sqrt(2.)
    max_linear_x = 0.8
    min_linear_x = -0.8
    max_angular_z = 0.7
    min_angular_z = -0.7

    asset_dir, robot_img = None, None      # rendering on the video frames is not part of this release

    # Controllers. All start at step 0 of an evaluation window.
    fcp = {'target_miscoverage_level': 0.1, 'step_size': 10.0}
    hard = {'safety_mode': 'hard', 'evade_relax_scale': 0.5}                                   # horizon relaxation weight beta = 0.5
    soft = {'safety_mode': 'soft', 'w_safety': 100.0, 'w_rule': 'theorem', 'w_delta': 0.707}   # per-step weight, budget eta_bar = delta
    controller_configs = {
        'acp-mpc': {'target_miscoverage_level': 0.1, 'step_size': 0.05, 'warmup_steps': 0},
        'ecp-mpc': {'target_miscoverage_level': 0.1, 'step_size': 0.02, 'warmup_steps': 0},
        'cc': {'risk_level': -2., 'step_size': 5000, 'warmup_steps': 0},
        'fcp-hard-nonadaptive': {**fcp, **hard, 'adaptive': False},
        'fcp-hard-adaptive': {**fcp, **hard, 'adaptive': True},
        'fcp-soft-nonadaptive': {**fcp, **soft, 'adaptive': False},
        'fcp-soft-adaptive': {**fcp, **soft, 'adaptive': True},
    }
    eval_functions = {k: (run_fcp_mpc if k.startswith('fcp') else {'acp-mpc': run_acp_mpc, 'ecp-mpc': run_ecp_mpc, 'cc': run_cc}[k])
                      for k in controller_configs}

    eval_task_configs = {
        'zara1': {'init_robot_pose': np.array([12., 5., np.pi]), 'goal_pos': np.array([3., 6.])},
        'zara2': {'init_robot_pose': np.array([1., 6., 0.]), 'goal_pos': np.array([14., 5.])},
        'eth': {'init_robot_pose': np.array([5., 1.0, np.pi / 2.]), 'goal_pos': np.array([3., 10.])},
        'hotel': {'init_robot_pose': np.array([-1.5, 0., -np.pi / 2.]), 'goal_pos': np.array([2., -6.])},
        'univ': {'init_robot_pose': np.array([3.5, 2., np.pi / 4.]), 'goal_pos': np.array([11.5, 8.5])},
    }

    scenarios = {
        'zara1': [100, 200, 300],
        'zara2': [100, 200, 300],
        # eth: window starts with long consecutive runs of forecasts
        'eth': [732, 339, 653],
        'hotel': [1001, 1245, 1582],
        # univ has a single fixed recording (frames 1..540); we draw 3 episodes by
        # varying the robot's entry phase into it. Pedestrians replay deterministically
        # and are independent of the robot, so each phase exposes a different crowd
        # configuration -> a clean, data-driven variance source (the 2D analog of the
        # 3D obstacle realizations). 300-step episodes keep starts <=240.
        'univ': [40, 140, 240]
    }

    init_frames = {
        'zara1': 0,
        'zara2': 1,
        'eth': 78,
        'hotel': 0,
        'univ': 0,
    }

    max_n_steps = {
        'zara1': 100,
        'zara2': 100,
        'eth': 100,
        'hotel': 100,
        'univ': 300
    }

    # ---- validate keys early (helps debugging) ----
    if args.dataset not in eval_task_configs:
        raise KeyError(f"Unknown dataset: {args.dataset}. Available: {list(eval_task_configs.keys())}")
    if args.controller not in eval_functions:
        raise KeyError(f"Unknown controller: {args.controller}. Available: {list(eval_functions.keys())}")

    task_kwargs = eval_task_configs[args.dataset]
    eval_func = eval_functions[args.controller]
    ctrl_kwargs = dict(controller_configs.get(args.controller, {}))
    if args.controller.startswith('fcp'):
        ctrl_kwargs['gap_policy'] = args.gap_policy
        if args.online_rule != "aci" or args.online_gamma is not None or args.online_window is not None:
            ctrl_kwargs.update(online_rule=args.online_rule, online_gamma=args.online_gamma, online_window=args.online_window)
        if args.w_safety is not None:
            ctrl_kwargs.update(w_safety=float(args.w_safety), w_rule="fixed")
        if args.w_rule is not None:
            ctrl_kwargs['w_rule'] = args.w_rule
        if args.w_delta is not None:
            ctrl_kwargs['w_delta'] = float(args.w_delta)
    if args.cost != "tracking":
        ctrl_kwargs['cost_mode'] = args.cost
    if args.controller == 'cc':
        if args.cc_eps is not None:
            ctrl_kwargs['risk_level'] = float(args.cc_eps)
        if args.cc_eta is not None:
            ctrl_kwargs['step_size'] = float(args.cc_eta)

    predictions = load_prediction_results(args.dataset, args.predictor)

    # The sims use the `dataset` string only to name the envelope cache and the baselines' plot folders;
    # tagging it keeps the envelopes of another predictor apart from the Trajectron++ ones.
    dataset_tag = args.dataset if args.predictor == "tpp" else f"{args.dataset}-{args.predictor}"

    # Reseed right before the rollout so --seed actually varies the MPPI sampler
    # (the per-seed variance source aggregated into mean +/- std).
    np.random.seed(args.seed)

    metric_dict, trajectories = eval_func(
        dataset=dataset_tag,
        scenarios=scenarios[args.dataset],
        max_linear_x=max_linear_x,
        min_linear_x=min_linear_x,
        max_angular_z=max_angular_z,
        min_angular_z=min_angular_z,
        predictions=predictions,
        dt=dt,
        init_frame=init_frames[args.dataset],
        visualize=False,
        asset_dir=asset_dir,
        robot_img=robot_img,
        max_n_steps=max_n_steps[args.dataset],
        robot_rad=robot_rad,
        obstacle_rad=obstacle_rad,
        sampler_seed=int(args.seed),
        **task_kwargs,
        **ctrl_kwargs
    )

    traj_dir = args.traj_dir or os.path.join(os.path.dirname(__file__), 'traj')
    os.makedirs(traj_dir, exist_ok=True)
    np.save(os.path.join(traj_dir, f'{args.dataset}_{args.controller}{args.out_suffix}.npy'), trajectories)

    # ---- static trajectory image (asset-free, generated on every run) ----
    # Output dir is overridable via FCP_FIG_DIR.
    try:
        from viz_traj import save_traj_image_2d
        fig_dir = os.environ.get('FCP_FIG_DIR', traj_dir)
        os.makedirs(fig_dir, exist_ok=True)
        img_path = os.path.join(fig_dir, f'{args.dataset}_{args.controller}{args.out_suffix}.png')
        save_traj_image_2d(
            trajectories=trajectories,
            goal=task_kwargs.get('goal_pos'),
            start=task_kwargs.get('init_robot_pose', np.zeros(3))[:2],
            title=f'{args.dataset} / {args.controller}',
            out_path=img_path,
        )
        print(f'[traj-img] saved {img_path}')
    except Exception as e:
        print(f'[traj-img] skipped ({e})')

    # ---- JSON to save ----
    dict_to_save = {
        "dataset": args.dataset,
        "controller": args.controller,
        "predictor": args.predictor,
        "seed": int(args.seed),
        "online_rule": args.online_rule,
        "online_gamma": args.online_gamma,
        "online_window": args.online_window,
        "cost_mode": args.cost,
        "w_safety": args.w_safety,
        "w_rule": args.w_rule,
        "cc_eps": args.cc_eps,
        "cc_eta": args.cc_eta,
        "w_delta": args.w_delta,

        # per-scene scalars
        "collision": [],
        "cost": [],
        "time": [],         # exit steps per scene
        "infeasible": [],
        "miscoverage": [],

        # optional: keep per-scene timing stats if available
        "timing_ctrl_ms": [],   # list of dict stats, one per scene (or None)
        "timing_loop_ms": [],

        # evaluation windows, in the order of the per-window lists
        "scene_ids": [],

        # per-step arrays (one dict per scene): collisions, infeasible, and controller diagnostics
        "per_step": [],
    }

    print(f'dataset: {args.dataset} / controller: {args.controller}')
    for scene_idx, eval_metric in metric_dict.items():
        print(f'-------- scene {scene_idx} --------')
        dict_to_save["scene_ids"].append(int(scene_idx))

        # collisions
        col_arr = np.asarray(eval_metric.get('collisions', []), dtype=np.float64)
        collision_ratio = float(np.sum(col_arr) / max(1, col_arr.size))
        print(f'* collision_ratio={collision_ratio}')
        dict_to_save['collision'].append(collision_ratio)

        # cost
        cost_arr = np.asarray(eval_metric.get('costs', []), dtype=np.float64)
        avg_cost = float(np.nanmean(cost_arr)) if cost_arr.size > 0 else float("nan")
        print(f'* avg cost={avg_cost:.4f}')
        dict_to_save['cost'].append(avg_cost)

        # exit time
        exit_time = eval_metric.get('exit_time', max_n_steps[args.dataset])

        # inf / nan 방지
        if exit_time is None:
            exit_time = max_n_steps[args.dataset]

        # numpy scalar / python float 모두 처리
        exit_time_f = float(exit_time)
        if not np.isfinite(exit_time_f):
            exit_time = max_n_steps[args.dataset]
        else:
            exit_time = int(exit_time_f)

        exit_time = min(exit_time, max_n_steps[args.dataset])
        print(f'* exit time={exit_time}')
        dict_to_save['time'].append(exit_time)

        # infeasible
        if 'infeasible' in eval_metric:
            infeas_arr = np.asarray(eval_metric['infeasible'], dtype=np.float64)
            infeasible_ratio = float(np.sum(infeas_arr) / max(1, infeas_arr.size))
            print(f'* infeasible_ratio={infeasible_ratio}')
            dict_to_save['infeasible'].append(infeasible_ratio)
        else:
            dict_to_save['infeasible'].append(float("nan"))

        # miscoverage
        if 'miscoverage' in eval_metric:
            mis_arr = np.asarray(eval_metric['miscoverage'], dtype=np.float64)
            miscoverage_ratio = float(np.sum(mis_arr) / max(1, mis_arr.size))
            print(f'* asymptotic miscoverage={miscoverage_ratio:.4f}')
            dict_to_save['miscoverage'].append(miscoverage_ratio)
        else:
            dict_to_save['miscoverage'].append(float("nan"))

        # per-step arrays (logging only; NaN-safe via to_json_safe + allow_nan)
        ps_out = {
            "collisions": np.asarray(eval_metric.get("collisions", []), dtype=np.float64).tolist(),
            "infeasible": np.asarray(eval_metric.get("infeasible", []), dtype=np.float64).tolist(),
            "costs": np.asarray(eval_metric.get("costs", []), dtype=np.float64).tolist(),
        }
        for k, arr in (eval_metric.get("per_step", {}) or {}).items():
            ps_out[k] = np.asarray(arr, dtype=np.float64).tolist()
        dict_to_save["per_step"].append(ps_out)

        # timing (optional)
        t_ctrl = eval_metric.get("timing_ctrl_ms", None)
        t_loop = eval_metric.get("timing_loop_ms", None)
        dict_to_save["timing_ctrl_ms"].append(stats_ms(t_ctrl))
        dict_to_save["timing_loop_ms"].append(stats_ms(t_loop))

    # ---- final JSON-safe conversion (extra safety) ----
    dict_to_save = to_json_safe(dict_to_save)

    save_dir = args.out_dir or os.path.join(os.path.dirname(__file__), 'metric')
    os.makedirs(save_dir, exist_ok=True)

    # Honor --out-suffix so per-seed sweeps (sweep_2d_seeds.sh, the delta_evade sweep)
    # don't overwrite each other. Empty suffix reproduces the original filename.
    out_name = f'{args.dataset}_{args.controller}{args.out_suffix}.json'
    with open(os.path.join(save_dir, out_name), 'w') as f:
        json.dump(dict_to_save, f, ensure_ascii=False, indent=4)