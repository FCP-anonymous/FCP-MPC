#!/usr/bin/env python
"""Numbers, tables and figures of the hardware experiment of the paper.

Analyses the eight real-robot runs of the paper (soft FCP-MPC with the
field-wise online adaptation, MLP predictor).  The quoted hardware numbers of
the paper (mean control time, pedestrian encounters, path lengths, field
coverage) are macros of the ``numbers.tex`` this script writes.

Stages
------
  extract   one worker per run log: load ``data.pkl`` (+ ``experiment.txt``),
            replay the tracker (legacy vs tuned) and the deployed controller
            (SoftAFCPFunctionalCPMPC, same arguments as ``run_fcp_mpc``) on the
            logged state, and cache a compact per-run pickle.
  bags      AMCL statistics from the raw bags (needs a ROS1 Python with
            ``rosbag``).
  report    tables (``tables/*.tex``), macros (``numbers.tex``) and figures
            (``figures/*.pdf|jpg``) from the cached pickles + dashboard stills.

Inputs and outputs (environment variables)
------------------------------------------
  FCP_HW_LOGS    directory with one sub-directory per run (``data.pkl``,
                 ``experiment.txt``), the raw bags ``<bag>.bag`` and the
                 dashboard videos ``_dashboard/<bag>/``.  Required.
  FCP_HW_CACHE   the calibration cache the runs used
                 (default ``fcp/cp_cache/site_pedonly_mlp.pkl``).
  FCP_HW_OUT     output directory (default ``results/analysis``).
  The site maps are read from ``maps/`` next to ``fcp/``.

    python analysis/paper_numbers.py extract --cache-dir <dir>
    <ros1-python> analysis/paper_numbers.py bags --cache-dir <dir>
    python analysis/paper_numbers.py report --cache-dir <dir>

The run logs, bags, maps and calibration cache are not part of this release
(see ``README.md``).  The controller replay is open loop: it re-solves the
deployed controller from the logged pose / occupancy map / predictions and the
previously SENT command; it reproduces the logged plan bit-for-bit when the
sampler state matches (checked and reported as ``replay_match``).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import pickle
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                  # the hardware/ directory (holds fcp/, maps/)
NOV = os.environ.get('FCP_HW_LOGS', os.path.join(REPO, 'logs'))
PREV = os.environ.get('FCP_HW_PREV', '')      # optional: numbers.tex of an earlier batch
CACHE = os.environ.get('FCP_HW_CACHE', os.path.join(REPO, 'fcp', 'cp_cache', 'site_pedonly_mlp.pkl'))
OUT = os.environ.get('FCP_HW_OUT', os.path.join(REPO, 'results', 'analysis'))
DASH = os.path.join(NOV, '_dashboard')

RUNS = ['2026-11-14-21-02-25', '2026-11-14-21-04-46', '2026-11-14-21-08-33',
        '2026-11-14-21-10-42', '2026-11-14-21-12-29', '2026-11-14-21-14-47',
        '2026-11-14-21-17-02', '2026-11-14-21-19-06']
EXCLUDED = {}
BAG_OF_RUN = {'2026-11-14-21-02-25': '2026-11-14-21-01-26',
              '2026-11-14-21-04-46': '2026-11-14-21-04-06',
              '2026-11-14-21-08-33': '2026-11-14-21-07-42',
              '2026-11-14-21-10-42': '2026-11-14-21-10-02',
              '2026-11-14-21-12-29': '2026-11-14-21-11-43',
              '2026-11-14-21-14-47': '2026-11-14-21-14-09',
              '2026-11-14-21-17-02': '2026-11-14-21-16-24',
              '2026-11-14-21-19-06': '2026-11-14-21-18-20'}

DT = 0.2
HORIZON = 12
ROBOT_RAD = 0.4
OBST_RAD = 0.5
STATIC_MARGIN = 0.15                          # rect footprint default
DELTA = 0.05                                  # safety margin delta
COLL_RADIUS = ROBOT_RAD + OBST_RAD + 0.1      # run_fcp_mpc.py's "collision" test
PED_EXTENT = 1.2                              # tracker size gate (is_dynamic)
JACKAL_HALF = (0.254, 0.215)                  # footprint 0.508 x 0.430 m


def short(run):
    return run[11:]


# ════════════════════════════════════════════════════════════════════════
#  extract
# ════════════════════════════════════════════════════════════════════════

def _setup_repo():
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    import fcp.np_compat  # noqa: F401  (numpy-2 pickles under numpy 1)


def parse_experiment(run_dir):
    txt = open(os.path.join(run_dir, 'experiment.txt')).read()
    head = txt.split('Per-frame metadata')[0]
    cfg = {}
    for line in head.splitlines():
        if ':' in line and not line.startswith(' '):
            k, v = line.split(':', 1)
            cfg[k.strip()] = v.strip()
    return cfg


def load_prior(cfg):
    """Static map exactly as the robot loaded it (map_server yaml)."""
    from fcp.tools.static_map import load_static_map_any
    name = os.path.basename(cfg.get('Static map', ''))
    path = os.path.join(REPO, 'maps', name)
    sm = load_static_map_any(path)
    if sm is None:
        return None, name
    prob = np.asarray(sm['prob'], np.float32)
    thr = float(sm.get('occupied_threshold', 0.6))
    res = float(sm.get('resolution', 0.05))
    org = np.asarray(sm['origin'], float).reshape(2)
    ij = np.argwhere(prob > thr)
    world = ij.astype(np.float64) * res + org + res / 2.0
    return world, name


def prior_mask(prior_world, origin, n, res=0.1):
    m = np.zeros((n, n), bool)
    if prior_world is None:
        return m
    gi = np.floor((prior_world - origin) / res).astype(int)
    ok = np.all((gi >= 0) & (gi < n), axis=1)
    gi = gi[ok]
    m[gi[:, 0], gi[:, 1]] = True
    return m


class _LoggedMap:
    """Occupancy queries on a logged probability grid (LocalOccupancyMap API)."""

    def __init__(self, prob, origin, res, thr):
        from fcp.detection.local_map import LocalOccupancyMap
        prob = np.asarray(prob, np.float32)
        m = LocalOccupancyMap(resolution=res, map_size=prob.shape[0] * res,
                              occupied_threshold=thr)
        m.origin = np.asarray(origin, np.float64).copy()
        m._initialized = True
        m._get_occupancy_prob = lambda: prob
        self.m = m

    def __getattr__(self, name):
        return getattr(self.m, name)


def build_controller(cache, static_map_obj=None, goal=None, route=False):
    """SoftAFCPFunctionalCPMPC with run_fcp_mpc's arguments for these runs
    (--constraint soft, --afcp field, default w_safety, --ics-brake,
    --max-lin-acc 0.5 --max-ang-acc 1.5, --static-footprint rect, margin 0.15)."""
    from fcp.controllers.fcp_mpc_soft import SoftAFCPFunctionalCPMPC

    class Probe(SoftAFCPFunctionalCPMPC):
        """Same decisions as the deployed class; additionally records the
        candidate set, the split of the score into goal and penalty, and the
        quantities of the revised soft-deployment theorem (V_t^o, eta_t(w),
        the budget-rule weight w_t)."""

        def generate_paths_random(self, *a, **k):
            p, v = super().generate_paths_random(*a, **k)
            self._probe_raw = (p.copy(), v.copy())
            return p, v

        def score_paths(self, paths, vels, goal):
            base = self._goal_and_control_cost(paths, vels, goal).astype(np.float64)
            pen = np.zeros(paths.shape[0], np.float64)
            pen_u = np.zeros(paths.shape[0], np.float64)   # paper's L = D - U (no clip at 0)
            viol1 = np.zeros(paths.shape[0], np.float64)
            dlow0 = None
            preds = self._soft_predictions
            if preds:
                arr = np.asarray(list(preds.values()), np.float32)
                if arr.ndim == 3:
                    arr = arr.transpose(1, 0, 2)
                    T_use = min(paths.shape[1] - 1, arr.shape[0])
                    dlow0 = np.zeros((paths.shape[0], T_use), np.float32)
                    for t in range(T_use):
                        x_t = paths[:, t + 1, :]
                        dn = np.min(np.linalg.norm(x_t[:, None, :] - arr[t][None], axis=-1), axis=1)
                        U_t = self.evaluate_U_batch(x_t, t)
                        dl = np.maximum(dn - U_t, 0.0)
                        dlow0[:, t] = dl
                        vio = np.maximum(0.0, self._effective_r_safe(t) - dl)
                        pen_u += np.maximum(0.0, self._effective_r_safe(t) - (dn - U_t)) ** 2
                        if t == 0:
                            viol1 = vio.astype(np.float64)
                        pen += vio ** 2
            total = base + self.w_safety * pen
            best = int(np.argmin(total))
            nb = int(np.argmin(base))
            # revised Prop. (soft violation): V^o, z^o, L^min over the pool
            V0 = float(pen.min())
            tie = np.flatnonzero(pen <= V0 + 1e-9)
            zo = int(tie[np.argmin(base[tie])])
            gapL = float(base[zo] - base.min())
            eta2 = gapL / self.w_safety
            wb = {}
            for name, eb in (('delta', DELTA), ('margin', DELTA + self._probe_delta_d),
                             ('robs', OBST_RAD)):
                w_t = max(1e-6, gapL / eb ** 2)
                kb = int(np.argmin(base + w_t * pen))
                wb[name] = {'w': float(w_t), 'pen': float(pen[kb]), 'viol1': float(viol1[kb]),
                            'cmd': vels[kb, 0].astype(float).tolist(),
                            'same': bool(kb == best)}
            ku = int(np.argmin(base + self.w_safety * pen_u))
            sat = float(np.mean(pen >= pen.max() - 1e-6)) if pen.max() > 0 else 0.0
            self._probe_score = {
                'unclip': {'cmd': vels[ku, 0].astype(float).tolist(), 'same': bool(ku == best),
                           'same_nopen': bool(ku == nb),
                           'spread': float(self.w_safety * (pen_u.max() - pen_u.min()))},
                'sat_frac': sat, 'pen_rel_spread': float((pen.max() - pen.min()) / max(pen.max(), 1e-9)),
                'n': int(paths.shape[0]), 'has_pred': bool(preds),
                'pen_best': float(pen[best]), 'pen_min': V0,
                'pen_max': float(pen.max()), 'pen_pos_frac': float(np.mean(pen > 0)),
                'wpen_spread': float(self.w_safety * (pen.max() - pen.min())),
                'base_spread': float(base.max() - base.min()),
                'argmin_changed': bool(best != nb),
                'cmd_nopen': vels[nb, 0].astype(float).tolist(),
                'cmd_pen': vels[best, 0].astype(float).tolist(),
                'dlow_zero_frac_best': (None if dlow0 is None else float(np.mean(dlow0[best] <= 0))),
                'dlow_zero_all_frac': (None if dlow0 is None else float(np.mean(np.all(dlow0 <= 0, axis=1)))),
                'V0': V0, 'gapL': gapL, 'eta2': float(eta2), 'viol1_best': float(viol1[best]),
                'viol1_min': float(viol1.min()), 'pen_nopen': float(pen[nb]),
                'viol1_nopen': float(viol1[nb]), 'wb': wb,
            }
            return best, float(total[best])

    params = sorted(cache['cp_params'], key=lambda p: int(p.t_idx))[:HORIZON]
    H, W = int(cache['grid_H']), int(cache['grid_W'])
    box = float(cache['grid_box'])
    delta_d = 0.5 * np.sqrt(2.0) * box / max(1, max(H, W) - 1)
    ctl = Probe(cp_params=copy.deepcopy(params), box=box,
                world_center=np.asarray(cache['world_center'], float),
                n_steps=HORIZON, dt=DT, n_skip=4, robot_rad=ROBOT_RAD,
                static_margin=STATIC_MARGIN, static_footprint='rect', obstacle_rad=OBST_RAD,
                safety_margin=DELTA + delta_d, min_linear_x=-0.7, max_linear_x=0.7,
                min_angular_z=-0.7, max_angular_z=0.7, n_paths=1200, seed=0,
                grid_H=H, grid_W=W, CP=True, max_linear_acc=0.5,
                max_angular_acc=1.5, ics_brake=True, w_safety=None, afcp_alpha=0.1)
    ctl._probe_delta_d = float(delta_d)
    if route and static_map_obj is not None:
        from fcp.planning.route_field import RouteField
        rf = RouteField(static_map_obj, np.asarray(goal, float), inflate_radius=ROBOT_RAD + 0.05)
        ctl.route_field = rf if rf.reached else None
        ctl._probe_route = bool(rf.reached)
    return ctl, delta_d


def _static_hits(ctl, paths, vels, yaw, lmap):
    """Number of raw candidates surviving the ICS guard + the static filter
    (rect footprint) on a given map."""
    p2, v2, _tails, n_ics = ctl._apply_ics_brake(paths, vels, [], lmap, yaw)
    if p2 is None or len(p2) == 0:
        return int(n_ics), 0, 0
    st = ctl.map_static_mask(lmap, p2[:, 1:, :], ctl.path_yaws(p2, v2))
    return int(n_ics), int(st.sum()), int((~st).sum())


def extract_run(run, cache_dir, replay=True):
    _setup_repo()
    from fcp.tools._ros_pickle import load_log
    from fcp.tracking.tracker import Tracker

    run_dir = os.path.join(NOV, run)
    out_path = os.path.join(cache_dir, run + '.pkl')
    cfg = parse_experiment(run_dir)
    d = load_log(os.path.join(run_dir, 'data.pkl'))
    n = len(d['timestamp'])
    prior_world, prior_name = load_prior(cfg)

    R = {'run': run, 'cfg': cfg, 'n': n, 'prior_name': prior_name}
    R['t'] = np.array([float(x) for x in d['timestamp']])
    R['x'] = np.array(d['pos_x'], float)
    R['y'] = np.array(d['pos_y'], float)
    R['yaw'] = np.array(d['orient_z'], float)
    R['v'] = np.array(d['cmd_linear_x'], float)
    R['w'] = np.array(d['cmd_angular_z'], float)
    R['goal'] = np.array([np.asarray(g, float) for g in d['goal']])
    R['feasible'] = np.array([bool(i['feasible']) for i in d['info']])
    R['counts'] = [dict(i.get('counts') or {}) for i in d['info']]
    R['final_path'] = [None if i.get('final_path') is None else np.asarray(i['final_path'], np.float32)
                       for i in d['info']]
    R['timing'] = [dict(t) for t in d['timing']]
    R['n_obs'] = np.array(d['n_obs'])
    R['predict'] = [{k: np.asarray(v, np.float32) for k, v in p.items()} for p in d['predict']]

    tracks = []
    for tr in d['track']:
        fr = {}
        for k, traj in tr['trajectories'].items():
            traj = np.asarray(traj)
            if traj.ndim == 2 and len(traj):
                fr[k] = (traj[-1, :2].astype(float), tr['object_types'].get(k, 'static'))
        tracks.append(fr)
    R['tracks'] = tracks

    dets = []
    rob = np.stack([R['x'], R['y']], 1)
    m_lidar = np.full(n, np.nan)
    m_lidar_front = np.full(n, np.nan)
    m_lidar_raw = np.full(n, np.nan)
    lid_sub = {}
    for i in range(n):
        lst = []
        for det in d['detect'][i]:
            cl = np.asarray(det.cluster) if det.cluster is not None else np.zeros((0, 2))
            cl = cl.reshape(-1, 2) if cl.size else np.zeros((0, 2))
            ext = max(det.box.w, det.box.h) if det.box is not None else np.nan
            dmin = float(np.min(np.linalg.norm(cl - rob[i], axis=1))) if len(cl) else np.nan
            # nearest cluster point to the footprint rectangle
            dfp = np.nan
            if len(cl):
                rel = cl - rob[i]
                c, s = math.cos(R['yaw'][i]), math.sin(R['yaw'][i])
                bx = rel[:, 0] * c + rel[:, 1] * s
                by = -rel[:, 0] * s + rel[:, 1] * c
                dfp = float(np.min(np.hypot(np.maximum(np.abs(bx) - JACKAL_HALF[0], 0),
                                            np.maximum(np.abs(by) - JACKAL_HALF[1], 0))))
            lst.append({'pos': np.asarray(det.position, float)[:2], 'ext': float(ext),
                        'label': det.label, 'src': getattr(det, 'range_source', None),
                        'dmin_pts': dmin, 'dfp_pts': dfp, 'npts': int(len(cl))})
        dets.append(lst)
        lp = np.asarray(d['lidar_points'][i])
        if lp.size:
            rel = lp[:, :2] - rob[i]
            dd = np.linalg.norm(rel, axis=1)
            m_lidar[i] = float(np.sort(dd)[min(2, len(dd) - 1)])
            c, s = math.cos(R['yaw'][i]), math.sin(R['yaw'][i])
            bx = rel[:, 0] * c + rel[:, 1] * s
            by = -rel[:, 0] * s + rel[:, 1] * c
            ex = np.maximum(np.abs(bx) - JACKAL_HALF[0], 0)
            ey = np.maximum(np.abs(by) - JACKAL_HALF[1], 0)
            m_lidar_front[i] = float(np.sort(np.hypot(ex, ey))[min(2, len(ex) - 1)])
            m_lidar_raw[i] = float(np.min(np.hypot(ex, ey)))
            if i % 5 == 0:
                lid_sub[i] = lp[:, :2].astype(np.float32)
    R['dets'] = dets
    R['lidar_min_centre'] = m_lidar
    R['lidar_min_footprint'] = m_lidar_front
    R['lidar_min_footprint_raw'] = m_lidar_raw
    R['lidar_sub'] = lid_sub

    occ = []
    for o in d['occupancy_map']:
        occ.append({'prob': (np.asarray(o['prob']) * 255).round().astype(np.uint8),
                    'origin': np.asarray(o['origin'], float),
                    'res': float(o['resolution']), 'thr': float(o['occupied_threshold'])})
    R['occ'] = occ

    leg, tun = Tracker(), Tracker(dt=DT, meas_std=0.15, accel_std=1.0)
    agree_leg = agree_tun = tot = 0
    for i in range(n):
        _, ty_l = leg(copy.deepcopy(d['detect'][i]))
        _, ty_t = tun(copy.deepcopy(d['detect'][i]))
        ty_log = d['track'][i]['object_types']
        for k, v in ty_log.items():
            tot += 1
            agree_leg += int(ty_l.get(k) == v)
            agree_tun += int(ty_t.get(k) == v)
    R['tracker_replay'] = {'labels': tot, 'agree_legacy': agree_leg, 'agree_tuned': agree_tun}
    R['yolo_ms'] = np.array([np.nan if t.get('yolo_ms') is None else float(t['yolo_ms']) for t in d['timing']])
    R['yolo_age'] = np.array([np.nan if t.get('yolo_age') is None else float(t['yolo_age']) for t in d['timing']])
    del d

    if replay:
        from fcp.tools.static_map import load_static_map_any
        sm = load_static_map_any(os.path.join(REPO, 'maps', prior_name))
        best = None
        for route in (False, True):
            rep = replay_controller(R, prior_world, sm, route)
            m = float(np.mean(rep['match']))
            print(run, 'route' if route else 'euclid', 'match %.3f' % m, flush=True)
            if best is None or m > best[0]:
                best = (m, route, rep)
            R['replay_match_route' if route else 'replay_match_euclid'] = m
        R['route_inferred'] = bool(best[1])
        R['replay'] = best[2]

    with open(out_path, 'wb') as f:
        pickle.dump(R, f, protocol=4)
    return run


def replay_controller(R, prior_world, static_map_obj=None, route=False):
    with open(CACHE, 'rb') as f:
        cache = pickle.load(f)
    ctl, delta_d = build_controller(cache, static_map_obj, R['goal'][0], route)
    n = R['n']
    out = defaultdict(list)
    for i in range(n):
        o = R['occ'][i]
        prob = o['prob'].astype(np.float32) / 255.0
        lmap = _LoggedMap(prob, o['origin'], o['res'], o['thr'])
        if i > 0:
            ctl.set_last_command(R['v'][i - 1], R['w'][i - 1])
        obs = {}
        for k, (p, ty) in R['tracks'][i].items():
            if ty == 'dynamic':
                obs[k] = p[None, :]
        ctl._probe_score = None
        act, info = ctl(pos_x=R['x'][i], pos_y=R['y'][i], orientation_z=R['yaw'][i],
                        boxes=[], predictions=R['predict'][i], goal=R['goal'][i],
                        observations=obs, local_map=lmap)
        fp_log = R['final_path'][i]
        fp = info.get('final_path')
        out['feasible'].append(bool(info['feasible']))
        out['match'].append(bool(fp is not None and fp_log is not None and
                                 np.allclose(fp, fp_log, atol=1e-4)) or
                            (fp is None and fp_log is None))
        out['c'].append(np.array([ctl._afcp.values[j] for j in range(HORIZON)]))
        out['score'].append(ctl._probe_score)
        out['counts'].append(info['counts'])
        xr = np.array([[R['x'][i], R['y'][i]]], np.float32)
        out['U_robot'].append(np.array([float(ctl.evaluate_U_batch(xr, t)[0]) for t in range(HORIZON)]))
        path = fp_log if fp_log is not None else fp
        if path is not None:
            out['U_path'].append(np.array([float(ctl.evaluate_U_batch(path[t + 1][None], t)[0])
                                           for t in range(HORIZON)]))
        else:
            out['U_path'].append(np.full(HORIZON, np.nan))
        preds = R['predict'][i]
        if preds and path is not None:
            arr = np.asarray(list(preds.values()), np.float32).transpose(1, 0, 2)
            dn = np.array([np.min(np.linalg.norm(arr[t] - path[t + 1], axis=1)) for t in range(HORIZON)])
            Up = out['U_path'][-1]
            reff = np.array([ctl._effective_r_safe(t) for t in range(HORIZON)])
            out['plan_dnom'].append(dn)
            out['plan_dlow'].append(np.maximum(dn - Up, 0))
            out['plan_reff'].append(reff)
        else:
            out['plan_dnom'].append(None)
            out['plan_dlow'].append(None)
            out['plan_reff'].append(None)

        diag = None
        if not info['feasible'] and getattr(ctl, '_probe_raw', None) is not None:
            paths, vels = ctl._probe_raw
            pm = prior_mask(prior_world, o['origin'], prob.shape[0], o['res'])
            occm = prob > o['thr']
            fi, _ = lmap.footprint_cells(R['x'][i], R['y'][i], R['yaw'][i],
                                         ctl.footprint_half_extents, ctl.static_margin)
            bi, _ = lmap.footprint_cells(R['x'][i], R['y'][i], R['yaw'][i],
                                         ctl.footprint_half_extents, 0.0)
            res_ = {}
            for name, pr in [('full', prob), ('prior_only', np.where(pm, prob, 0.0)),
                             ('online_only', np.where(pm, 0.0, prob))]:
                lm = _LoggedMap(pr.astype(np.float32), o['origin'], o['res'], o['thr'])
                ics, st, free = _static_hits(ctl, paths, vels, R['yaw'][i], lm)
                res_[name] = {'ics': ics, 'static': st, 'free': free}
            ij = np.argwhere(occm)
            xy = ij * o['res'] + o['origin'] + o['res'] / 2
            near = np.linalg.norm(xy - [R['x'][i], R['y'][i]], axis=1) < 1.0
            diag = {'start_blocked': bool(fi.size > 0), 'body_overlap': bool(bi.size > 0),
                    'maps': res_,
                    'near_prior': int(np.sum(near & pm[ij[:, 0], ij[:, 1]])),
                    'near_online': int(np.sum(near & ~pm[ij[:, 0], ij[:, 1]]))}
        out['diag'].append(diag)
    out = dict(out)
    out['afcp_history'] = [(r.frame, r.t_idx, r.err, r.value_used, r.worst_gap)
                           for r in ctl._afcp.history]
    out['delta_d'] = delta_d
    out['r_eff'] = np.array([ctl._effective_r_safe(t) for t in range(HORIZON)])
    out['w_safety'] = ctl.w_safety
    return out


# ════════════════════════════════════════════════════════════════════════
#  bags (ROS1 env)
# ════════════════════════════════════════════════════════════════════════

def bag_stats(cache_dir):
    import rosbag
    res = {}
    for run, bag in BAG_OF_RUN.items():
        if bag is None:
            continue
        path = os.path.join(NOV, bag + '.bag')
        amcl, odom = [], []
        b = rosbag.Bag(path)
        info = b.get_type_and_topic_info().topics
        for topic, msg, t in b.read_messages(topics=['/amcl_pose', '/odometry/filtered']):
            st = msg.header.stamp.to_sec()
            p = msg.pose.pose
            yaw = 2 * math.atan2(p.orientation.z, p.orientation.w)
            if topic == '/amcl_pose':
                cov = np.array(msg.pose.covariance).reshape(6, 6)
                amcl.append((st, p.position.x, p.position.y, yaw, cov[0, 0], cov[1, 1], cov[5, 5]))
            else:
                odom.append((st, p.position.x, p.position.y, yaw))
        b.close()
        res[run] = {'bag': bag, 'amcl': np.array(amcl), 'odom': np.array(odom),
                    'topics': {k: (v.msg_type, v.message_count) for k, v in info.items()}}
        print(bag, len(amcl), len(odom), flush=True)
    with open(os.path.join(cache_dir, '_bags.pkl'), 'wb') as f:
        pickle.dump(res, f, protocol=2)


# ════════════════════════════════════════════════════════════════════════
#  report
# ════════════════════════════════════════════════════════════════════════

def registration(runs, tol=0.15):
    """Per sampled frame: share of live lidar points (band 0.14-2.44 m) within
    ``tol`` of a prior-occupied cell at the logged (AMCL) pose, and after the
    best rigid correction (shift +-1.0 m / 0.05 m, rotation +-3 deg / 1 deg
    about the robot).  Points on people/clutter are never inliers, so only
    the gain and the correction size are meaningful."""
    from scipy.ndimage import distance_transform_edt
    sm = load_map_image()
    prob = np.asarray(sm['prob'], float)
    occ = prob > float(sm.get('occupied_threshold', 0.5))
    res = float(sm['resolution']); org = np.asarray(sm['origin'], float)
    dt = distance_transform_edt(~occ, sampling=res)
    inl = dt < tol
    inl[0, :] = inl[-1, :] = False      # clipped out-of-map points never count
    inl[:, 0] = inl[:, -1] = False
    inl_flat = inl.ravel()
    Wd = inl.shape[1]

    def score(Q):
        g = np.floor((Q - org) / res).astype(np.int64)
        gx = np.clip(g[..., 0], 0, inl.shape[0] - 1)
        gy = np.clip(g[..., 1], 0, Wd - 1)
        return np.mean(np.take(inl_flat, gx * Wd + gy), axis=-1)

    def search(P_, gx_, gy_):
        QQ = P_[None, None] + np.stack(np.meshgrid(gx_, gy_, indexing='ij'), -1)[:, :, None, :]
        S_ = score(QQ)
        k = np.unravel_index(np.argmax(S_), S_.shape)
        return float(S_[k]), gx_[k[0]], gy_[k[1]]

    coarse = np.arange(-1.0, 1.0001, 0.1)
    fine = np.arange(-0.075, 0.0751, 0.025)
    out = {}
    for r in RUNS:
        R = runs[r]
        in0s, in1s, shifts, rots, sxs, sys_ = [], [], [], [], [], []
        for i, P in sorted(R['lidar_sub'].items()):
            if i % 10:
                continue
            P = np.asarray(P, float)
            c = np.array([R['x'][i], R['y'][i]])
            P = P[np.linalg.norm(P - c, axis=1) < 10.0]
            if len(P) < 200:
                continue
            P = P[::max(1, len(P) // 800)]
            in0 = float(score(P))
            best = (in0, 0.0, 0.0, 0.0)
            for a in np.deg2rad(np.arange(-3, 3.01, 1.0)):
                ca, sa = math.cos(a), math.sin(a)
                Q = (P - c) @ np.array([[ca, sa], [-sa, ca]]) + c
                _, bx, by = search(Q, coarse, coarse)
                sc_, bx, by = search(Q, bx + fine, by + fine)
                if sc_ > best[0] + 1e-9:
                    best = (sc_, bx, by, math.degrees(a))
            in0s.append(in0); in1s.append(best[0])
            sxs.append(abs(best[1])); sys_.append(abs(best[2]))
            shifts.append(math.hypot(best[1], best[2])); rots.append(abs(best[3]))
        out[r] = {'n': len(in0s), 'in0': float(np.median(in0s)), 'in1': float(np.median(in1s)),
                  'shift_med': float(np.median(shifts)), 'shift_p90': float(np.percentile(shifts, 90)),
                  'rot_med': float(np.median(rots)), 'shifts': np.array(shifts),
                  'sx': np.array(sxs), 'sy': np.array(sys_),
                  'in0s': np.array(in0s), 'in1s': np.array(in1s)}
    return out


def load_cached(cache_dir, run):
    with open(os.path.join(cache_dir, run + '.pkl'), 'rb') as f:
        return pickle.load(f)


def angdiff(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ped_tracks(R, near=3.0):
    """Per track id: positions over time, ever-dynamic, person-labelled
    (a 'person' detection within 0.5 m on some frame), min distance."""
    T = defaultdict(lambda: {'f': [], 'p': [], 'dyn': [], 'person': False})
    for i, fr in enumerate(R['tracks']):
        pers = [dt['pos'] for dt in R['dets'][i] if dt['label'] == 'person']
        for k, (p, ty) in fr.items():
            T[k]['f'].append(i)
            T[k]['p'].append(p)
            T[k]['dyn'].append(ty == 'dynamic')
            if pers and min(np.linalg.norm(np.array(pers) - p, axis=1)) < 0.5:
                T[k]['person'] = True
    rob = np.stack([R['x'], R['y']], 1)
    out = {}
    for k, v in T.items():
        f = np.array(v['f'])
        p = np.array(v['p'])
        dist = np.linalg.norm(p - rob[f], axis=1)
        disp = np.linalg.norm(p[-1] - p[0]) if len(p) > 1 else 0.0
        out[k] = {'f': f, 'p': p, 'dyn': np.array(v['dyn']), 'person': v['person'],
                  'dmin': float(dist.min()), 'disp': float(disp), 'dist': dist}
    return out


def frame_metrics(R):
    n = R['n']
    rob = np.stack([R['x'], R['y']], 1)
    d_dyn = np.full(n, np.inf)
    d_person = np.full(n, np.inf)
    d_pedclu = np.full(n, np.inf)
    d_pedclu_pts = np.full(n, np.inf)
    d_pedclu_fp = np.full(n, np.inf)
    for i in range(n):
        for k, (p, ty) in R['tracks'][i].items():
            if ty == 'dynamic':
                d_dyn[i] = min(d_dyn[i], np.linalg.norm(p - rob[i]))
        for dt in R['dets'][i]:
            dc = np.linalg.norm(dt['pos'] - rob[i])
            if dt['label'] == 'person':
                d_person[i] = min(d_person[i], dc)
            if dt['ext'] <= PED_EXTENT:
                d_pedclu[i] = min(d_pedclu[i], dc)
                if not np.isnan(dt['dmin_pts']):
                    d_pedclu_pts[i] = min(d_pedclu_pts[i], dt['dmin_pts'])
                    d_pedclu_fp[i] = min(d_pedclu_fp[i], dt['dfp_pts'])
    return {'d_dyn': d_dyn, 'd_person': d_person, 'd_pedclu': d_pedclu,
            'd_pedclu_pts': d_pedclu_pts, 'd_pedclu_fp': d_pedclu_fp}


def run_summary(R):
    n = R['n']
    t = R['t'] - R['t'][0]
    xy = np.stack([R['x'], R['y']], 1)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    feas = R['feasible']
    esc = (~feas) & ((np.abs(R['v']) > 1e-6) | (np.abs(R['w']) > 1e-6))
    goal = R['goal'][-1]
    fm = frame_metrics(R)
    coll = fm['d_dyn'] <= COLL_RADIUS
    tim = R['timing']
    tot = np.array([x['total'] for x in tim])
    return {
        'n': n, 'dur': float(t[-1] + DT), 'path': float(step.sum()),
        'dgoal': float(np.linalg.norm(xy[-1] - goal)),
        'dgoal_start': float(np.linalg.norm(xy[0] - goal)),
        # the runner exits before logging the frame that enters the 0.3 m box,
        # so the last logged frame is one control step (<= 0.14 m) short
        'reached': bool(np.linalg.norm(xy[-1] - goal) < 0.6),
        'vmean': float(step.sum() / (t[-1] + DT)),
        'vcmd_mean': float(np.mean(np.abs(R['v']))),
        'feas': int(feas.sum()), 'infeas': int((~feas).sum()), 'esc': int(esc.sum()),
        'stop': int(((~feas) & ~esc).sum()),
        'coll_frames': int(coll.sum()),
        'coll_rate_recomputed': float(sum(
            sum(1 for k, (p, ty) in R['tracks'][i].items() if ty == 'dynamic' and np.linalg.norm(p - xy[i]) <= COLL_RADIUS)
            for i in range(n)) / n),
        'min_d_dyn': float(fm['d_dyn'].min()),
        'min_d_person': float(fm['d_person'].min()),
        'min_d_pedclu': float(fm['d_pedclu'].min()),
        'min_d_pedclu_pts': float(fm['d_pedclu_pts'].min()),
        'min_d_pedclu_fp': float(fm['d_pedclu_fp'].min()),
        'min_lidar_fp_raw': float(np.nanmin(R['lidar_min_footprint_raw'])),
        'min_lidar_fp': float(np.nanmin(R['lidar_min_footprint'])),
        'min_lidar_c': float(np.nanmin(R['lidar_min_centre'])),
        'frames_pred': int(sum(1 for p in R['predict'] if p)),
        't_tot_mean': float(tot.mean() * 1e3), 't_tot_p95': float(np.percentile(tot, 95) * 1e3),
        't_tot_max': float(tot.max() * 1e3), 'over_budget': int(np.sum(tot > 0.2)),
        'fm': fm,
    }


def soft_theorem(runs, S, num, tabdir):
    """Quantities of the revised soft-deployment analysis (Prop. soft violation,
    Thm. soft safety, Cor. budgeted incursion) on the executed plans.

    Per step t: V_t^o (least total violation over the static-safe candidate
    pool), eta_t(w)^2 = (L(z^o) - L^min)/w, s_t = sqrt(V^o + eta^2), the
    planned step-1 violation v_t of the executed plan, and the tracker-measured
    distance d_{t+1} to the nearest dynamic track one step later."""
    r_c = ROBOT_RAD + OBST_RAD
    rows, P = [], defaultdict(list)
    for r in RUNS:
        R = runs[r]
        fm = S[r]['fm']
        sc = R['replay']['score']
        n = R['n']
        v = np.zeros(n); s = np.zeros(n); V0 = np.zeros(n); hp = np.zeros(n, bool)
        eta = np.zeros(n); okb = np.ones(n, bool); wt = np.full(n, np.nan)
        diff = np.zeros(n, bool); vb = np.zeros(n)
        for t in range(n):
            x = sc[t]
            if not x or not x['has_pred']:
                continue
            hp[t] = True
            v[t] = x['viol1_best']; V0[t] = x['V0']; eta[t] = math.sqrt(max(x['eta2'], 0.0))
            s[t] = math.sqrt(x['V0'] + max(x['eta2'], 0.0))
            okb[t] = x['pen_best'] <= x['V0'] + x['eta2'] + 1e-6
            wt[t] = x['wb']['delta']['w']; diff[t] = not x['wb']['delta']['same']
            vb[t] = x['wb']['delta']['viol1']
        d1 = np.r_[fm['d_dyn'][1:], np.inf]
        m = np.arange(n) < n - 1
        ex = []
        for t in range(n - 1):
            fp = R['final_path'][t]
            if fp is not None:
                ex.append(float(np.hypot(R['x'][t + 1] - fp[1, 0], R['y'][t + 1] - fp[1, 1])))
        q = {'n': int(m.sum()), 'hp': int(hp[m].sum()),
             'hardfeas': int((hp & (V0 <= 1e-9))[m].sum()),
             'rho0': int((v > 1e-9)[m].sum()), 'vgt': int((v > DELTA)[m].sum()),
             'sgt': int((s > DELTA)[m].sum()),
             'coll_margin': int((d1 < r_c + DELTA)[m].sum()), 'coll': int((d1 < r_c)[m].sum()),
             'cert_fail': int((d1 < r_c + DELTA - v - 1e-9)[m].sum()),
             'prop_viol': int((~okb).sum())}
        for k, val in q.items():
            P[k].append(val)
        P['eta'].extend(eta[hp & (V0 <= 1e-9)].tolist())
        P['wt'].extend(wt[hp].tolist()); P['diff'].extend(diff[hp].tolist())
        P['v'].extend(v[hp].tolist()); P['vb'].extend(vb[hp].tolist()); P['ex'].extend(ex)
        P['V0pos'].extend(np.sqrt(V0[hp & (V0 > 1e-9)]).tolist())
        N = max(1, q['n'])
        rows.append('%s & %d & %d & %.0f & %.1f & %.1f & %.1f & %.1f & %.1f & %.2f \\\\' % (
            short(r), q['n'], q['hp'], 100.0 * q['hardfeas'] / max(1, q['hp']),
            100.0 * q['rho0'] / N, 100.0 * q['sgt'] / N, 100.0 * q['coll_margin'] / N,
            100.0 * q['coll'] / N, 100.0 * q['cert_fail'] / N, 0.1 + q['rho0'] / N))
    N = sum(P['n'])
    tot = {k: sum(P[k]) for k in ('n', 'hp', 'hardfeas', 'rho0', 'vgt', 'sgt', 'coll_margin', 'coll', 'cert_fail', 'prop_viol')}
    rows.append('\\midrule all & %d & %d & %.0f & %.1f & %.1f & %.1f & %.1f & %.1f & %.2f \\\\' % (
        tot['n'], tot['hp'], 100.0 * tot['hardfeas'] / max(1, tot['hp']), 100.0 * tot['rho0'] / N,
        100.0 * tot['sgt'] / N, 100.0 * tot['coll_margin'] / N, 100.0 * tot['coll'] / N,
        100.0 * tot['cert_fail'] / N, 0.1 + tot['rho0'] / N))
    with open(os.path.join(tabdir, 'softbound.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')
    num('thN', tot['n'], '{:d}'); num('thPred', tot['hp'], '{:d}')
    num('thHardFeas', 100.0 * tot['hardfeas'] / max(1, tot['hp']), '{:.0f}')
    num('thHardInfeas', 100.0 - 100.0 * tot['hardfeas'] / max(1, tot['hp']), '{:.0f}')
    num('thHardInfeasAll', 100.0 * (tot['hp'] - tot['hardfeas']) / N, '{:.0f}')
    num('thRhoZero', 100.0 * tot['rho0'] / N, '{:.1f}')
    num('thVgtDelta', 100.0 * tot['vgt'] / N, '{:.1f}')
    num('thSgtDelta', 100.0 * tot['sgt'] / N, '{:.1f}')
    num('thCollMargin', 100.0 * tot['coll_margin'] / N, '{:.1f}')
    num('thColl', 100.0 * tot['coll'] / N, '{:.1f}')
    num('thNcoll', tot['coll'], '{:d}'); num('thNcollMargin', tot['coll_margin'], '{:d}')
    num('thCertFail', 100.0 * tot['cert_fail'] / N, '{:.1f}'); num('thNcertFail', tot['cert_fail'], '{:d}')
    num('thBound', 100.0 * (0.1 + tot['rho0'] / N), '{:.1f}')
    num('thBoundS', 100.0 * (0.1 + tot['sgt'] / N), '{:.1f}')
    num('thPropViol', tot['prop_viol'], '{:d}')
    num('thLowerS', 90.0 - 100.0 * tot['sgt'] / N, '{:.1f}')
    num('thLowerV', 90.0 - 100.0 * tot['rho0'] / N, '{:.1f}')
    num('thFree', 100.0 - 100.0 * tot['coll'] / N, '{:.1f}')
    num('thFreeMargin', 100.0 - 100.0 * tot['coll_margin'] / N, '{:.1f}')
    e = np.array(P['eta'])
    num('thEtaMed', float(np.median(e)) if len(e) else 0.0)
    num('thEtaPninety', float(np.percentile(e, 90)) if len(e) else 0.0)
    num('thEtaGtDelta', 100.0 * np.mean(e > DELTA) if len(e) else 0.0, '{:.0f}')
    w = np.array(P['wt'])
    num('thWtMed', float(np.median(w)), '{:.0f}'); num('thWtPninety', float(np.percentile(w, 90)), '{:.0f}')
    num('thWtGtHundred', 100.0 * np.mean(w > 100.0), '{:.0f}')
    num('thWtDiff', 100.0 * np.mean(P['diff']), '{:.0f}')
    vv, vb_ = np.array(P['v']), np.array(P['vb'])
    num('thVposDeployed', 100.0 * np.mean(vv > 1e-9), '{:.0f}')
    num('thVposBudget', 100.0 * np.mean(vb_ > 1e-9), '{:.0f}')
    num('thVmeanDeployed', float(vv.mean())); num('thVmeanBudget', float(vb_.mean()))
    ex = np.array(P['ex'])
    num('execErrMed', float(np.median(ex)), '{:.3f}'); num('execErrPninetyfive', float(np.percentile(ex, 95)), '{:.3f}')
    num('execErrMax', float(ex.max()))
    num('thSqrtVoMed', float(np.median(P['V0pos'])) if P['V0pos'] else 0.0)


def field_analysis(runs, num, tabdir, cache_dir):
    """Residual fields S_{t+i|t} = D_pred - D_true of the deployment, on the
    cache's full 128x128 grid in the fixed map frame (same construction as the
    AFCP feedback, which uses a 1024-anchor subset).  Against the offline cache:
    field coverage at c=1, required multiplier, variance captured by the cached
    FPCA basis, and a translation-homogeneity test of the per-cell
    residual law."""
    from fcp.cp.functional_cp import envelope_width
    with open(CACHE, 'rb') as f:
        cache = pickle.load(f)
    params = sorted(cache['cp_params'], key=lambda p: int(p.t_idx))[:HORIZON]
    H, W = int(cache['grid_H']), int(cache['grid_W'])
    box = float(cache['grid_box'])
    wc = np.asarray(cache['world_center'], float)
    xs = np.linspace(-box / 2, box / 2, W, dtype=np.float32) + np.float32(wc[0])
    ys = np.linspace(-box / 2, box / 2, H, dtype=np.float32) + np.float32(wc[1])
    Xg, Yg = np.meshgrid(xs, ys)
    gx, gy = Xg.ravel(), Yg.ravel()

    def field(pts):
        d2 = np.full(gx.shape, np.inf, np.float32)
        for px, py in pts:
            np.minimum(d2, (gx - px) ** 2 + (gy - py) ** 2, out=d2)
        return np.sqrt(d2)

    rng = np.random.default_rng(0)
    out = {'grid': (xs, ys), 'per_i': {}}
    hist = [h for r in RUNS for h in runs[r]['replay']['afcp_history']]
    hh = np.array([(h[1], h[2]) for h in hist])
    rows = []
    for i in range(HORIZON):
        Ss, churn, npred = [], [], []
        for r in RUNS:
            R = runs[r]
            for t in range(R['n'] - i - 1):
                pr = R['predict'][t]
                if not pr:
                    continue
                act = {k: p for k, (p, ty) in R['tracks'][t + i + 1].items() if ty == 'dynamic'}
                if not act:
                    continue
                pp = [np.asarray(v)[i, :2] for v in pr.values() if len(v) > i]
                Ss.append(field(pp) - field(list(act.values())))
                churn.append(set(pr.keys()) != set(act.keys()))
                npred.append(len(pp))
        Sm = np.asarray(Ss, np.float32)
        churn = np.array(churn)
        p = params[i]
        mean = np.asarray(p.mean, np.float32).reshape(-1)
        Wd = envelope_width(p)
        U = mean + Wd
        cov = np.all(Sm <= U[None] + 1e-6, axis=1)
        pt = float(np.mean(Sm <= U[None] + 1e-6))
        a_req = np.max((Sm - mean[None]) / np.maximum(Wd[None], 1e-6), axis=1)
        Sc = Sm - Sm.mean(0, keepdims=True)
        tot = float(np.sum(Sc ** 2))
        Q, _ = np.linalg.qr(np.asarray(p.phi_basis, np.float64).T)
        pe = Q.shape[1]
        cap_cache = float(np.sum((Sc.astype(np.float64) @ Q) ** 2)) / tot
        sv = np.linalg.svd(Sc.astype(np.float64), compute_uv=False)
        cap_own = float(np.sum(sv[:pe] ** 2)) / tot
        # variance captured about the cache's own mean field (as the envelope uses it)
        Sc2 = Sm - mean[None]
        cap_cache_m = float(np.sum((Sc2.astype(np.float64) @ Q) ** 2)) / float(np.sum(Sc2 ** 2))
        g = hh[hh[:, 0] == i, 1] if len(hh) else np.array([])
        out['per_i'][i] = {'n': len(Sm), 'cov': float(cov.mean()), 'pt': pt,
                           'a_med': float(np.median(a_req)), 'a_p90': float(np.percentile(a_req, 90)),
                           'cap_cache': cap_cache, 'cap_own': cap_own, 'cap_ratio': cap_cache / cap_own,
                           'cap_cache_m': cap_cache_m,
                           'cov_same': float(cov[~churn].mean()) if (~churn).any() else float('nan'),
                           'cov_churn': float(cov[churn].mean()) if churn.any() else float('nan'),
                           'n_churn': int(churn.sum()), 'afcp_cov': float(1 - g.mean()) if len(g) else float('nan'),
                           'a_req': a_req, 'p': pe}
        if i in (0, 5):
            Sall = Sm
            Sm = Sm[~churn]          # same track set: the residual the cache models
            q90 = np.quantile(Sm, 0.9, axis=0)
            sd = Sm.std(0)
            sup = Sm.max(1)
            kappa = float(np.quantile(sup, 0.9))
            band_cov = float(np.mean(np.all(Sm <= q90[None] + 1e-6, axis=1)))
            spread = float(np.percentile(q90, 95) - np.percentile(q90, 5))
            sd_cv = float(sd.std() / sd.mean())
            null_s, null_cv = [], []
            S3 = Sm.reshape(-1, H, W)
            for _ in range(20):
                Z = np.empty_like(S3)
                for k in range(len(S3)):
                    Z[k] = np.roll(S3[k], (int(rng.integers(H)), int(rng.integers(W))), axis=(0, 1))
                qn = np.quantile(Z.reshape(len(Z), -1), 0.9, axis=0)
                sn = Z.reshape(len(Z), -1).std(0)
                null_s.append(float(np.percentile(qn, 95) - np.percentile(qn, 5)))
                null_cv.append(float(sn.std() / sn.mean()))
            out['per_i'][i].update({'q90': q90.reshape(H, W), 'sd': sd.reshape(H, W),
                                    'W': Wd.reshape(H, W), 'mean': mean.reshape(H, W),
                                    'spread': spread, 'null_spread': float(np.mean(null_s)),
                                    'null_spread_sd': float(np.std(null_s)),
                                    'sd_cv': sd_cv, 'null_cv': float(np.mean(null_cv)),
                                    'q90_med': float(np.median(q90)), 'W_med': float(np.median(Wd)),
                                    'ratio_med': float(np.median(Wd / np.maximum(q90, 1e-3))),
                                    'kappa': kappa, 'band_cov': band_cov, 'U_mean': float(U.mean()),
                                    'U_min': float(U.min()), 'U_max': float(U.max()),
                                    'q90_mean': float(q90.mean()), 'n_same': int(len(Sm)),
                                    'U_cov_same': float(np.mean(np.all(Sm <= U[None] + 1e-6, axis=1)))})
            Sm = Sall
        o = out['per_i'][i]
        if (i + 1) in (1, 2, 4, 6, 8, 10, 12):
            rows.append('%d & %d & %.2f & %.3f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f (%d) \\\\' % (
                i + 1, o['n'], o['cov'], o['pt'], o['afcp_cov'], o['a_med'], o['a_p90'],
                o['cap_cache'], o['cap_own'], o['cap_ratio'], o['cov_churn'], o['n_churn']))
        print('field', i + 1, {k: v for k, v in o.items() if not isinstance(v, np.ndarray)}, flush=True)
    with open(os.path.join(tabdir, 'field.tex'), 'w') as f:
        f.write('\n'.join(rows) + '\n')
    P = out['per_i']
    num('fldNone', P[0]['n'], '{:d}'); num('fldNtwelve', P[11]['n'], '{:d}')
    num('fldCovOne', P[0]['cov']); num('fldCovTwelve', P[11]['cov'])
    num('fldCovMin', min(P[i]['cov'] for i in range(HORIZON)))
    num('fldCovMax', max(P[i]['cov'] for i in range(HORIZON)))
    num('fldPtMin', min(P[i]['pt'] for i in range(HORIZON)), '{:.3f}')
    num('fldCapMin', min(P[i]['cap_ratio'] for i in range(HORIZON)))
    num('fldCapMax', max(P[i]['cap_ratio'] for i in range(HORIZON)))
    num('fldCapOne', P[0]['cap_ratio']); num('fldCapTwelve', P[11]['cap_ratio'])
    num('fldCapAbsOne', P[0]['cap_cache']); num('fldCapOwnOne', P[0]['cap_own'])
    num('fldAmedOne', P[0]['a_med']); num('fldAmedTwelve', P[11]['a_med'])
    num('fldApninetyOne', P[0]['a_p90']); num('fldApninetyTwelve', P[11]['a_p90'])
    num('fldAmedMin', min(P[i]['a_med'] for i in range(HORIZON)))
    num('fldAmedMax', max(P[i]['a_med'] for i in range(HORIZON)))
    num('fldCovSameOne', P[0]['cov_same']); num('fldCovChurnOne', P[0]['cov_churn'])
    num('fldCovSameTwelve', P[11]['cov_same']); num('fldCovChurnTwelve', P[11]['cov_churn'])
    num('fldCovSameMin', min(P[i]['cov_same'] for i in range(HORIZON)))
    num('fldCovChurnMin', min(P[i]['cov_churn'] for i in range(HORIZON)))
    num('fldCovChurnMax', max(P[i]['cov_churn'] for i in range(HORIZON)))
    num('fldChurnOne', 100.0 * P[0]['n_churn'] / P[0]['n'], '{:.0f}')
    num('fldChurnTwelve', 100.0 * P[11]['n_churn'] / P[11]['n'], '{:.0f}')
    for tag, i in (('One', 0), ('Six', 5)):
        num('homSpread' + tag, P[i]['spread']); num('homNull' + tag, P[i]['null_spread'])
        num('homNullSd' + tag, P[i]['null_spread_sd'], '{:.3f}')
        num('homCv' + tag, P[i]['sd_cv']); num('homNullCv' + tag, P[i]['null_cv'])
        num('homQmed' + tag, P[i]['q90_med']); num('homWmed' + tag, P[i]['W_med'])
        num('homRatio' + tag, P[i]['ratio_med'], '{:.1f}')
        num('homKappa' + tag, P[i]['kappa']); num('homBandCov' + tag, P[i]['band_cov'])
        num('homUmean' + tag, P[i]['U_mean']); num('homUmin' + tag, P[i]['U_min']); num('homUmax' + tag, P[i]['U_max'])
        num('homQmean' + tag, P[i]['q90_mean']); num('homNsame' + tag, P[i]['n_same'], '{:d}')
        num('homNullSdSpread' + tag, (P[i]['spread'] - P[i]['null_spread']) / max(P[i]['null_spread_sd'], 1e-9), '{:.1f}')
    return out


def main_report(cache_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _setup_repo()

    figdir = os.path.join(OUT, 'figures')
    tabdir = os.path.join(OUT, 'tables')
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(tabdir, exist_ok=True)
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                         'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'figure.dpi': 150, 'savefig.bbox': 'tight', 'font.family': 'serif'})
    NUM = {}

    def num(key, val, fmt='{:.2f}'):
        NUM[key] = fmt.format(val) if not isinstance(val, str) else val

    runs = {r: load_cached(cache_dir, r) for r in RUNS}
    S = {r: run_summary(R) for r, R in runs.items()}
    bags = None
    bp = os.path.join(cache_dir, '_bags.pkl')
    if os.path.exists(bp):
        with open(bp, 'rb') as f:
            bags = pickle.load(f, encoding='latin1')

    # ── main per-run table ────────────────────────────────────────────
    rows = []
    for r in RUNS:
        s = S[r]
        cfg = runs[r]['cfg']
        rows.append('%s & %d & %.1f & %.1f & %.2f & %.2f & %.2f & %d/%d/%d & %.2f & %.2f & %.2f & %.2f & %s & %s \\\\' % (
            short(r), s['n'], s['dur'], s['path'], s['vmean'], s['dgoal_start'], s['dgoal'],
            s['feas'], s['stop'], s['esc'],
            s['min_d_dyn'] if np.isfinite(s['min_d_dyn']) else float('nan'),
            s['min_d_pedclu_pts'], s['min_d_pedclu_fp'], s['min_lidar_fp'],
            '%.3f' % float(cfg['Collision rate']), '%.3f' % float(cfg['Infeasible rate'])))
    with open(os.path.join(tabdir, 'runs.tex'), 'w') as f:
        f.write('\n'.join(rows).replace('nan', '--').replace('inf', '--') + '\n')
    tot_n = sum(S[r]['n'] for r in RUNS)
    num('totFrames', tot_n, '{:d}')
    num('totDur', sum(S[r]['dur'] for r in RUNS) / 60.0, '{:.1f}')
    num('totPath', sum(S[r]['path'] for r in RUNS), '{:.0f}')
    num('nReached', sum(S[r]['reached'] for r in RUNS), '{:d}')
    num('totInfeas', sum(S[r]['infeas'] for r in RUNS), '{:d}')
    num('totEsc', sum(S[r]['esc'] for r in RUNS), '{:d}')
    num('minLidarFp', min(S[r]['min_lidar_fp'] for r in RUNS))
    num('minPedFp', min(S[r]['min_d_pedclu_fp'] for r in RUNS))
    num('minLidarFpRaw', min(S[r]['min_lidar_fp_raw'] for r in RUNS))
    num('overBudget', sum(S[r]['over_budget'] for r in RUNS), '{:d}')

    # ── pedestrians / encounters / classification ─────────────────────
    enc_rows = []
    ENC = {}
    for r in RUNS:
        R = runs[r]
        T = ped_tracks(R)
        # pedestrian candidates: ever dynamic OR person-labelled OR moved > 1 m
        ped = {k: v for k, v in T.items() if v['dyn'].any() or v['person'] or v['disp'] > 1.0}
        enc = {k: v for k, v in ped.items() if v['dmin'] < 3.0}
        ENC[r] = (T, ped, enc)
        tr = R['tracker_replay']
        enc_rows.append('%s & %d & %d & %d & %d & %d & %.0f & %d & %.0f \\\\' % (
            short(r), len(T), len(ped), len(enc),
            sum(v['dyn'].any() for v in enc.values()),
            sum(v['person'] for v in enc.values()),
            100.0 * tr['agree_legacy'] / max(1, tr['labels']),
            S[r]['frames_pred'],
            100.0 * tr['agree_tuned'] / max(1, tr['labels'])))
    with open(os.path.join(tabdir, 'peds.tex'), 'w') as f:
        f.write('\n'.join(enc_rows) + '\n')
    num('nEnc', sum(len(ENC[r][2]) for r in RUNS), '{:d}')
    num('nEncDyn', sum(sum(v['dyn'].any() for v in ENC[r][2].values()) for r in RUNS), '{:d}')
    num('nEncPerson', sum(sum(v['person'] for v in ENC[r][2].values()) for r in RUNS), '{:d}')
    agl = sum(runs[r]['tracker_replay']['agree_legacy'] for r in RUNS)
    agt = sum(runs[r]['tracker_replay']['agree_tuned'] for r in RUNS)
    lab = sum(runs[r]['tracker_replay']['labels'] for r in RUNS)
    num('agreeLegacy', 100.0 * agl / lab, '{:.1f}')
    num('agreeTuned', 100.0 * agt / lab, '{:.1f}')
    num('framesPred', sum(S[r]['frames_pred'] for r in RUNS), '{:d}')
    num('fracFramesPred', 100.0 * sum(S[r]['frames_pred'] for r in RUNS) / tot_n, '{:.0f}')

    # dynamic-classification lead: distance at first 'dynamic' label vs min distance
    lead = []
    for r in RUNS:
        for k, v in ENC[r][2].items():
            if v['dyn'].any():
                j = int(np.argmax(v['dyn']))
                lead.append((r, k, float(v['dist'][j]), v['dmin']))
    if lead:
        num('dynFirstDistMed', float(np.median([l[2] for l in lead])))

    # ── self-reported collisions ──────────────────────────────────────
    ev_rows = []
    EVENTS = []
    for r in RUNS:
        R = runs[r]
        fm = S[r]['fm']
        rob = np.stack([R['x'], R['y']], 1)
        T = ENC[r][0]
        idx = np.flatnonzero(fm['d_dyn'] <= COLL_RADIUS)
        if not len(idx):
            continue
        # group consecutive frames into events
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1)
        for g in groups:
            ids = set()
            for i in g:
                for k, (p, ty) in R['tracks'][i].items():
                    if ty == 'dynamic' and np.linalg.norm(p - rob[i]) <= COLL_RADIUS:
                        ids.add(k)
            # physical clearance: nearest point of ANY detection cluster within
            # 1.2 m of those tracks, and nearest lidar point to the footprint
            dpts = []
            dfps = []
            for i in g:
                for dt in R['dets'][i]:
                    if any(np.linalg.norm(dt['pos'] - R['tracks'][i][k][0]) < 0.6
                           for k in ids if k in R['tracks'][i]):
                        dpts.append(dt['dmin_pts'])
                        dfps.append(dt['dfp_pts'])
            # distance of the track to the prior wall
            pw = None
            lo = min(R['lidar_min_footprint'][g])
            speed = []
            for k in ids:
                v = T[k]
                if len(v['p']) > 2:
                    sp = np.linalg.norm(np.diff(v['p'], axis=0), axis=1) / DT
                    speed.append(float(np.median(sp)))
            person = any(T[k]['person'] for k in ids)
            ncoast = 0
            for i in g:
                for k in ids:
                    if k in R['tracks'][i] and np.linalg.norm(R['tracks'][i][k][0] - rob[i]) <= COLL_RADIUS:
                        dd_ = [np.linalg.norm(dt['pos'] - R['tracks'][i][k][0]) for dt in R['dets'][i]]
                        ncoast += int(not dd_ or min(dd_) > 0.5)
            nflag = sum(1 for i in g for k in ids if k in R['tracks'][i] and np.linalg.norm(R['tracks'][i][k][0] - rob[i]) <= COLL_RADIUS)
            ev = {'run': r, 'f0': int(g[0]), 'f1': int(g[-1]), 'ids': sorted(ids),
                  't0': float(R['t'][g[0]] - R['t'][0]),
                  'dcentre': float(fm['d_dyn'][g].min()),
                  'dpts': float(np.nanmin(dpts)) if dpts else float('nan'),
                  'dfps': float(np.nanmin(dfps)) if dfps else float('nan'),
                  'lidar_fp': float(lo), 'person': person,
                  'speed': float(np.median(speed)) if speed else float('nan'),
                  'vrob': float(np.mean(np.abs(R['v'][g]))),
                  'feas': int(R['feasible'][g].sum()), 'nf': len(g),
                  'ncoast': int(ncoast), 'nflag': int(nflag),
                  'lidar_fp_raw': float(np.nanmin(R['lidar_min_footprint_raw'][g]))}
            EVENTS.append(ev)
    with open(os.path.join(cache_dir, '_events.json'), 'w') as f:
        json.dump(EVENTS, f, indent=1)
    with open(os.path.join(tabdir, 'events.tex'), 'w') as f:
        f.write('\\begin{tabular}{lrrrrrrrrcr}\n\\toprule\n'
                'run & steps & $t$ [s] & $d_c$ [m] & $d_p$ [m] & $d_{\\rm fp}$ [m] & fp [m] & $v_{\\rm ped}$ [m/s] & '
                '$\\bar v_{\\rm rob}$ [m/s] & person & coast\\\\\n\\midrule\n')
        for e in EVENTS:
            f.write('%s & %d--%d & %.1f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %s & %d/%d \\\\\n' % (
                short(e['run']), e['f0'], e['f1'], e['t0'], e['dcentre'], e['dpts'], e['dfps'], e['lidar_fp'],
                e['speed'], e['vrob'], 'yes' if e['person'] else 'no', e['ncoast'], e['nflag']))
        f.write('\\bottomrule\n\\end{tabular}\n')
    num('evDpMin', min(e['dpts'] for e in EVENTS)); num('evDpMax', max(e['dpts'] for e in EVENTS))
    num('evFpMin', min(e['lidar_fp'] for e in EVENTS))
    num('evDfpMin', np.nanmin([e['dfps'] for e in EVENTS]))
    num('evDcMin', min(e['dcentre'] for e in EVENTS))
    num('evCoast', sum(e['ncoast'] for e in EVENTS), '{:d}'); num('evFlag', sum(e['nflag'] for e in EVENTS), '{:d}')
    num('evPerson', sum(e['person'] for e in EVENTS), '{:d}')
    num('evFpRawMin', min(e['lidar_fp_raw'] for e in EVENTS))
    num('evWalking', sum(e['speed'] > 0.4 for e in EVENTS), '{:d}')

    # ── envelope / AFCP / penalty ─────────────────────────────────────
    Urob = np.concatenate([np.array(runs[r]['replay']['U_robot']) for r in RUNS])
    c_end = np.array([runs[r]['replay']['c'][-1] for r in RUNS])
    num('UrobOne', np.median(Urob[:, 0]))
    num('UrobSix', np.median(Urob[:, 5]))
    num('UrobTwelve', np.median(Urob[:, 11]))
    num('cMin', c_end.min())
    num('cMax', c_end.max())
    hist = [h for r in RUNS for h in runs[r]['replay']['afcp_history']]
    num('afcpEvents', len(hist), '{:d}')
    num('afcpErr', 100.0 * np.mean([h[2] for h in hist]) if hist else float('nan'), '{:.1f}')
    num('afcpGapMed', float(np.median([h[4] for h in hist])) if hist else float('nan'))
    reff = runs[RUNS[0]]['replay']['r_eff']
    num('reffOne', reff[0]); num('reffTwelve', reff[-1])
    num('deltaD', runs[RUNS[0]]['replay']['delta_d'], '{:.3f}')
    sc = [s for r in RUNS for s in runs[r]['replay']['score'] if s and s['has_pred']]
    num('nScorePred', len(sc), '{:d}')
    num('penActive', 100.0 * np.mean([s['pen_best'] > 0 for s in sc]), '{:.0f}')
    num('penAnyCand', 100.0 * np.mean([s['pen_max'] > 0 for s in sc]), '{:.0f}')
    num('argminChanged', 100.0 * np.mean([s['argmin_changed'] for s in sc]), '{:.0f}')
    num('nArgminChanged', int(np.sum([s['argmin_changed'] for s in sc])), '{:d}')
    num('dlowZeroAll', 100.0 * np.mean([s['dlow_zero_all_frac'] for s in sc]), '{:.0f}')
    num('unclipDiff', 100.0 * np.mean([not s['unclip']['same'] for s in sc]), '{:.0f}')
    num('unclipDiffNopen', 100.0 * np.mean([not s['unclip']['same_nopen'] for s in sc]), '{:.0f}')
    num('unclipSpreadMed', float(np.median([s['unclip']['spread'] for s in sc])), '{:.0f}')
    num('satFracMed', 100.0 * float(np.median([s['sat_frac'] for s in sc])), '{:.0f}')
    num('penRelSpreadMed', 100.0 * float(np.median([s['pen_rel_spread'] for s in sc])), '{:.0f}')
    dvu = [s['unclip']['cmd'][0] - s['cmd_pen'][0] for s in sc if not s['unclip']['same']]
    num('unclipDvMean', float(np.mean(dvu)) if dvu else 0.0)
    num('wpenSpreadMed', float(np.median([s['wpen_spread'] for s in sc])), '{:.1f}')
    num('baseSpreadMed', float(np.median([s['base_spread'] for s in sc])), '{:.0f}')
    dcmd = [np.hypot(*(np.subtract(s['cmd_pen'], s['cmd_nopen']))) for s in sc if s['argmin_changed']]
    num('dcmdMed', float(np.median(dcmd)) if dcmd else 0.0)
    # realized step-1 slack of the executed plan (soft-deployment theorem):
    # v1 = [r_eff(1) - L_{t+1|t}(x_{t+1})]_+ with L = max(D_nom - U_1, 0)
    v1 = []
    for r in RUNS:
        for dl, rf in zip(runs[r]['replay']['plan_dlow'], runs[r]['replay']['plan_reff']):
            if dl is not None:
                v1.append(max(0.0, rf[0] - dl[0]))
    v1 = np.array(v1)
    num('slackFramesPred', len(v1), '{:d}')
    num('slackPos', 100.0 * np.mean(v1 > 1e-9), '{:.0f}')
    num('slackGtDelta', 100.0 * np.mean(v1 > 0.05), '{:.0f}')
    num('slackGtDeltaAll', 100.0 * np.sum(v1 > 0.05) / tot_n, '{:.0f}')
    num('slackMed', float(np.median(v1[v1 > 0])) if np.any(v1 > 0) else 0.0)
    num('slackFull', 100.0 * np.mean(v1 >= runs[RUNS[0]]['replay']['r_eff'][0] - 1e-6), '{:.0f}')
    # tracker-measured next-frame distance vs the paper's collision radius
    nxt = []
    for r in RUNS:
        R = runs[r]
        fm = S[r]['fm']
        for i in range(R['n'] - 1):
            if R['predict'][i] and np.isfinite(fm['d_dyn'][i + 1]):
                nxt.append(fm['d_dyn'][i + 1])
    nxt = np.array(nxt)
    num('nextBelowNine', int(np.sum(nxt < ROBOT_RAD + OBST_RAD)), '{:d}')
    num('nextN', len(nxt), '{:d}')
    match = np.concatenate([np.array(runs[r]['replay']['match']) for r in RUNS])
    num('replayMatch', 100.0 * match.mean(), '{:.1f}')
    rf = np.concatenate([np.array(runs[r]['replay']['feasible']) for r in RUNS])
    lf = np.concatenate([runs[r]['feasible'] for r in RUNS])
    num('replayFeasAgree', 100.0 * np.mean(rf == lf), '{:.1f}')

    # ── infeasibility attribution (rect footprint) ───────────────────
    inf_rows = []
    agg = defaultdict(int)
    for r in RUNS:
        R = runs[r]
        c = defaultdict(int)
        feas = R['feasible']
        esc = (~feas) & ((np.abs(R['v']) > 1e-6) | (np.abs(R['w']) > 1e-6))
        # longest infeasible streak
        best = cur = 0
        for b_ in ~feas:
            cur = cur + 1 if b_ else 0
            best = max(best, cur)
        c['streak'] = best
        c['esc'] = int(esc.sum())
        c['last'] = int(not feas[-1])
        for i in np.flatnonzero(~feas):
            x = R['replay']['diag'][i]
            if x is None:
                continue
            c['n'] += 1
            c['start'] += x['start_blocked']
            c['body'] += x['body_overlap']
            m = x['maps']
            c['ics_all'] += (m['full']['ics'] == 1200)
            c['both_needed'] += (m['prior_only']['free'] > 0) and (m['online_only']['free'] > 0)
            c['online_cause'] += (m['prior_only']['free'] > 0) and (m['online_only']['free'] == 0)
            c['prior_cause'] += (m['prior_only']['free'] == 0) and (m['online_only']['free'] > 0)
            c['neither'] += (m['prior_only']['free'] == 0) and (m['online_only']['free'] == 0)
            c['near_online'] += x['near_online']
            c['near_prior'] += x['near_prior']
        for k, v in c.items():
            agg[k] = max(agg[k], v) if k == 'streak' else agg[k] + v
        inf_rows.append('%s & %d & %d & %d & %d & %d & %d & %d & %d & %d & %d \\\\' % (
            short(r), c['n'], c['streak'], c['start'], c['body'], c['esc'], c['ics_all'],
            c['online_cause'], c['prior_cause'], c['both_needed'], c['neither']))
    with open(os.path.join(tabdir, 'infeas.tex'), 'w') as f:
        f.write('\n'.join(inf_rows) + '\n')
    for k, v in agg.items():
        num('inf' + k.replace('_', '').capitalize(), v, '{:d}')
    num('infStreakSec', agg['streak'] * DT, '{:.1f}')

    # AFCP per horizon: miss rate, final c (mean over runs)
    hh = np.array([(h[1], h[2]) for h in hist])
    arow = []
    for i in range(HORIZON):
        g = hh[hh[:, 0] == i, 1]
        arow.append((i + 1, len(g), 100.0 * g.mean() if len(g) else float('nan'),
                     float(np.median(Urob[:, i])), float(np.mean(c_end[:, i])), float(c_end[:, i].min()),
                     float(c_end[:, i].max()), float(reff[i])))
    with open(os.path.join(tabdir, 'afcp.tex'), 'w') as f:
        for a_ in arow:
            f.write('%d & %d & %.1f & %.2f & %.2f & %.2f--%.2f & %.2f \\\\\n' % a_)
    num('afcpErrOne', arow[0][2], '{:.0f}'); num('afcpErrTwelve', arow[-1][2], '{:.0f}')

    # registration of the live scans against the static prior (AMCL pose)
    rp_ = os.path.join(cache_dir, '_registration.pkl')
    if os.path.exists(rp_):
        with open(rp_, 'rb') as f:
            reg = pickle.load(f)
    else:
        reg = registration(runs)
        with open(rp_, 'wb') as f:
            pickle.dump(reg, f)
    with open(os.path.join(tabdir, 'registration.tex'), 'w') as f:
        for r in RUNS:
            g = reg[r]
            f.write('%s & %d & %.2f & %.2f & %.2f & %.2f & %.1f \\\\\n' % (
                short(r), g['n'], g['in0'], g['in1'], g['shift_med'], g['shift_p90'], g['rot_med']))
    allsh = np.concatenate([reg[r]['shifts'] for r in RUNS])
    num('regShiftMed', float(np.median(allsh)))
    num('regShiftPninety', float(np.percentile(allsh, 90)))
    num('regSxMed', float(np.median(np.concatenate([reg[r]['sx'] for r in RUNS]))))
    num('regSyMed', float(np.median(np.concatenate([reg[r]['sy'] for r in RUNS]))))
    num('regInZero', float(np.median(np.concatenate([reg[r]['in0s'] for r in RUNS]))))
    num('regInOne', float(np.median(np.concatenate([reg[r]['in1s'] for r in RUNS]))))

    # ── timing ────────────────────────────────────────────────────────
    stages = [('map', 'occupancy map'), ('cam_submit_time', 'camera submit/fetch'),
              ('lidar_detect_time', 'lidar detection + fusion'), ('track_time', 'tracking'),
              ('cp_update_time', 'AFCP update'), ('mpc_rollout_time', 'MPC rollout + ICS'),
              ('mpc_filter_time', 'MPC static filter'), ('mpc_score_time', 'MPC scoring (soft CP)'),
              ('escape_time', 'escape search')]
    allT = [t for r in RUNS for t in runs[r]['timing']]
    trow = []
    for k, lab_ in stages:
        a = np.array([t.get(k, 0.0) or 0.0 for t in allT]) * 1e3
        trow.append('%s & %.1f & %.1f & %.1f & %.1f \\\\' % (lab_, a.mean(), np.median(a), np.percentile(a, 95), a.max()))
    a = np.array([t['total'] for t in allT]) * 1e3
    trow.append('\\midrule total loop & %.1f & %.1f & %.1f & %.1f \\\\' % (a.mean(), np.median(a), np.percentile(a, 95), a.max()))
    y = np.array([t.get('yolo_ms') for t in allT if t.get('yolo_ms') is not None], float)
    trow.append('YOLO inference (async) & %.1f & %.1f & %.1f & %.1f \\\\' % (y.mean(), np.median(y), np.percentile(y, 95), y.max()))
    with open(os.path.join(tabdir, 'timing.tex'), 'w') as f:
        f.write('\n'.join(trow) + '\n')
    num('tTotMean', a.mean(), '{:.0f}'); num('tTotMax', a.max(), '{:.0f}')
    num('tTotPninetyfive', np.percentile(a, 95), '{:.0f}')
    mpc = np.array([(t.get('mpc_time') or 0) + (t.get('cp_update_time') or 0) for t in allT]) * 1e3
    num('tMpcMean', mpc.mean(), '{:.0f}'); num('tMpcMax', mpc.max(), '{:.0f}')
    num('tYoloMed', np.median(y), '{:.0f}')
    num('nOver', int(np.sum(a > 200)), '{:d}')

    # ── localization (bags) ───────────────────────────────────────────
    if bags:
        lrow = []
        jumps_all = []
        for r in RUNS:
            if r not in bags:
                continue
            B = bags[r]
            am, od = B['amcl'], B['odom']
            R = runs[r]
            sel = (am[:, 0] >= R['t'][0] - 1) & (am[:, 0] <= R['t'][-1] + 1)
            a2 = am[sel] if sel.sum() > 2 else am
            # correction per AMCL update = AMCL displacement - odom displacement
            corr = []
            for j in range(1, len(a2)):
                t0, t1 = a2[j - 1, 0], a2[j, 0]
                i0 = np.searchsorted(od[:, 0], t0); i1 = np.searchsorted(od[:, 0], t1)
                if i1 >= len(od) or i0 >= len(od):
                    continue
                dpo = od[i1, 1:3] - od[i0, 1:3]
                th = od[i0, 3]
                body = np.array([math.cos(th) * dpo[0] + math.sin(th) * dpo[1],
                                 -math.sin(th) * dpo[0] + math.cos(th) * dpo[1]])
                tha = a2[j - 1, 3]
                pred = a2[j - 1, 1:3] + np.array([math.cos(tha) * body[0] - math.sin(tha) * body[1],
                                                   math.sin(tha) * body[0] + math.cos(tha) * body[1]])
                corr.append(np.linalg.norm(a2[j, 1:3] - pred))
            corr = np.array(corr)
            jumps_all.extend(corr.tolist())
            # logged-pose jumps: step displacement vs commanded
            sd = np.sqrt(a2[:, 4:6].sum(1))
            lrow.append('%s & %d & %.2f & %.2f & %.2f & %.2f \\\\' % (
                short(r), len(a2), np.median(sd), sd.max(),
                np.median(corr) if len(corr) else float('nan'), corr.max() if len(corr) else float('nan')))
        with open(os.path.join(tabdir, 'amcl.tex'), 'w') as f:
            f.write('\n'.join(lrow) + '\n')
        if jumps_all:
            num('amclCorrMed', float(np.median(jumps_all)))
            num('amclCorrPninety', float(np.percentile(jumps_all, 90)))
            num('amclCorrMax', float(np.max(jumps_all)))

    num('novInfeas', 100.0 * sum(S[r]['infeas'] for r in RUNS) / tot_n, '{:.1f}')
    num('novCollFrames', sum(S[r]['coll_frames'] for r in RUNS), '{:d}')
    num('nEvents', len(EVENTS), '{:d}')
    num('yoloAgeMed', float(np.nanmedian(np.concatenate([runs[r]['yolo_age'] for r in RUNS])) * 1e3), '{:.0f}')
    num('routeMatch', 100.0 * np.mean([runs[r]['replay_match_route'] for r in RUNS]), '{:.0f}')
    num('euclidMatch', 100.0 * np.mean([runs[r]['replay_match_euclid'] for r in RUNS]), '{:.1f}')
    src = defaultdict(int)
    for r in RUNS:
        for fr in runs[r]['dets']:
            for dt_ in fr:
                if dt_['label'] == 'person':
                    src[str(dt_['src'])] += 1
    num('personSrc', ', '.join('%s %d' % (k.replace('_', '-'), v) for k, v in sorted(src.items())))

    # earlier batch macros (optional), prefixed \P...
    prev = {}
    pp = os.path.join(PREV, 'numbers.tex') if PREV else ''
    if os.path.exists(pp):
        for m_ in re.finditer(r'\\newcommand\{\\N(\w+)\}\{([^}]*)\}', open(pp).read()):
            prev[m_.group(1)] = m_.group(2)

    soft_theorem(runs, S, num, tabdir)
    FA = field_analysis(runs, num, tabdir, cache_dir)

    # ───────────────────── figures ─────────────────────
    make_figures(runs, S, ENC, EVENTS, bags, figdir, plt, FA)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'numbers.tex'), 'w') as f:
        f.write('% generated by paper_numbers.py -- do not edit\n')
        for k, v in sorted(NUM.items()):
            f.write('\\newcommand{\\N%s}{%s}\n' % (k, v))
        for k, v in sorted(prev.items()):
            f.write('\\newcommand{\\P%s}{%s}\n' % (k, v))
    with open(os.path.join(cache_dir, '_events_print.txt'), 'w') as f:
        for e in EVENTS:
            f.write(json.dumps(e) + '\n')
    print(json.dumps(NUM, indent=1))
    for e in EVENTS:
        print(e)


# ── figures ────────────────────────────────────────────────────────────

RUN_COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C']


def load_map_image():
    _setup_repo()
    from fcp.tools.static_map import load_static_map_any
    sm = load_static_map_any(os.path.join(REPO, 'maps', 'site_clean_ped_edit.yaml'))
    return sm


def draw_map(ax, sm, xlim, ylim):
    prob = np.asarray(sm['prob'], float)
    res = float(sm['resolution'])
    org = np.asarray(sm['origin'], float)
    obs = sm.get('observed')
    img = np.full(prob.shape, 0.80)            # unknown grey
    if obs is not None:
        img[np.asarray(obs, bool)] = 1.0
    else:
        img[prob < 0.25] = 1.0
    img[prob > float(sm.get('occupied_threshold', 0.5))] = 0.15
    ext = [org[0], org[0] + prob.shape[0] * res, org[1], org[1] + prob.shape[1] * res]
    ax.imshow(img.T, origin='lower', extent=ext, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect('equal')


def make_figures(runs, S, ENC, EVENTS, bags, figdir, plt, FA=None):
    sm = load_map_image()
    allxy = np.concatenate([np.stack([runs[r]['x'], runs[r]['y']], 1) for r in RUNS]
                           + [runs[r]['goal'][-1:] for r in RUNS])
    lo = allxy.min(0) - 1.5
    hi = allxy.max(0) + 1.5

    # Fig: trajectories
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    draw_map(ax, sm, (lo[0], hi[0]), (lo[1], hi[1]))
    for j, r in enumerate(RUNS):
        R = runs[r]
        c = RUN_COLORS[j]
        ax.plot(R['x'], R['y'], '-', color=c, lw=1.3, label=short(r))
        ax.plot(R['x'][0], R['y'][0], 'o', color=c, ms=4)
        g = R['goal'][-1]
        ax.plot(g[0], g[1], '*', color=c, ms=9, mec='k', mew=0.4)
        inf = ~R['feasible']
        ax.plot(R['x'][inf], R['y'][inf], 'x', color=c, ms=3, mew=0.8)
    for e in EVENTS:
        R = runs[e['run']]
        ax.plot(R['x'][e['f0']], R['y'][e['f0']], 's', mfc='none', mec='r', ms=8, mew=1.2)
    ax.set_xlabel('x [m] (map frame)'); ax.set_ylabel('y [m]')
    ax.legend(loc='upper left', ncol=4, frameon=True, fontsize=6.5)
    ax.set_title('Robot paths (o start, * goal, x infeasible frame, red square: self-reported "collision")')
    fig.savefig(os.path.join(figdir, 'trajectories.pdf'))
    plt.close(fig)

    # Fig: per-run timelines (speed, feasibility, ped distances, U/c)
    fig, axes = plt.subplots(len(RUNS), 1, figsize=(7.0, 9.0), sharex=False)
    for j, r in enumerate(RUNS):
        R = runs[r]; s = S[r]; fm = s['fm']
        t = R['t'] - R['t'][0]
        ax = axes[j]
        ax.plot(t, R['v'], color='#4C72B0', lw=0.9, label='$v$ cmd [m/s]')
        ax.plot(t, R['w'], color='#55A868', lw=0.7, alpha=0.8, label='$\\omega$ cmd [rad/s]')
        ax.set_ylim(-0.8, 0.8)
        inf = ~R['feasible']
        for i in np.flatnonzero(inf):
            ax.axvspan(t[i] - 0.1, t[i] + 0.1, color='#C44E52', alpha=0.15, lw=0)
        ax2 = ax.twinx()
        dd = np.where(np.isfinite(fm['d_pedclu_pts']), fm['d_pedclu_pts'], np.nan)
        ax2.plot(t, np.where(np.isfinite(fm['d_dyn']), fm['d_dyn'], np.nan), 'k.', ms=2.5, label='dyn. track (centre)')
        ax2.plot(t, dd, '-', color='#DD8452', lw=0.7, label='ped-sized cluster (nearest pt)')
        ax2.axhline(COLL_RADIUS, color='r', lw=0.6, ls='--')
        ax2.set_ylim(0, 6)
        ax2.set_ylabel('dist [m]')
        ax.set_ylabel(short(r), rotation=0, ha='right', va='center')
        ax.set_xlim(0, max(t[-1], 1))
        if j == 0:
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.02), fontsize=6.5)
    axes[-1].set_xlabel('time since run start [s]  (red bands: infeasible frames; dashed: 1.0 m self-report radius)')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'timelines.pdf'))
    plt.close(fig)

    # Fig: envelope at robot vs horizon + AFCP c
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.3), gridspec_kw={'width_ratios': [1, 1, 1, 1]})
    U = np.concatenate([np.array(runs[r]['replay']['U_robot']) for r in RUNS])
    k = np.arange(1, HORIZON + 1)
    axs[0].fill_between(k, np.percentile(U, 5, 0), np.percentile(U, 95, 0), color='#4C72B0', alpha=0.25, lw=0)
    axs[0].plot(k, np.median(U, 0), 'o-', color='#4C72B0', ms=3, label='$U_i$ at robot (median, 5--95%)')
    reff = runs[RUNS[0]]['replay']['r_eff']
    axs[0].plot(k, reff, 's--', color='#C44E52', ms=3, label='$r_{\\rm eff}(i)$ (ICS brake)')
    # realized residual scale: |pred - realized| track error by step (AFCP history worst gap)
    axs[0].set_xlabel('horizon step $i$'); axs[0].set_ylabel('[m]')
    axs[0].legend(fontsize=6)
    axs[0].set_title('(a) $U_i$ vs. clearance')
    for j, r in enumerate(RUNS):
        c = np.array(runs[r]['replay']['c'])
        t = runs[r]['t'] - runs[r]['t'][0]
        axs[1].plot(t, c[:, 0], color=RUN_COLORS[j], lw=0.9)
        axs[1].plot(t, c[:, -1], color=RUN_COLORS[j], lw=0.9, ls=':')
    axs[1].set_xlabel('time [s]'); axs[1].set_ylabel('AFCP scale $c_i$')
    axs[1].set_title('(b) $c_1$ solid, $c_{12}$ dotted')
    hist = [h for r in RUNS for h in runs[r]['replay']['afcp_history']]
    if hist:
        hh = np.array([(h[1], h[4]) for h in hist])
        for i in range(HORIZON):
            g = hh[hh[:, 0] == i, 1]
            if len(g):
                axs[2].boxplot(g, positions=[i + 1], widths=0.6, showfliers=False)
        axs[2].axhline(0, color='r', lw=0.6, ls='--')
        axs[2].set_xlabel('horizon step $i$'); axs[2].set_ylabel('$\\max_x (S-U)$ [m]')
        axs[2].set_title('(c) worst gap ($>0$: miss)')
        axs[2].set_xticks(range(1, 13)); axs[2].set_xticklabels([str(i) if i % 2 else '' for i in range(1, 13)])
    # sliding-window field coverage of the AFCP feedback events
    W_ = 50
    for j, r in enumerate(RUNS):
        h = np.array([(x[0], x[1], x[2]) for x in runs[r]['replay']['afcp_history']])
        if len(h) < W_:
            continue
        h = h[np.argsort(h[:, 0], kind='stable')]
        cov = 1.0 - np.convolve(h[:, 2], np.ones(W_) / W_, mode='valid')
        tt = (h[W_ - 1:, 0] - 1) * DT
        axs[3].plot(tt, cov, color=RUN_COLORS[j], lw=0.8)
    axs[3].axhline(0.9, color='k', ls='--', lw=0.7)
    axs[3].set_ylim(0.4, 1.02)
    axs[3].set_xlabel('time [s]'); axs[3].set_ylabel('coverage, last %d events' % W_)
    axs[3].set_title('(d) sliding coverage')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'envelope.pdf'))
    plt.close(fig)

    # Fig: timing
    stages = [('map', 'occupancy map'), ('cam_submit_time', 'camera submit'),
              ('lidar_detect_time', 'lidar det.+fusion'), ('track_time', 'tracking'),
              ('cp_update_time', 'AFCP'), ('mpc_rollout_time', 'rollout+ICS'),
              ('mpc_filter_time', 'static filter'), ('mpc_score_time', 'scoring'),
              ('escape_time', 'escape')]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={'width_ratios': [1.3, 1]})
    bottom = np.zeros(len(RUNS))
    cols = plt.cm.tab10(np.arange(len(stages)))
    for (key, lab), col in zip(stages, cols):
        m = np.array([np.mean([(t.get(key) or 0.0) for t in runs[r]['timing']]) * 1e3 for r in RUNS])
        axs[0].bar(range(len(RUNS)), m, bottom=bottom, color=col, label=lab, width=0.7)
        bottom += m
    tot = [np.array([t['total'] for t in runs[r]['timing']]) * 1e3 for r in RUNS]
    axs[0].plot(range(len(RUNS)), [np.percentile(t, 95) for t in tot], 'k_', ms=12, mew=1.5, label='total p95')
    axs[0].plot(range(len(RUNS)), [t.max() for t in tot], 'kv', ms=3, label='total max')
    axs[0].axhline(200, color='r', ls='--', lw=0.8)
    axs[0].set_xticks(range(len(RUNS))); axs[0].set_xticklabels([short(r) for r in RUNS], rotation=45, fontsize=6)
    axs[0].set_ylabel('ms / frame (mean)'); axs[0].set_title('loop time per stage (200 ms budget dashed)')
    axs[0].legend(fontsize=5.5, ncol=2)
    allt = np.concatenate(tot)
    axs[1].hist(allt, bins=50, color='#4C72B0')
    axs[1].axvline(200, color='r', ls='--', lw=0.8)
    axs[1].set_yscale('log'); axs[1].set_xlabel('total loop time [ms]'); axs[1].set_ylabel('frames')
    axs[1].set_title('all %d frames' % len(allt))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'timing.pdf'))
    plt.close(fig)

    # Fig: infeasibility snapshot(s) -- the longest infeasible streak in the
    # two high-infeasibility runs
    picks = []
    for r in ['2026-11-14-21-02-25', '2026-11-14-21-04-46']:
        R = runs[r]
        inf = ~R['feasible']
        best, cur, bi = 0, 0, None
        for i, b in enumerate(inf):
            cur = cur + 1 if b else 0
            if cur > best:
                best, bi = cur, i - cur + 1
        if bi is not None:
            picks.append((r, bi + min(3, best - 1), best))
    fig, axs = plt.subplots(1, len(picks), figsize=(6.0, 3.0))
    for ax, (r, i, L) in zip(np.atleast_1d(axs), picks):
        R = runs[r]
        o = R['occ'][i]
        prob = o['prob'] / 255.0
        prior_world, _ = load_prior(R['cfg'])
        pm = prior_mask(prior_world, o['origin'], prob.shape[0], o['res'])
        occm = prob > o['thr']
        img = np.ones(prob.shape + (3,))
        img[occm & pm] = (0.70, 0.62, 0.86)        # prior (lavender)
        img[occm & ~pm] = (0.95, 0.60, 0.20)       # online-only (amber)
        ext = [o['origin'][0], o['origin'][0] + prob.shape[0] * o['res'],
               o['origin'][1], o['origin'][1] + prob.shape[1] * o['res']]
        ax.imshow(np.transpose(img, (1, 0, 2)), origin='lower', extent=ext, interpolation='nearest')
        j0 = max(0, i - 50)
        ax.plot(R['x'][j0:i + 1], R['y'][j0:i + 1], 'k-', lw=0.8)
        hl, hw = JACKAL_HALF[0] + STATIC_MARGIN, JACKAL_HALF[1] + STATIC_MARGIN
        cy, sy = math.cos(R['yaw'][i]), math.sin(R['yaw'][i])
        cor = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw], [hl, hw]])
        cor = cor @ np.array([[cy, sy], [-sy, cy]]) + [R['x'][i], R['y'][i]]
        ax.plot(cor[:, 0], cor[:, 1], 'r-', lw=0.8)
        ax.arrow(R['x'][i], R['y'][i], 0.6 * math.cos(R['yaw'][i]), 0.6 * math.sin(R['yaw'][i]),
                 head_width=0.15, color='r', lw=0.8)
        for k, (p, ty) in R['tracks'][i].items():
            ax.plot(p[0], p[1], 'o', ms=3, color='#C44E52' if ty == 'dynamic' else '#4C72B0')
        g = R['goal'][i]
        ax.set_xlim(R['x'][i] - 2.5, R['x'][i] + 2.5); ax.set_ylim(R['y'][i] - 2.5, R['y'][i] + 2.5)
        ax.set_aspect('equal')
        dg = R['replay']['diag'][i]
        ttl = '%s f%d (%d-frame streak)' % (short(r), i, L)
        if dg:
            ttl += '\nprior-only free %d, online-only free %d' % (dg['maps']['prior_only']['free'], dg['maps']['online_only']['free'])
        ax.set_title(ttl, fontsize=6.5)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'infeasible_snapshots.pdf'))
    plt.close(fig)

    # Fig: residual field of the deployment vs. the offline cache
    if FA is not None:
        P = FA['per_i']; xs, ys = FA['grid']
        ext = [xs[0], xs[-1], ys[0], ys[-1]]
        fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.25), gridspec_kw={'width_ratios': [1, 1, 1, 1.05]})
        vmax = float(np.percentile(P[0]['W'], 99))
        im = axs[0].imshow(P[0]['W'], origin='lower', extent=ext, cmap='viridis', vmin=0, vmax=vmax)
        axs[0].set_title('(a) cache: $U_1-\\bar S_1$ [m]')
        fig.colorbar(im, ax=axs[0], fraction=0.046, pad=0.02)
        im = axs[1].imshow(P[0]['q90'], origin='lower', extent=ext, cmap='viridis', vmin=0,
                           vmax=float(np.percentile(P[0]['q90'], 99)))
        axs[1].set_title('(b) runs: per-cell $q_{0.9}(S_1)$ [m]')
        fig.colorbar(im, ax=axs[1], fraction=0.046, pad=0.02)
        for ax in axs[:2]:
            for j, r in enumerate(RUNS):
                ax.plot(runs[r]['x'], runs[r]['y'], '-', color='w', lw=0.5, alpha=0.8)
            ax.set_xlabel('x [m]'); ax.tick_params(labelsize=6)
        axs[0].set_ylabel('y [m] (map frame)')
        k = np.arange(1, HORIZON + 1)
        axs[2].plot(k, [P[i]['cap_ratio'] for i in range(HORIZON)], 'o-', ms=3, color='#4C72B0', label='cache basis / own basis')
        axs[2].plot(k, [P[i]['cap_own'] for i in range(HORIZON)], 's--', ms=3, color='#8C8C8C', label='own basis (abs.)')
        axs[2].set_ylim(0, 1.05); axs[2].set_xlabel('horizon step $i$'); axs[2].set_ylabel('captured variance')
        axs[2].legend(fontsize=5.5, loc='lower left'); axs[2].set_title('(c) FPCA transfer')
        axs[3].plot(k, [P[i]['cov'] for i in range(HORIZON)], 'o-', ms=3, color='#C44E52', label='offline envelope ($c=1$)')
        axs[3].plot(k, [P[i]['afcp_cov'] for i in range(HORIZON)], 's-', ms=3, color='#55A868', label='AFCP (as run)')
        axs[3].plot(k, [P[i]['cov_same'] for i in range(HORIZON)], '^:', ms=3, color='#8172B3', label='$c=1$, same track IDs')
        axs[3].axhline(0.9, color='k', ls='--', lw=0.7)
        axs[3].set_ylim(0, 1.05); axs[3].set_xlabel('horizon step $i$'); axs[3].set_ylabel('field coverage')
        axs[3].legend(fontsize=5.5, loc='lower left'); axs[3].set_title('(d) coverage')
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, 'field.pdf'))
        plt.close(fig)

    # Fig: distance distributions
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for key, lab, col in [('d_dyn', 'dynamic track centre', 'k'), ('d_person', 'camera "person" det. centre', '#55A868'),
                          ('d_pedclu_pts', 'ped-sized cluster, nearest pt', '#DD8452')]:
        v = np.concatenate([S[r]['fm'][key] for r in RUNS])
        v = v[np.isfinite(v)]
        ax.hist(v, bins=np.arange(0, 8.01, 0.25), histtype='step', color=col, label='%s (%d fr.)' % (lab, len(v)))
    ax.axvline(COLL_RADIUS, color='r', ls='--', lw=0.7)
    ax.set_xlabel('distance to robot centre [m]'); ax.set_ylabel('frames')
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'distances.pdf'))
    plt.close(fig)


def dashboard_stills(cache_dir, specs):
    """specs: list of (run, log_frame, tag). Extract rgb/bev/occ/tsdf stills
    at the dashboard scan nearest the log frame's timestamp; tile them."""
    outdir = os.path.join(OUT, 'figures')
    for run, fr, tag in specs:
        bag = BAG_OF_RUN.get(run)
        if bag is None:
            continue
        R = load_cached(cache_dir, run)
        t = R['t'][fr]
        lb = json.load(open(os.path.join(DASH, bag, 'lidar_boxes.json')))
        st = np.array(lb['scan_stamp'], float)
        k = int(np.argmin(np.abs(st - t)))
        fps = 10.0
        tiles = []
        for panel in ['rgb', 'bev', 'occ', 'tsdf']:
            src = os.path.join(DASH, bag, panel + '.mp4')
            dst = os.path.join(cache_dir, '%s_%s.jpg' % (tag, panel))
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', '%.3f' % ((k + 0.5) / fps),
                            '-i', src, '-frames:v', '1', '-q:v', '3', dst], check=True)
            tiles.append(dst)
        out = os.path.join(outdir, 'case_%s.jpg' % tag)
        # one row, every panel scaled to 480 px high
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error'] + sum([['-i', p] for p in tiles], []) +
                       ['-filter_complex',
                        '[0]scale=-2:480[a];[1]scale=-2:480[b];[2]scale=-2:480[c];[3]scale=-2:480[d];'
                        '[a][b][c][d]hstack=inputs=4',
                        '-q:v', '3', out], check=True)
        print('still', run, fr, '-> scan', k, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['extract', 'bags', 'report', 'stills'])
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--runs', nargs='*', default=None)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--specs', default=None, help='stills: run:frame:tag,...')
    a = ap.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True)
    if a.stage == 'extract':
        runs = a.runs or RUNS
        from multiprocessing import Pool
        with Pool(min(a.jobs, len(runs))) as p:
            for r in p.starmap(extract_run, [(r, a.cache_dir) for r in runs]):
                print('done', r, flush=True)
    elif a.stage == 'bags':
        bag_stats(a.cache_dir)
    elif a.stage == 'report':
        main_report(a.cache_dir)
    elif a.stage == 'stills':
        specs = [tuple(s.split(':')) for s in a.specs.split(',')]
        dashboard_stills(a.cache_dir, [(('2026-11-14-' + r) if len(r) == 8 else r, int(f), tag) for r, f, tag in specs])


if __name__ == '__main__':
    main()
