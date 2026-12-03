from typing import Dict, List, Optional, Tuple

import time
from datetime import datetime
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib
import numpy as np
from fcp.prediction.factory import add_predictor_arg, add_predictor_mismatch_arg, make_predictor, describe as describe_predictor
from fcp.tracking.tracker import ROBUST_HUBER_C
import cv2
import rospy
import pickle

import fcp.np_compat  # noqa: F401  (numpy-2 pickles under numpy 1)
import os
import copy
import re
from scipy.ndimage import distance_transform_edt

import sys

from geometry_msgs.msg import Twist

from fcp.robot import Robot
from fcp.ros_common.geometry import sensor_transformation
from fcp.pose_source import add_pose_source_args, pose_source_kwargs
from fcp.ros_common.plan_publisher import PlanPublisher
from fcp.ros_common.goal_source import (RvizGoalSource, add_goal_source_args,
                                        rviz_goal_topic_from_args)
from fcp.detection.detector import Detector
from fcp.detection.camera_detector import CameraDetector
from fcp.detection.fused_detector import FusedDetector
from fcp.detection.async_camera_detector import AsyncCameraDetector
from fcp.detection.frustum_localizer import FrustumLocalizer
from fcp.detection.local_map import LocalOccupancyMap
from fcp.tracking.tracker import Tracker
from fcp.prediction.linear_predictor import LinearPredictor

from fcp.controllers.fcp_mpc import FunctionalCPMPC
from fcp.controllers.fcp_mpc_afcp import AFCPFunctionalCPMPC
from fcp.controllers.fcp_mpc_soft import SoftFunctionalCPMPC, SoftAFCPFunctionalCPMPC
from fcp.tools.static_map import find_latest_static_map, load_static_map_any
from fcp.utils import DataBuffer, visualize, detection_camera_model



# from visualization_utils import visualize_detection_result, visualize_tracking_result, visualize_prediction_result, visualize_controller_info, visualize_cp_result

matplotlib.use('Agg')
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

MIN_LINEAR_X = -0.7
MAX_LINEAR_X = 0.7
MIN_ANGULAR_Z = -0.7
MAX_ANGULAR_Z = 0.7


def _acc_or_none(a):
    """CLI acceleration limit -> controller kwarg (<= 0 means unlimited)."""
    return None if a is None or float(a) <= 0.0 else float(a)


def _compute_escape_cmd(local_map, pos_x, pos_y, yaw, robot_rad, static_margin,
                        goal_xy=None, v_max=0.15, w_max=0.6, footprint=None):
    """Boxed-in recovery: when the START pose already violates the static filter
    (an occupied cell within robot_rad+static_margin), every sampled path is
    filtered and the planner freezes forever. Instead of freezing, creep along
    the occupancy-SDF ASCENT direction (straight away from the nearby occupied
    cells, 1/d-weighted so nearer cells push harder) until the start clears the
    filter radius -- then normal planning resumes on its own.

    ``footprint`` = (half length, half width) when the planner tests the
    oriented rectangle (``--static-footprint rect``): boxed = an occupied cell
    inside that rectangle + static_margin (+0.05 slack, as the circle) at the
    current pose, and "body overlapping a wall" = inside the bare rectangle.
    None = the legacy circle + square rule.

    Unicycle law v = v_max*cos(err), w = w_max*sin(err): drives forward when the
    escape direction is ahead, backward when behind, turns in place at +-90 deg.

    STATIC-ONLY CONTRACT (paper consistency): this recovery fires ONLY when the
    start pose violates the STATIC occupancy filter -- an implementation detail
    outside the paper's CP contribution. The dynamic conformal constraint is
    NEVER overridden: in hard mode, CP-infeasible-but-clear-of-walls means the
    robot stays stopped (the certified brake behavior); in soft mode dynamic
    infeasibility does not exist. Returns None when not statically boxed in, or
    when the repulsion cancels out (fully surrounded).
    """
    if local_map is None:
        return None
    try:
        prob = local_map._get_occupancy_prob()
        occ = prob >= local_map.occupied_threshold
        origin = np.asarray(local_map.origin, dtype=np.float64).reshape(2)
        res = float(local_map.resolution)
    except Exception:
        return None
    if not occ.any():
        return None
    oi, oj = np.nonzero(occ)                       # grid is prob[x_idx, y_idx]
    dx = pos_x - (origin[0] + oi * res)
    dy = pos_y - (origin[1] + oj * res)
    d = np.hypot(dx, dy)
    boxed = d <= (robot_rad + static_margin + 0.05)   # start violates the filter
    # The planner's static filter (LocalOccupancyMap.check_paths_collision) is
    # a SQUARE maximum filter of +-ceil((robot_rad+static_margin)/res) cells
    # around the cell of each path point -- up to 0.71 m on the diagonal for
    # 0.5 m.  The circle above alone missed the corners of that square: the
    # planner was boxed in but the escape declined, and the robot published
    # zero indefinitely (2026-11-09 runs: 269 of 290 start-blocked steps, a
    # 152-step wait).  Also count every occupied cell the filter's square
    # sees from the robot's cell (same index rounding, same > threshold).
    k = int(np.ceil((robot_rad + static_margin) / res))
    ri, rj = (np.array([pos_x, pos_y]) - origin) / res
    ri, rj = int(ri), int(rj)
    in_square = ((np.abs(oi - ri) <= k) & (np.abs(oj - rj) <= k)
                 & (prob[oi, oj] > local_map.occupied_threshold))
    boxed |= in_square
    body = None
    if footprint is not None:
        # Rectangle mode replaces both rules above.
        mark = np.zeros(occ.shape, bool)
        fi, fj = local_map.footprint_cells(pos_x, pos_y, yaw, footprint,
                                           static_margin + 0.05)
        mark[fi, fj] = True
        boxed = mark[oi, oj]
        bi, _ = local_map.footprint_cells(pos_x, pos_y, yaw, footprint, 0.0)
        body = bi.size > 0
    if not np.any(boxed):
        return None
    w = 1.0 / np.maximum(d[boxed], 0.05)
    ex = float(np.sum(w * dx[boxed] / np.maximum(d[boxed], 1e-6)))
    ey = float(np.sum(w * dy[boxed] / np.maximum(d[boxed], 1e-6)))
    norm = float(np.hypot(ex, ey))
    if norm < 1e-6:
        return None                                # symmetric trap: keep still
    ex, ey = ex / norm, ey / norm
    # Goal bias: pure repulsion reaches an equilibrium at the local SDF maximum of a
    # corner POCKET whose best clearance is below the filter radius (junction corner:
    # ~0.40 m < 0.45 m) -> the robot un-hugs the wall but then wobbles in place
    # forever. A weak attractive term toward the goal breaks the equilibrium and
    # slides it out along the corridor; near walls the 1/d repulsion still dominates.
    if goal_xy is not None:
        gx = float(goal_xy[0]) - pos_x
        gy = float(goal_xy[1]) - pos_y
        gn = float(np.hypot(gx, gy))
        if gn > 0.5:
            # Adaptive weight: body overlapping a wall (d < robot_rad) -> repulsion
            # dominates (get off the wall first); only the MARGIN violated -> the
            # goal dominates (1.2 > 1.0) so the robot commits to sliding out of the
            # pocket instead of dithering at its rim. Safe because escape only runs
            # while boxed (v <= 0.15) and the planner takes over the moment it clears.
            dmin = float(np.min(d[boxed]))
            overlap = (dmin < robot_rad) if body is None else body
            w_goal = 0.4 if overlap else 1.2
            ex += w_goal * gx / gn
            ey += w_goal * gy / gn
            n2 = float(np.hypot(ex, ey))
            if n2 < 1e-6:
                return None
            ex, ey = ex / n2, ey / n2
    err = float(np.arctan2(ey, ex)) - float(yaw)
    err = float(np.arctan2(np.sin(err), np.cos(err)))
    # Three regimes; crucially, escape-behind means DRIVE BACKWARD, not rotate 180
    # (the old sin(err) law had w~0 near 180 deg -> the robot only spun in place).
    if abs(err) <= np.deg2rad(75.0):
        # escape roughly ahead: drive forward, steering toward it
        v = float(np.clip(v_max * np.cos(err), -v_max, v_max))
        w_cmd = float(np.clip(w_max * np.sin(err), -w_max, w_max))
    elif abs(err) >= np.deg2rad(105.0):
        # escape roughly behind: reverse away, steering the tail toward it
        err_b = float(np.arctan2(np.sin(err - np.pi), np.cos(err - np.pi)))
        v = float(np.clip(-v_max * np.cos(err_b), -v_max, v_max))
        w_cmd = float(np.clip(w_max * np.sin(err_b), -w_max, w_max))
    else:
        # near-perpendicular: rotate IN PLACE at full rate (skid-steer needs it to
        # actually turn) toward the NEARER of forward/backward alignment
        spin = 1.0 if abs(err) < np.pi / 2.0 else -1.0
        v = 0.0
        w_cmd = float(w_max * spin * (1.0 if err > 0 else -1.0))
    return v, w_cmd


# Per-stage wall-clock timers recorded per frame (seconds).  ``detect_time``
# / ``plan_time`` keep their legacy meaning (detection+tracking, whole
# controller call); these split them further.  Order = CSV column order.
_STAGE_LABELS = [
    ('cam_submit_time', 'camera submit/fetch (async)'),
    ('lidar_detect_time', 'lidar detection + fusion'),
    ('track_time', 'tracking + classification'),
    ('cp_update_time', 'online CP update (AFCP)'),
    ('mpc_time', 'MPC (controller minus CP update)'),
    ('mpc_rollout_time', '  MPC rollout (+ICS)'),
    ('mpc_filter_time', '  MPC safety filter'),
    ('mpc_score_time', '  MPC scoring'),
    ('escape_time', 'escape-creep search'),
    ('publish_time', 'command publish'),
]


def _stage_times(cam_submit_time, lidar_detect_time, track_time, cp_update_time,
                 mpc_time, mpc_rollout_time, mpc_filter_time, mpc_score_time,
                 escape_time, publish_time):
    return {
        'cam_submit_time': float(cam_submit_time),
        'lidar_detect_time': float(lidar_detect_time),
        'track_time': float(track_time),
        'cp_update_time': float(cp_update_time),
        'mpc_time': float(mpc_time),
        'mpc_rollout_time': float(mpc_rollout_time),
        'mpc_filter_time': float(mpc_filter_time),
        'mpc_score_time': float(mpc_score_time),
        'escape_time': float(escape_time),
        'publish_time': float(publish_time),
    }


def main(goal, map_resolution=0.1, map_size=30.0, cp_cache_path=None, afcp='legacy',
         constraint='soft', w_safety=None, static_margin=None, robot_rad=0.4,
         escape=True, use_cp=True,
         static_map_path=None, use_static_map=True, use_background_mask=True, split_merged_clusters=False, tuned_tracker=False, robust_tracker=False, predictor='linear',
         allow_predictor_mismatch=False,
         frustum_camera=True,
         horizon=12, ped_keepout=None, start_at=7.5,
         route_on_prior=False, pose_source=None,
         visualize_after=True, rviz_goal_topic=None,
         max_lin_acc=0.5, max_ang_acc=1.0, ics_brake=False,
         soft_prior=False, static_footprint='rect'):
    # Static margin default depends on the footprint (2026-11-10): the
    # rectangle check rounds centre and obstacle to 0.1 m cells (up to
    # ~0.07 m lost), so it gets 0.15 (0.2 blocked angled poses in
    # corridors);
    # the legacy square keeps 0.1.
    if static_margin is None:
        static_margin = 0.15 if static_footprint == 'rect' else 0.1
    static_margin = float(static_margin)
    # RViz goal mode (--goal-from-rviz, rviz_goal_topic set, goal may be
    # None): subscribe FIRST so a 2D Nav Goal clicked during the slow setup
    # below is latched; the blocking wait happens right before the goal is
    # first needed (route field / control loop).
    goal_source = None
    if rviz_goal_topic:
        goal_source = RvizGoalSource(rviz_goal_topic)

    # odometry/filtered rate : 50Hz / ouster/points rate : 10Hz
    dt = 0.2
    prediction_len = int(horizon)
    # Jackal footprint 0.508 x 0.430 m -> circumscribed radius ~0.333 m; the 0.4
    # default keeps ~7 cm slack. Tunable via --robot-rad (>= 0.34 recommended).
    robot_rad = float(robot_rad)
    obstacle_rad = 0.5
    safety_margin = 0.05
    n_paths = 1200
    # NOMINAL baseline (--no-cp): the SAME pipeline/sampler/margins/escape with the
    # conformal envelope disabled (controller ignores U; dynamic constraint uses the
    # raw predicted distance). The cache is still loaded for grid geometry only, so
    # the A/B against FCP differs in exactly one thing: the CP bound.
    CP = bool(use_cp)

    # Measured camera model (fcp/config/camera.yaml) via the shared helper --
    # same geometry as run_sqp_mpc and collect_hw_cp_cache.  Replaces the
    # R=eye(3), t=0 placeholder (every camera-only detection landed at its raw
    # optical coordinates: a phantom dynamic obstacle within ~1 m of the robot
    # whenever YOLO saw a person in depth range) and the stale 615/320/240
    # intrinsics.  CP caches calibrated before 2026-08-14 predate this
    # geometry: rebuild them before the next camera-enabled run.
    camera_intrinsics, camera_extrinsics = detection_camera_model()

    alpha = 0.1
    p_base = 6
    k_mix = 7

    # modules: detection -> tracker -> predictor -> planner
    lidar_detector = Detector()
    # Frustum camera localization (default since 2026-08-24): truncate the
    # trusted depth interval to ~2 m and range YOLO boxes on the foreground
    # lidar component inside their frustum (fcp/detection/frustum_localizer.py).
    # --no-frustum-camera restores the legacy depth-median path (use it when
    # deploying a cache calibrated on the legacy camera localization).
    frustum_loc = FrustumLocalizer() if frustum_camera else None
    print("Camera localization: %s"
          % ("FRUSTUM (depth trunc %.1f m + lidar ranging) [default; "
             "--no-frustum-camera disables]" % frustum_loc.depth_trunc
             if frustum_loc else "legacy depth median (--no-frustum-camera)"))
    camera_detector = CameraDetector(model_path='yolov8n.pt', confidence_threshold=0.5,
                                     frustum_localizer=frustum_loc)
    async_camera = AsyncCameraDetector(camera_detector)
    async_camera.start()
    obj_detector = FusedDetector(lidar_detector, camera_detector, fusion_distance_threshold=1.0)
    # dt MUST be the loop period: the legacy Tracker() default of 0.1 s
    # against this 0.2 s loop alone cost 16.5 points of dynamic recall, and
    # the legacy R = I*1.0 (a 1 m std on a lidar centroid) kept tr(P_vv)
    # permanently above is_dynamic's 0.5 gate.  See
    # --robust-tracker (2026-11-10): Huber-weighted Kalman update, so a single
    # centroid snap does not rotate a track's velocity (tracker.py huber_c).
    huber_c = ROBUST_HUBER_C if robust_tracker else None
    obj_tracker = (Tracker(dt=dt, meas_std=0.15, accel_std=1.0, huber_c=huber_c)
                   if tuned_tracker else Tracker(huber_c=huber_c))
    print("Tracker filter: %s%s"
          % ("TUNED (dt=%.2f s, meas_std 0.15 m, accel_std 1.0 m/s^2)" % dt
             if tuned_tracker else "legacy (dt=0.10 s, R=I*1.0) [--tuned-tracker]",
             ", robust update (Huber c=%g)" % huber_c if huber_c else ""))
    # --predictor (2026-11-10): 'linear' (default) = the LinearPredictor as before.
    obj_predictor = make_predictor(predictor, prediction_len, dt)
    print("Predictor: %s" % describe_predictor(predictor))

    local_map = LocalOccupancyMap(
        resolution=map_resolution,
        map_size=map_size,
        log_odds_hit=0.7,
        log_odds_miss=-0.4,
        log_odds_max=5.0,
        log_odds_min=-2.0,
        occupied_threshold=0.6,
        decay_factor=0.97,
        max_ray_samples=300,
        # --soft-prior: live free-space evidence may release misplaced prior
        # cells within the run (default off = authoritative persistent prior)
        soft_prior=bool(soft_prior),
    )

    cp_params = None

    cache_dir = os.path.join(os.path.dirname(__file__), "cp_cache")

    def _hardware_cache_horizon(path):
        match = re.match(r"^hw_H(\d+)_", os.path.basename(path))
        if match is None:
            return None
        return int(match.group(1))

    # Bundled dataset caches use 128x128 and are only a fallback.
    default_grid_H = 128
    default_grid_W = 128
    default_grid_box = float(map_size)
    default_world_center = np.array([3.0, -3.5], dtype=float)

    hw_cache_signature = "_a%.3f_p%d_k%d_" % (alpha, p_base, k_mix)

    def _is_pedonly(path):
        n = os.path.basename(path).lower()
        return ("pedonly" in n) or ("pedestrian" in n)

    def _hw_signature_match(path):
        # _hardware_cache_horizon's regex is case-sensitive (^hw_H), so match on
        # the ORIGINAL basename, not a lower-cased copy.
        base = os.path.basename(path)
        return (_hardware_cache_horizon(base) is not None
                and hw_cache_signature in base)

    def _eligible(path):
        # Auto-detect only considers pedestrian-only caches (any name) or
        # hardware caches whose filename carries the (alpha, p_base, k_mix)
        # signature -- never a random pickle with mismatched calibration params.
        return _is_pedonly(path) or _hw_signature_match(path)

    def _cache_rank(path):
        # Lower tuple = higher priority. Prefer a pooled pedestrian-only cache
        # (the deployment cache from build_cache.sh / pedestrian_scenarios.py,
        # e.g. hallway_pedonly.pkl) over per-session and dataset caches, newest
        # first within a tier. Content is confirmed by loading below.
        n = os.path.basename(path).lower()
        canonical = _is_pedonly(path) and ("hallway" in n or "pooled" in n)
        try:
            mtime = -os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        tier = 0 if canonical else (1 if _is_pedonly(path) else 2)
        return (tier, mtime, n)

    if cp_cache_path is not None:
        cache_candidates = [cp_cache_path]
        cache_candidate_sources = {cp_cache_path: "explicit saved cache"}
    else:
        # NOTE: the bundled dataset cache (zara2, dt=0.4, pedestrian-world
        # frame) is intentionally NOT a fallback -- an envelope calibrated on a
        # different world/dt must be an explicit --cp-cache choice, never a
        # silent default on the robot.
        cache_candidates = []
        if os.path.isdir(cache_dir):
            for name in os.listdir(cache_dir):
                if not name.endswith(".pkl"):
                    continue
                path = os.path.join(cache_dir, name)
                try:
                    if not os.path.isfile(path) or os.path.getsize(path) == 0:
                        continue  # skip 0-byte / corrupt caches
                except OSError:
                    continue
                if not _eligible(path):
                    continue
                cache_candidates.append(path)
            cache_candidates.sort(key=_cache_rank)
        cache_candidate_sources = {
            p: ("pooled pedestrian-only cache" if _is_pedonly(p)
                else "previously saved hardware cache")
            for p in cache_candidates
        }

    # Use the first candidate that loads with a sufficient horizon; skip
    # corrupt/too-short caches instead of aborting on the first hit.
    cache_path = None
    cache_obj = {}
    for candidate in cache_candidates:
        if candidate is None or not os.path.isfile(candidate):
            continue
        try:
            with open(candidate, "rb") as f:
                obj = pickle.load(f)
        except Exception as exc:
            print("Skipping unreadable CP cache %s: %s" % (candidate, exc))
            continue
        params = obj.get("cp_params") if isinstance(obj, dict) else None
        if not params:
            print("Skipping %s: no cp_params." % candidate)
            continue
        if len(params) < prediction_len:
            print("Skipping CP cache %s: horizon %d < required %d."
                  % (candidate, len(params), prediction_len))
            continue
        # Auto-detect only: a cache calibrates ONE predictor (2026-11-10).
        if cp_cache_path is None and obj.get("predictor", "linear") != predictor:
            print("Skipping CP cache %s: calibrated for --predictor %s."
                  % (candidate, obj.get("predictor", "linear")))
            continue
        cache_path = candidate
        cache_obj = obj
        break

    if cache_path is not None:
        cache_source = cache_candidate_sources.get(cache_path, "previously saved cache")
        print("Using %s: %s  (calibration_source=%s)"
              % (cache_source, cache_path, cache_obj.get("calibration_source", "?")))
        # Caches carry 'predictor' since 2026-11-10 (build_cp_cache_from_traj);
        # older and hardware-log caches calibrated the LinearPredictor.
        # A mismatch is fatal since 2026-11-14 (the experiment script now
        # defaults to mlp, so an old linear cache passed via CACHE= would
        # otherwise run uncovered with only a log line);
        # --allow-predictor-mismatch (or --no-cp) restores the old warning.
        cache_pred = cache_obj.get("predictor", "linear")
        if cache_pred != predictor:
            msg = ("CP cache %s calibrated the '%s' predictor but --predictor %s is "
                   "running; the envelope does not cover this predictor's residual."
                   % (cache_path, cache_pred, predictor))
            if CP and not allow_predictor_mismatch:
                raise RuntimeError(msg + " Pass --predictor %s, a cache built with "
                                   "--predictor %s, or --allow-predictor-mismatch."
                                   % (cache_pred, predictor))
            print("WARNING: " + msg)
        cp_params = sorted(cache_obj["cp_params"], key=lambda p: int(p.t_idx))
        if len(cp_params) > prediction_len:
            print("CP cache horizon %d is longer than controller horizon %d; using the first %d steps."
                  % (len(cp_params), prediction_len, prediction_len))
            cp_params = copy.deepcopy(cp_params[:prediction_len])
        grid_H = int(cache_obj.get("grid_H", default_grid_H))
        grid_W = int(cache_obj.get("grid_W", default_grid_W))
        grid_box = float(cache_obj.get("grid_box", default_grid_box))
        world_center = np.asarray(
            cache_obj.get("world_center", default_world_center), dtype=float)
    else:
        rospy.logwarn("Compatible CP cache was not found in %s; CP will be disabled." % cache_dir)
        cache_source = "missing cache"
        grid_H = default_grid_H
        grid_W = default_grid_W
        grid_box = default_grid_box
        world_center = default_world_center

    if cp_params is None:
        raise RuntimeError(
            "No usable CP cache (searched %s, --cp-cache=%s). Build one with "
            "`python fcp/tools/pedestrian_scenarios.py build --manifest "
            "fcp/ped_scenarios/good_sessions.txt --out-cache "
            "fcp/cp_cache/hallway_pedonly.pkl` or pass an explicit --cp-cache."
            % (cache_dir, cp_cache_path))

    # ── static map prior (localization-only mode) ──────────────────────
    # Built once by a joystick mapping run (fcp/run_joystick_mapping.py) or by
    # fcp/tools/static_map.py from logs. Loaded here so the runner starts from
    # the known static structure and only localizes against it (DLIO pose);
    # dynamic obstacles are still integrated online. Never conformalized.
    static_map_obj = None
    if not use_static_map:
        static_map_source = "disabled (--no-static-map)"
    elif static_map_path is not None:
        static_map_obj = load_static_map_any(static_map_path)
        if static_map_obj is None:
            raise RuntimeError(
                "--static-map %s could not be loaded as a static map (missing/"
                "corrupt pickle, or neither a static map nor a cp_cache with a "
                "'static_map' key)." % static_map_path)
        static_map_source = static_map_path
    elif cache_obj.get("static_map") is not None:
        static_map_obj = cache_obj["static_map"]
        static_map_source = "embedded in CP cache %s" % cache_path
    else:
        auto_path = find_latest_static_map()
        if auto_path is not None:
            static_map_obj = load_static_map_any(auto_path)
            if static_map_obj is not None:
                static_map_source = "auto-detected %s" % auto_path
            else:
                static_map_source = ("auto-detect failed on %s (online mapping only)"
                                     % auto_path)
                rospy.logwarn(
                    "Newest fcp/maps pickle %s is not a usable static map; "
                    "ignoring it and mapping online." % auto_path)
        else:
            static_map_source = "none found (online mapping only)"
            rospy.logwarn(
                "No static map found (fcp/maps/*.pkl empty, none embedded in "
                "the CP cache). Running with ONLINE mapping only -- build one "
                "with `python -m fcp.run_joystick_mapping` for "
                "localization-only operation.")
    print("Static map: %s" % static_map_source)

    # Static-map background subtraction for the detector: clusters hugging
    # the prebuilt map's occupancy (walls/shelves) never reach the tracker,
    # so their viewpoint-dependent centroids can't masquerade as pedestrians.
    background_mask = None
    if use_background_mask and static_map_obj is not None:
        from fcp.detection.background_mask import StaticBackgroundMask
        background_mask = StaticBackgroundMask(static_map_obj)
        print("Detection background mask: ON (margin %.2f m, bg fraction %.2f)"
              % (background_mask.margin, background_mask.bg_fraction))
    else:
        print("Detection background mask: OFF (%s)"
              % ("--no-background-mask" if not use_background_mask
                 else "no static map"))
    print("Merged-cluster splitting: %s"
          % ("ON (vertical planes peeled off oversized clusters)"
             if split_merged_clusters else "OFF (--split-merged-clusters)"))

    # Grid-discretization margin delta_d (paper Eq. 22): nearest-cell snapping
    # displaces the query by at most half the CP-grid cell diagonal, and the
    # conformalized distance field is 1-Lipschitz, so the constraint margin
    # must absorb it. Added on top of the hand-tuned safety_margin (delta).
    cp_cell = grid_box / max(1, (max(grid_H, grid_W) - 1))
    # delta_d compensates the CP-grid nearest-cell lookup; without CP there is no
    # lookup, so the honest nominal margin is safety_margin alone.
    delta_d = (0.5 * np.sqrt(2.0) * cp_cell) if CP else 0.0
    total_margin = safety_margin + delta_d
    if CP:
        print("CP grid cell %.3f m -> discretization margin delta_d %.3f m "
              "(total dynamic margin %.3f m)" % (cp_cell, delta_d, total_margin))
    else:
        print("NOMINAL (no CP): envelope disabled, delta_d=0, dynamic margin %.3f m; "
              "same sampler/margins/escape as FCP for a fair A/B." % total_margin)

    controller_kwargs = dict(
        cp_params=copy.deepcopy(cp_params),
        box=grid_box,
        world_center=world_center,
        n_steps=prediction_len,
        dt=dt,
        n_skip=4,
        robot_rad=robot_rad,
        static_margin=static_margin,
        static_footprint=static_footprint,
        obstacle_rad=obstacle_rad,
        safety_margin=total_margin,
        min_linear_x=MIN_LINEAR_X,
        max_linear_x=MAX_LINEAR_X,
        min_angular_z=MIN_ANGULAR_Z,
        max_angular_z=MAX_ANGULAR_Z,
        n_paths=n_paths,
        seed=0,
        grid_H=grid_H, #resolution of the grid for CP
        grid_W=grid_W,
        CP=CP,
        max_linear_acc=_acc_or_none(max_lin_acc),
        max_angular_acc=_acc_or_none(max_ang_acc),
        ics_brake=bool(ics_brake),
    )
    print("ICS brake guard: %s" % ("ON" if ics_brake else "off"))
    print("Acceleration limits: linear %s, angular %s"
          % ("%.2f m/s^2" % max_lin_acc if _acc_or_none(max_lin_acc) else "OFF",
             "%.2f rad/s^2" % max_ang_acc if _acc_or_none(max_ang_acc) else "OFF"))
    if constraint == 'soft':
        # Practical deployment (paper): dynamic conformal constraint -> quadratic
        # penalty; static obstacles stay hard. Optionally + field AFCP.
        if afcp == 'field':
            controller = SoftAFCPFunctionalCPMPC(
                w_safety=w_safety, afcp_alpha=alpha, **controller_kwargs)
        else:
            controller = SoftFunctionalCPMPC(w_safety=w_safety, **controller_kwargs)
    else:
        # Hard feasibility filter (paper's certified variant / A/B baseline).
        if afcp == 'field':
            controller = AFCPFunctionalCPMPC(afcp_alpha=alpha, **controller_kwargs)
        else:
            controller = FunctionalCPMPC(**controller_kwargs)
    if ped_keepout is not None:
        controller.ped_keepout = float(ped_keepout)
    print("Dynamic keep-out: %.3f m from a pedestrian centre (+ %.3f m margin "
          "= %.3f m at i=1)%s"
          % (controller.safe_rad if ped_keepout is None else ped_keepout,
             total_margin,
             (controller.safe_rad if ped_keepout is None else ped_keepout)
             + total_margin,
             "" if ped_keepout is None else "  [--ped-keepout]"))
    print("Horizon: %d steps x %.2f s = %.1f s of look-ahead"
          % (prediction_len, dt, prediction_len * dt))

    w_safety_eff = getattr(controller, 'w_safety', None)
    print("Constraint mode: %s%s | Online CP adaptation: %s"
          % (constraint,
             ("" if w_safety_eff is None else " (w_safety=%.3g)" % w_safety_eff),
             afcp))

    # First goal: in RViz mode block here (setup above is done, so a click
    # now starts driving within a frame or two; an earlier click was latched).
    if goal_source is not None and goal is None:
        goal = goal_source.wait_for_goal()
    goal = np.asarray(goal, dtype=float).reshape(2)

    # Global guidance on the prebuilt map (--route-on-prior): rollouts are
    # scored by the static map's geodesic cost-to-go to the goal, so route
    # choice ignores transient live perception (people never block a route,
    # only the local CP/occupancy constraints react to them).  A closure
    # because an RViz goal change mid-run rebuilds the field (~0.1 s).
    def _set_route_field(goal_xy):
        if not route_on_prior:
            return
        if static_map_obj is None:
            rospy.logwarn("--route-on-prior needs a static map; falling back "
                          "to Euclidean goal scoring.")
            return
        from fcp.planning.route_field import RouteField
        rf = RouteField(static_map_obj, goal_xy,
                        inflate_radius=robot_rad + 0.05)
        if rf.reached:
            controller.route_field = rf
            print("Global routing: geodesic on static map "
                  "(d_max %.1f m, inflate %.2f m)"
                  % (rf.d_max, robot_rad + 0.05))
        else:
            # Clear any previous field: it would keep pulling toward the OLD
            # goal, which is worse than Euclidean scoring toward the new one.
            controller.route_field = None
            rospy.logwarn("Goal unreachable on the static map; falling "
                          "back to Euclidean goal scoring.")

    _set_route_field(goal)

    r = rospy.Rate(1.0 / dt)
    robot = Robot(**(pose_source or {}))     # spawn a robot

    n_static_seeded = 0
    if static_map_obj is not None:
        seed_xy = None
        if robot.ordered_state is not None:
            seed_xy = np.asarray(robot.ordered_state[:2], dtype=float)
        # persistent=True: the prebuilt map is authoritative static structure;
        # it survives temporal decay, free-carving, and grid re-centring, so
        # the run only *localizes* against it instead of re-mapping (SLAM).
        n_static_seeded = local_map.load_static(
            static_map_obj, robot_xy=seed_xy, persistent=True)
        print("Static map prior seeded: %d occupied cells (persistent, "
              "localization-only mode%s)" % (n_static_seeded,
              ", soft: live scans may release it" if soft_prior else ""))

    cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
    # Visualization side channel: the open-loop horizon, so the evaluation
    # recorder can draw it live on the overhead/chase videos (it runs inside
    # the sim and cannot read this run's data.pkl).  Fail-soft, never in the
    # control path.
    plan_pub = PlanPublisher()
    last_cmd = {"linear_x": 0.0, "angular_z": 0.0}

    def publish_cmd(linear_x, angular_z):
        linear_x = float(linear_x)
        angular_z = float(angular_z)
        last_cmd["linear_x"] = linear_x
        last_cmd["angular_z"] = angular_z

        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        cmd_pub.publish(msg)

    def republish_cmd(_event):
        # The timer keeps firing while rospy tears the node down on Ctrl-C;
        # publishing then raises "publish() to a closed topic" from the
        # timer thread (harmless, but it litters the log).  Guard, don't
        # unregister -- publishers are never torn down mid-run.
        if rospy.is_shutdown():
            return
        msg = Twist()
        msg.linear.x = last_cmd["linear_x"]
        msg.angular.z = last_cmd["angular_z"]
        try:
            cmd_pub.publish(msg)
        except rospy.ROSException:      # topic closed during shutdown
            pass

    cmd_timer = rospy.Timer(rospy.Duration(0.05), republish_cmd)

    def build_cp_bound_snapshot(predictions=None, horizon_step=0):
        n = int(local_map.n_cells)
        grid_ij = np.indices((n, n), dtype=np.int32).reshape(2, -1).T
        world_xy = local_map.grid_to_world(grid_ij).astype(np.float32)
        bound = controller.evaluate_U_batch(world_xy, horizon_step)
        danger_circles = []
        pred_centers = []
        if predictions:
            for obj_id, traj in predictions.items():
                arr = np.asarray(traj, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] <= horizon_step:
                    continue
                center = arr[horizon_step, :2]
                if not np.all(np.isfinite(center)) or np.any(np.abs(center) > 1e6):
                    continue
                pred_centers.append(center.copy())
                cp_radius = float(controller.evaluate_U(center, horizon_step))
                danger_circles.append({
                    'object_id': obj_id,
                    'center': center.copy(),
                    'radius': float(controller.safe_rad + controller.safety_margin + max(cp_radius, 0.0)),
                    'base_safe_radius': float(controller.safe_rad + controller.safety_margin),
                    'cp_radius': cp_radius,
                })
        conformalized_sdf = None
        if pred_centers:
            centers = np.asarray(pred_centers, dtype=np.float32)
            d_nom = np.min(
                np.linalg.norm(world_xy[:, None, :] - centers[None, :, :], axis=-1),
                axis=1,
            )
            conformalized_sdf = np.maximum(d_nom - bound, 0.0).reshape(n, n).astype(np.float32)
        return {
            'grid': bound.reshape(n, n).astype(np.float32),
            'conformalized_sdf': conformalized_sdf,
            'safety_radius': float(controller.safe_rad + controller.safety_margin),
            'origin': local_map.origin.copy(),
            'resolution': local_map.resolution,
            'n_cells': n,
            'horizon_step': int(horizon_step),
            'danger_circles': danger_circles,
            'description': 'Conformalized lower-bound distance max(D_pred(x) - U_i(x), 0).',
        }

    def write_png_video(image_dirpath, video_path, fps=5.0):
        image_files = sorted(
            [
                os.path.join(image_dirpath, name)
                for name in os.listdir(image_dirpath)
                if name.endswith('.png')
            ]
        )
        if not image_files:
            return

        first = cv2.imread(image_files[0])
        if first is None:
            return
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (w, h),
        )
        for image_file in image_files:
            frame_img = cv2.imread(image_file)
            if frame_img is None:
                continue
            if frame_img.shape[:2] != (h, w):
                frame_img = cv2.resize(frame_img, (w, h))
            writer.write(frame_img)
        writer.release()

    # r.sleep()
    infeasible_count = 0
    escape_count = 0        # boxed-in recovery frames (SDF-ascent creep)
    collision_count = 0
    minimum_cost = []

    buffer = DataBuffer(labels=[
        'detect', 'track', 'predict', 'info',
        'pos_x', 'pos_y', 'orient_z', 'cmd_linear_x',
        'cmd_angular_z', 'timestamp', 'goal',
        'rgb_image', 'lidar_points', 'lidar_points3d', 'occupancy_map', 'cp_functional_bound', 'timing',
        'n_obs',
    ])
    frame = 0  # discrete time step
    metadata_records = []

    # Crowd-phase barrier.  The scripted pedestrians start at world load, so a
    # planner that begins driving later meets a DIFFERENT crowd: SQP's CasADi
    # JIT costs ~10.5 s of wall time (sim time advances with it), which shifted
    # actor-to-robot distances by up to 8 m at the robot's first move and made
    # seed-paired FCP-vs-SQP comparisons invalid.  Waiting until a fixed SIM
    # time that exceeds every planner's setup puts all arms at the same crowd
    # phase.  The 7.5 s default is the legacy settle value; raise it above the
    # slowest planner's setup (measured: SQP ~18.2 s) for a fair sweep.
    sim_time_target = rospy.Time(0) + rospy.Duration(float(start_at))
    while rospy.Time.now() < sim_time_target:
        rospy.sleep(0.05)
    if rospy.Time.now().to_sec() > float(start_at) + 0.5:
        rospy.logwarn('start barrier %.1f s already passed at setup end '
                      '(sim t=%.1f) -- crowd phase will NOT match a faster '
                      'planner; raise --start-at',
                      float(start_at), rospy.Time.now().to_sec())

    try:
        while not rospy.is_shutdown():
            sys.stdout.write('[frame %d]' % frame)
            sys.stdout.flush()
            time_per_step = time.time()

            if robot.pcd is None or robot.ordered_state is None or robot.velocity is None:
                rospy.loginfo("Waiting for sensor data...")
                r.sleep()
                continue

            position_x, position_y, orientation_z, timestamp = robot.ordered_state
            print('timestamp: %s' % timestamp)

            # The cloud is in the lidar frame: perception and the map rays
            # use the lidar's pose (robot pose + base_link -> os_sensor
            # lever arm from tf; see Robot.sensor_offset).  robot_xy stays
            # the robot (base_link) position for planning and logging.
            transformation = sensor_transformation(
                position_x, position_y, orientation_z, robot.sensor_offset)
            robot_xy = np.array([position_x, position_y])
            sensor_xy = np.array([transformation['position_x'],
                                  transformation['position_y']])

            # Live retargeting (RViz mode only): a new 2D Nav Goal click
            # replaces the goal without restarting the run.
            if goal_source is not None:
                new_goal = goal_source.poll()
                if new_goal is not None and not np.allclose(new_goal, goal):
                    goal = new_goal
                    print('*New RViz goal: (%.2f, %.2f)' % (goal[0], goal[1]))
                    _set_route_field(goal)

            # task completion
            reached = np.abs(position_x - goal[0]) < 0.3 and np.abs(position_y - goal[1]) < 0.3
            if reached:
                print('*Goal reached!')
                publish_cmd(0.0, 0.0)
                robot.pause()
                if goal_source is not None:
                    # RViz mode: hold position and wait for the next click
                    # instead of ending the run (Ctrl-C ends it; the single
                    # log/video then spans all goals).
                    r.sleep()
                    continue
                r.sleep()
                break

            map_time = time.time()
            # 3D here, sliced to 2D for the map: [:, :2] is bit-identical to
            # the old 2D return, and logging the z lets 3D remedies
            # (wall/pedestrian separation, ground handling) be scored offline.
            raw_world_points3d = Detector.get_world_points(
                robot.pcd, transformation, effective_range=15.0, voxel_size=0.1,
                return_z=True
            )
            raw_world_points = raw_world_points3d[:, :2]
            local_map.update(sensor_xy, raw_world_points)
            map_time = time.time() - map_time

            # (i) detection + tracking.  Each stage is timed on its own
            # (camera submit / lidar+fusion detection / tracking); the legacy
            # ``detect_time`` keeps its meaning (detection + tracking).
            detect_time = time.time()
            cam_submit_time = time.time()

            if robot.camera_available:
                async_camera.submit(
                    rgb_image=robot.rgb_image,
                    depth_image=robot.depth_image,
                    intrinsics=camera_intrinsics,
                    extrinsics=camera_extrinsics,
                    transformation=transformation,
                    # Capture-time sensor-frame points ride along with the
                    # frame so frustum ranging is latency-free by construction.
                    lidar_points=(FrustumLocalizer.preprocess_cloud(robot.pcd)
                                  if frustum_loc else None),
                )

            cam_result, _ = async_camera.get_result()
            cam_submit_time = time.time() - cam_submit_time

            lidar_detect_time = time.time()
            detection_res = obj_detector(
                pcd=robot.pcd,
                obstacles=[],
                transformation=transformation,
                camera_result=cam_result,
                background_mask=background_mask,
                split_merged=split_merged_clusters,
            )
            lidar_detect_time = time.time() - lidar_detect_time

            # (ii) tracking : object tracking -> return (trajectories, object_types)
            track_time = time.time()
            tracking_trajectories, object_types = obj_tracker(detection_res)

            # (iii) object type classification : get only dynamic objects
            dynamic_obs = {obj_id: traj for obj_id, traj in tracking_trajectories.items() if
                           object_types.get(obj_id) == 'dynamic'}
            track_time = time.time() - track_time

            detect_time = time.time() - detect_time

            if dynamic_obs:
                initial_positions = np.array([traj[-1, :2] for traj in dynamic_obs.values()])
                distances_sq = np.sum((initial_positions - robot_xy) ** 2, axis=-1) ** .5
                collisions = distances_sq <= robot_rad + obstacle_rad + .1
                if np.any(collisions):
                    print("collision detected")
                    collision_count += int(np.sum(collisions))

            # (iv) prediction : with dynamic object & predictor -> get pedestrian trajectories
            pred_start = time.time()
            prediction_res = obj_predictor(dynamic_obs)
            pred_time = time.time() - pred_start

            # Online CP adaptation handled inside the controller.
            
            # planning
            begin = time.time()
            velocity, info = controller(
                pos_x=position_x,
                pos_y=position_y,
                orientation_z=orientation_z,
                boxes=[],
                predictions=prediction_res,
                goal=goal,
                observations=dynamic_obs,
                local_map=local_map,
            )

            comp_time = time.time() - begin
            # The controller reports its internal split (ms): the online CP
            # update (legacy adapter or FieldAFCP) and the MPC proper
            # (rollout / filter / score).  ``mpc_time`` = everything in the
            # controller call that is not the CP update.
            ctrl_timing = info.get('timing', {}) or {}
            cp_update_time = float(ctrl_timing.get('cp_update_ms', 0.0)) * 1e-3
            mpc_time = max(comp_time - cp_update_time, 0.0)
            mpc_rollout_time = float(ctrl_timing.get('rollout_ms', 0.0)) * 1e-3
            mpc_filter_time = float(ctrl_timing.get('filter_ms', 0.0)) * 1e-3
            mpc_score_time = float(ctrl_timing.get('score_ms', 0.0)) * 1e-3
            escape_time = 0.0
            plan_pub.publish(info.get('final_path'))

            if not info['feasible']:
                # Statically boxed in (start pose inside the inflated wall region)?
                # Creep along the SDF-ascent direction instead of freezing forever;
                # normal planning resumes as soon as the start clears the filter.
                esc = None
                if escape:
                    escape_time = time.time()
                    esc = _compute_escape_cmd(
                        local_map, position_x, position_y, orientation_z,
                        robot_rad, static_margin, goal_xy=goal,
                        footprint=(controller.footprint_half_extents
                                   if static_footprint == 'rect' else None))
                    escape_time = time.time() - escape_time
                publish_time = time.time()
                if esc is not None:
                    cmd_linear_x, cmd_angular_z = esc
                    escape_count += 1
                    print('*No safe paths; start is boxed in -> escape creep '
                          '(v=%.2f m/s, w=%.2f rad/s)' % (cmd_linear_x, cmd_angular_z))
                    robot.sim(cmd_linear_x, cmd_angular_z)
                    publish_cmd(cmd_linear_x, cmd_angular_z)
                else:
                    print('*No safe paths found, stopping robot movement for this frame.')
                    cmd_linear_x, cmd_angular_z = 0., 0.
                    publish_cmd(cmd_linear_x, cmd_angular_z)
                    robot.pause()
                publish_time = time.time() - publish_time
                # The controller did not produce this command: anchor its
                # acceleration limit on what was actually sent.
                controller.set_last_command(cmd_linear_x, cmd_angular_z)
                time_per_step = time.time() - time_per_step
                cp_bound_snapshot = build_cp_bound_snapshot(prediction_res, horizon_step=0)
                metadata_records.append({
                    'frame': frame,
                    'timestamp': timestamp,
                    'pos_x': position_x,
                    'pos_y': position_y,
                    'orient_z': orientation_z,
                    'cmd_linear_x': cmd_linear_x,
                    'cmd_angular_z': cmd_angular_z,
                    'feasible': False,
                    'escape': esc is not None,
                    'cost': None,
                    'n_safe': info.get('counts', {}).get('n_safe'),
                    'n_obs': len(dynamic_obs),
                    'map_time': map_time,
                    'detect_time': detect_time,
                    'pred_time': pred_time,
                    'plan_time': comp_time,
                    'total_time': time_per_step,
                    **_stage_times(cam_submit_time, lidar_detect_time, track_time,
                                   cp_update_time, mpc_time, mpc_rollout_time,
                                   mpc_filter_time, mpc_score_time,
                                   escape_time, publish_time),
                })

                # Log the FULL frame even when infeasible (occupancy, lidar, camera,
                # predictions) so an all-infeasible run is still diagnosable and renders
                # dashboards -- otherwise data.pkl is empty and vis/ has nothing.
                buffer.append(datadict={
                    'detect': detection_res,
                    'track': {'trajectories': tracking_trajectories, 'object_types': object_types},
                    'predict': prediction_res,
                    'n_obs': len(dynamic_obs),
                    'info': info,
                    'pos_x': position_x,
                    'pos_y': position_y,
                    'orient_z': orientation_z,
                    'cmd_linear_x': cmd_linear_x,
                    'cmd_angular_z': cmd_angular_z,
                    'timestamp': timestamp,
                    'goal': goal,
                    'rgb_image': robot.rgb_image.copy() if robot.camera_available and robot.rgb_image is not None else None,
                    'lidar_points': raw_world_points.copy(),
                    'lidar_points3d': raw_world_points3d.copy(),
                    'occupancy_map': {
                        'prob': local_map._get_occupancy_prob().copy(),
                        'origin': local_map.origin.copy(),
                        'resolution': local_map.resolution,
                        'occupied_threshold': local_map.occupied_threshold,
                    },
                    'cp_functional_bound': cp_bound_snapshot,
                    'timing': {
                        'map': map_time, 'detect_track': detect_time,
                        'yolo_ms': async_camera.last_infer_ms,
                        'yolo_age': async_camera.result_age(),
                        'yolo_errors': async_camera.error_count,
                        'predict': pred_time, 'plan': comp_time, 'total': time_per_step,
                        **_stage_times(cam_submit_time, lidar_detect_time, track_time,
                                       cp_update_time, mpc_time, mpc_rollout_time,
                                       mpc_filter_time, mpc_score_time,
                                       escape_time, publish_time),
                    },
                })

                infeasible_count += 1
                # Count this step in the frame denominator so collision/
                # infeasible rates are per executed control step (they were
                # previously divided by feasible steps only), and so metadata
                # frame ids stay unique.
                frame += 1
                r.sleep()
                continue  # Skip to the next frame
            else:
                cmd_linear_x, cmd_angular_z = velocity
                # publish ctrl inputs
                publish_time = time.time()
                robot.sim(cmd_linear_x, cmd_angular_z)
                publish_cmd(cmd_linear_x, cmd_angular_z)
                publish_time = time.time() - publish_time

            time_per_step = time.time() - time_per_step
            cp_bound_snapshot = build_cp_bound_snapshot(prediction_res, horizon_step=0)

            print('pos_x: %.3f / pos_y: %.3f / orient_z: %.3f' % (position_x, position_y, orientation_z))
            print('lin. vel.: %.1f / ang. vel.: %.1f' % (cmd_linear_x, cmd_angular_z))
            metadata_records.append({
                'frame': frame,
                'timestamp': timestamp,
                'pos_x': position_x,
                'pos_y': position_y,
                'orient_z': orientation_z,
                'cmd_linear_x': cmd_linear_x,
                'cmd_angular_z': cmd_angular_z,
                'feasible': True,
                'escape': False,
                'cost': info.get('cost'),
                'n_safe': info.get('counts', {}).get('n_safe'),
                'n_obs': len(dynamic_obs),
                'map_time': map_time,
                'detect_time': detect_time,
                'pred_time': pred_time,
                'plan_time': comp_time,
                'total_time': time_per_step,
                **_stage_times(cam_submit_time, lidar_detect_time, track_time,
                               cp_update_time, mpc_time, mpc_rollout_time,
                               mpc_filter_time, mpc_score_time,
                               escape_time, publish_time),
            })

            datadict = {
                'detect': detection_res,
                'track': {'trajectories': tracking_trajectories, 'object_types': object_types},
                'predict': prediction_res,
                'n_obs': len(dynamic_obs),
                'info': info,
                'pos_x': position_x,
                'pos_y': position_y,
                'orient_z': orientation_z,
                'cmd_linear_x': cmd_linear_x,
                'cmd_angular_z': cmd_angular_z,
                'timestamp': timestamp,
                'goal': goal,
                'rgb_image': robot.rgb_image.copy() if robot.camera_available and robot.rgb_image is not None else None,
                'lidar_points': raw_world_points.copy(),
                'lidar_points3d': raw_world_points3d.copy(),
                'occupancy_map': {
                    'prob': local_map._get_occupancy_prob().copy(),
                    'origin': local_map.origin.copy(),
                    'resolution': local_map.resolution,
                    'occupied_threshold': local_map.occupied_threshold,
                },
                'cp_functional_bound': cp_bound_snapshot,
                'timing': {
                    'map': map_time,
                    'detect_track': detect_time,
                    'yolo_ms': async_camera.last_infer_ms,
                    'yolo_age': async_camera.result_age(),
                    'yolo_errors': async_camera.error_count,
                    'predict': pred_time,
                    'plan': comp_time,
                    'total': time_per_step,
                    **_stage_times(cam_submit_time, lidar_detect_time, track_time,
                                   cp_update_time, mpc_time, mpc_rollout_time,
                                   mpc_filter_time, mpc_score_time,
                                   escape_time, publish_time),
                },
            }
            buffer.append(datadict=datadict)
            frame += 1
            r.sleep()
            
    except KeyboardInterrupt:
        print('KeyboardInterrupt detected')
    finally:
        publish_cmd(0.0, 0.0)
        cmd_timer.shutdown()
        robot.pause()
        async_camera.stop()

    # simulation statistics
    if frame > 0:
        print("collision rate: ", collision_count / frame)
        print("infeasible rate: ", infeasible_count / frame)
        # print("avg minimal cost: ", np.sum(minimum_cost) / len(minimum_cost))

    # save outputs
    datetime_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dirpath = os.path.join('outputs', datetime_str)
    vis_dirpath = os.path.join(output_dirpath, 'vis')
    os.makedirs(output_dirpath, exist_ok=True)
    if visualize_after:
        visualize(buffer=buffer, dirpath=vis_dirpath)
    data_filepath = os.path.join(output_dirpath, 'data.pkl')
    buffer.save(path=data_filepath)
    cp_bound_dirpath = os.path.join(vis_dirpath, 'CP_bound')
    os.makedirs(cp_bound_dirpath, exist_ok=True)
    # --no_visualize: skip the (slow) per-frame renders; data.pkl above and
    # experiment.txt below are still written.  Render later with fcp.utils.
    for idx, scene in (buffer if visualize_after else []):
        cp_bound = scene.get('cp_functional_bound')
        occ = scene.get('occupancy_map')
        if cp_bound is None or occ is None:
            continue

        occ_grid = occ['prob']
        conformalized_sdf = cp_bound.get('conformalized_sdf')
        display_grid = conformalized_sdf
        display_label = 'Conformalized lower bound max(D_pred(x) - U_i(x), 0) (m)'
        display_title = 'Conformalized lower-bound distance field'
        origin = cp_bound['origin']
        res = cp_bound['resolution']
        n = cp_bound['n_cells']
        extent = [
            origin[0], origin[0] + n * res,
            origin[1], origin[1] + n * res,
        ]

        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        ax = axes[0]
        ax.imshow(
            occ_grid.T,
            origin='lower',
            extent=extent,
            cmap='gray_r',
            vmin=0.0,
            vmax=1.0,
            alpha=0.35,
            zorder=1,
        )
        safety_radius = float(cp_bound.get('safety_radius', robot_rad + obstacle_rad))
        if display_grid is None:
            im = ax.imshow(
                np.full_like(occ_grid, np.nan).T,
                origin='lower',
                extent=extent,
                cmap='viridis',
                alpha=0.80,
                zorder=2,
            )
            ax.text(
                0.5,
                0.5,
                'No dynamic predictions\navailable for D_pred - U_i',
                ha='center',
                va='center',
                transform=ax.transAxes,
                fontsize=12,
                color='black',
                bbox=dict(facecolor='white', alpha=0.8),
                zorder=10,
            )
        else:
            im = ax.imshow(
                display_grid.T,
                origin='lower',
                extent=extent,
                cmap='viridis',
                alpha=0.80,
                zorder=2,
            )
            ax.contour(
                np.linspace(extent[0], extent[1], n),
                np.linspace(extent[2], extent[3], n),
                display_grid.T,
                levels=[safety_radius],
                colors='red',
                linewidths=1.8,
                linestyles='--',
                zorder=4,
            )
        ax.contour(
            np.linspace(extent[0], extent[1], n),
            np.linspace(extent[2], extent[3], n),
            occ_grid.T,
            levels=[occ['occupied_threshold']],
            colors='red',
            linewidths=0.8,
            zorder=3,
        )
        danger_circles = cp_bound.get('danger_circles', [])
        for circle_idx, circle in enumerate(danger_circles):
            center = np.asarray(circle['center'], dtype=float)
            radius = float(circle['radius'])
            base_radius = float(circle['base_safe_radius'])
            ax.add_patch(
                patches.Circle(
                    center,
                    radius,
                    fill=True,
                    facecolor='red',
                    edgecolor='red',
                    alpha=0.16,
                    linewidth=1.2,
                    linestyle='--',
                    zorder=4,
                    label='CP danger circle' if circle_idx == 0 else None,
                )
            )
            ax.add_patch(
                patches.Circle(
                    center,
                    base_radius,
                    fill=False,
                    edgecolor='white',
                    alpha=0.85,
                    linewidth=1.0,
                    linestyle='--',
                    zorder=5,
                    label='base safety radius' if circle_idx == 0 else None,
                )
            )
            ax.scatter(center[0], center[1], c='red', edgecolors='black', s=45, zorder=6)
        ax.scatter(scene['pos_x'], scene['pos_y'], c='white', edgecolors='black', s=60, zorder=4, label='robot')
        ax.scatter(scene['goal'][0], scene['goal'][1], c='#b4ff32', marker='*', edgecolors='black', s=120, zorder=4, label='goal')
        ax.set_title(display_title)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_aspect('equal')
        ax.legend(loc='upper right')
        fig.colorbar(im, ax=ax, label=display_label)

        ax = axes[1]
        valid_values = np.array([], dtype=float)
        if display_grid is not None:
            valid_values = display_grid[np.isfinite(display_grid)]
        if valid_values.size > 0:
            ax.hist(valid_values, bins=40, color='#4b8bbe', alpha=0.85)
            ax.axvline(float(np.mean(valid_values)), color='black', linewidth=1.5, label='mean')
            ax.axvline(float(np.percentile(valid_values, 5)), color='red', linewidth=1.5, label='5th pct.')
            ax.axvline(safety_radius, color='red', linewidth=1.5, linestyle='--', label='danger threshold')
            ax.legend(loc='upper right')
        ax.set_title('Conformalized lower-bound distribution')
        ax.set_xlabel(display_label)
        ax.set_ylabel('Grid cells')

        ax = axes[2]
        occ_mask = occ_grid > occ['occupied_threshold']
        free_mask = ~occ_mask
        occupancy_sdf = (
            distance_transform_edt(free_mask, sampling=res)
            - distance_transform_edt(occ_mask, sampling=res)
        )
        sdf_abs = float(np.nanmax(np.abs(occupancy_sdf))) if np.any(np.isfinite(occupancy_sdf)) else 1.0
        if sdf_abs <= 0.0:
            sdf_abs = 1.0
        im_sdf = ax.imshow(
            occupancy_sdf.T,
            origin='lower',
            extent=extent,
            cmap='RdBu',
            vmin=-sdf_abs,
            vmax=sdf_abs,
            alpha=0.90,
            zorder=1,
        )
        ax.contour(
            np.linspace(extent[0], extent[1], n),
            np.linspace(extent[2], extent[3], n),
            occupancy_sdf.T,
            levels=[0.0, robot_rad],
            colors=['red', 'black'],
            linewidths=[1.0, 1.2],
            linestyles=['-', '--'],
            zorder=2,
        )
        ax.scatter(scene['pos_x'], scene['pos_y'], c='white', edgecolors='black', s=60, zorder=3, label='robot')
        ax.scatter(scene['goal'][0], scene['goal'][1], c='#b4ff32', marker='*', edgecolors='black', s=120, zorder=3, label='goal')
        ax.set_title('Occupancy-map SDF')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_aspect('equal')
        ax.legend(loc='upper right')
        fig.colorbar(im_sdf, ax=ax, label='Signed distance to occupied cells (m)')
        fig.tight_layout()
        fig.savefig(os.path.join(cp_bound_dirpath, '{:03d}.png'.format(idx)), dpi=120)
        plt.close(fig)
    cp_bound_video_path = os.path.join(cp_bound_dirpath, 'CP_bound.mp4')
    if visualize_after:
        write_png_video(cp_bound_dirpath, cp_bound_video_path, fps=1.0 / dt)
    experiment_txt = os.path.join(output_dirpath, 'experiment.txt')
    with open(experiment_txt, 'w') as f:
        f.write("FCP-MPC hardware experiment\n")
        f.write("===========================\n\n")
        f.write("Controller: FunctionalCPMPC\n")
        f.write("Goal: [%.3f, %.3f]\n" % (goal[0], goal[1]))
        f.write("Control dt: %.3f s\n" % dt)
        f.write("Prediction horizon: %d steps\n" % prediction_len)
        f.write("Number of sampled paths: %d\n" % n_paths)
        f.write("CP enabled: %s\n\n" % CP)

        f.write("Cache\n")
        f.write("-----\n")
        f.write("Source: %s\n" % cache_source)
        f.write("Path: %s\n" % cache_path)
        f.write("Grid: %dx%d\n" % (grid_H, grid_W))
        f.write("Grid box: %.3f\n" % grid_box)
        f.write("World center: [%.3f, %.3f]\n\n" % (world_center[0], world_center[1]))

        f.write("Robot and map\n")
        f.write("-------------\n")
        f.write("Robot radius: %.3f m\n" % robot_rad)
        f.write("Static wall margin: %.3f m (static filter radius = %.3f m)\n"
                % (static_margin, robot_rad + static_margin))
        if static_footprint == 'rect':
            hl, hw = controller.footprint_half_extents
            f.write("Static footprint: rect %.3f x %.3f m + %.3f m margin "
                    "(%d heading bins)\n" % (2 * hl, 2 * hw, static_margin,
                                             controller.footprint_bins))
        else:
            f.write("Static footprint: radius (square filter +-%d cells)\n"
                    % int(np.ceil((robot_rad + static_margin)
                                  / map_resolution)))
        f.write("Obstacle radius: %.3f m\n" % obstacle_rad)
        f.write("Safety margin delta: %.3f m\n" % safety_margin)
        f.write("Grid discretization margin delta_d: %.3f m\n" % delta_d)
        f.write("Total dynamic margin: %.3f m\n" % total_margin)
        f.write("Constraint mode: %s\n" % constraint)
        if constraint == 'soft':
            f.write("Soft penalty weight w_safety: %s\n"
                    % ("default" if w_safety is None else "%.3g" % w_safety))
        f.write("Online CP adaptation: %s\n" % afcp)
        f.write("Map resolution: %.3f m/cell\n" % map_resolution)
        f.write("Map size: %.3f m\n" % map_size)
        f.write("Static map: %s\n" % static_map_source)
        f.write("Static cells seeded: %d\n" % n_static_seeded)
        f.write("Command topic: /cmd_vel\n")
        f.write("ICS brake guard: %s\n" % ("on" if ics_brake else "off"))
        f.write("Soft static prior: %s\n" % ("on" if soft_prior else "off"))
        f.write("Tracker filter: %s\n" % ("tuned" if tuned_tracker else "legacy"))
        f.write("Tracker robust update: %s\n" % ("Huber c=%g" % ROBUST_HUBER_C if robust_tracker else "off"))
        f.write("Predictor: %s\n" % predictor)
        f.write("Acceleration limits: linear %s, angular %s\n"
                % ("%.2f m/s^2" % max_lin_acc if _acc_or_none(max_lin_acc) else "off",
                   "%.2f rad/s^2" % max_ang_acc if _acc_or_none(max_ang_acc) else "off"))
        f.write("Command republish rate: 20 Hz\n")
        f.write("CP bound images: %s\n" % cp_bound_dirpath)
        f.write("CP bound video: %s\n\n" % cp_bound_video_path)

        f.write("Results\n")
        f.write("-------\n")
        f.write("Frames executed: %d\n" % frame)
        if frame > 0:
            f.write("Collision rate: %.6f\n" % (collision_count / frame))
            f.write("Infeasible rate: %.6f\n" % (infeasible_count / frame))
            f.write("Escape frames (boxed-in SDF-ascent recovery): %d\n" % escape_count)
        f.write("Data file: %s\n" % data_filepath)
        f.write("Visualization directory: %s\n\n" % vis_dirpath)

        if metadata_records:
            total_times = np.array([row['total_time'] for row in metadata_records], dtype=float)
            map_times = np.array([row['map_time'] for row in metadata_records], dtype=float)
            detect_times = np.array([row['detect_time'] for row in metadata_records], dtype=float)
            pred_times = np.array([row['pred_time'] for row in metadata_records], dtype=float)
            plan_times = np.array([row['plan_time'] for row in metadata_records], dtype=float)
            feasible_count = sum(1 for row in metadata_records if row['feasible'])

            f.write("Timing summary\n")
            f.write("--------------\n")
            f.write("Recorded frames: %d\n" % len(metadata_records))
            f.write("Feasible frames: %d\n" % feasible_count)
            f.write("Average total time: %.6f s\n" % float(np.mean(total_times)))
            f.write("Average map time: %.6f s\n" % float(np.mean(map_times)))
            f.write("Average detect+track time: %.6f s\n" % float(np.mean(detect_times)))
            f.write("Average prediction time: %.6f s\n" % float(np.mean(pred_times)))
            f.write("Average planning time: %.6f s\n" % float(np.mean(plan_times)))
            f.write("Per-stage breakdown (mean / median / max over recorded frames):\n")
            for key, label in _STAGE_LABELS:
                vals = np.array([row.get(key, 0.0) for row in metadata_records], dtype=float)
                f.write("  %-32s %.6f / %.6f / %.6f s\n"
                        % (label, float(np.mean(vals)), float(np.median(vals)),
                           float(np.max(vals))))
            f.write("\n")

            f.write("Per-frame metadata\n")
            f.write("------------------\n")
            f.write(
                "frame,timestamp,feasible,pos_x,pos_y,orient_z,"
                "cmd_linear_x,cmd_angular_z,cost,n_safe,n_obs,"
                "map_time,detect_track_time,predict_time,plan_time,total_time,"
                + ",".join(key for key, _ in _STAGE_LABELS) + "\n"
            )
            for row in metadata_records:
                cost = "" if row['cost'] is None else "%.6f" % float(row['cost'])
                n_safe = "" if row['n_safe'] is None else "%d" % int(row['n_safe'])
                stage_cols = ",".join("%.6f" % float(row.get(key, 0.0))
                                      for key, _ in _STAGE_LABELS)
                f.write(
                    "%d,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%s,%d,"
                    "%.6f,%.6f,%.6f,%.6f,%.6f,"
                    % (
                        row['frame'],
                        row['timestamp'],
                        row['feasible'],
                        row['pos_x'],
                        row['pos_y'],
                        row['orient_z'],
                        row['cmd_linear_x'],
                        row['cmd_angular_z'],
                        cost,
                        n_safe,
                        int(row.get('n_obs', 0)),
                        row['map_time'],
                        row['detect_time'],
                        row['pred_time'],
                        row['plan_time'],
                        row['total_time'],
                    )
                    + stage_cols + "\n"
                )
    print("Experiment documentation saved to %s" % experiment_txt)

    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--goal_x', type=float, default=6.0)  # 8.0
    parser.add_argument('--goal_y', type=float, default=-6.0)  # 0.2
    parser.add_argument('--cp-cache', type=str, default=None,
                        help='Optional explicit CP cache path. If omitted, auto-detect compatible default/hardware cache.')
    parser.add_argument('--map_resolution', type=float, default=0.1,
                        help='Occupancy grid resolution in meters (default: 0.1)')
    parser.add_argument('--map_size', type=float, default=30.0,
                        help='Occupancy grid side length in meters (default: 30.0)')
    parser.add_argument('--constraint', choices=['soft', 'hard'], default='soft',
                        help="Dynamic conformal constraint enforcement. 'soft' (default, "
                             "paper's practical deployment): quadratic penalty, static "
                             "obstacles stay hard, robot never freezes. 'hard': feasibility "
                             "filter (certified variant / A/B baseline).")
    parser.add_argument('--w_safety', type=float, default=None,
                        help='Soft penalty weight (only used with --constraint soft; '
                             'larger => more conservative, closer to hard). Default 100.')
    parser.add_argument('--static-margin', type=float, default=None,
                        help='Extra clearance (m) for the STATIC (wall/occupancy) collision '
                             'check: added on every side of the Jackal rectangle '
                             '(--static-footprint rect, default 0.15) or to robot_rad (radius, '
                             'default 0.1). For radius: in a narrow corridor '
                             '(~2 m) the old 0.2 made robot_rad+margin=0.6 m too tight -> all '
                             'paths clip the wall ("no safe path"); lower this if boxed in.')
    parser.add_argument('--robot-rad', type=float, default=0.4,
                        help='Robot bounding radius (m). Jackal footprint 0.508x0.430 m -> '
                             'circumscribed ~0.333 m; default 0.4 keeps ~7 cm slack. '
                             '0.35 is a reasonable floor in tight corridors; do not go below.')
    parser.add_argument('--no-escape', action='store_true',
                        help='Disable the boxed-in recovery (slow SDF-ascent creep when the '
                             'start pose violates the STATIC filter). Dynamic/CP infeasibility '
                             'never triggers escape either way.')
    parser.add_argument('--no-cp', action='store_true',
                        help='NOMINAL baseline: disable the conformal envelope (dynamic '
                             'constraint uses the raw predicted distance). Same sampler, '
                             'margins, and escape as FCP -> fair A/B; the cache is still '
                             'loaded for grid geometry only.')
    parser.add_argument('--afcp', choices=['legacy', 'field'], default='legacy',
                        help="Online CP adaptation: 'legacy' = per-coefficient CPOnlineAdapter "
                             "(unchanged behaviour), 'field' = paper-style field-violation "
                             "AFCP (fcp/cp/afcp.py).")
    parser.add_argument('--static-map', type=str, default=None,
                        help='Prebuilt static map pickle (from fcp.run_joystick_mapping or '
                             'fcp.tools.static_map). If omitted, auto-detect: cp_cache '
                             "'static_map' key, else newest fcp/maps/*.pkl.")
    parser.add_argument('--no-static-map', action='store_true',
                        help='Skip the static-map prior and map online only (legacy behaviour).')
    parser.add_argument('--start-at', type=float, default=7.5,
                        help='Hold still until this SIM time [s] before the '
                             'first command.  Scripted pedestrians start at '
                             'world load, so arms that begin driving at '
                             'different times meet different crowds; set this '
                             'above the slowest planner\'s setup so every arm '
                             'sees the same crowd phase.')
    parser.add_argument('--horizon', type=int, default=12,
                        help='MPC / prediction horizon in STEPS (x dt = the '
                             'seconds the planner reasons over). Must match '
                             'the CP cache horizon.')
    parser.add_argument('--ped-keepout', type=float, default=None,
                        help='Geometric keep-out [m] from a pedestrian CENTRE '
                             'for the dynamic constraint, replacing the legacy '
                             'robot_rad+obstacle_rad = 0.9 m. The Eq. 22 '
                             'discretization margin is still added on top.')
    parser.add_argument('--robust-tracker', action='store_true',
                        help='Huber-weighted Kalman update in the tracker: a '
                             'detection whose normalised innovation exceeds '
                             'c=%g pulls the track proportionally less, so one '
                             'centroid snap does not swing the velocity. Use '
                             'with --tuned-tracker.' % ROBUST_HUBER_C)
    add_predictor_arg(parser)
    add_predictor_mismatch_arg(parser)
    parser.add_argument('--tuned-tracker', action='store_true',
                        help='Use the corrected Kalman tuning: the true loop '
                             'dt (the default 0.1 s is wrong for the 0.2 s '
                             'loop), a realistic 0.15 m centroid std instead '
                             'of R=I*1.0, and a proper constant-velocity Q. '
                             'Raises dynamic recall 13%% -> 61%% on s0109.')
    parser.add_argument('--split-merged-clusters', action='store_true',
                        help='Peel vertical planes (walls) off oversized lidar '
                             'clusters and re-cluster, recovering pedestrians '
                             'that DBSCAN merged into the wall behind them '
                             '(fcp/detection/cluster_split.py).')
    parser.add_argument('--no-frustum-camera', action='store_true',
                        help='Restore the legacy camera localization (depth '
                             'median over [0.3, 8.0] m). The default frustum '
                             'mode ranges YOLO detections on the foreground '
                             'lidar component in their frustum and trusts the '
                             'depth image only below ~2 m '
                             '(fcp/detection/frustum_localizer.py). Use this '
                             'flag when deploying a cache calibrated on the '
                             'legacy camera localization.')
    parser.add_argument('--no-background-mask', action='store_true',
                        help='Disable static-map background subtraction in the '
                             'detector (keep tracking wall/shelf clusters).')
    parser.add_argument('--route-on-prior', action='store_true',
                        help='Score rollouts by geodesic cost-to-go on the '
                             'prebuilt static map instead of Euclidean goal '
                             'distance (global routing ignores live '
                             'perception; local constraints still react).')
    parser.add_argument('--no_visualize', action='store_true',
                        help='Run only: save the log (data.pkl) and experiment.txt '
                             'without rendering frames/videos (batch evaluation).')
    parser.add_argument('--max-lin-acc', type=float, default=0.5,
                        help='Linear acceleration limit on the commanded velocity [m/s^2] (default 0.5; 0 = unlimited/legacy). Abrupt velocity steps destabilise wheel odometry and the velocity PID, so commands are rate-limited inside the MPC.')
    parser.add_argument('--max-ang-acc', type=float, default=1.0,
                        help='Angular acceleration limit on the commanded velocity [rad/s^2] (default 1.0; 0 = unlimited/legacy).')
    parser.add_argument('--static-footprint', choices=('rect', 'radius'),
                        default='rect',
                        help="Robot shape tested against the occupancy map. "
                             "'rect' (default, 2026-11-10) = the Jackal "
                             "0.508 x 0.430 m rectangle + --static-margin on "
                             "every side, at each pose's heading; 'radius' = "
                             "the legacy square filter of +-ceil((robot_rad + "
                             "static_margin)/res) cells.")
    parser.add_argument('--soft-prior', action='store_true',
                        help='Let live lidar free space release static-prior cells '
                             'within the run (a prior wall that the scan sees through '
                             '-- misplaced by localization error -- stops blocking the '
                             'planner). The stored map is never changed. Default off: '
                             'the prior is authoritative.')
    parser.add_argument('--ics-brake', action='store_true', help='Inevitable-collision-state guard for the rate-limited robot: every plan must admit the rate-feasible stop from its terminal state without hitting the static map (braking tail), and the dynamic evasion budget Delta_i is re-derived for the bounded angular acceleration. Needs --max-lin-acc/--max-ang-acc > 0.')
    add_goal_source_args(parser)
    add_pose_source_args(parser)
    rospy.init_node("navigation", anonymous=True)
    args = parser.parse_args()

    # --goal-from-rviz: goal=None -> main() waits for the first 2D Nav Goal.
    goal = None if args.goal_from_rviz else np.array([args.goal_x, args.goal_y])
    main(goal, map_resolution=args.map_resolution, map_size=args.map_size,
         cp_cache_path=args.cp_cache, afcp=args.afcp,
         constraint=args.constraint, w_safety=args.w_safety, static_margin=args.static_margin,
         robot_rad=args.robot_rad, escape=not args.no_escape, use_cp=not args.no_cp,
         static_map_path=args.static_map, use_static_map=not args.no_static_map,
         use_background_mask=not args.no_background_mask,
         split_merged_clusters=args.split_merged_clusters,
         tuned_tracker=args.tuned_tracker, robust_tracker=args.robust_tracker,
         predictor=args.predictor,
         allow_predictor_mismatch=args.allow_predictor_mismatch,
         frustum_camera=not args.no_frustum_camera,
         horizon=args.horizon, ped_keepout=args.ped_keepout,
         start_at=args.start_at,
         route_on_prior=args.route_on_prior,
         pose_source=pose_source_kwargs(args),
         visualize_after=not args.no_visualize,
         rviz_goal_topic=rviz_goal_topic_from_args(args),
         max_lin_acc=args.max_lin_acc, max_ang_acc=args.max_ang_acc,
         ics_brake=args.ics_brake, soft_prior=args.soft_prior,
         static_footprint=args.static_footprint)
