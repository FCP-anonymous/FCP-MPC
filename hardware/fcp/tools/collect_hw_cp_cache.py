from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from datetime import datetime
from typing import Optional

import matplotlib
import numpy as np
from fcp.prediction.factory import (add_predictor_arg, make_predictor, describe as describe_predictor,
                                   resolve_log_predictor)
from fcp.tracking.tracker import ROBUST_HUBER_C
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy

if __package__ is None or __package__ == '':
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fcp.robot import Robot
from fcp.ros_common.geometry import sensor_transformation
from fcp.pose_source import add_pose_source_args, pose_source_kwargs
from fcp.detection.detector import Detector
from fcp.detection.camera_detector import CameraDetector
from fcp.detection.fused_detector import FusedDetector
from fcp.detection.async_camera_detector import AsyncCameraDetector
from fcp.detection.frustum_localizer import FrustumLocalizer
from fcp.detection.local_map import LocalOccupancyMap
from fcp.tracking.tracker import Tracker
from fcp.prediction.linear_predictor import LinearPredictor
from fcp.run_joystick_mapping import JoyTeleop

from fcp.controllers.sqp_mpc import SqpMPC
from fcp.cp.functional_cp import CPStepParameters, get_envelopes_function
from fcp.utils import DataBuffer, build_grid, visualize, detection_camera_model
from fcp.tools.calibrate_hw_cp import (
    _compute_residuals_from_dataset,
    _gather_dataset_from_logs,
)
from fcp.tools.static_map import find_latest_static_map, load_static_map_any

matplotlib.use('Agg')
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

MIN_LINEAR_X = -0.7
MAX_LINEAR_X = 0.7
MIN_ANGULAR_Z = -0.7
MAX_ANGULAR_Z = 0.7


def _acc_or_none(a):
    """CLI acceleration limit -> controller kwarg (<= 0 means unlimited)."""
    return None if a is None or float(a) <= 0.0 else float(a)

# Lean logging (long unattended teleop collection): the CP cache build reads
# only predict/track/pose, so RGB/lidar/per-frame occupancy -- the heavy,
# viz-only fields -- are dropped to keep RAM and disk bounded.  One occupancy
# snapshot is still kept every LEAN_OCC_EVERY frames so the zero-dynamic
# grid-frame fallback in build_cp_cache_from_logs keeps working.
LEAN_OCC_EVERY = 20


def collect_log(goal, map_resolution=0.1, map_size=30.0, prediction_len=12,
                static_map_path=None, use_static_map=True,
                use_background_mask=True, split_merged_clusters=False, tuned_tracker=False, robust_tracker=False, predictor='linear', pose_source=None,
                frustum_camera=True,
                teleop=None, lean=False,
                max_lin_acc=0.5, max_ang_acc=1.0, ics_brake=False):
    """Drive and record one calibration log.

    ``teleop=None`` (default): autonomous SQP-MPC drive to ``goal`` (legacy).
    ``teleop={'joy_topic', 'drive', 'max_frames'}``: joystick-driven collection
    like the mapping run -- no planner and no goal (pass ``goal=None``); the
    run ends on Ctrl-C (or ``max_frames``) and then saves/builds as usual.
    Perception and cache building are IDENTICAL in both modes; only the command
    source differs, so teleop logs feed the same builder.

    ``lean=True``: store only the fields the CP cache build actually reads
    (predict/track/pose), dropping the heavy viz-only fields (RGB, lidar,
    per-frame occupancy). Cuts RAM and disk ~100x so a long unattended
    collection cannot OOM or fill the robot; the trade-off is no per-frame
    dashboard afterwards (incompatible with save_visualization).
    """
    dt = 0.2
    robot_rad = 0.4
    obstacle_rad = 0.5

    # Measured camera model (fcp/config/camera.yaml) via the shared helper.
    # Calibration collection MUST use the same camera geometry as the
    # deployment runners (run_fcp_mpc / run_sqp_mpc), or the CP envelope is
    # calibrated under a different residual distribution than it is deployed
    # against.  Replaces the R=eye(3), t=0 placeholder and 615/320/240
    # intrinsics (2026-08-14).
    camera_intrinsics, camera_extrinsics = detection_camera_model()

    lidar_detector = Detector()
    # Frustum camera localization (default since 2026-08-24, same default as
    # the deployment runners).  Calibration MUST use the same camera
    # localization as deployment (exchangeability): pass --no-frustum-camera
    # here iff the experiment runs will use it too.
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
    # permanently above is_dynamic's 0.5 gate.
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
    )

    if teleop is not None:
        # Joystick-driven collection: no planner at all; the command comes
        # from the joystick (Jackal PS4 convention: deadman L1, turbo R1),
        # exactly like the mapping node. The /joy subscriber is created once
        # here and never unregistered (ROS I/O rule); a joystick dropout only
        # zeroes the command via JoyTeleop's timeout.
        controller = None
        teleop_ctl = JoyTeleop(joy_timeout=0.5)
        rospy.Subscriber(teleop['joy_topic'], Joy, teleop_ctl.joy_cb,
                         queue_size=5)
    else:
        teleop_ctl = None
        controller = SqpMPC(
            n_steps=prediction_len,
            dt=dt,
            min_linear_x=MIN_LINEAR_X,
            max_linear_x=MAX_LINEAR_X,
            min_angular_z=MIN_ANGULAR_Z,
            max_angular_z=MAX_ANGULAR_Z,
            robot_rad=robot_rad,
            obstacle_rad=obstacle_rad,
            safety_margin=0.05,
            weight_goal=1.0,
            weight_terminal=10.0,
            weight_control=0.01,
            weight_smoothness=0.1,
            tsdf_trunc=10.0,
            max_dynamic_obs=10,
            max_iter=200,
            jit=False,
            max_linear_acc=_acc_or_none(max_lin_acc),
            max_angular_acc=_acc_or_none(max_ang_acc),
            ics_brake=bool(ics_brake),
        )
        print("Acceleration limits: linear %s, angular %s"
              % ("%.2f m/s^2" % max_lin_acc if _acc_or_none(max_lin_acc) else "OFF",
                 "%.2f rad/s^2" % max_ang_acc if _acc_or_none(max_ang_acc) else "OFF"))

    # ── static map prior (localization-only mode) ─────────────────────
    # Calibration logs are collected while planning against the same saved
    # static map the deployment runners use, so train and test conditions
    # match. Dynamic obstacles stay online; the map is never conformalized.
    # Resolved BEFORE Robot() so a bad --static-map fails fast, not after the
    # whole sensor stack has come up.
    static_map_obj = None
    if use_static_map:
        if static_map_path is not None:
            static_map_obj = load_static_map_any(static_map_path)
            if static_map_obj is None:
                raise RuntimeError(
                    "--static-map %s could not be loaded as a static map "
                    "(missing/corrupt pickle, or neither a static map nor a "
                    "cp_cache with a 'static_map' key)." % static_map_path)
            print("Static map: %s" % static_map_path)
        else:
            auto_path = find_latest_static_map()
            if auto_path is not None:
                static_map_obj = load_static_map_any(auto_path)
                if static_map_obj is not None:
                    print("Static map: auto-detected %s" % auto_path)
                else:
                    rospy.logwarn(
                        "Newest fcp/maps pickle %s is not a usable static map; "
                        "ignoring it and mapping online." % auto_path)
            else:
                rospy.logwarn(
                    "No static map found under fcp/maps/; collecting with "
                    "ONLINE mapping only. Build one with "
                    "`python -m fcp.run_joystick_mapping`.")

    r = rospy.Rate(1.0 / dt)
    robot = Robot(**(pose_source or {}))

    if static_map_obj is not None:
        seed_xy = None
        if robot.ordered_state is not None:
            seed_xy = np.asarray(robot.ordered_state[:2], dtype=float)
        n_seeded = local_map.load_static(
            static_map_obj, robot_xy=seed_xy, persistent=True)
        print("Static map prior seeded: %d occupied cells (persistent)" % n_seeded)

    # Static-map background subtraction, same as the runners: calibration
    # must see the same detection stream the deployed pipeline sees.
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

    # --no-drive (teleop): an external teleop (e.g. the Jackal bluetooth pad)
    # owns /cmd_vel -- this node must not publish even zeros, so no command
    # publisher/timer is created at all. Everything else is unchanged.
    drive = teleop is None or teleop.get('drive', True)
    cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10) if drive else None
    last_cmd = {'linear_x': 0.0, 'angular_z': 0.0}

    def publish_cmd(linear_x, angular_z):
        linear_x = float(linear_x)
        angular_z = float(angular_z)
        last_cmd['linear_x'] = linear_x
        last_cmd['angular_z'] = angular_z
        if cmd_pub is None:
            return
        robot.sim(linear_x, angular_z)

        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        cmd_pub.publish(msg)

    def republish_cmd(_event):
        # Teleop pulls the LIVE joystick state here (not last_cmd), so a
        # deadman release stops the robot within one timer tick (50 ms)
        # even while the perception loop is busy.
        if teleop_ctl is not None:
            lin, ang = teleop_ctl.command()
            last_cmd['linear_x'], last_cmd['angular_z'] = lin, ang
        else:
            lin, ang = last_cmd['linear_x'], last_cmd['angular_z']
        msg = Twist()
        msg.linear.x = lin
        msg.angular.z = ang
        if rospy.is_shutdown():
            return
        try:
            cmd_pub.publish(msg)
        except rospy.ROSException:      # topic closed during Ctrl-C teardown
            pass

    cmd_timer = (rospy.Timer(rospy.Duration(0.05), republish_cmd)
                 if cmd_pub is not None else None)

    if teleop is not None:
        print('TELEOP collection on %s%s: Ctrl-C stops the run, saves the '
              'log, and continues to the cache build.'
              % (teleop['joy_topic'],
                 ' (driving: hold the deadman button)' if drive
                 else ' -- record only, external teleop drives (--no-drive)'))

    infeasible_count = 0
    collision_count = 0

    buffer = DataBuffer(labels=['detect', 'track', 'predict', 'info', 'pos_x', 'pos_y', 'orient_z', 'cmd_linear_x',
                                'cmd_angular_z', 'timestamp', 'goal',
                                'rgb_image', 'lidar_points', 'occupancy_map', 'timing',
                                'sqp_info'])
    frame = 0

    sim_time_target = rospy.Time(0) + rospy.Duration(7.5)
    while rospy.Time.now() < sim_time_target:
        rospy.sleep(0.05)

    try:
        while not rospy.is_shutdown():
            print('[frame %d]' % frame, end='')
            time_per_step = time.time()

            if robot.pcd is None or robot.ordered_state is None or robot.velocity is None:
                rospy.loginfo('Waiting for sensor data...')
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

            reached = (goal is not None
                       and np.abs(position_x - goal[0]) < 0.3
                       and np.abs(position_y - goal[1]) < 0.3)
            if reached:
                print('*Goal reached!')
                publish_cmd(0.0, 0.0)
                robot.pause()
                r.sleep()
                break

            map_time = time.time()
            raw_world_points = Detector.get_world_points(
                robot.pcd, transformation, effective_range=15.0, voxel_size=0.1
            )
            local_map.update(sensor_xy, raw_world_points)
            map_time = time.time() - map_time

            detect_time = time.time()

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
            detection_res = obj_detector(
                pcd=robot.pcd,
                obstacles=[],
                transformation=transformation,
                camera_result=cam_result,
                background_mask=background_mask,
                split_merged=split_merged_clusters,
            )

            tracking_trajectories, object_types = obj_tracker(detection_res)
            dynamic_obs = {
                obj_id: traj for obj_id, traj in tracking_trajectories.items()
                if object_types.get(obj_id) == 'dynamic'
            }

            detect_time = time.time() - detect_time

            if dynamic_obs:
                initial_positions = np.array([traj[-1, :2] for traj in dynamic_obs.values()])
                distances_sq = np.sum((initial_positions - robot_xy) ** 2, axis=-1) ** 0.5
                collisions = distances_sq <= robot_rad + obstacle_rad + 0.1
                if np.any(collisions):
                    print('collision detected')
                    collision_count += int(np.sum(collisions))

            pred_start = time.time()
            prediction_res = obj_predictor(dynamic_obs)
            pred_time = time.time() - pred_start

            begin = time.time()
            if controller is None:
                velocity = teleop_ctl.command()
                info = {'feasible': True, 'mode': 'teleop'}
            else:
                velocity, info = controller(
                    pos_x=position_x,
                    pos_y=position_y,
                    orientation_z=orientation_z,
                    predictions=prediction_res,
                    goal=goal,
                    local_map=local_map,
                )
            comp_time = time.time() - begin

            if not info['feasible']:
                print('*No safe paths found, stopping robot movement for this frame.')
                cmd_linear_x, cmd_angular_z = 0.0, 0.0
                publish_cmd(cmd_linear_x, cmd_angular_z)
                robot.pause()
                if controller is not None:
                    controller.set_last_command(cmd_linear_x, cmd_angular_z)
                infeasible_count += 1
                r.sleep()
                continue

            cmd_linear_x, cmd_angular_z = velocity
            publish_cmd(cmd_linear_x, cmd_angular_z)
            time_per_step = time.time() - time_per_step
            print('pos_x: %.3f / pos_y: %.3f / orient_z: %.3f' % (position_x, position_y, orientation_z))
            print('lin. vel.: %.2f / ang. vel.: %.2f' % (cmd_linear_x, cmd_angular_z))

            # In lean mode keep an occupancy snapshot only every LEAN_OCC_EVERY
            # frames (enough for the zero-dynamic grid-frame fallback), and drop
            # RGB/lidar entirely -- the CP build never reads them.
            keep_occ = (not lean) or (frame % LEAN_OCC_EVERY == 0)
            datadict = {
                'detect': None if lean else detection_res,
                'track': {'trajectories': tracking_trajectories, 'object_types': object_types},
                'predict': prediction_res,
                'info': info,
                'pos_x': position_x,
                'pos_y': position_y,
                'orient_z': orientation_z,
                'cmd_linear_x': cmd_linear_x,
                'cmd_angular_z': cmd_angular_z,
                'timestamp': timestamp,
                'goal': goal,
                'rgb_image': None if lean else (
                    robot.rgb_image.copy()
                    if robot.camera_available and robot.rgb_image is not None else None),
                'lidar_points': None if lean else raw_world_points.copy(),
                'occupancy_map': {
                    'prob': local_map._get_occupancy_prob().copy(),
                    'origin': local_map.origin.copy(),
                    'resolution': local_map.resolution,
                    'occupied_threshold': local_map.occupied_threshold,
                } if keep_occ else None,
                'timing': {
                    'map': map_time,
                    'detect_track': detect_time,
                    'predict': pred_time,
                    'plan': comp_time,
                    'total': time_per_step,
                },
                'sqp_info': None if controller is None else {
                    'tsdf': controller.get_tsdf_data(),
                    **info.get('sqp_vis', {}),
                    'solver_iters': info.get('solver_iters', 0),
                    'solver_cost': info.get('cost', None),
                },
            }
            buffer.append(datadict=datadict)
            frame += 1
            if teleop is not None and frame >= int(teleop.get('max_frames', 3000)):
                # Cap open-ended teleop sessions. In full-log mode every frame
                # also keeps an RGB image, so this bounds robot memory; in lean
                # mode it just bounds the (small) log length.
                print('\nReached --teleop-max-frames=%d; stopping collection. '
                      'The log will be saved and the cache built.' % frame)
                publish_cmd(0.0, 0.0)
                break
            r.sleep()

    except KeyboardInterrupt:
        print('KeyboardInterrupt detected')
    except Exception as exc:
        # A crash mid-loop (e.g. a transient sensor glitch) must NOT throw away
        # the frames already collected. Swallow it here so the save + cache
        # build below still run, exactly like a clean Ctrl-C. The save lives
        # after this try/except on purpose, so it is reached in every exit path
        # (max-frames break, Ctrl-C, or crash).
        import traceback as _traceback
        n_so_far = len(buffer.data.get('pos_x', []))
        print('\nCollection loop crashed: %s' % exc)
        _traceback.print_exc()
        print('Saving the %d frames collected so far, then building the cache.'
              % n_so_far)
    finally:
        publish_cmd(0.0, 0.0)
        if cmd_timer is not None:
            cmd_timer.shutdown()
        robot.pause()
        if hasattr(robot, '_cmd_thread_stop') and hasattr(robot, '_cmd_thread'):
            robot.stop_cmd_thread()
        async_camera.stop()

    datetime_str = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    output_dirpath = os.path.join('outputs', datetime_str)
    vis_dirpath = os.path.join(output_dirpath, 'vis')
    os.makedirs(output_dirpath, exist_ok=True)
    data_filepath = os.path.join(output_dirpath, 'data.pkl')
    buffer.save(path=data_filepath)
    # Which predictor produced the logged predictions (2026-11-14): a cache
    # built from this log calibrates THAT predictor (read back by
    # fcp.prediction.factory.log_predictor at --build-only time).
    with open(os.path.join(output_dirpath, 'predictor.txt'), 'w') as f:
        f.write('%s\n' % predictor)
    return data_filepath, buffer, vis_dirpath


def build_cp_cache_from_logs(
    log_paths,
    out_cache,
    horizon,
    grid_box,
    grid_H,
    grid_W,
    map_size,
    world_center_x,
    world_center_y,
    alpha,
    test_size,
    random_state,
    p_base,
    k_mix,
    cov_jitter,
    max_calibration_samples,
    zero_fill=True,
    predictor='linear',
):
    """Build a dynamic CP cache from hardware logs.

    ``zero_fill`` (default True): every frame that saw no moving obstacle is
    added as an identically-zero residual sample, so the envelope is calibrated
    for MARGINAL coverage over all frames.  In a sparse-traffic setting (a
    hallway where pedestrians pass only occasionally) those empty frames
    dominate and pull the conformal quantile toward zero, washing the envelope
    out.  Pass ``zero_fill=False`` to calibrate ONLY on pedestrian-present
    scenarios -- coverage then becomes conditional on "a pedestrian is present",
    which is exactly the case the safety margin has to handle, and the envelope
    is no longer diluted by empty corridor time.
    """
    calibration_source = 'dynamic_sdf' if zero_fill else 'dynamic_sdf_pedestrian_only'
    try:
        print('Building dynamic CP cache: gathering prediction/future pairs...')
        dataset = _gather_dataset_from_logs(log_paths, horizon)
        all_points = []
        for scene in dataset['prediction'].values():
            for traj in scene.values():
                arr = np.asarray(traj, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    all_points.append(arr[:, :2])
        for scene in dataset['future'].values():
            for traj in scene.values():
                arr = np.asarray(traj, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    all_points.append(arr[:, :2])

        if len(all_points) == 0:
            raise RuntimeError('Could not infer global workspace because no trajectory points were found in logs.')

        stacked = np.concatenate(all_points, axis=0)
        xmin = float(np.min(stacked[:, 0]))
        xmax = float(np.max(stacked[:, 0]))
        ymin = float(np.min(stacked[:, 1]))
        ymax = float(np.max(stacked[:, 1]))
        auto_world_center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5], dtype=np.float32)

        if grid_box is None:
            xspan = xmax - xmin
            yspan = ymax - ymin
            grid_box = float(max(map_size, xspan, yspan))

        if world_center_x is None or world_center_y is None:
            world_center = auto_world_center
        else:
            world_center = np.array([world_center_x, world_center_y], dtype=np.float32)

        print('Building dynamic CP cache: computing residual fields on %dx%d grid...' % (grid_H, grid_W))
        _, _, Xg, Yg = build_grid(grid_box, grid_H, grid_W)
        residuals = _compute_residuals_from_dataset(
            dataset,
            Xg=Xg,
            Yg=Yg,
            world_center=world_center,
            horizon=horizon,
        )
        if zero_fill:
            residuals = _append_zero_dynamic_residual_samples(
                log_paths,
                residuals=residuals,
                horizon=horizon,
                grid_H=grid_H,
                grid_W=grid_W,
            )
        else:
            print('Pedestrian-only calibration: %d dynamic scenarios, '
                  'no empty-frame zero padding.' % residuals.shape[0])
        residuals = _limit_calibration_samples(
            residuals,
            max_calibration_samples=max_calibration_samples,
            random_state=random_state,
        )
        print('Building dynamic CP cache: fitting functional CP with %d residual samples...' % residuals.shape[0])
        updated_params = get_envelopes_function(
            residuals,
            p_base=p_base,
            K=k_mix,
            alpha=alpha,
            test_size=test_size,
            random_state=random_state,
            n_jobs=-1,  # fit horizon indices in parallel; per-task deterministic
                        # (fixed random_state) + ordered results => identical output
            backend='loky',
            cov_jitter=cov_jitter,
        )
        g_upper_grid = None
        print('Building dynamic CP cache: functional CP fit finished.')
    except RuntimeError as exc:
        if "No usable prediction/future pairs were found" not in str(exc):
            raise
        calibration_source = 'zero_dynamic_sdf'
        grid_box, world_center = _infer_zero_dynamic_grid_frame(
            log_paths,
            map_size=map_size,
            grid_box=grid_box,
            world_center_x=world_center_x,
            world_center_y=world_center_y,
        )
        updated_params, g_upper_grid = _build_zero_dynamic_cp_params(
            horizon=horizon,
            grid_H=grid_H,
            grid_W=grid_W,
            p_base=p_base,
        )
        print('No moving-object prediction/future pairs found; saving zero dynamic CP cache.')

    _save_cp_cache(
        out_cache=out_cache,
        cp_params=updated_params,
        g_upper_grid=g_upper_grid,
        grid_box=grid_box,
        grid_H=grid_H,
        grid_W=grid_W,
        world_center=world_center,
        calibration_source=calibration_source,
        predictor=predictor,
    )


def _load_log_dict(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise ValueError('%s does not contain a dictionary log.' % path)
    return data


def _save_cp_cache(
    out_cache,
    cp_params,
    g_upper_grid,
    grid_box,
    grid_H,
    grid_W,
    world_center,
    calibration_source,
    predictor='linear',
):
    out_dir = os.path.dirname(out_cache)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_cache, 'wb') as f:
        pickle.dump(
            {
                'cp_params': cp_params,
                'g_upper_grid': g_upper_grid,
                'grid_box': float(grid_box),
                'grid_H': int(grid_H),
                'grid_W': int(grid_W),
                'world_center': np.asarray(world_center, dtype=np.float32),
                'calibration_source': calibration_source,
                # runners refuse a cache of another predictor (2026-11-14)
                'predictor': predictor,
            },
            f,
        )


def _infer_zero_dynamic_grid_frame(log_paths, map_size, grid_box, world_center_x, world_center_y):
    if world_center_x is not None and world_center_y is not None:
        world_center = np.array([world_center_x, world_center_y], dtype=np.float32)
        return float(map_size if grid_box is None else grid_box), world_center

    mins = []
    maxs = []
    for path in log_paths:
        data = _load_log_dict(path)
        for occ in data.get('occupancy_map', []):
            if not isinstance(occ, dict):
                continue
            if 'prob' not in occ or 'origin' not in occ or 'resolution' not in occ:
                continue
            prob = np.asarray(occ['prob'], dtype=np.float32)
            if prob.ndim != 2 or prob.size == 0:
                continue
            origin = np.asarray(occ['origin'], dtype=np.float32).reshape(2,)
            resolution = float(occ['resolution'])
            extent = np.array(prob.shape, dtype=np.float32) * resolution
            mins.append(origin)
            maxs.append(origin + extent)

    if mins:
        mins = np.asarray(mins, dtype=np.float32)
        maxs = np.asarray(maxs, dtype=np.float32)
        lower = np.min(mins, axis=0)
        upper = np.max(maxs, axis=0)
        world_center = ((lower + upper) * 0.5).astype(np.float32)
        if grid_box is None:
            span = upper - lower
            grid_box = float(max(map_size, span[0], span[1]))
        return float(grid_box), world_center

    return float(map_size if grid_box is None else grid_box), np.zeros(2, dtype=np.float32)


def _build_zero_dynamic_cp_params(horizon, grid_H, grid_W, p_base):
    D = int(grid_H * grid_W)
    p_eff = max(1, int(min(p_base, D)))
    phi_basis = np.zeros((p_eff, D), dtype=np.float32)
    mean = np.zeros((D,), dtype=np.float32)
    coeff_upper = np.zeros((p_eff,), dtype=np.float32)
    params = [
        CPStepParameters(
            t_idx=t_idx,
            phi_basis=phi_basis.copy(),
            mean=mean.copy(),
            epsilon=0.0,
            coeff_upper=coeff_upper.copy(),
            p_eff=p_eff,
        )
        for t_idx in range(int(horizon))
    ]
    g_upper_grid = None
    return params, g_upper_grid


def _limit_calibration_samples(residuals, max_calibration_samples, random_state):
    if residuals.shape[0] == 1:
        print('Only one residual sample found; duplicating it so train/calibration split can run.')
        residuals = np.concatenate([residuals, residuals.copy()], axis=0)
    if max_calibration_samples is None or int(max_calibration_samples) <= 0:
        return residuals
    max_calibration_samples = int(max_calibration_samples)
    if residuals.shape[0] <= max_calibration_samples:
        return residuals
    rng = np.random.default_rng(int(random_state))
    keep = np.sort(rng.choice(residuals.shape[0], size=max_calibration_samples, replace=False))
    print(
        'Using %d/%d residual samples for CP calibration to keep cache building bounded.'
        % (max_calibration_samples, residuals.shape[0])
    )
    return residuals[keep]


def _append_zero_dynamic_residual_samples(log_paths, residuals, horizon, grid_H, grid_W):
    n_candidate_frames = 0
    for path in log_paths:
        data = _load_log_dict(path)
        n_frames = len(data.get('predict', []))
        n_candidate_frames += max(0, n_frames - int(horizon))

    n_dynamic_samples = int(residuals.shape[0])
    n_zero = max(0, n_candidate_frames - n_dynamic_samples)
    if n_zero == 0:
        print('Dynamic CP residual samples: %d/%d candidate frames.' % (n_dynamic_samples, n_candidate_frames))
        return residuals

    zeros = np.zeros((n_zero, int(horizon), int(grid_H), int(grid_W)), dtype=np.float32)
    print(
        'Dynamic CP residual samples: %d dynamic + %d zero no-moving samples = %d/%d candidate frames.'
        % (n_dynamic_samples, n_zero, n_dynamic_samples + n_zero, n_candidate_frames)
    )
    return np.concatenate([residuals, zeros], axis=0)


def main():
    parser = argparse.ArgumentParser(
        description='Collect hardware logs with SQP-MPC and optionally build a CP cache offline.'
    )
    parser.add_argument('--goal_x', type=float, default=6.0)
    parser.add_argument('--goal_y', type=float, default=-6.0)
    parser.add_argument('--map_resolution', type=float, default=0.1)
    parser.add_argument('--map_size', type=float, default=30.0)
    parser.add_argument('--cp-grid-H', type=int, default=128,
                        help='CP calibration grid height. Keep this smaller than the local map grid for fast cache building.')
    parser.add_argument('--cp-grid-W', type=int, default=128,
                        help='CP calibration grid width. Keep this smaller than the local map grid for fast cache building.')
    parser.add_argument('--max-calibration-samples', type=int, default=80,
                        help='Maximum residual-field samples used for CP fitting. Use <=0 to disable subsampling.')
    parser.add_argument('--save-visualization', action='store_true',
                        help='Render collected log visualization after saving the cache. Disabled by default because it can be slow.')
    parser.add_argument('--horizon', '--prediction-len', '--prediction_len',
                        dest='horizon', type=int, default=12)
    parser.add_argument('--out-cache', default=None,
                        help='Output CP cache path. If omitted, save under fcp/cp_cache/ with timestamp.')
    parser.add_argument('--grid-box', type=float, default=None,
                        help='Global CP grid side length. Defaults to map_size or inferred trajectory span.')
    parser.add_argument('--world-center-x', type=float, default=None,
                        help='Optional global CP grid center X. Defaults to inferred workspace center.')
    parser.add_argument('--world-center-y', type=float, default=None,
                        help='Optional global CP grid center Y. Defaults to inferred workspace center.')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--p-base', type=int, default=6)
    parser.add_argument('--test-size', type=float, default=0.3)
    parser.add_argument('--k-mix', type=int, default=7)
    parser.add_argument('--cov-jitter', type=float, default=1e-6)
    parser.add_argument('--random-state', type=int, default=0)
    parser.add_argument('--logs', nargs='*', default=None,
                        help='Optional existing log files for CP cache building.')
    parser.add_argument('--collect-only', action='store_true',
                        help='Only run SQP-MPC and collect a hardware log; do not build CP cache.')
    parser.add_argument('--build-only', action='store_true',
                        help='Only build CP cache from --logs; do not run SQP-MPC collection.')
    parser.add_argument('--static-map', type=str, default=None,
                        help='Prebuilt static map pickle (from fcp.run_joystick_mapping) used '
                             'while collecting. If omitted, auto-detect the newest fcp/maps/*.pkl.')
    parser.add_argument('--no-static-map', action='store_true',
                        help='Collect with online mapping only (legacy behaviour).')
    parser.add_argument('--robust-tracker', action='store_true',
                        help='Huber-weighted Kalman update in the tracker: a '
                             'detection whose normalised innovation exceeds '
                             'c=%g pulls the track proportionally less, so one '
                             'centroid snap does not swing the velocity. Use '
                             'with --tuned-tracker.' % ROBUST_HUBER_C)
    add_predictor_arg(parser)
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
    parser.add_argument('--no-background-mask', action='store_true',
                        help='Disable static-map background subtraction in the '
                             'detector (see fcp.run_fcp_mpc).')
    parser.add_argument('--no-frustum-camera', action='store_true',
                        help='Restore the legacy camera localization (depth '
                             'median over [0.3, 8.0] m) instead of the default '
                             'frustum mode (lidar ranging + ~2 m trusted-depth '
                             'truncation, fcp/detection/frustum_localizer.py). '
                             'Calibration must match deployment perception: '
                             'pass it here iff the experiment runs use it.')
    parser.add_argument('--teleop', action='store_true',
                        help='Collect while joystick-driving (like the mapping run) '
                             'instead of the autonomous SQP-MPC drive: no goal, '
                             'Ctrl-C ends the run and builds the cache. Perception '
                             'and logging are identical to the SQP mode.')
    parser.add_argument('--joy-topic', type=str, default='/joy',
                        help="Joy topic for --teleop (Jackal bluetooth pad: "
                             "/bluetooth_teleop/joy).")
    parser.add_argument('--no-drive', action='store_true',
                        help='With --teleop: record only; an external teleop '
                             '(e.g. the Jackal bluetooth pad) drives, this node '
                             'never publishes /cmd_vel.')
    parser.add_argument('--teleop-max-frames', type=int, default=3000,
                        help='Stop a --teleop collection after this many frames '
                             '(default 3000 ~10 min at 5 Hz). With lean logging '
                             '(the teleop default) this can be raised a lot -- '
                             '~6 KB/frame, so 1 h ~= 18000 frames ~= 110 MB.')
    parser.add_argument('--lean-log', action='store_true',
                        help='Store only the CP-build inputs (predict/track/pose), '
                             'dropping RGB/lidar/per-frame occupancy. ~100x less '
                             'RAM/disk; safe for long unattended runs. Default ON '
                             'for --teleop unless --save-visualization.')
    parser.add_argument('--full-log', action='store_true',
                        help='Force full per-frame logging (RGB/occupancy) even '
                             'in --teleop mode; needed only to visualize later.')
    parser.add_argument('--pedestrian-only', action='store_true',
                        help='Calibrate the CP envelope ONLY on frames where a '
                             'pedestrian was present, skipping the empty-frame '
                             'zero padding. Use for sparse-traffic sites (a mostly '
                             'empty hallway) where empty frames would otherwise '
                             'wash the envelope out; coverage becomes conditional '
                             'on a pedestrian being present.')
    parser.add_argument('--max-lin-acc', type=float, default=0.5,
                        help='Linear acceleration limit on the SQP-MPC command [m/s^2] '
                             '(default 0.5; 0 = unlimited/legacy). Ignored with --teleop.')
    parser.add_argument('--max-ang-acc', type=float, default=1.0,
                        help='Angular acceleration limit on the SQP-MPC command [rad/s^2] '
                             '(default 1.0; 0 = unlimited/legacy).')
    parser.add_argument('--ics-brake', action='store_true', help='Inevitable-collision-state guard for the rate-limited robot: every plan must admit the rate-feasible stop from its terminal state without hitting the static map (braking tail), and the dynamic evasion budget Delta_i is re-derived for the bounded angular acceleration. Needs --max-lin-acc/--max-ang-acc > 0.')
    add_pose_source_args(parser)

    args = parser.parse_args()

    # disable_signals: Ctrl-C raises KeyboardInterrupt inside the collection
    # loop instead of tearing rospy down first, so the final zero-command and
    # the log save/cache build all happen over LIVE connections (same pattern
    # as the mapping node). Ctrl-C is the normal way to end a --teleop run.
    # --build-only is pure offline log processing: no node, no master needed
    # (init_node without a master silently retries forever).
    if not args.build_only:
        rospy.init_node('hw_cp_cache_collector', anonymous=True,
                        disable_signals=True)

    if args.collect_only and args.build_only:
        raise ValueError('Use at most one of --collect-only or --build-only.')
    prediction_len = args.horizon

    log_paths = list(args.logs) if args.logs else []
    visualization_jobs = []

    if not args.build_only and not log_paths:
        goal = None if args.teleop else np.array([args.goal_x, args.goal_y])
        teleop_cfg = None
        if args.teleop:
            teleop_cfg = {
                'joy_topic': args.joy_topic,
                'drive': not args.no_drive,
                'max_frames': args.teleop_max_frames,
            }
        # Lean logging: default ON for a teleop collection (bounds RAM/disk so a
        # long unattended run is safe), OFF when the user asks for a dashboard
        # (--save-visualization needs the heavy per-frame RGB/occupancy). Force
        # either way with --lean-log / --full-log.
        if args.lean_log and args.full_log:
            raise ValueError('Use at most one of --lean-log or --full-log.')
        if args.lean_log:
            lean = True
        elif args.full_log:
            lean = False
        else:
            lean = bool(args.teleop and not args.save_visualization)
        if lean and args.save_visualization:
            raise ValueError('--save-visualization needs full logging; drop it '
                             'or pass --full-log (memory-heavy for long runs).')
        if args.teleop:
            n_cap = int(args.teleop_max_frames)
            if lean:
                mb = n_cap * 0.006  # ~6 KB/frame (predict+track+pose+sparse occ)
                print('Lean logging ON: storing only predict/track/pose (the CP '
                      'build inputs). ~%d frames -> ~%.0f MB RAM/disk; safe to '
                      'leave running. No per-frame dashboard afterwards.'
                      % (n_cap, mb))
            else:
                gb = n_cap * 0.0013 / 1.0  # ~1.3 MB/frame with camera RGB
                print('FULL logging (RGB/occupancy every frame): ~%d frames -> '
                      '~%.1f GB RAM+disk with camera. Fine for a short test; for '
                      'a long unattended run use lean logging (drop '
                      '--save-visualization or pass --lean-log).' % (n_cap, gb))
        log_path, log_buffer, vis_dirpath = collect_log(
            goal,
            map_resolution=args.map_resolution,
            map_size=args.map_size,
            prediction_len=prediction_len,
            static_map_path=args.static_map,
            use_static_map=not args.no_static_map,
            use_background_mask=not args.no_background_mask,
         split_merged_clusters=args.split_merged_clusters,
         tuned_tracker=args.tuned_tracker, robust_tracker=args.robust_tracker,
         predictor=args.predictor,
         frustum_camera=not args.no_frustum_camera,
            pose_source=pose_source_kwargs(args),
            teleop=teleop_cfg,
            max_lin_acc=args.max_lin_acc, max_ang_acc=args.max_ang_acc,
            ics_brake=args.ics_brake,
            lean=lean,
        )
        log_paths = [log_path]
        visualization_jobs.append((log_buffer, vis_dirpath))

    if args.collect_only:
        grid_H = int(args.cp_grid_H)
        grid_W = int(args.cp_grid_W)
        cp_cache_dir = os.path.join('fcp', 'cp_cache')
        os.makedirs(cp_cache_dir, exist_ok=True)
        out_cache = args.out_cache
        if out_cache is None:
            timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            out_cache = os.path.join(
                cp_cache_dir,
                'hw_H%d_G%dx%d_a%.3f_p%d_k%d_%s.pkl'
                % (prediction_len, grid_H, grid_W, args.alpha, args.p_base, args.k_mix, timestamp),
            )
        build_cp_cache_from_logs(
            log_paths=log_paths,
            out_cache=out_cache,
            horizon=prediction_len,
            grid_box=args.grid_box,
            grid_H=grid_H,
            grid_W=grid_W,
            map_size=args.map_size,
            world_center_x=args.world_center_x,
            world_center_y=args.world_center_y,
            alpha=args.alpha,
            test_size=args.test_size,
            random_state=args.random_state,
            p_base=args.p_base,
            k_mix=args.k_mix,
            cov_jitter=args.cov_jitter,
            max_calibration_samples=args.max_calibration_samples,
            zero_fill=not args.pedestrian_only,
            predictor=resolve_log_predictor(log_paths, args.predictor),
        )
        print('Collected hardware log(s): %s' % ', '.join(log_paths))
        print('Saved CP cache to %s' % out_cache)
        if args.save_visualization:
            for log_buffer, vis_dirpath in visualization_jobs:
                visualize(buffer=log_buffer, dirpath=vis_dirpath)
        # Everything is saved -- only now shut rospy down (disable_signals).
        rospy.signal_shutdown('hw cp cache collection finished')
        return

    if not log_paths:
        raise ValueError('No logs available. Provide --logs or run without --build-only.')

    grid_H = int(args.cp_grid_H)
    grid_W = int(args.cp_grid_W)
    cp_cache_dir = os.path.join('fcp', 'cp_cache')
    os.makedirs(cp_cache_dir, exist_ok=True)
    out_cache = args.out_cache
    if out_cache is None:
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        out_cache = os.path.join(
            cp_cache_dir,
            'hw_H%d_G%dx%d_a%.3f_p%d_k%d_%s.pkl'
            % (prediction_len, grid_H, grid_W, args.alpha, args.p_base, args.k_mix, timestamp),
        )

    build_cp_cache_from_logs(
        log_paths=log_paths,
        out_cache=out_cache,
        horizon=prediction_len,
        grid_box=args.grid_box,
        grid_H=grid_H,
        grid_W=grid_W,
        map_size=args.map_size,
        world_center_x=args.world_center_x,
        world_center_y=args.world_center_y,
        alpha=args.alpha,
        test_size=args.test_size,
        random_state=args.random_state,
        p_base=args.p_base,
        k_mix=args.k_mix,
        cov_jitter=args.cov_jitter,
        max_calibration_samples=args.max_calibration_samples,
        zero_fill=not args.pedestrian_only,
        predictor=resolve_log_predictor(log_paths, args.predictor),
    )
    print('Saved CP cache to %s' % out_cache)
    if args.save_visualization:
        for log_buffer, vis_dirpath in visualization_jobs:
            visualize(buffer=log_buffer, dirpath=vis_dirpath)
    # Everything is saved -- only now shut rospy down (disable_signals).
    rospy.signal_shutdown('hw cp cache collection finished')


if __name__ == '__main__':
    main()
