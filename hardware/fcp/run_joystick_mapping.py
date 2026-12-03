"""Joystick-driven mapping run: drive the Jackal by joystick, fuse a STATIC
occupancy map online, and save it for localization-only experiment runs.

This is the mapping half of the map-then-localize split: instead of every
experiment run re-mapping the workspace from scratch (SLAM-style), you drive
the robot around ONCE with this node, save the fused static map, and the
experiment runners (``run_fcp_mpc`` / ``run_fcp_mpc_soft`` / ``run_sqp_mpc`` /
``collect_hw_cp_cache``) then load it as a persistent prior and only localize
against it -- dynamic obstacles are still integrated online, but the static
structure comes from the saved map.

The run needs an odometry/SLAM node to say where the robot is while it drives;
**FAST-LIO2 is the current one** (lidar-inertial, no 2D projection -- the
reason a long corridor is mappable at all), DLIO is the legacy alternative:

    # FAST-LIO2 mapping (roslaunch launch/hw_mapping_fastlio.launch first)
    python -m fcp.run_joystick_mapping --localization fastlio-slam \\
        --out fcp/maps/hallway.pkl

While driving, per frame at ``dt``: pose + Ouster scan ->
``LocalOccupancyMap.update`` -> ``StaticMapFuser.add_frame`` (occupancy voting
in the absolute world frame, so transient pedestrians are filtered out by
``min_vote_frac``).  The fused map is saved

  * every ``--autosave-sec`` seconds (atomic tmp+rename, a crash can never
    corrupt the map),
  * whenever the save button is pressed (default: button 2),
  * and once more on shutdown (Ctrl-C), together with a preview PNG and a
    ``data.pkl`` mapping log that ``fcp/tools/static_map.py`` can re-fuse
    offline with different vote fractions.

Every save also exports the map in the ROS ``map_server`` format
(``<out>.pgm`` + ``<out>.yaml``, disable with ``--no-ros-map``) so a 2D
localizer (AMCL) can load it directly; the served ``map`` frame coincides with
the mapping run's world frame (the SLAM node's start pose), i.e. the frame the
planner's static-map prior and CP envelope live in.

**A 3D map is saved alongside it** -- ``<out>.pcd`` -- and that is what the
deployed localization stack actually matches against
(``fcp.localization.fastlio_localization_node``, which publishes ``map ->
odom`` like AMCL but registers full 3D scans, because a horizontal slice of a
long corridor does not constrain the along-corridor direction).  It is built
by accumulating the SLAM node's world-frame registered cloud
(``--pcd-source topic``, FAST-LIO2's ``/cloud_registered``), so it saves
incrementally and works with any backend; ``--pcd-source dlio`` keeps the old
``save_pcd`` service call, and ``auto`` (default) picks by pose source.  One
mapping run therefore still produces every map the site needs: 2D prior +
map_server export + 3D .pcd.

Teleop follows the Jackal PS4 convention: hold the deadman button (default 4 =
L1) and steer with the left stick; the turbo button (default 5 = R1) raises
the speed cap.  Commands are republished at 20 Hz from a timer so the Jackal
motor watchdog never times out while the map fusion is busy.

Network/socket care: every ROS publisher/subscriber is created exactly once at
startup and never unregistered while running -- a joystick dropout or a failed
save only zeroes the velocity command, it never tears down a connection.  Map
saving is plain local file I/O in the main loop and touches no socket.  The
node runs with ``disable_signals=True`` and handles Ctrl-C itself, so the
final map save, the DLIO pcd export, and the zero-velocity command all happen
while the ROS connections are still alive; only then is rospy shut down.

Joystick note: the /joy publisher should autorepeat (e.g. ``rosrun joy
joy_node _autorepeat_rate:=20``; Jackal's bluetooth_teleop already does).
With a publish-on-change-only joystick the ``--joy-timeout`` deadman guard
zeroes a held-constant command after 0.5 s and the robot stutters.

Usage (on the robot, with DLIO + Ouster running):
    python -m fcp.run_joystick_mapping --out fcp/maps/hallway.pkl
    # drive with the existing Jackal bluetooth teleop instead of this node:
    python -m fcp.run_joystick_mapping --no-drive --joy-topic /bluetooth_teleop/joy
"""

import argparse
import os
import threading
import time
from datetime import datetime

import numpy as np
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy

from fcp.robot import Robot
from fcp.ros_common.geometry import sensor_transformation
from fcp.pose_source import add_pose_source_args, pose_source_kwargs
from fcp.detection.detector import Detector
from fcp.detection.local_map import LocalOccupancyMap
from fcp.tools.static_map import (
    DEFAULT_MAPS_DIR,
    StaticMapFuser,
    export_map_server,
    plot_static_map,
    save_static_map,
)
from fcp.utils import DataBuffer

MIN_LINEAR_X = -0.7
MAX_LINEAR_X = 0.7
MIN_ANGULAR_Z = -0.7
MAX_ANGULAR_Z = 0.7

# DLIO (run in SLAM mode during mapping) can export its accumulated 3D point
# cloud map via a save_pcd service; that .pcd is the input for the upcoming
# map-based localization node (candidate: hdl_localization).  The service name
# depends on the launch namespace, so 'auto' probes the usual ones.
DLIO_SAVE_PCD_CANDIDATES = [
    '/jackal/dlio/map_node/save_pcd',
    '/jackal/dlio_map/save_pcd',
    '/robot/dlio_map/save_pcd',
    '/dlio_map/save_pcd',
]


def export_dlio_pcd(save_dir, leaf_size, service_name='auto'):
    """Ask DLIO's map node to write its 3D map (dlio_map.pcd) into save_dir.

    Uses rosservice's dynamic typing so the DLIO srv Python bindings need not
    be importable here.  Failures only warn -- the 2D static map is already
    saved independently, and no ROS connection is torn down either way.
    """
    try:
        import rosservice
    except ImportError as exc:
        print("rosservice unavailable (%s); skipping DLIO pcd export." % exc)
        return False
    candidates = (DLIO_SAVE_PCD_CANDIDATES if service_name == 'auto'
                  else [service_name])
    resolved = None
    for cand in candidates:
        try:
            if rosservice.get_service_type(cand):
                resolved = cand
                break
        except Exception:
            continue
    if resolved is None:
        print("DLIO save_pcd service not found (tried: %s); skipping 3D map "
              "export. Is DLIO running in SLAM mode?" % ", ".join(candidates))
        return False
    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    try:
        _, resp = rosservice.call_service(resolved, [float(leaf_size), save_dir])
        ok = bool(getattr(resp, 'success', True))
        print("DLIO 3D map export via %s -> %s/dlio_map.pcd (leaf %.2f m): %s"
              % (resolved, save_dir, leaf_size, "ok" if ok else "FAILED"))
        return ok
    except Exception as exc:
        print("DLIO save_pcd call failed: %s" % exc)
        return False


def probe_dlio_pcd(service_name='auto'):
    """Startup check: is the save_pcd service up AND its srv type importable?

    rosservice resolves srv classes by importing the DLIO package, so a shell
    without the DLIO workspace sourced would only fail at save time -- warn
    loudly now instead of after a full mapping session."""
    try:
        import rosservice
    except ImportError:
        print("WARNING: rosservice not importable -- DLIO pcd export will be "
              "skipped (2D static map is unaffected).")
        return
    candidates = (DLIO_SAVE_PCD_CANDIDATES if service_name == 'auto'
                  else [service_name])
    for cand in candidates:
        try:
            if not rosservice.get_service_type(cand):
                continue
        except Exception:
            continue
        try:
            rosservice.get_service_class_by_name(cand)
            print("DLIO save_pcd service ready: %s" % cand)
        except Exception as exc:
            print("WARNING: DLIO save_pcd service %s exists but its srv type "
                  "cannot be loaded (%s). Source the DLIO catkin workspace in "
                  "this shell or the 3D pcd export will fail." % (cand, exc))
        return
    print("WARNING: no DLIO save_pcd service found yet (tried: %s). The 3D "
          "pcd export will be retried at save time; the 2D static map is "
          "unaffected." % ", ".join(candidates))


class JoyTeleop:
    """Latest-joystick-state holder with deadman gating.

    The ``/joy`` callback only stores state (never publishes, never raises),
    so a flaky joystick link can never stall or kill the ROS I/O threads.
    """

    def __init__(self, axis_linear=1, axis_angular=0,
                 enable_button=4, turbo_button=5, save_button=2,
                 scale_linear=0.4, scale_angular=0.5,
                 turbo_scale_linear=0.7, turbo_scale_angular=0.7,
                 joy_timeout=0.5):
        self.axis_linear = axis_linear
        self.axis_angular = axis_angular
        self.enable_button = enable_button
        self.turbo_button = turbo_button
        self.save_button = save_button
        self.scale_linear = scale_linear
        self.scale_angular = scale_angular
        self.turbo_scale_linear = turbo_scale_linear
        self.turbo_scale_angular = turbo_scale_angular
        self.joy_timeout = joy_timeout

        self._cmd = (0.0, 0.0)
        self._last_joy_time = None
        self._save_was_down = False
        self.save_requested = False

    @staticmethod
    def _get(seq, idx):
        return float(seq[idx]) if 0 <= idx < len(seq) else 0.0

    def joy_cb(self, msg):
        try:
            axes, buttons = msg.axes, msg.buttons
            self._last_joy_time = time.time()

            # Save button: rising edge -> request a save (handled in the main
            # loop, never inside this callback).
            save_down = self._get(buttons, self.save_button) > 0.5
            if save_down and not self._save_was_down:
                self.save_requested = True
            self._save_was_down = save_down

            if self._get(buttons, self.enable_button) <= 0.5:
                self._cmd = (0.0, 0.0)  # deadman released -> stop
                return
            turbo = self._get(buttons, self.turbo_button) > 0.5
            s_lin = self.turbo_scale_linear if turbo else self.scale_linear
            s_ang = self.turbo_scale_angular if turbo else self.scale_angular
            lin = np.clip(self._get(axes, self.axis_linear) * s_lin,
                          MIN_LINEAR_X, MAX_LINEAR_X)
            ang = np.clip(self._get(axes, self.axis_angular) * s_ang,
                          MIN_ANGULAR_Z, MAX_ANGULAR_Z)
            self._cmd = (float(lin), float(ang))
        except Exception as exc:  # never let a bad message kill the callback
            rospy.logwarn_throttle(5.0, "joy callback error: %s" % exc)
            self._cmd = (0.0, 0.0)

    def command(self):
        """(linear_x, angular_z), zeroed if the joystick went silent."""
        if (self._last_joy_time is None
                or time.time() - self._last_joy_time > self.joy_timeout):
            return 0.0, 0.0
        return self._cmd


def resolve_pcd_source(args):
    """Which 3D-map export to use ('topic' / 'dlio' / 'none').

    'auto' follows the pose source: a DLIO run keeps the legacy save_pcd
    service call, anything else (FAST-LIO2 and friends) accumulates the
    registered cloud here.  Explicit --pcd-source / --no-pcd always win, so
    every existing command line behaves exactly as before."""
    if args.no_pcd:
        return 'none'
    if args.pcd_source != 'auto':
        return args.pcd_source
    return 'dlio' if 'dlio' in (args.pose_topic or '').lower() else 'topic'


class CloudMapper:
    """Subscriber that folds a world-frame registered cloud into a 3D map.

    Lives for the whole run (the subscriber is never unregistered, per the
    hardware ROS I/O rule); a malformed cloud only warns.  Saving is plain
    file I/O and takes the same lock, so an autosave never races the callback.
    """

    def __init__(self, topic, voxel, max_voxels, min_hits):
        from fcp.mapping.cloud_accumulator import CloudAccumulator
        from fcp.ros_common.pointcloud2 import pointcloud2_to_xyz
        from sensor_msgs.msg import PointCloud2

        self._to_xyz = pointcloud2_to_xyz
        self.acc = CloudAccumulator(voxel=voxel, max_voxels=max_voxels)
        self.min_hits = int(min_hits)
        self.topic = topic
        self.lock = threading.Lock()
        self.n_msgs = 0
        rospy.Subscriber(topic, PointCloud2, self._cb, queue_size=2)
        print("3D map: accumulating %s at %.2f m voxels (min hits %d)."
              % (topic, voxel, self.min_hits))

    def _cb(self, msg):
        try:
            pts = self._to_xyz(msg)
            with self.lock:
                self.acc.add_points(pts)
                self.n_msgs += 1
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "3D cloud callback error: %s" % exc)

    def save(self, out_path):
        """Write the accumulated map next to the 2D map. Never raises."""
        try:
            with self.lock:
                if self.acc.n_frames == 0:
                    print("  3D map: no clouds received on %s yet -- is the SLAM "
                          "node publishing it?" % self.topic)
                    return None
                self.acc.save(out_path, min_hits=self.min_hits)
                summary = self.acc.summary()
            print("  3D map -> %s  (%s)" % (out_path, summary))
            return out_path
        except Exception as exc:   # the 2D map is already saved; never abort
            print("  3D map save failed: %s" % exc)
            return None


def main(args):
    dt = args.dt

    teleop = JoyTeleop(
        axis_linear=args.axis_linear, axis_angular=args.axis_angular,
        enable_button=args.enable_button, turbo_button=args.turbo_button,
        save_button=args.save_button,
        scale_linear=args.scale_linear, scale_angular=args.scale_angular,
        turbo_scale_linear=args.turbo_scale_linear,
        turbo_scale_angular=args.turbo_scale_angular,
        joy_timeout=args.joy_timeout,
    )

    local_map = LocalOccupancyMap(
        resolution=args.map_resolution,
        map_size=args.map_size,
        log_odds_hit=0.7,
        log_odds_miss=-0.4,
        log_odds_max=5.0,
        log_odds_min=-2.0,
        occupied_threshold=0.6,
        decay_factor=0.97,
        max_ray_samples=300,
    )
    fuser = StaticMapFuser(min_vote_frac=args.min_vote_frac)

    # ── ROS I/O: created once, never unregistered while running ──────────
    rospy.Subscriber(args.joy_topic, Joy, teleop.joy_cb, queue_size=5)

    cmd_pub = None
    if not args.no_drive:
        cmd_pub = rospy.Publisher(args.cmd_vel_topic, Twist, queue_size=10)

        def republish_cmd(_event):
            lin, ang = teleop.command()
            msg = Twist()
            msg.linear.x = lin
            msg.angular.z = ang
            cmd_pub.publish(msg)

        # 20 Hz keeps the Jackal motor watchdog fed while fusion is busy.
        cmd_timer = rospy.Timer(rospy.Duration(0.05), republish_cmd)
    else:
        cmd_timer = None
        print("--no-drive: recording only; drive with your own teleop.")

    robot = Robot(**pose_source_kwargs(args))  # blocks until pose + points stream

    pcd_source = resolve_pcd_source(args)
    cloud_mapper = None
    if pcd_source == 'dlio':
        probe_dlio_pcd(args.dlio_save_pcd_service)
    elif pcd_source == 'topic':
        cloud_mapper = CloudMapper(args.pcd_topic, args.pcd_voxel,
                                   args.pcd_max_voxels, args.pcd_min_hits)
    else:
        print("3D pcd map export disabled (--pcd-source none).")

    # ── output locations ─────────────────────────────────────────────────
    # A relative --out is anchored at the REPO ROOT, not the shell's CWD:
    # otherwise re-running `--out fcp/maps/x.pkl` from inside fcp/maps would
    # nest a fresh fcp/maps/ level per run (fcp/maps/fcp/maps/...).
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    datetime_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    if args.out:
        out_path = (args.out if os.path.isabs(args.out)
                    else os.path.join(repo_root, args.out))
    else:
        out_path = os.path.join(DEFAULT_MAPS_DIR, "static_map_%s.pkl" % datetime_str)
    out_path = os.path.normpath(out_path)
    print("Static map will be saved to: %s" % out_path)
    output_dirpath = os.path.join("outputs", datetime_str + "_mapping")

    buffer = DataBuffer(labels=[
        'pos_x', 'pos_y', 'orient_z', 'timestamp',
        'cmd_linear_x', 'cmd_angular_z', 'lidar_points', 'occupancy_map',
    ])

    def save_map(reason):
        """Fuse-so-far -> atomic pickle. Pure file I/O; touches no socket."""
        if fuser.n_frames == 0:
            print("[save skipped: no frames fused yet]")
            return None
        static_map = fuser.finalize(
            build_sdf=True,
            min_observations=args.min_obs,
            min_component_cells=args.min_component_cells,
        )
        save_static_map(static_map, out_path)
        print("\n[%s] saved static map -> %s  (%dx%d @ %.2f m, %d static cells, "
              "%d frames)" % (reason, out_path,
                              static_map["n_cells"][0], static_map["n_cells"][1],
                              static_map["resolution"],
                              static_map["n_static_cells"],
                              static_map["source_frames"]))
        if not args.no_ros_map:
            try:
                pgm, yml = export_map_server(
                    static_map, os.path.splitext(out_path)[0])
                print("  AMCL map_server export -> %s + %s" % (pgm, yml))
            except Exception as exc:  # pkl is already saved; never abort a run
                print("  AMCL map_server export failed (pkl is saved): %s" % exc)
        return static_map

    def save_3d_map():
        """3D point-cloud map next to the 2D one -- the prior the 3D
        localization node matches live scans against.  Named after the 2D map
        (``<out>.pcd``) so a site's maps stay one bundle; the DLIO service
        path keeps its historical ``dlio_map.pcd`` name."""
        if cloud_mapper is not None:
            return cloud_mapper.save(os.path.splitext(out_path)[0] + ".pcd")
        if pcd_source == 'dlio':
            return export_dlio_pcd(os.path.dirname(os.path.abspath(out_path)),
                                   args.pcd_leaf_size, args.dlio_save_pcd_service)
        return None

    r = rospy.Rate(1.0 / dt)
    frame = 0
    last_autosave = time.time()
    static_map = None
    # Frozen-pose guard: if the commanded velocity is nonzero but the pose
    # never changes, the localization source (DLIO) is stuck and every scan
    # is being fused at the same spot -- the map would be garbage.
    frozen_pose_frames = 0
    last_pose = None

    print("Joystick mapping: hold button %d (deadman) to drive, button %d "
          "saves the map. Autosave every %.0f s -> %s"
          % (args.enable_button, args.save_button, args.autosave_sec, out_path))

    try:
        while not rospy.is_shutdown():
            if robot.pcd is None or robot.ordered_state is None:
                rospy.loginfo_throttle(2.0, "Waiting for sensor data...")
                r.sleep()
                continue

            position_x, position_y, orientation_z, timestamp = robot.ordered_state
            # The cloud is in the lidar frame: perception and the map rays
            # use the lidar's pose (robot pose + base_link -> os_sensor
            # lever arm from tf; see Robot.sensor_offset).  robot_xy stays
            # the robot (base_link) position for planning and logging.
            transformation = sensor_transformation(
                position_x, position_y, orientation_z, robot.sensor_offset)
            robot_xy = np.array([position_x, position_y])
            sensor_xy = np.array([transformation['position_x'],
                                  transformation['position_y']])

            raw_world_points = Detector.get_world_points(
                robot.pcd, transformation, effective_range=15.0, voxel_size=0.1
            )
            local_map.update(sensor_xy, raw_world_points)

            # Occupancy voting in the absolute world frame (same rule as the
            # offline fcp/tools/static_map.py batch tool). The observe-radius
            # gate keeps long dwells from diluting out-of-lidar-range walls.
            fuser.add_frame(
                local_map._get_occupancy_prob(),
                local_map.origin,
                local_map.resolution,
                local_map.occupied_threshold,
                robot_xy=robot_xy,
                observe_radius=args.observe_radius,
            )

            cmd_linear_x, cmd_angular_z = teleop.command()
            n_logged = len(buffer.data['pos_x'])
            if (not args.no_log and frame % args.log_every == 0
                    and n_logged < args.max_log_frames):
                if n_logged == args.max_log_frames - 1:
                    print("Mapping log reached --max-log-frames=%d; further "
                          "frames are fused but not logged." % args.max_log_frames)
                buffer.append(datadict={
                    'pos_x': position_x,
                    'pos_y': position_y,
                    'orient_z': orientation_z,
                    'timestamp': timestamp,
                    'cmd_linear_x': cmd_linear_x,
                    'cmd_angular_z': cmd_angular_z,
                    'lidar_points': raw_world_points.copy(),
                    'occupancy_map': {
                        'prob': local_map._get_occupancy_prob().copy(),
                        'origin': local_map.origin.copy(),
                        'resolution': local_map.resolution,
                        'occupied_threshold': local_map.occupied_threshold,
                    },
                })

            pose_now = (position_x, position_y, orientation_z)
            if last_pose is not None and pose_now == last_pose \
                    and (abs(cmd_linear_x) > 0.05 or abs(cmd_angular_z) > 0.05):
                frozen_pose_frames += 1
            elif pose_now != last_pose:
                frozen_pose_frames = 0
            last_pose = pose_now
            if frozen_pose_frames > 0 and frozen_pose_frames % 25 == 0:
                rospy.logwarn(
                    "POSE FROZEN for %d frames while driving -- the "
                    "odometry source (%s) is not updating. Scans are "
                    "being fused at one spot; this map will be INVALID. "
                    "Check the SLAM node (IMU/lidar input) before continuing."
                    % (frozen_pose_frames, args.pose_topic))

            if frame % 25 == 0:
                print("[frame %d] pos (%.2f, %.2f) yaw %.2f | cmd (%.2f, %.2f) "
                      "| fused %d frames"
                      % (frame, position_x, position_y, orientation_z,
                         cmd_linear_x, cmd_angular_z, fuser.n_frames))

            if teleop.save_requested:
                teleop.save_requested = False
                static_map = save_map("button") or static_map
                save_3d_map()
                last_autosave = time.time()
            elif time.time() - last_autosave >= args.autosave_sec:
                static_map = save_map("autosave") or static_map
                # Autosaving the 3D map too keeps the pair on disk consistent;
                # the DLIO service path stays button/shutdown-only (a service
                # call re-serializes DLIO's whole map).
                if cloud_mapper is not None:
                    save_3d_map()
                last_autosave = time.time()

            frame += 1
            r.sleep()

    except KeyboardInterrupt:
        print('KeyboardInterrupt detected')
    finally:
        # The node was started with disable_signals=True, so rospy is STILL
        # ALIVE here: the stop command, the final save, and the DLIO pcd
        # export all go out over live connections before we shut down.
        if cmd_timer is not None:
            cmd_timer.shutdown()
        if cmd_pub is not None:
            stop = Twist()
            for _ in range(3):  # a few repeats so the watchdog latches zero
                cmd_pub.publish(stop)
                robot.pause()
                time.sleep(0.05)
        else:
            robot.pause()

        static_map = save_map("shutdown") or static_map
        # 3D map for the localization node
        # (fcp/localization/fastlio_localization_node.py).
        save_3d_map()

        if static_map is not None:
            png = os.path.splitext(out_path)[0] + "_preview.png"
            try:
                plot_static_map(static_map, png)
                print("Saved preview -> %s" % png)
            except Exception as exc:
                print("Preview plot failed (map itself is saved): %s" % exc)

        if not args.no_log and len(buffer.data['pos_x']) > 0:
            os.makedirs(output_dirpath, exist_ok=True)
            data_filepath = os.path.join(output_dirpath, 'data.pkl')
            buffer.save(path=data_filepath)
            print("Saved mapping log -> %s  (re-fuse offline with "
                  "`python -m fcp.tools.static_map --logs %s`)"
                  % (data_filepath, data_filepath))

        # Everything is saved -- now shut rospy down cleanly.
        rospy.signal_shutdown('mapping run finished')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=str, default=None,
                        help='Static map output path '
                             '(default: fcp/maps/static_map_<timestamp>.pkl).')
    parser.add_argument('--dt', type=float, default=0.2,
                        help='Mapping loop period in seconds (default 0.2).')
    parser.add_argument('--map_resolution', type=float, default=0.1,
                        help='Occupancy grid resolution in meters (default 0.1).')
    parser.add_argument('--map_size', type=float, default=30.0,
                        help='Local occupancy grid side length in meters (default 30).')
    parser.add_argument('--min-vote-frac', type=float, default=0.3,
                        help='Cell is static iff occupied in >= this fraction of '
                             'observing frames (default 0.3).')
    parser.add_argument('--min-obs', type=int, default=5,
                        help='Cell needs >= this many observed frames before it can '
                             'be voted static; kills sparse-observation speckles '
                             '(default 5).')
    parser.add_argument('--min-component-cells', type=int, default=3,
                        help='Drop static blobs smaller than this many cells '
                             '(default 3; walls are long, 1-2 cell blobs are noise).')
    parser.add_argument('--autosave-sec', type=float, default=30.0,
                        help='Autosave the fused map every N seconds (default 30).')
    parser.add_argument('--log-every', type=int, default=5,
                        help='Record every Nth frame into the mapping data.pkl '
                             '(default 5 => ~1 Hz; bounds memory).')
    parser.add_argument('--max-log-frames', type=int, default=1200,
                        help='Stop logging after this many frames (~20 min at 1 Hz; '
                             'fusion continues). Bounds RAM on the robot (default 1200).')
    parser.add_argument('--no-log', action='store_true',
                        help='Skip the data.pkl mapping log (map is still saved).')
    parser.add_argument('--observe-radius', type=float, default=15.0,
                        help='Only cells within this range of the robot count as '
                             'observed for map voting (matches the 15 m lidar '
                             'effective range; 0 disables the gate).')
    # Teleop wiring (defaults follow the Jackal PS4 convention).
    parser.add_argument('--joy-topic', type=str, default='/joy')
    parser.add_argument('--cmd-vel-topic', type=str, default='/cmd_vel')
    parser.add_argument('--no-drive', action='store_true',
                        help='Do not publish /cmd_vel; record while an external '
                             'teleop (e.g. Jackal bluetooth) drives.')
    parser.add_argument('--axis-linear', type=int, default=1,
                        help='Joy axis for linear velocity (default 1 = left stick Y).')
    parser.add_argument('--axis-angular', type=int, default=0,
                        help='Joy axis for angular velocity (default 0 = left stick X).')
    parser.add_argument('--enable-button', type=int, default=4,
                        help='Deadman button; hold to drive (default 4 = L1).')
    parser.add_argument('--turbo-button', type=int, default=5,
                        help='Turbo button (default 5 = R1).')
    parser.add_argument('--save-button', type=int, default=2,
                        help='Button that saves the map (default 2 = triangle/X).')
    parser.add_argument('--scale-linear', type=float, default=0.4)
    parser.add_argument('--scale-angular', type=float, default=0.5)
    parser.add_argument('--turbo-scale-linear', type=float, default=0.7)
    parser.add_argument('--turbo-scale-angular', type=float, default=0.7)
    parser.add_argument('--joy-timeout', type=float, default=0.5,
                        help='Zero the command if no /joy message for this many '
                             'seconds (default 0.5).')
    parser.add_argument('--no-ros-map', action='store_true',
                        help='Skip the ROS map_server (.pgm/.yaml) export that '
                             'AMCL loads; only the .pkl is saved.')
    # 3D pcd map export -- the prior map the 3D localization node matches
    # against (fcp/localization/fastlio_localization_node.py).
    parser.add_argument('--pcd-source', choices=('auto', 'topic', 'dlio', 'none'),
                        default='auto',
                        help="How to produce the 3D .pcd map: 'topic' accumulates "
                             "the SLAM node's world-frame registered cloud here "
                             "(FAST-LIO2 /cloud_registered; works with any "
                             "backend and saves incrementally), 'dlio' calls "
                             "DLIO's save_pcd service (legacy), 'none' skips it. "
                             "'auto' (default) = 'dlio' when the pose source is "
                             "DLIO, else 'topic'.")
    parser.add_argument('--pcd-topic', type=str, default='/cloud_registered',
                        help="World-frame registered cloud for --pcd-source topic "
                             "(default: FAST-LIO2's /cloud_registered).")
    parser.add_argument('--pcd-voxel', type=float, default=0.1,
                        help='Voxel size (m) of the accumulated 3D map '
                             '(--pcd-source topic; default 0.1).')
    parser.add_argument('--pcd-min-hits', type=int, default=1,
                        help='Drop 3D map voxels observed fewer than this many '
                             'times (--pcd-source topic). 2-3 filters people out '
                             'of a slow survey drive; default 1 keeps everything.')
    parser.add_argument('--pcd-max-voxels', type=int, default=8_000_000,
                        help='Memory ceiling for the accumulated 3D map.')
    parser.add_argument('--no-pcd', action='store_true',
                        help='Skip the 3D .pcd map entirely (same as '
                             '--pcd-source none).')
    parser.add_argument('--pcd-leaf-size', type=float, default=0.2,
                        help='Voxel leaf size (m) for the DLIO pcd export (default 0.2).')
    parser.add_argument('--dlio-save-pcd-service', type=str, default='auto',
                        help="DLIO save_pcd service name; 'auto' probes common "
                             "namespaces (default).")
    add_pose_source_args(parser)
    # disable_signals: Ctrl-C raises KeyboardInterrupt in the main loop instead
    # of killing rospy first, so the shutdown save/export still has live
    # connections (see the module docstring).
    rospy.init_node('joystick_mapping', anonymous=True, disable_signals=True)
    main(parser.parse_args())
