"""3D map-based localization node: FAST-LIO2 odometry + ICP against a prebuilt
point-cloud map, publishing ``map -> odom`` exactly like AMCL.

    python -m fcp.localization.fastlio_localization_node \
        --map fcp/maps/hallway.pcd --init-x 0 --init-y 0 --init-yaw 0

Why this exists
---------------
The site this repo now targets is a **long indoor corridor**.  A 2D scan
matcher (AMCL on a horizontal lidar slice) sees two parallel lines there: the
measurement likelihood is flat along the corridor, so the filter's along-axis
estimate is pure wheel odometry and drifts until a door or junction shows up.
That drift lands directly on the planner, because the static-map prior and the
CP envelope grid are both expressed in the map frame.

FAST-LIO2 fixes the *odometry* half (lidar-inertial, no per-scan 2D
projection), but FAST-LIO2 alone is SLAM: its frame starts wherever the robot
booted and it has no notion of the prebuilt map.  This node adds the missing
half — it estimates the alignment ``map <- camera_init`` between FAST-LIO2's
odometry frame and the mapping run's 3D map, and republishes it as the
``map -> odom`` transform.

What that buys, concretely:

* **Nothing downstream changes.**  The tf tree stays ``map -> odom ->
  base_link``, so every runner keeps using ``--pose-msg tf`` with the wheel
  odometry for velocity — the same flags the AMCL path uses.  Swapping the
  localizer is a launch-time decision, not a code change.
* **The map frame is the mapping frame.**  Goals, scenario manifests, the
  static-map prior and the CP grid all keep their coordinates.
* **Degeneracy is handled explicitly** rather than hidden in a particle
  cloud: see ``fcp.localization.map_matcher``.

ROS I/O rule (as for every hardware runner in this repo): publishers and
subscribers are created once at startup and never unregistered mid-run.  A
failed match, a stale cloud or a dropped odometry message only *stops updating*
the transform — the last good one keeps being published, so localization
degrades to odometry instead of vanishing.

Inputs
------
``--odom-topic``   FAST-LIO2 ``/Odometry``       (pose of ``body`` in ``camera_init``)
``--cloud-topic``  FAST-LIO2 ``/cloud_registered`` (deskewed scan, ``camera_init`` frame)
``--wheel-odom-topic`` the base's own odometry   (pose of ``base_link`` in ``odom``)
``/initialpose``   RViz "2D Pose Estimate", to (re)seed the filter

Output
------
``/tf``: ``map -> odom``  (20 Hz by default)
``/fastlio_localization/pose``    PoseWithCovarianceStamped in the map frame
``/fastlio_localization/status``  one-line health string (match rate, fitness,
                                  which axes are degenerate)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from collections import deque

import numpy as np
import rospy
from geometry_msgs.msg import (PoseWithCovarianceStamped, TransformStamped)
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from fcp.localization.map_matcher import (
    MapMatcher, angle_diff, flatten_to_planar, make_transform,
    matrix_from_quat, quat_from_matrix, transform_to_xyyaw)
from fcp.mapping.pcd_io import read_pcd_xyz
from fcp.ros_common.pointcloud2 import pointcloud2_to_xyz


def _pose_to_matrix(pose) -> np.ndarray:
    """4x4 transform from a geometry_msgs/Pose."""
    T = matrix_from_quat(pose.orientation.x, pose.orientation.y,
                         pose.orientation.z, pose.orientation.w)
    T[0, 3] = pose.position.x
    T[1, 3] = pose.position.y
    T[2, 3] = pose.position.z
    return T


class FastLIOLocalization:
    """Keeps the ``map <- odometry-frame`` alignment and broadcasts it."""

    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()

        # ── prior map ────────────────────────────────────────────────────
        t0 = time.time()
        map_points = read_pcd_xyz(args.map, max_points=args.map_max_points)
        self.matcher = MapMatcher(
            map_points,
            voxel=args.voxel,
            crop_radius=args.crop_radius,
            max_corr_dist=args.max_corr_dist,
            min_fitness=args.min_fitness,
            max_rmse=args.max_rmse,
            max_jump_xy=args.max_jump_xy,
            max_jump_yaw=args.max_jump_yaw,
            deg_lambda=args.deg_lambda,
            planar=not args.no_planar,
        )
        rospy.loginfo("Prior map %s: %d points -> %d map voxels @ %.2f m (%.1f s)",
                      args.map, map_points.shape[0],
                      self.matcher.map_pts.shape[0], args.voxel, time.time() - t0)

        # ── state ────────────────────────────────────────────────────────
        # T_map_slam: alignment of the SLAM (FAST-LIO camera_init) frame to the
        # prior map.  This is the ONLY thing ICP estimates; everything else is
        # read off the incoming messages.
        self.T_map_slam = make_transform(0.0, 0.0, 0.0)
        self.T_slam_body = None      # latest FAST-LIO odometry
        self.T_odom_base = None      # latest wheel odometry
        self.T_body_base = np.linalg.inv(
            make_transform(args.body_x, args.body_y, args.body_yaw, z=args.body_z))
        self.cloud = None            # latest registered scan (SLAM frame)
        self.cloud_stamp = None
        # Recent registered scans for re-localization submaps.  All clouds
        # live in the SLAM (camera_init) frame, which is drift-free over a
        # few seconds and independent of the (possibly lost) map alignment,
        # so accumulating is plain concatenation.
        self.cloud_history = deque()   # (stamp, subsampled pts)
        self.have_fix = False        # a match has been accepted at least once
        self.pending_init = None     # (x, y, yaw) waiting for the first scan
        self.n_match = 0
        self.n_reject = 0
        self.consecutive_reject = 0
        self.last_result = None
        self.last_match_time = None
        self.n_reloc = 0             # auto-relocalization attempts / successes
        self.n_reloc_ok = 0
        self._last_reloc_attempt = 0.0

        if args.init_pose is not None:
            self.pending_init = tuple(args.init_pose)
            rospy.loginfo("Seeding from --init-pose x=%.2f y=%.2f yaw=%.2f",
                          *self.pending_init)
        else:
            rospy.loginfo("No --init-pose: assuming the run starts at the map "
                          "origin (identity). Use RViz '2D Pose Estimate' "
                          "(/initialpose) to reseed.")

        # ── ROS I/O: created once, never unregistered ────────────────────
        self.tf_pub = rospy.Publisher('/tf', TFMessage, queue_size=10)
        self.pose_pub = rospy.Publisher(
            '~pose', PoseWithCovarianceStamped, queue_size=5)
        self.status_pub = rospy.Publisher('~status', String, queue_size=5)
        rospy.Subscriber(args.odom_topic, Odometry, self._slam_odom_cb, queue_size=20)
        rospy.Subscriber(args.cloud_topic, PointCloud2, self._cloud_cb, queue_size=2)
        rospy.Subscriber(args.wheel_odom_topic, Odometry, self._wheel_odom_cb,
                         queue_size=20)
        rospy.Subscriber('/initialpose', PoseWithCovarianceStamped,
                         self._initialpose_cb, queue_size=2)

        # Broadcast at a fixed rate, independent of the match rate: the pose
        # source in every runner polls tf at 20 Hz, and the wheel odometry
        # inside the chain is what keeps it smooth between matches.
        self.tf_timer = rospy.Timer(rospy.Duration(1.0 / max(args.publish_rate, 1.0)),
                                    self._publish_tf)
        self.status_timer = rospy.Timer(rospy.Duration(2.0), self._publish_status)
        # ICP runs in its own thread: a match takes 50-200 ms and must never
        # stall the broadcast timer.
        self.stop = threading.Event()
        self.icp_thread = threading.Thread(target=self._icp_loop, daemon=True)

    # ── callbacks (store only; never raise, never block) ─────────────────
    def _slam_odom_cb(self, msg):
        try:
            T = _pose_to_matrix(msg.pose.pose)
            with self.lock:
                self.T_slam_body = T
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "slam odom callback error: %s", exc)

    def _wheel_odom_cb(self, msg):
        try:
            T = _pose_to_matrix(msg.pose.pose)
            with self.lock:
                self.T_odom_base = T
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "wheel odom callback error: %s", exc)

    def _cloud_cb(self, msg):
        try:
            pts = pointcloud2_to_xyz(msg)
            stamp = msg.header.stamp.to_sec()
            window = self.args.relocalize_window
            sub = pts
            if window > 0.0 and pts.shape[0] > 4000:
                sub = pts[np.linspace(0, pts.shape[0] - 1, 4000,
                                      dtype=np.int64)]
            with self.lock:
                self.cloud = pts
                self.cloud_stamp = stamp
                if window > 0.0:
                    self.cloud_history.append((stamp, sub))
                    while (self.cloud_history
                           and stamp - self.cloud_history[0][0] > window):
                        self.cloud_history.popleft()
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "cloud callback error: %s", exc)

    def _initialpose_cb(self, msg):
        """RViz 2D Pose Estimate: reseed the alignment on the next scan."""
        try:
            T = _pose_to_matrix(msg.pose.pose)
            x, y, yaw = transform_to_xyyaw(T)
            with self.lock:
                self.pending_init = (x, y, yaw)
            rospy.loginfo("/initialpose received: x=%.2f y=%.2f yaw=%.2f "
                          "(re-seeding on the next scan)", x, y, yaw)
        except Exception as exc:
            rospy.logwarn("initialpose callback error: %s", exc)

    # ── the estimate ─────────────────────────────────────────────────────
    def _seed(self, x, y, yaw):
        """Set T_map_slam so that the robot's map pose becomes (x, y, yaw)."""
        with self.lock:
            T_slam_body = self.T_slam_body
        if T_slam_body is None:
            return False
        T_slam_base = T_slam_body @ self.T_body_base
        T_map_slam = make_transform(x, y, yaw) @ np.linalg.inv(T_slam_base)
        with self.lock:
            self.T_map_slam = flatten_to_planar(T_map_slam) \
                if not self.args.no_planar else T_map_slam
        return True

    # ── ICP loop ─────────────────────────────────────────────────────────
    def _icp_loop(self):
        period = 1.0 / max(self.args.icp_rate, 0.1)
        last_stamp = None
        while not self.stop.is_set() and not rospy.is_shutdown():
            start = time.time()
            with self.lock:
                cloud = self.cloud
                stamp = self.cloud_stamp
                pending = self.pending_init
                T_map_slam = self.T_map_slam.copy()
                have_odom = self.T_slam_body is not None
            if cloud is None or not have_odom or stamp == last_stamp:
                self.stop.wait(max(0.02, period - (time.time() - start)))
                continue
            last_stamp = stamp

            try:
                if pending is not None:
                    self._handle_seed(pending, cloud)
                else:
                    self._match(cloud, T_map_slam)
                    self._maybe_relocalize(cloud)
            except Exception as exc:   # a bad scan must not kill localization
                rospy.logwarn_throttle(5.0, "ICP iteration failed: %s", exc)
            self.stop.wait(max(0.02, period - (time.time() - start)))

    def _handle_seed(self, pending, cloud):
        """Apply a pending initial pose, optionally with a yaw sweep."""
        x, y, yaw = pending
        if not self._seed(x, y, yaw):
            return
        with self.lock:
            self.pending_init = None
            T_init = self.T_map_slam.copy()
        if self.args.init_search_radius > 0.0:
            res = self.matcher.multi_start(
                cloud, T_init,
                radius=self.args.init_search_radius,
                xy_step=self.args.init_xy_step,
                n_yaw=self.args.init_yaw_steps,
                yaw_span=self.args.init_yaw_span,
                min_margin=self.args.init_margin)
            rospy.loginfo("Multi-start init: %s -> %s", res.reason,
                          "ACCEPTED" if res.ok else "rejected (keeping the seed)")
        elif self.args.global_init:
            res = self.matcher.yaw_search(cloud, T_init, n_yaw=self.args.init_yaw_steps)
            rospy.loginfo("Global init: %d yaw hypotheses -> fitness %.2f, "
                          "rmse %.3f, %s", self.args.init_yaw_steps, res.fitness,
                          res.inlier_rmse, "ACCEPTED" if res.ok else "rejected")
        else:
            res = self.matcher.align(cloud, T_init,
                                     max_corr_dist=max(self.args.max_corr_dist, 2.0))
            rospy.loginfo("Seed refinement: fitness %.2f, rmse %.3f, %s",
                          res.fitness, res.inlier_rmse,
                          "ACCEPTED" if res.ok else "rejected (keeping the seed)")
        if res.ok:
            with self.lock:
                self.T_map_slam = res.T
                self.have_fix = True
                self.n_match += 1
                self.consecutive_reject = 0
                self.last_result = res
                self.last_match_time = time.time()

    def _match(self, cloud, T_map_slam):
        res = self.matcher.align(cloud, T_map_slam)
        with self.lock:
            self.last_result = res
            if res.ok:
                self.T_map_slam = res.T
                self.have_fix = True
                self.n_match += 1
                self.consecutive_reject = 0
                self.last_match_time = time.time()
            else:
                self.n_reject += 1
                self.consecutive_reject += 1
                rejects = self.consecutive_reject
        if not res.ok:
            level = rospy.logwarn if rejects >= self.args.reject_warn else rospy.loginfo
            level("scan-to-map match rejected (%d in a row): %s | fitness %.2f "
                  "rmse %.3f -- still publishing the last good transform "
                  "(odometry only)", rejects, res.reason, res.fitness,
                  res.inlier_rmse)

    def _maybe_relocalize(self, cloud):
        """Recover a lost filter with a multi-start search (opt-in).

        Triggered when matches have been rejected for ``--relocalize-after``
        seconds straight; retried at most once per that same interval.  Runs
        in the ICP thread, so a search only delays the next regular match --
        the broadcast timer keeps publishing the last good transform
        throughout.  An ambiguous search result changes nothing (the margin
        gate inside ``multi_start`` fails), so a symmetric corridor degrades
        to odometry instead of teleporting to a look-alike branch.
        """
        after = self.args.relocalize_after
        if after <= 0.0:
            return
        now = time.time()
        with self.lock:
            last = self.last_match_time
            lost = (self.have_fix and self.consecutive_reject > 0
                    and last is not None and now - last > after)
            T_init = self.T_map_slam.copy()
        if not lost or now - self._last_reloc_attempt < after:
            return
        self._last_reloc_attempt = now
        with self.lock:
            self.n_reloc += 1
            history = list(self.cloud_history)
        # Match an accumulated submap, not one scan: a single corridor scan
        # is mostly two parallel walls and shifted/flipped placements come
        # close in score; a few seconds of swath adds the junction/doorway
        # geometry that separates the basins.
        if len(history) > 1:
            cloud = np.concatenate([p for _, p in history])
        rospy.logwarn("no accepted match for %.0f s -- running multi-start "
                      "re-localization (radius %.1f m, %d-scan submap)",
                      now - last, self.args.relocalize_radius,
                      max(len(history), 1))
        res = self.matcher.multi_start(
            cloud, T_init,
            radius=self.args.relocalize_radius,
            xy_step=self.args.init_xy_step,
            n_yaw=self.args.init_yaw_steps,
            yaw_span=self.args.relocalize_yaw_span,
            min_margin=self.args.init_margin)
        if res.ok:
            with self.lock:
                self.T_map_slam = res.T
                self.n_match += 1
                self.n_reloc_ok += 1
                self.consecutive_reject = 0
                self.last_result = res
                self.last_match_time = time.time()
            rospy.logwarn("re-localization ACCEPTED: %s", res.reason)
        else:
            rospy.logwarn("re-localization failed (%s) -- still odometry-only, "
                          "will retry in %.0f s", res.reason, after)

    # ── output ───────────────────────────────────────────────────────────
    def _publish_tf(self, _event):
        """map -> odom (or map -> base_link with --publish-base-tf)."""
        with self.lock:
            T_map_slam = self.T_map_slam.copy()
            T_slam_body = self.T_slam_body
            T_odom_base = self.T_odom_base
            healthy = self.have_fix and self.consecutive_reject == 0
        if T_slam_body is None:
            return
        T_map_base = T_map_slam @ T_slam_body @ self.T_body_base

        if self.args.publish_base_tf:
            parent, child, T = self.args.map_frame, self.args.base_frame, T_map_base
        else:
            if T_odom_base is None:
                rospy.logwarn_throttle(
                    5.0, "no wheel odometry on %s yet -- cannot publish "
                    "%s -> %s (use --publish-base-tf if this robot has no "
                    "odom frame)", self.args.wheel_odom_topic,
                    self.args.map_frame, self.args.odom_frame)
                return
            parent, child = self.args.map_frame, self.args.odom_frame
            T = T_map_base @ np.linalg.inv(T_odom_base)
        if not self.args.no_planar:
            T = flatten_to_planar(T)

        msg = TransformStamped()
        # Post-date the transform like AMCL does: tf consumers interpolate up
        # to 'now', and a transform stamped in the past makes lookups at the
        # current time fail during the gap between publishes.
        msg.header.stamp = rospy.Time.now() + rospy.Duration(
            self.args.transform_tolerance)
        msg.header.frame_id = parent
        msg.child_frame_id = child
        msg.transform.translation.x = float(T[0, 3])
        msg.transform.translation.y = float(T[1, 3])
        msg.transform.translation.z = float(T[2, 3])
        qx, qy, qz, qw = quat_from_matrix(T)
        msg.transform.rotation.x, msg.transform.rotation.y = qx, qy
        msg.transform.rotation.z, msg.transform.rotation.w = qz, qw
        self.tf_pub.publish(TFMessage([msg]))

        pose = PoseWithCovarianceStamped()
        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = self.args.map_frame
        pose.pose.pose.position.x = float(T_map_base[0, 3])
        pose.pose.pose.position.y = float(T_map_base[1, 3])
        pose.pose.pose.position.z = float(T_map_base[2, 3])
        qx, qy, qz, qw = quat_from_matrix(T_map_base)
        pose.pose.pose.orientation.x, pose.pose.pose.orientation.y = qx, qy
        pose.pose.pose.orientation.z, pose.pose.pose.orientation.w = qz, qw
        # Rough, honest covariance: tight once matching, loose while the
        # estimate is odometry-only.
        var = 0.02 if healthy else 1.0
        cov = [0.0] * 36
        cov[0] = cov[7] = var
        cov[35] = var * 0.5
        pose.pose.covariance = cov
        self.pose_pub.publish(pose)

    def _publish_status(self, _event):
        with self.lock:
            res = self.last_result
            n_match, n_reject = self.n_match, self.n_reject
            n_reloc, n_reloc_ok = self.n_reloc, self.n_reloc_ok
            rejects = self.consecutive_reject
            last = self.last_match_time
            T_map_slam, T_slam_body = self.T_map_slam.copy(), self.T_slam_body
        T_map_base = (None if T_slam_body is None
                      else T_map_slam @ T_slam_body @ self.T_body_base)
        age = ("never" if last is None else "%.1fs" % (time.time() - last))
        if T_map_base is None:
            txt = "waiting for FAST-LIO odometry on %s" % self.args.odom_topic
        else:
            x, y, yaw = transform_to_xyyaw(T_map_base)
            txt = ("pose (%.2f, %.2f, %.2f rad) | matches %d, rejected %d "
                   "(%d in a row), last fix %s" % (x, y, yaw, n_match, n_reject, rejects, age))
            if n_reloc:
                txt += " | relocalized %d/%d" % (n_reloc_ok, n_reloc)
            if res is not None:
                txt += (" | fitness %.2f rmse %.3f | axis shrink %s%s"
                        % (res.fitness, res.inlier_rmse,
                           np.round(res.shrink, 2).tolist(),
                           " DEGENERATE" if any(res.degenerate) else ""))
        self.status_pub.publish(String(data=txt))
        if rejects >= self.args.reject_warn:
            rospy.logwarn_throttle(5.0, "LOCALIZATION UNHEALTHY: %s", txt)
        else:
            rospy.loginfo_throttle(10.0, "localization: %s", txt)

    # ── lifecycle ────────────────────────────────────────────────────────
    def spin(self):
        self.icp_thread.start()
        rospy.loginfo("3D localization running: matching %s against %s at %.1f Hz, "
                      "publishing %s -> %s at %.0f Hz.", self.args.cloud_topic,
                      os.path.basename(self.args.map), self.args.icp_rate,
                      self.args.map_frame,
                      self.args.base_frame if self.args.publish_base_tf
                      else self.args.odom_frame, self.args.publish_rate)
        try:
            rospy.spin()
        finally:
            # Stop the worker, but never unregister the publishers: other
            # nodes' tf listeners are watching this connection.
            self.stop.set()


def build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', required=True,
                    help='Prior 3D map (.pcd) from the mapping run.')
    ap.add_argument('--map-max-points', type=int, default=None,
                    help='Subsample the prior map to at most this many points '
                         'before voxelization (huge maps / low-RAM robot).')

    g = ap.add_argument_group('topics and frames')
    g.add_argument('--odom-topic', default='/Odometry',
                   help="FAST-LIO2's odometry (pose of body in its own world "
                        "frame). DLIO: /jackal/dlio/odom_node/odom.")
    g.add_argument('--cloud-topic', default='/cloud_registered',
                   help='Deskewed scan already registered into the odometry '
                        'frame (FAST-LIO2 /cloud_registered).')
    g.add_argument('--wheel-odom-topic', default='/jackal_velocity_controller/odom',
                   help='Base odometry defining odom -> base_link.')
    g.add_argument('--map-frame', default='map')
    g.add_argument('--odom-frame', default='odom')
    g.add_argument('--base-frame', default='base_link')
    g.add_argument('--publish-base-tf', action='store_true',
                   help='Publish map -> base_link directly instead of '
                        'map -> odom. ONLY when nothing else owns base_link '
                        "(no wheel odometry); two parents break the tf tree.")
    g.add_argument('--transform-tolerance', type=float, default=0.2,
                   help='Post-date published transforms by this many seconds '
                        '(AMCL does the same; covers the publish period).')

    g = ap.add_argument_group('sensor mounting (body -> base_link)')
    g.add_argument('--body-x', type=float, default=0.0,
                   help="x of FAST-LIO's body frame (its IMU) in base_link.")
    g.add_argument('--body-y', type=float, default=0.0)
    g.add_argument('--body-z', type=float, default=0.0)
    g.add_argument('--body-yaw', type=float, default=0.0)

    g = ap.add_argument_group('initialization')
    g.add_argument('--init-pose', type=float, nargs=3, default=None,
                   metavar=('X', 'Y', 'YAW'),
                   help='Robot pose in the map at startup. Omit to assume the '
                        'run starts at the map origin; RViz /initialpose '
                        'reseeds at any time.')
    g.add_argument('--global-init', action='store_true',
                   help='Sweep headings around the initial guess before the '
                        'first fix (needed when the heading is unknown).')
    g.add_argument('--init-yaw-steps', type=int, default=12,
                   help='Heading hypotheses for --global-init / the '
                        'multi-start searches.')
    g.add_argument('--init-search-radius', type=float, default=0.0,
                   help='Multi-start init: also search xy seeds within this '
                        'radius (m) of --init-pose, for start spots only known '
                        'to within metres. Accepts the best ICP fit only if it '
                        'clearly beats every distinct runner-up (see '
                        '--init-margin). 0 keeps the legacy behaviour '
                        '(--global-init yaw sweep, or plain refinement).')
    g.add_argument('--init-xy-step', type=float, default=1.5,
                   help='Seed grid spacing (m) for the multi-start searches. '
                        'Must stay below the ICP basin (~half the map voxel '
                        'structure scale); 1-2 m works for corridors.')
    g.add_argument('--init-margin', type=float, default=0.08,
                   help='Multi-start acceptance margin: best fitness must '
                        'exceed the best DISTINCT runner-up by this much, '
                        'else the search reports ambiguity and keeps the '
                        'previous estimate.')
    g.add_argument('--init-yaw-span', type=float, default=None,
                   help='Limit the multi-start init heading sweep to +- this '
                        'many rad around --init-pose (e.g. 0.8 when the '
                        'parking direction is roughly known): several times '
                        'faster, and far-away basins never enter the '
                        'comparison. Default: full circle.')
    g.add_argument('--relocalize-after', type=float, default=0.0,
                   help='If matches have been rejected for this many seconds, '
                        'run a multi-start search around the current estimate '
                        'to recover a lost filter (retried at most once per '
                        'interval). 0 disables auto-re-localization.')
    g.add_argument('--relocalize-radius', type=float, default=4.0,
                   help='Search radius (m) for auto-re-localization.')
    g.add_argument('--relocalize-yaw-span', type=float, default=1.0,
                   help='Heading sweep half-width (rad) for re-localization. '
                        'The lost estimate\'s heading is still roughly right '
                        '(odom yaw drifts slowly), so a limited sweep avoids '
                        'the corridor-flip impostor. Full circle: 3.15.')
    g.add_argument('--relocalize-window', type=float, default=8.0,
                   help='Accumulate registered scans over this many seconds '
                        'into the re-localization submap (clouds share the '
                        'drift-free SLAM frame). 0 matches the single latest '
                        'scan.')

    g = ap.add_argument_group('matching')
    g.add_argument('--icp-rate', type=float, default=2.0,
                   help='Scan-to-map matches per second. The odometry carries '
                        'the pose between them, so 1-3 Hz is plenty and leaves '
                        "the robot's CPU to the planner.")
    g.add_argument('--publish-rate', type=float, default=20.0,
                   help='map -> odom broadcast rate (Hz).')
    g.add_argument('--voxel', type=float, default=0.25,
                   help='Map/scan downsample size (m).')
    g.add_argument('--crop-radius', type=float, default=40.0,
                   help='Prior-map radius used per match (m).')
    g.add_argument('--max-corr-dist', type=float, default=1.0,
                   help='ICP correspondence cutoff (m); must exceed the drift '
                        'you expect between matches.')
    g.add_argument('--min-fitness', type=float, default=0.45,
                   help='Reject matches with a lower inlier ratio.')
    g.add_argument('--max-rmse', type=float, default=0.5,
                   help='Reject matches with a higher inlier RMSE (m).')
    g.add_argument('--max-jump-xy', type=float, default=2.0,
                   help='Reject a correction larger than this (m).')
    g.add_argument('--max-jump-yaw', type=float, default=0.5,
                   help='Reject a correction larger than this (rad).')
    g.add_argument('--deg-lambda', type=float, default=0.005,
                   help='Degeneracy damping: a direction carrying a fraction e '
                        'of the surface-normal energy keeps e/(e+lambda) of its '
                        'correction. 0 disables it (a featureless corridor will '
                        'then let ICP slide along its axis).')
    g.add_argument('--no-planar', action='store_true',
                   help='Publish the full 6-DoF correction instead of x/y/yaw '
                        "only. Not recommended: FAST-LIO2's gravity-aligned "
                        'attitude is better than ICP roll/pitch.')
    g.add_argument('--reject-warn', type=int, default=5,
                   help='Consecutive rejected matches before the node starts '
                        'warning loudly (localization is odometry-only then).')
    return ap


def main(argv=None):
    args = build_parser().parse_args(
        rospy.myargv(argv=(argv if argv is not None else sys.argv))[1:])
    if not os.path.isfile(args.map):
        raise SystemExit("prior map not found: %s" % args.map)
    rospy.init_node('fastlio_localization', anonymous=False)
    node = FastLIOLocalization(args)
    node.spin()


if __name__ == '__main__':
    main()
