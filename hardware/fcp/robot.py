import numpy as np
import time
import threading
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Quaternion
import rospy
# import roslaunch
from geometry_msgs.msg import Twist, Pose, Point
from sensor_msgs.msg import PointCloud2, Image as ROSImage
import cv2
import ros_numpy
import open3d as o3d
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped

from fcp.ros_common.sensor_stream import SensorStream
from fcp.ros_common.img_decode import imgmsg_to_numpy as _imgmsg_to_numpy
from fcp.ros_common.geometry import compose_tf_chain, quat2euler


# Pose-source selection (mapping vs localization split) lives in the ROS-free
# fcp/pose_source.py; defaults keep the current DLIO SLAM wiring.
from fcp.pose_source import DEFAULT_ODOM_TOPIC, DEFAULT_POSE_TOPIC


class Robot:
    def __init__(self, pose_topic=DEFAULT_POSE_TOPIC, pose_msg='pose_stamped',
                 odom_topic=DEFAULT_ODOM_TOPIC, pose_frame='map',
                 base_frame='base_link', lidar_lever_arm=True):
        # Lidar lever arm (2026-11-08): with pose_msg='tf' the pose is the
        # base frame's, while the cloud is in its own frame (os_sensor,
        # 0.155 m ahead of base_link).  ``sensor_offset`` resolves base frame
        # -> cloud frame from the same tf buffer; the runners place the cloud
        # with that sensor pose.  Topic pose sources leave it None (the
        # frame their pose refers to is not known here).  False = legacy.
        self._lidar_lever_arm = bool(lidar_lever_arm)
        self._sensor_offset = None
        self._sensor_offset_warned = False
        # ── sensor streams ───────────────────────────────────────────
        self._pose_stream = SensorStream()
        self._odom_stream = SensorStream()
        self._pcd_raw_stream = SensorStream()  # raw PointCloud2 msg
        self._rgb_stream = SensorStream()
        self._depth_stream = SensorStream()

        # Lazy point-cloud conversion cache (convert once per new msg)
        self._pcd_cache_lock = threading.Lock()
        self._pcd_cache = None
        self._pcd_cache_seq = -1

        self.camera_available = False

        self.num_odom_callback = 0
        self.num_pcd_callback = 0

        # ── continuous command republisher ────────────────────────────
        # The Jackal's motor controller times out if /cmd_vel is not
        # received frequently enough (~100 ms).  This thread republishes
        # the last commanded velocity at a fixed rate so the robot keeps
        # moving while the main loop is busy computing.
        # self._cmd_lock = threading.Lock()
        self._cmd_linear_x = 0.0
        self._cmd_angular_z = 0.0
        self._cmd_republish_rate = 20.0  # Hz
        # self._cmd_thread_stop = threading.Event()
        # self._cmd_thread = threading.Thread(
        #     target=self._cmd_republish_loop, daemon=True)

        # ── subscribers ──────────────────────────────────────────────
        # Smaller queue sizes: callbacks are lightweight, so queues
        # rarely fill; a small queue drops stale messages quickly.
        if pose_msg == 'odometry':
            pose_msg_cls = Odometry
            pose_cb = self._pose_odom_cb
        elif pose_msg == 'pose_stamped':
            pose_msg_cls = PoseStamped
            pose_cb = self._pose_cb
        elif pose_msg == 'pose_cov':
            # AMCL's /amcl_pose. Same field layout as Odometry's pose part
            # (msg.pose.pose + msg.header), so the odometry callback works.
            # NOTE: AMCL publishes this topic only on filter updates (i.e.
            # while the robot moves past update_min_d/update_min_a), so the
            # pose FREEZES between corrections -- prefer pose_msg='tf'.
            pose_msg_cls = PoseWithCovarianceStamped
            pose_cb = self._pose_odom_cb
        elif pose_msg == 'tf':
            pose_msg_cls = None  # polled from the tf tree, no pose topic
        else:
            raise ValueError("pose_msg must be 'pose_stamped', 'odometry', "
                             "'pose_cov' or 'tf', got %r" % (pose_msg,))
        self._pose_topic = pose_topic
        self._odom_topic = odom_topic
        if pose_msg_cls is not None:
            rospy.Subscriber(
                pose_topic, pose_msg_cls,
                pose_cb, queue_size=5)
        else:
            # Continuous pose from tf (pose_frame -> base_frame), polled at a
            # fixed 20 Hz regardless of how often the localization node
            # publishes its pose topic.  AMCL re-broadcasts the map->odom
            # transform on EVERY laser scan (even without a filter update),
            # and odom->base_link comes from wheel odometry at ~50 Hz, so the
            # composed pose keeps moving between AMCL corrections -- unlike
            # /amcl_pose, which only appears when the filter updates.
            #
            # NOT tf2_ros: ROS Melodic ships it for Python 2 only (its _tf2 C
            # extension cannot load in the py3 conda env the runners use), so
            # we subscribe to /tf + /tf_static directly (pure-Python
            # messages) and compose the chain ourselves via compose_tf_chain
            # -- the same thing tf2_ros.TransformListener does internally.
            from tf2_msgs.msg import TFMessage  # generated msg, py3-safe
            self._pose_frame = pose_frame
            self._base_frame = base_frame
            self._tf_edges = {}   # child frame -> latest parent->child edge
            self._tf_lock = threading.Lock()
            rospy.Subscriber('/tf', TFMessage, self._tf_cb,
                             callback_args=False, queue_size=100)
            rospy.Subscriber('/tf_static', TFMessage, self._tf_cb,
                             callback_args=True, queue_size=100)
            # Created once, runs for the life of the node (never shut down
            # mid-run, per the ROS I/O rule for all hardware runners).
            self._tf_pose_timer = rospy.Timer(
                rospy.Duration(0.05), self._tf_pose_poll)
        rospy.Subscriber(
            odom_topic, Odometry,
            self._odom_cb, queue_size=5)
        rospy.Subscriber(
            "/ouster/points", PointCloud2,
            self._pcd_cb, queue_size=2)
        rospy.Subscriber(
            "/camera/color/image_raw", ROSImage,
            self._rgb_cb, queue_size=2)
        rospy.Subscriber(
            "/camera/aligned_depth_to_color/image_raw", ROSImage,
            self._depth_cb, queue_size=2)

        self.drive_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

        # ── block until essential sensors publish ────────────────────
        if pose_msg_cls is not None:
            rospy.wait_for_message(pose_topic, pose_msg_cls)
        else:
            while not rospy.is_shutdown() and self._pose_stream.data is None:
                rospy.loginfo_throttle(
                    2.0, "Waiting for tf %s -> %s (is the localization node "
                    "publishing?)" % (self._pose_frame, self._base_frame))
                time.sleep(0.1)
        rospy.wait_for_message(odom_topic, Odometry)
        rospy.wait_for_message("/ouster/points", PointCloud2)

        # Optional camera (non-blocking check)
        try:
            rospy.wait_for_message(
                "/camera/color/image_raw", ROSImage, timeout=5.0)
            rospy.wait_for_message(
                "/camera/aligned_depth_to_color/image_raw", ROSImage,
                timeout=5.0)
            self.camera_available = True
            rospy.loginfo("Camera available — fused detection enabled")
        except rospy.ROSException:
            self.camera_available = False
            rospy.loginfo("Camera not available — using LiDAR-only detection")

        # Start the command republish thread now that the publisher exists.
        # self._cmd_thread.start()

    # ── continuous command republisher ───────────────────────────────
    '''
    def _cmd_republish_loop(self):
        """Background thread: republish the last velocity command at a
        fixed rate so the motor controller never times out."""
        rate = self._cmd_republish_rate
        period = 1.0 / rate
        while not self._cmd_thread_stop.is_set() and not rospy.is_shutdown():
            msg = Twist()
            with self._cmd_lock:
                msg.linear.x = self._cmd_linear_x
                msg.angular.z = self._cmd_angular_z
            self.drive_pub.publish(msg)
            self._cmd_thread_stop.wait(period)

    def stop_cmd_thread(self):
        """Shut down the republish thread (call on exit)."""
        self._cmd_thread_stop.set()
        self._cmd_thread.join(timeout=1.0)
    '''
    # ── ROS callbacks (minimal work, store data) ─────────────────────

    def _pose_cb(self, msg):
        self.num_odom_callback += 1
        p = msg.pose
        q = (p.orientation.x, p.orientation.y,
             p.orientation.z, p.orientation.w)
        _, _, yaw = quat2euler(*q)
        # Store the stamp as float seconds, not the raw genpy.rostime.Time.
        # This keeps the pose array float64 (instead of dtype=object) and, more
        # importantly, keeps run logs free of ROS types so the offline
        # --visualize_only stage can unpickle them without ROS installed.
        # Mirrors the ROS2 Robot, which already stores a float stamp.
        self._pose_stream.put(
            np.array([p.position.x, p.position.y, yaw, msg.header.stamp.to_sec()]))

    def _pose_odom_cb(self, msg):
        """Pose source from a nav_msgs/Odometry topic (map-based localization
        nodes such as hdl_localization publish pose this way) OR a
        geometry_msgs/PoseWithCovarianceStamped topic (AMCL /amcl_pose) --
        both expose the pose as msg.pose.pose."""
        self.num_odom_callback += 1
        p = msg.pose.pose
        q = (p.orientation.x, p.orientation.y,
             p.orientation.z, p.orientation.w)
        _, _, yaw = quat2euler(*q)
        self._pose_stream.put(
            np.array([p.position.x, p.position.y, yaw, msg.header.stamp.to_sec()]))

    def _tf_cb(self, msg, is_static):
        """Store the latest transform of every parent->child tf edge (the
        buffer behind pose_msg='tf').  Minimal work; never raises, so a bad
        message can never kill the ROS I/O threads."""
        try:
            with self._tf_lock:
                for tr in msg.transforms:
                    t = tr.transform.translation
                    q = tr.transform.rotation
                    self._tf_edges[tr.child_frame_id.lstrip('/')] = (
                        tr.header.frame_id.lstrip('/'),
                        (t.x, t.y, t.z),
                        (q.x, q.y, q.z, q.w),
                        tr.header.stamp.to_sec(),
                        is_static,
                    )
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "tf callback error: %s" % exc)

    def _tf_pose_poll(self, _event):
        """Timer callback (pose_msg='tf'): compose the pose_frame ->
        base_frame chain from the stored edges and put it into the pose
        stream.  Until the chain exists the pose stream simply stays
        empty/stale, exactly like a silent pose topic; nothing is torn down."""
        with self._tf_lock:
            edges = dict(self._tf_edges)
        res = compose_tf_chain(edges, self._pose_frame, self._base_frame)
        if res is None:
            return
        x, y, yaw, stamp = res
        if stamp is None:   # fully static chain: no data time to report
            stamp = time.time()
        self.num_odom_callback += 1
        self._pose_stream.put(np.array([x, y, yaw, stamp]))

    def _odom_cb(self, msg):
        tw = msg.twist.twist
        self._odom_stream.put(np.array([tw.linear.x, tw.angular.z]))

    def _pcd_cb(self, msg):
        # Store the raw ROS message; Open3D conversion is deferred to
        # the first property access (avoids blocking the spinner).
        self.num_pcd_callback += 1
        self._pcd_raw_stream.put(msg)

    def _rgb_cb(self, msg):
        img = _imgmsg_to_numpy(msg)
        if msg.encoding == 'rgb8':
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif msg.encoding == 'rgba8':
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif msg.encoding == 'bgra8':
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        # 'bgr8' needs no conversion
        self._rgb_stream.put(img)

    def _depth_cb(self, msg):
        img = _imgmsg_to_numpy(msg)
        if msg.encoding == '16UC1':
            img = img.astype(np.float32) / 1000.0
        self._depth_stream.put(img)

    # ── backward-compatible properties ───────────────────────────────

    @property
    def ordered_state(self):
        return self._pose_stream.data

    @property
    def sensor_offset(self):
        """Planar ``(dx, dy, dyaw)`` of the lidar frame in the base frame,
        from tf (pose_msg='tf' only), or None: lever arm disabled, topic pose
        source, or the chain not (yet) resolvable.  Cached once found
        (base_link -> os_sensor is static).  Feed it to
        ``fcp.ros_common.geometry.sensor_transformation``."""
        if self._sensor_offset is not None or not self._lidar_lever_arm:
            return self._sensor_offset
        if not hasattr(self, '_tf_edges'):
            return None
        raw = self._pcd_raw_stream.data
        if raw is None:
            return None
        sensor_frame = (raw.header.frame_id or 'os_sensor').lstrip('/')
        with self._tf_lock:
            edges = dict(self._tf_edges)
        res = compose_tf_chain(edges, self._base_frame, sensor_frame)
        if res is None:
            if not self._sensor_offset_warned:
                rospy.logwarn("no tf %s -> %s yet: placing the cloud at the "
                              "%s pose (no lever arm) until it appears"
                              % (self._base_frame, sensor_frame,
                                 self._base_frame))
                self._sensor_offset_warned = True
            return None
        self._sensor_offset = tuple(float(v) for v in res[:3])
        rospy.loginfo("lidar lever arm %s -> %s: dx %.3f dy %.3f dyaw %.2f deg"
                      % (self._base_frame, sensor_frame, res[0], res[1],
                         np.degrees(res[2])))
        return self._sensor_offset

    @property
    def velocity(self):
        return self._odom_stream.data

    @property
    def pcd(self):
        """Return the latest point cloud, converting lazily from the
        raw ROS message.  The result is cached until a new message
        arrives, so repeated access within one control step is free."""
        raw, _, seq = self._pcd_raw_stream.get()
        if raw is None:
            return None
        with self._pcd_cache_lock:
            if self._pcd_cache_seq != seq:
                self._pcd_cache = pointcloud2_to_open3d(raw)
                self._pcd_cache_seq = seq
            return self._pcd_cache

    @property
    def rgb_image(self):
        return self._rgb_stream.data

    @property
    def depth_image(self):
        return self._depth_stream.data

    # ── commands ─────────────────────────────────────────────────────

    def sim(self, linear_x, angular_z):
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.drive_pub.publish(msg)
        return 

    def pause(self):
        self.sim(0.0, 0.0)

    # ── new convenience API ──────────────────────────────────────────

    def get_snapshot(self, max_age=1.0):
        """
        Return a dict with all sensor data grabbed atomically, or
        *None* if essential data is missing or stale.

        Useful for ensuring temporal consistency: within one control
        step the caller works with a single snapshot rather than
        accessing properties at different moments.

        Parameters
        ----------
        max_age : float
            Maximum acceptable age (seconds) for pose and point-cloud
            data.  If either is older, returns *None*.
        """
        state, state_t, _ = self._pose_stream.get()
        vel, vel_t, _ = self._odom_stream.get()
        pcd_raw, pcd_t, pcd_seq = self._pcd_raw_stream.get()
        rgb, rgb_t, _ = self._rgb_stream.get()
        depth, depth_t, _ = self._depth_stream.get()

        if state is None or vel is None or pcd_raw is None:
            return None

        now = time.time()
        if (now - state_t) > max_age or (now - pcd_t) > max_age:
            return None

        # Lazy pcd conversion (uses cache)
        with self._pcd_cache_lock:
            if self._pcd_cache_seq != pcd_seq:
                self._pcd_cache = pointcloud2_to_open3d(pcd_raw)
                self._pcd_cache_seq = pcd_seq
            pcd = self._pcd_cache

        cam_ok = (self.camera_available
                  and rgb is not None and depth is not None
                  and rgb_t is not None and (now - rgb_t) < max_age
                  and depth_t is not None and (now - depth_t) < max_age)

        return {
            'ordered_state': state,
            'velocity': vel,
            'pcd': pcd,
            'rgb_image': rgb if cam_ok else None,
            'depth_image': depth if cam_ok else None,
            'camera_available': cam_ok,
            'timestamps': {
                'pose': state_t,
                'velocity': vel_t,
                'pcd': pcd_t,
                'rgb': rgb_t,
                'depth': depth_t,
            },
        }

    def is_ready(self):
        """True once every essential sensor has produced at least one
        reading (pose, odometry, point cloud)."""
        return (self._pose_stream.data is not None
                and self._odom_stream.data is not None
                and self._pcd_raw_stream.data is not None)

    def is_data_fresh(self, max_age=1.0):
        """True if all essential sensor readings are younger than
        *max_age* seconds."""
        return (self._pose_stream.is_fresh(max_age)
                and self._odom_stream.is_fresh(max_age)
                and self._pcd_raw_stream.is_fresh(max_age))


# ── free functions (unchanged) ───────────────────────────────────────

def start_dlio_launch():
    rospy.loginfo("Starting dlio.launch using roslaunch API...")
    uuid = roslaunch.rlutil.get_or_generate_uuid(None, False)
    roslaunch.configure_logging(uuid)
    launch_file = os.path.expanduser("~/jackal_ws/src/direct_lidar_inertial_odometry/launch/dlio.launch")
    launch_parent = roslaunch.parent.ROSLaunchParent(uuid, [launch_file])
    launch_parent.start()
    rospy.loginfo("dlio.launch started successfully")
    return launch_parent


def terminate_dlio_launch(launch_parent):
    if launch_parent is not None:
        rospy.loginfo("Shutting down dlio.launch...")
        launch_parent.shutdown()


def pointcloud2_to_open3d(pcd_msg):
    cloud_array = np.reshape(
        ros_numpy.point_cloud2.pointcloud2_to_array(pcd_msg), newshape=(-1))
    points = np.zeros((cloud_array.shape[0], 3))
    points[:, 0] = cloud_array['x']
    points[:, 1] = cloud_array['y']
    points[:, 2] = cloud_array['z']

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


