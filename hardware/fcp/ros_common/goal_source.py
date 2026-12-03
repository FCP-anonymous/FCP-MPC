"""Take the navigation goal from RViz instead of --goal_x/--goal_y.

RViz's *2D Nav Goal* tool publishes a ``geometry_msgs/PoseStamped`` on
``/move_base_simple/goal`` in the current fixed frame -- set the fixed frame
to ``map`` (both hardware localization launch files already do) and a click
in RViz IS a goal in exactly the frame the runners plan in.  This module
lets every hardware runner consume those clicks:

    python fcp/run_fcp_mpc.py --goal-from-rviz --localization fastlio ...
    ./scripts/run_fcp_experiment.sh            # no goal args = RViz mode

Semantics (shared by all runners):

* startup blocks until the first 2D Nav Goal click (a click made while the
  runner is still loading YOLO/cache/map is latched -- the subscriber is up
  from the start);
* a new click MID-RUN retargets the run in place (with --route-on-prior the
  geodesic field is rebuilt for the new goal, ~0.1 s once per click);
* reaching the goal HOLDS the robot and waits for the next click instead of
  ending the run -- Ctrl-C ends it, and the single log/video spans all goals;
* the arrow's orientation is ignored: goals are positions (the arrival check
  is the runners' usual 0.3 m box), so just click, no need to drag carefully.

The goal must arrive in the map frame; a different (non-empty) frame_id is
accepted with a loud warning, because the common cause is an RViz fixed-frame
slip the operator can see and fix immediately.

Module import is ROS-free (rospy is imported when the subscriber is
constructed) so the CLI helpers are usable by runners with offline stages.
Per the repo's ROS I/O rule the subscriber is created once and never
unregistered.
"""
from __future__ import annotations

import math
import threading

import numpy as np

# RViz's 2D Nav Goal default topic (shared with move_base, which must NOT be
# running -- only the MPC may command the robot; see REAL_WORLD_DEMO.md §4).
DEFAULT_GOAL_TOPIC = '/move_base_simple/goal'


class RvizGoalSource(object):
    """Latest RViz 2D Nav Goal, with wait-for-first / poll-for-new access."""

    def __init__(self, topic=DEFAULT_GOAL_TOPIC, expected_frame='map'):
        import rospy
        from geometry_msgs.msg import PoseStamped
        self._rospy = rospy
        self.topic = topic
        self.expected_frame = expected_frame
        self._lock = threading.Lock()
        self._goal = None            # (x, y, yaw) of the latest click
        self._seq = 0                # bumped per click
        self._consumed = 0           # last seq handed out by wait/poll
        self._warned_frame = None
        self._sub = rospy.Subscriber(topic, PoseStamped, self._on_goal,
                                     queue_size=1)

    def _on_goal(self, msg):
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        frame = (msg.header.frame_id or '').lstrip('/')
        if frame and frame != self.expected_frame \
                and frame != self._warned_frame:
            self._rospy.logwarn(
                "RViz goal arrived in frame '%s', expected '%s' -- using its "
                "coordinates AS-IS. Set RViz's fixed frame to '%s' unless "
                "this is intentional.", frame, self.expected_frame,
                self.expected_frame)
            self._warned_frame = frame
        with self._lock:
            self._goal = (float(msg.pose.position.x),
                          float(msg.pose.position.y), float(yaw))
            self._seq += 1
            seq = self._seq
        print('\n[rviz goal #%d] (%.2f, %.2f)  yaw %.2f  frame %s'
              % (seq, self._goal[0], self._goal[1], yaw, frame or '?'))

    def wait_for_goal(self):
        """Block until at least one click has arrived; return its (2,) xy.

        Returns immediately if a click was already latched during setup.
        Raises rospy.ROSInterruptException (via rospy.sleep) on shutdown.
        """
        printed = False
        while True:
            with self._lock:
                if self._goal is not None:
                    self._consumed = self._seq
                    return np.array(self._goal[:2], dtype=float)
            if not printed:
                print("Waiting for a goal from RViz: click with the "
                      "'2D Nav Goal' tool (topic %s, fixed frame '%s'). "
                      "The arrow's direction is ignored."
                      % (self.topic, self.expected_frame))
                printed = True
            self._rospy.sleep(0.2)

    def poll(self):
        """(2,) xy of a click newer than the last wait/poll, else None."""
        with self._lock:
            if self._goal is None or self._seq == self._consumed:
                return None
            self._consumed = self._seq
            return np.array(self._goal[:2], dtype=float)


def add_goal_source_args(parser):
    """Attach the shared --goal-from-rviz / --goal-topic options."""
    parser.add_argument('--goal-from-rviz', action='store_true',
                        help="Take goals from RViz's '2D Nav Goal' clicks "
                             "instead of --goal_x/--goal_y (which are then "
                             "ignored): wait for the first click, retarget on "
                             "every later click, and on arrival hold for the "
                             "next click instead of exiting (Ctrl-C ends the "
                             "run). Clicks must be in the map frame (RViz "
                             "fixed frame 'map'); arrow direction is ignored.")
    parser.add_argument('--goal-topic', type=str, default=DEFAULT_GOAL_TOPIC,
                        help='PoseStamped topic for --goal-from-rviz '
                             '(default: %s, what RViz publishes).'
                             % DEFAULT_GOAL_TOPIC)
    return parser


def rviz_goal_topic_from_args(args):
    """The runner-main rviz_goal_topic kwarg: the topic, or None when off."""
    return args.goal_topic if getattr(args, 'goal_from_rviz', False) else None
