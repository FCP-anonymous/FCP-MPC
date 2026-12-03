"""Publish the MPC's open-loop solution so other nodes can draw it.

The evaluation recorder of the simulation setup (not included)
runs *inside* the sim session and renders the overhead / chase videos live,
so it cannot read the planner's `data.pkl`.  The planners therefore
advertise their current horizon as a `nav_msgs/Path` in the map frame; the
recorder subscribes and overlays it in the same style the offline ego panel
uses.

Add-only and fail-soft: if rospy or the message types are unavailable, or a
publish raises, the planner is unaffected -- this is a visualization side
channel, never part of the control path.
"""
from __future__ import annotations

import numpy as np

DEFAULT_TOPIC = '/mpc_plan'


class PlanPublisher(object):
    """Latest open-loop MPC horizon as nav_msgs/Path (map frame)."""

    def __init__(self, topic=DEFAULT_TOPIC, frame_id='map', queue_size=1):
        self.frame_id = frame_id
        self._pub = None
        self._Path = None
        self._PoseStamped = None
        self._rospy = None
        try:
            import rospy
            from geometry_msgs.msg import PoseStamped
            from nav_msgs.msg import Path
            self._rospy = rospy
            self._Path, self._PoseStamped = Path, PoseStamped
            self._pub = rospy.Publisher(topic, Path, queue_size=queue_size)
        except Exception:                       # no ROS -> silently inert
            self._pub = None

    def publish(self, path_xy, z=0.0):
        """path_xy: (N, >=2) world-frame horizon, or None to publish empty."""
        if self._pub is None:
            return
        try:
            msg = self._Path()
            msg.header.frame_id = self.frame_id
            msg.header.stamp = self._rospy.Time.now()
            if path_xy is not None:
                p = np.asarray(path_xy, dtype=float).reshape(-1,
                                                             np.shape(path_xy)[-1])
                for row in p:
                    ps = self._PoseStamped()
                    ps.header = msg.header
                    ps.pose.position.x = float(row[0])
                    ps.pose.position.y = float(row[1])
                    ps.pose.position.z = float(z)
                    ps.pose.orientation.w = 1.0
                    msg.poses.append(ps)
            self._pub.publish(msg)
        except Exception:
            pass
