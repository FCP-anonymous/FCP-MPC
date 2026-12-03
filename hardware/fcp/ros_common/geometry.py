import math


def quat2euler(x, y, z, w):
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = math.atan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch_y = math.asin(t2)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = math.atan2(t3, t4)
    return roll_x, pitch_y, yaw_z


def quat_mul(q1, q2):
    """Hamilton product of two quaternions in (x, y, z, w) order."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def quat_rotate(q, v):
    """Rotate a 3-vector v by a unit quaternion q ((x, y, z, w) order)."""
    qv = (v[0], v[1], v[2], 0.0)
    x, y, z, _ = quat_mul(quat_mul(q, qv), (-q[0], -q[1], -q[2], q[3]))
    return x, y, z


def compose_tf_chain(edges, target_frame, source_frame, max_hops=32):
    """Pose of ``source_frame`` expressed in ``target_frame`` from raw tf
    edges -- the ROS-free math behind Robot's ``pose_msg='tf'`` source
    (ROS Melodic ships tf2_ros only for Python 2, so the runners cannot use
    tf2's own buffer and compose the chain themselves).

    ``edges`` maps child frame -> ``(parent frame, (tx, ty, tz),
    (qx, qy, qz, qw), stamp_sec, is_static)``, i.e. the LATEST transform of
    every parent->child edge seen on /tf + /tf_static.  tf gives each frame
    exactly one parent, so the chain is found by walking up from
    ``source_frame`` until ``target_frame`` (``max_hops`` guards against
    cycles from malformed trees).  Using each edge's latest value mirrors a
    tf lookup at Time(0).

    Returns ``(x, y, yaw, stamp)`` where ``stamp`` is the newest non-static
    edge stamp (None if the whole chain is static), or None while no
    complete chain exists yet.
    """
    frame = source_frame
    chain = []
    for _ in range(max_hops):
        if frame == target_frame:
            break
        edge = edges.get(frame)
        if edge is None:
            return None
        chain.append(edge)
        frame = edge[0]
    if frame != target_frame:
        return None
    x = y = 0.0
    q = (0.0, 0.0, 0.0, 1.0)
    stamp = None
    for _parent, t, eq, es, is_static in reversed(chain):
        dx, dy, _dz = quat_rotate(q, t)
        x, y = x + dx, y + dy
        q = quat_mul(q, eq)
        if not is_static and es is not None:
            stamp = es if stamp is None else max(stamp, es)
    _, _, yaw = quat2euler(*q)
    return x, y, yaw, stamp


def sensor_transformation(x, y, yaw, offset=None):
    """World pose of the lidar from the robot pose and the lever arm.

    The pose sources report the robot frame (``base_link``), but the lidar
    points are in the sensor frame (``os_sensor``, 0.155 m ahead of
    ``base_link`` on the Jackal).  Every consumer of the raw cloud --
    ``Detector.get_world_points`` / ``extract_clusters``, the camera lift
    (its extrinsics are in the sensor frame) and the occupancy-map ray
    origin -- therefore needs the sensor's pose, not the robot's.

    ``offset`` is the planar ``(dx, dy, dyaw)`` of the sensor in the robot
    frame (``compose_tf_chain(edges, base_frame, sensor_frame)[:3]``);
    None = no lever arm (the pre-2026-11-08 behaviour).

    Returns the ``{'position_x', 'position_y', 'orientation_z'}`` dict the
    detection code takes.
    """
    if offset is not None:
        dx, dy, dyaw = offset[:3]
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, yaw = x + c * dx - s * dy, y + s * dx + c * dy, yaw + dyaw
    return {'position_x': x, 'position_y': y, 'orientation_z': yaw}
