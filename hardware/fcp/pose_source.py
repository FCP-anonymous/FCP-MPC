"""Pose-source selection shared by every hardware runner (ROS-free module).

Mapping vs localization split: a run either builds a map (SLAM) or localizes
in a prebuilt one, and the planner only ever asks "where am I in the map
frame".  These helpers give all runners the same CLI so the localization
backend is a **launch-time choice, not a code change**:

    --localization {fastlio,fastlio-slam,amcl,dlio}   presets, plus the
    --pose-topic / --pose-msg / --odom-topic / --pose-frame / --base-frame
    escape hatches for anything the presets do not cover.

Preset guide
------------
``fastlio`` — **the default localization stack for the corridor site.**
FAST-LIO2 (lidar-inertial odometry) plus this repo's 3D map matcher
(``fcp.localization.fastlio_localization_node``), which publishes
``map -> odom`` against the mapping run's ``.pcd`` exactly like AMCL does.
Pose is therefore read from tf, and velocity from the wheel odometry:

    python -m fcp.run_fcp_mpc --localization fastlio ...
    # equivalent to:
    #   --pose-msg tf --odom-topic /jackal_velocity_controller/odom

``fastlio-slam`` — FAST-LIO2 alone (no prior map): pose straight off its
``/Odometry`` topic, in the frame where the run started.  This is the mapping
configuration; use it with ``run_joystick_mapping``.

``amcl`` — the 2D stack (``map_server`` + AMCL on a projected scan).  Kept as
the fallback/baseline.  **In a long corridor its along-corridor estimate is
weakly observed** (a horizontal slice of a corridor is two parallel lines),
which is why the 3D presets exist; Reads the
pose from tf for the same reason as ``fastlio``: AMCL publishes ``/amcl_pose``
only on filter updates (so that topic FREEZES between corrections) but
re-broadcasts ``map -> odom`` every scan, and composed with wheel odometry the
tf pose is continuous.

``dlio`` — the legacy default: DLIO in SLAM mode, pose from its PoseStamped
topic.  Still the fallback when no prebuilt map exists.

Anything else (e.g. hdl_localization publishing nav_msgs/Odometry on /odom)
needs no preset:

    python -m fcp.run_fcp_mpc --pose-topic /odom --pose-msg odometry

Kept free of rospy imports on purpose: runners with an offline stage
(``run_sqp_mpc --visualize_only``) import this at module scope.
"""

DEFAULT_POSE_TOPIC = "/jackal/dlio/odom_node/pose"
DEFAULT_ODOM_TOPIC = "/jackal/dlio/odom_node/odom"

# The Jackal's own wheel odometry: the twist source whenever pose comes from a
# localization node rather than from DLIO, and the odom->base_link tf edge the
# 3D localizer's map->odom transform is composed with.
WHEEL_ODOM_TOPIC = "/jackal_velocity_controller/odom"

# FAST-LIO2's odometry topic (pose of its `body` frame in `camera_init`).
FASTLIO_ODOM_TOPIC = "/Odometry"

DEFAULT_POSE_FRAME = "map"
DEFAULT_BASE_FRAME = "base_link"

# Preset -> the pose-source fields it fixes.  A field the user set explicitly
# on the command line always wins over the preset (see resolve_pose_source).
LOCALIZATION_PRESETS = {
    "dlio": dict(pose_topic=DEFAULT_POSE_TOPIC, pose_msg="pose_stamped",
                 odom_topic=DEFAULT_ODOM_TOPIC),
    "fastlio-slam": dict(pose_topic=FASTLIO_ODOM_TOPIC, pose_msg="odometry",
                         odom_topic=WHEEL_ODOM_TOPIC),
    "fastlio": dict(pose_msg="tf", pose_frame=DEFAULT_POSE_FRAME,
                    base_frame=DEFAULT_BASE_FRAME, odom_topic=WHEEL_ODOM_TOPIC),
    "amcl": dict(pose_msg="tf", pose_frame=DEFAULT_POSE_FRAME,
                 base_frame=DEFAULT_BASE_FRAME, odom_topic=WHEEL_ODOM_TOPIC),
}

# Parser defaults, so resolve_pose_source can tell "left alone" from "set to
# the same value on purpose" (both resolve identically, so this only has to be
# right, not clever).
_ARG_DEFAULTS = dict(pose_topic=DEFAULT_POSE_TOPIC, pose_msg="pose_stamped",
                     odom_topic=DEFAULT_ODOM_TOPIC,
                     pose_frame=DEFAULT_POSE_FRAME, base_frame=DEFAULT_BASE_FRAME)


def add_pose_source_args(parser):
    """Attach the shared --localization/--pose-topic/--pose-msg/... options."""
    parser.add_argument('--localization', choices=sorted(LOCALIZATION_PRESETS),
                        default=None,
                        help="Localization backend preset (see fcp/pose_source.py): "
                             "'fastlio' = FAST-LIO2 + this repo's 3D map matcher "
                             "publishing map->odom (recommended for corridors); "
                             "'fastlio-slam' = FAST-LIO2 odometry only (mapping runs); "
                             "'amcl' = the 2D map_server/AMCL stack; "
                             "'dlio' = legacy DLIO SLAM (the default when omitted). "
                             "Individual --pose-* flags override the preset.")
    parser.add_argument('--pose-topic', type=str, default=DEFAULT_POSE_TOPIC,
                        help='Pose source topic (default: DLIO SLAM pose). Point at a '
                             'localization node output to run against a prebuilt map.')
    parser.add_argument('--pose-msg',
                        choices=('pose_stamped', 'odometry', 'pose_cov', 'tf'),
                        default='pose_stamped',
                        help="Message type on --pose-topic: 'pose_stamped' "
                             "(geometry_msgs/PoseStamped, DLIO default), 'odometry' "
                             "(nav_msgs/Odometry, e.g. FAST-LIO2 /Odometry or "
                             "hdl_localization /odom), 'pose_cov' "
                             "(geometry_msgs/PoseWithCovarianceStamped, "
                             "AMCL /amcl_pose -- updates only while moving), or "
                             "'tf' (poll --pose-frame -> --base-frame from the tf "
                             "tree at 20 Hz; --pose-topic is ignored. Recommended "
                             "with AMCL and with the 3D localizer: continuous "
                             "between corrections).")
    parser.add_argument('--odom-topic', type=str, default=DEFAULT_ODOM_TOPIC,
                        help='Twist (velocity) source topic (nav_msgs/Odometry).')
    parser.add_argument('--pose-frame', type=str, default=DEFAULT_POSE_FRAME,
                        help="tf parent frame for --pose-msg tf (default 'map', "
                             "the frame AMCL and the 3D localizer serve).")
    parser.add_argument('--base-frame', type=str, default=DEFAULT_BASE_FRAME,
                        help="tf robot frame for --pose-msg tf (default "
                             "'base_link').")
    parser.add_argument('--no-lidar-lever-arm', dest='lidar_lever_arm',
                        action='store_false', default=True,
                        help="Place the lidar cloud at the --base-frame pose, "
                             "ignoring the base_link -> os_sensor offset "
                             "(the behaviour before 2026-11-08). By default, "
                             "with --pose-msg tf, the cloud is placed at the "
                             "sensor pose composed from tf.")
    return parser


def resolve_pose_source(args):
    """Apply the --localization preset to any field left at its default.

    Mutates ``args`` in place (so later reads of ``args.pose_topic`` -- e.g. a
    runner's own log line -- report what is actually being used) and returns
    it.  Idempotent, and a no-op when --localization is omitted, so every
    existing command line keeps its exact behaviour.
    """
    preset = getattr(args, 'localization', None)
    if not preset:
        return args
    for key, value in LOCALIZATION_PRESETS[preset].items():
        if getattr(args, key, None) == _ARG_DEFAULTS[key]:
            setattr(args, key, value)
    return args


def pose_source_kwargs(args):
    """Robot() kwargs from options parsed via add_pose_source_args."""
    resolve_pose_source(args)
    return dict(pose_topic=args.pose_topic, pose_msg=args.pose_msg,
                odom_topic=args.odom_topic, pose_frame=args.pose_frame,
                base_frame=args.base_frame,
                lidar_lever_arm=getattr(args, 'lidar_lever_arm', True))


def describe_pose_source(args) -> str:
    """One-line human summary of where pose and velocity come from."""
    resolve_pose_source(args)
    if args.pose_msg == 'tf':
        pose = "tf %s -> %s" % (args.pose_frame, args.base_frame)
    else:
        pose = "%s (%s)" % (args.pose_topic, args.pose_msg)
    preset = getattr(args, 'localization', None)
    return "pose: %s | velocity: %s%s" % (
        pose, args.odom_topic, "" if not preset else "  [preset: %s]" % preset)
