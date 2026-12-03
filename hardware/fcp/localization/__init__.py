"""3D map-based localization (the localize half of the map-then-localize split).

``map_matcher`` is the ROS-free scan-to-map registration core (Open3D ICP with
degeneracy handling); ``fastlio_localization_node`` is the ROS node that drives
it from FAST-LIO2's odometry and publishes ``map -> odom``, exactly like AMCL
does, so every runner's existing ``--pose-msg tf`` path works unchanged.
"""
