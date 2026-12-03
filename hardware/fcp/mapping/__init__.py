"""3D mapping helpers (ROS-free cores).

The hardware mapping run produces two artefacts from ONE drive:

  * the 2D static occupancy map the planner loads as its prior
    (``fcp/tools/static_map.py``, unchanged), and
  * a 3D point-cloud map (``.pcd``) that the 3D localization node matches
    live scans against (``fcp/localization/``).

Everything in this package is importable without ROS so the same code can be
exercised off-robot on saved clouds.
"""
