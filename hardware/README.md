# Hardware experiment

Code of the real-robot experiment of the paper: soft FCP-MPC with the field-wise online adaptation on a Clearpath Jackal that
navigates among pedestrians. The code runs on the robot and uses its ROS1 software stack, so it cannot be run without the robot.
It is released so that the deployed controller, the perception pipeline and the calibration can be read. The analysis script
(`analysis/paper_numbers.py`) shows how the hardware numbers of the paper were computed from the run logs.

The code is the robot code at the time of the experiment. The only change since the deployed version is a refactor that adds the
opt-in `--route-on-prior` option. That option was off in all runs, and with it off the controller is unchanged.
Comments keep the development notes of the robot code, some with the date of a change.

## Platform

* Clearpath Jackal, ROS1 Melodic on a Jetson Xavier.
* Ouster lidar (10 Hz), RGB-D camera, wheel and IMU odometry.
* Python 3.9 environment with `requirements_robot.txt` and `rospy` on the path. The person detector runs as a TensorRT server
  under the system Python of JetPack (`scripts/run_yolo_trt.sh`).
* Localization: AMCL on a 2D map of the site (`launch/hw_localization.launch`). The FAST-LIO2 scan-to-map localizer
  (`launch/hw_localization_fastlio.launch`, `scripts/run_fastlio_localization.sh`) is included but was not used in the runs of
  the paper.

## Layout

```
fcp/controllers/   fcp_mpc.py (FCP-MPC, hard), fcp_mpc_soft.py (soft), fcp_mpc_afcp.py (with online adaptation),
                   sampling MPC utilities; acp_mpc.py, ecp_mpc.py, cc.py, sqp_mpc.py are the baselines of the controller module
fcp/cp/            functional_cp.py (FPCA + GMM envelope), afcp.py (field-wise online adaptation)
fcp/detection/     lidar clustering, camera detector (YOLO, local or TensorRT), frustum localizer, fusion
fcp/tracking/      Kalman tracker of the pedestrians
fcp/prediction/    linear and learned (MLP) trajectory predictors, weights of the MLP
fcp/localization/  scan-to-map localizer (FAST-LIO2 variant)
fcp/mapping/, fcp/planning/   occupancy and point-cloud maps, route field for --route-on-prior
fcp/tools/         calibration data collection, scenario extraction, cache fitting, static maps
fcp/run_fcp_mpc.py the runner: perception, prediction, controller, command loop, logging
scripts/           shell entry points (below)
launch/, config/   ROS launch files, FAST-LIO2 and RViz configuration
analysis/          paper_numbers.py, the analysis of the eight runs
```

## Pipeline

All commands run from this directory, inside `tmux` on the robot, with this directory on `PYTHONPATH`. Each script lists its options
in its header.

1. **Map and localization.** Build a 2D map of the site (`maps/<site>.yaml` and `.pgm`, map_server format) and start AMCL with
   `roslaunch launch/hw_localization.launch map:=maps/<site>.yaml`.
2. **Person detector.** `scripts/run_yolo_trt.sh` (TensorRT engine built from `yolov8n` once per Xavier, see the script header).
3. **Calibration data.** With the robot parked, `scripts/collect_session.sh` logs the tracked pedestrians and the predictions of the
   chosen predictor and extracts the scenarios into `fcp/ped_scenarios/`. Repeat over sessions.
4. **Envelope.** `scripts/build_cache.sh` fits the functional CP envelope on the pooled scenarios and writes it, with the static map,
   to `fcp/cp_cache/`.
5. **Runs.** `scripts/run_fcp_experiment.sh <goal_x> <goal_y>`. Every run writes a log directory with `data.pkl` and
   `experiment.txt` (the full configuration).

Configuration of the runs of the paper (identical in all eight runs, as recorded in `experiment.txt`):

```bash
POSE_MODE=amcl CONSTRAINT=soft AFCP=field PREDICTOR=mlp TUNED_TRACKER=1 ICS_BRAKE=1 MAX_ANG_ACC=1.5 \
YOLO_BACKEND=trt STATIC_MAP=maps/<site>.yaml CACHE=fcp/cp_cache/<site>_pedonly_mlp.pkl \
./scripts/run_fcp_experiment.sh <goal_x> <goal_y>
```

This gives: soft constraint with the fixed weight w = 100; field-wise adaptation with α = 0.1, step γ = 0.05, multiplier mode,
1024 anchors and a 12-step warm-up; Δt = 0.2 s, horizon N = 12, 1200 sampled rollouts, |v|, |ω| ≤ 0.7; robot radius 0.4 m,
obstacle radius 0.5 m, δ = 0.05 m; static check with the Jackal rectangle plus 0.15 m; acceleration limits 0.5 m/s² and
1.5 rad/s²; envelope on a 128 x 128 grid over 30 m. `ICS_BRAKE=1` keeps only plans that can brake to rest without hitting the
static map. It concerns the static map only, not the pedestrians.

## Analysis

`analysis/paper_numbers.py` replays the tracker and the deployed controller on the logged states and writes the tables,
figures and the `numbers.tex` macros behind the hardware numbers of the paper (mean control time, pedestrian encounters, path
lengths, field coverage). Its docstring lists the stages and the environment variables that point to the logs, the cache and
the output directory.

## Not included

* Run logs, bags and dashboard videos: they contain camera images of the people at the site.
* Site maps, scenario pools and calibration caches: they describe the building where the experiment took place.
* The YOLO weights and TensorRT engine: download `yolov8n` from Ultralytics (AGPL-3.0) and build the engine on the robot.
