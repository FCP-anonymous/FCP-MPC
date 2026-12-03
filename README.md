# From Prediction Uncertainty to Conformalized Distance Fields for Safe Motion Planning

Code for the experiments of the paper: FCP-MPC (functional conformal prediction over the predicted distance field, hard and
soft variants, with and without online adaptation) and the three baselines (ACP-MPC, CC-MPC, ECP-MPC), on

* **2D pedestrian navigation** with ETH-UCY recordings (`eth`, `hotel`, `univ`, `zara1`, `zara2`), and
* a **3D quadrotor benchmark** in PyBullet with 50 and 280 moving obstacles,

and the robot code of the **hardware experiment** on a Clearpath Jackal (`hardware/`, see `hardware/README.md`).

Each table and each quoted number of the simulation experiments is produced by a script in `experiments/`, and `scripts/*.sh` run them
in order.

## Layout

```
controllers/     the planners: func_cp_mpc.py (FCP-MPC, 2D), func_3d_mpc.py (FCP-MPC, 3D), acp_*, ecp_*, cc.py, cp_3d_mpc.py
cp/              functional_cp.py (FPCA + GMM envelope), online_rules.py (ACI, DtACI, conformal PID, ...)
planar/          2D simulators (sims/), entry point runner_2d.py, held-out calibration calib_2d.py, forecasts (predictions/)
quadrotor/       3D environment quad_env.py, simulators sim_*_3d.py, offline calibration calib_3d.py, benchmark settings benchmark.py
experiments/     one script per result of the paper (planar/, quadrotor/); common.py holds the shared settings
scripts/         shell entry points
utils.py         grid and distance-field helpers; viz_traj.py saves a plot of each run's trajectories
hardware/        robot code and analysis of the hardware experiment (ROS1; own README)
reference/       the tables of the paper as produced by this code, and the control times measured for the 3D real-time runs
results/         created by the scripts (not tracked)
```

## Install

Python 3.10. The 3D environment needs `gym-pybullet-drones`, which `requirements.txt` installs from its git commit.

```bash
conda create -n fcp python=3.10 -y && conda activate fcp
pip install -r requirements.txt
bash scripts/smoke_test.sh        # about 6 minutes on a fresh checkout: 7 controllers on one 2D scene, one 3D episode
```

The scripts call `python`; set `PYTHON=/path/to/python` to use another interpreter. The trajectory forecasts of the 2D experiments are
included (`planar/predictions/`, 63 MB), so no dataset has to be downloaded.

## Reproducing the paper

| Result | Command | Output |
|---|---|---|
| 2D results table, online-adaptation ablation, feasible-step table | `bash scripts/2d_main.sh` | `results/planar/tables/table_2d_{results,ablation,feasible_step}.tex` |
| Safety-progress trade-off figure | `bash scripts/2d_tradeoff.sh` | `results/planar/tables/fig_tradeoff.pdf` |
| 2D numbers quoted in the text: collision-free arrivals, constraint with the grid margin, time-to-goal objective, other predictors | `bash scripts/2d_extra.sh` | `results/planar/tables/summary.md`, `predictors.md` |
| Field-coverage table (appendix), online-rules table and long-run figure, early-to-late transfer (panel (b) of the residual-field figure) | `bash scripts/2d_analysis.sh` | `results/planar/tables/table_field_coverage.tex`, `table_online_rules.tex`, `fig_online_rules_drift.pdf`, `early_late.md` |
| 3D results table | `bash scripts/3d_main.sh` | `results/quadrotor/tables/table_3d_results.tex` |
| Density-shift table, coverage near the robot, online slack update, 3D early-to-late stability | `bash scripts/3d_analysis.sh` | `results/quadrotor/tables/` |
| All of the above | `bash scripts/run_all.sh` | |

Finished runs are skipped, so every script can be interrupted and restarted. Each script in `experiments/` can also be run on its own.
Its docstring states what it computes and what it writes.

| Script | What it does |
|---|---|
| `experiments/planar/run_fcp.py` | fits the 15 held-out envelopes and runs the four FCP-MPC variants. Options: `--budget-sweep`, `--time-cost`, `--grid-margin`, `--offline-cost` |
| `experiments/planar/run_baselines.py` | ACP-MPC, CC-MPC, ECP-MPC. Option: `--cc-sweep` |
| `experiments/planar/run_timing.py` | control time of the seven controllers, one process at a time |
| `experiments/planar/make_tables.py`, `fig_tradeoff.py`, `summarize.py` | tables, figure and text numbers from the stored runs |
| `experiments/planar/run_predictors.py` | FCP-MPC with AgentFormer and MoFlow forecasts |
| `experiments/planar/field_coverage.py`, `online_rules.py`, `early_late.py` | open-loop analyses of the envelope |
| `quadrotor/calib_3d.py` | offline envelopes of the 3D benchmark (calibration seeds 1000 to 1059) |
| `experiments/quadrotor/run_table.py`, `make_table.py` | the 170 episodes of the 3D table. `--timing` measures the control times |
| `experiments/quadrotor/density_shift.py`, `local_coverage.py`, `slack_update.py`, `early_late.py` | analyses in the 3D benchmark |

### Settings

* **2D.** Horizon 12 steps of 0.4 s, 128 x 128 grid, miscoverage level 0.1. Envelope with 2 FPCA modes and 3 GMM components per horizon
  step, fitted for every evaluation window on the frames of the scene outside that window (`planar/calib_2d.py`). Three evaluation
  windows per scene and 10 sampler seeds. The soft variant uses the per-step penalty weight with a violation budget of 0.707 m.
  All settings are in `experiments/planar/common.py` and in the controller table of `planar/runner_2d.py`.
* **3D.** Horizon 12 steps of 0.1 s, 40 x 40 x 40 grid, 5 FPCA modes and 5 GMM components, 17 evaluation seeds. All settings are in
  `quadrotor/benchmark.py`.
* Environment variables of the 2D FCP-MPC controller: `FCP_P_BASE` (FPCA modes, default 2), `FCP_K_MIX` (GMM components, default 3),
  `FCP_GRID_MARGIN=1` (evaluate the constraint at the nearest grid point and add the grid resolution to the clearance. Off in the main
  tables and reported separately in the text).

### Reproducibility

* All runs are seeded. On the machine used for the paper (Apple silicon, 10 cores, macOS, the package versions of `requirements.txt`)
  the scripts reproduce the tables in `reference/` exactly, apart from control times. Other platforms can differ in the last digits of
  the linear algebra, which can change individual closed-loop runs.
* **Control times** depend on the machine. They are measured in separate sequential passes (`run_timing.py`, `run_table.py --timing`).
  Run those on an otherwise idle machine.
* **Real-time rule of the 3D benchmark.** A solve started at step k occupies ceil(mean control time of step k / 0.1 s) planning periods.
  The rows of ECP-MPC and ACP-MPC therefore depend on the measured control times. `REFERENCE_TIMING=1 bash scripts/3d_main.sh` uses
  the control times measured for the paper (`reference/quadrotor/timing/`) and reproduces the table of the paper.
* The 3D episodes run one per process (`run_table.py` does this). Several episodes in one Python process share random state and give
  different trajectories.
* Disk: the 3D calibration caches its residual fields (about 1 GB per obstacle density) under `results/quadrotor/envelopes/`.

Approximate run times on the machine above, with 8 worker processes: `2d_main.sh` 15 min, `2d_tradeoff.sh` 15 min, `2d_extra.sh`
15 min, `2d_analysis.sh` 30 min, `3d_main.sh` and `3d_analysis.sh` about one hour each.

## Data

`planar/predictions/{scene}.pkl` holds, for every frame of a recording, the Trajectron++ forecast (12 steps), the observed history and
the realized future of every pedestrian: `{"prediction" | "history" | "future": {frame: {agent id: (T, 2) array}}}`, in metres.
`planar/predictions/agentformer/` and `planar/predictions/moflow/` hold the same frames and agents with the forecasts of AgentFormer and
MoFlow. `planar/prediction/external_predictor.py` documents how forecasts of another model are brought into this format.

## Not included

* The logs, maps and calibration caches of the hardware experiment (see `hardware/README.md`).
* Rendering of the 2D runs on the video frames of the recordings (each run saves a plot of its trajectories instead).
* The illustrative figures of the paper (problem setting, pipeline overview, residual-field panels other than (b), qualitative
  trajectories).

## License

MIT. See `LICENSE`.
