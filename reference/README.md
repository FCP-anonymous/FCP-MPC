# Reference outputs

Tables and summaries as produced by this code on the machine used for the paper (see the main README). A rerun writes the same files
under `results/`, so the two can be compared with `diff`.

| File | Script |
|---|---|
| `planar/table_2d_results.tex`, `table_2d_ablation.tex`, `table_2d_feasible_step.tex` | `experiments/planar/make_tables.py` |
| `planar/tradeoff.json` | `experiments/planar/fig_tradeoff.py` |
| `planar/summary.md` | `experiments/planar/summarize.py` |
| `planar/predictors.md` | `experiments/planar/run_predictors.py` |
| `planar/table_field_coverage.tex`, `table_field_coverage_horizon.tex` | `experiments/planar/field_coverage.py` |
| `planar/table_online_rules.tex` | `experiments/planar/online_rules.py` |
| `planar/early_late.md` | `experiments/planar/early_late.py` |
| `quadrotor/table_3d_results.tex`, `table_3d.md` | `experiments/quadrotor/make_table.py` |
| `quadrotor/table_density_shift.tex`, `density_shift.md` | `experiments/quadrotor/density_shift.py` |
| `quadrotor/local_coverage.md` | `experiments/quadrotor/local_coverage.py` |
| `quadrotor/slack_update.md` | `experiments/quadrotor/slack_update.py --summary` |
| `quadrotor/early_late_3d.md`, `table_early_late_3d.tex` | `experiments/quadrotor/early_late.py` |
| `quadrotor/timing/` | `experiments/quadrotor/run_table.py --timing` (control times of the paper, used by `REFERENCE_TIMING=1 scripts/3d_main.sh`) |

Control times in the tables depend on the machine. The 2D control times come from a sequential pass on an otherwise idle machine.
