# FCP-MPC with the projection slack updated online

N_obs = 280, 17 seeds; steps over the runs that reach the goal.

| row | collision | infeasible | steps | reached | field coverage in the episodes, i = 1, 2, 3, 6, 12 | static slack on the same steps | slack eps_1 (m) |
|---|---|---|---|---|---|---|---|
| FCP-MPC (soft), static slack (table) | 0.005 ± 0.013 | 0.000 | 79.5 ± 12.5 | 100% | -- | -- | -- |
| FCP-MPC (soft), online update | 0.008 ± 0.016 | 0.000 | 76.4 ± 9.4 | 100% | 0.896 / 0.893 / 0.901 / 0.907 / 0.900 | 0.521 / 0.848 / 0.963 / 0.978 / 0.985 | 0.090 -> 0.139 |
| FCP-MPC (hard), static slack (table) | 0.028 ± 0.032 | 0.460 | 182.2 ± 41.1 | 59% | -- | -- | -- |
| FCP-MPC (hard), online update | 0.028 ± 0.029 | 0.461 | 171.4 ± 58.5 | 65% | 0.897 / 0.898 / 0.903 / 0.908 / 0.905 | 0.563 / 0.892 / 0.980 / 0.988 / 0.987 | 0.090 -> 0.137 |
