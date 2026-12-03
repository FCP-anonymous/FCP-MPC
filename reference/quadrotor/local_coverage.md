# Field coverage at i = 1 over the grid points reachable in one step

## N_obs = 280

Full field, 250 steps with a hovering robot: 0.560

| path | applied point | within 0.51 m (pooled; violated steps / steps) | within 1 m | within 2 m | full field on the same steps |
|---|---|---|---|---|---|
| FCP-MPC (soft), own seed | 1.000 | 0.9993 (1 / 1352) | 0.996 | 0.957 | 0.525 |
| FCP-MPC (soft), other seed | 1.000 | 1.0000 (0 / 1352) | 0.994 | 0.952 | 0.522 |
| FCP-MPC (hard), own seed | 1.000 | 1.0000 (0 / 3565) | 0.997 | 0.975 | 0.557 |
| FCP-MPC (hard), other seed | 1.000 | 0.9994 (2 / 3565) | 0.992 | 0.970 | 0.560 |

## N_obs = 50

Full field, 250 steps with a hovering robot: 0.875

| path | applied point | within 0.51 m (pooled; violated steps / steps) | within 1 m | within 2 m | full field on the same steps |
|---|---|---|---|---|---|
| FCP-MPC (soft), own seed | 1.000 | 1.0000 (0 / 1285) | 0.999 | 0.987 | 0.848 |
| FCP-MPC (soft), other seed | 1.000 | 1.0000 (0 / 1285) | 0.999 | 0.991 | 0.849 |
| FCP-MPC (hard), own seed | 1.000 | 1.0000 (0 / 1327) | 0.999 | 0.988 | 0.851 |
| FCP-MPC (hard), other seed | 1.000 | 1.0000 (0 / 1327) | 0.999 | 0.992 | 0.851 |

