# Live tuning: live10_lag0

62 trials · train 20 clips, validation 10 clips of other performers (BR, LH, LO, WA, phone)

| | train sk_cost | train dev (deg) | validation sk_cost | validation dev (deg) |
|---|---|---|---|---|
| defaults | 6.35 | 8.3 | 2.87 | 7.8 |
| best (trial 42) | 5.66 | 8.5 | 2.00 | 7.9 |

| parameter | default | best |
|---|---|---|
| body.hampel_k | 3 | 3.262 |
| body.smooth_hz | 6 | 5.061 |
| body.conf_hz | 2 | 3.44 |
| body.hold_s | 1.5 | 0.542 |
| hands.sharp_hz | 5 | 5.201 |
| hands.soft_hz | 1.5 | 1.675 |
| hands.shape_hz | 5 | 7.324 |
| root.x_hz | 2.5 | 4.697 |
| root.depth_hz | 0.7 | 1.184 |
| root.z_hz | 3 | 5.171 |
| root.vert_hz | 3 | 2.491 |
| contacts.hz | 4 | 2.902 |
