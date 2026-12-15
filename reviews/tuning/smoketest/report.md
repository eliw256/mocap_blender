# Overnight solver tuning: smoketest

65 candidates judged on 5 clips (dance, excited, expressions, phone, winner). Cost is relative to the current hand-tuned solver, which scores **1.00** on every clip (0.90 = 10% better). Lower is better. Fidelity may drop at most a little before it's penalised, so a lower cost means better-looking motion that still follows the performance.

## Recommendation: trial 51 (cost 0.870, 13% better)

Watch `videos/<clip>_compare.mp4` (left: current solver, right: candidate) before adopting it. To try it on any clip:

```bash
MOCAP_PARAMS=reviews/tuning/smoketest/best.json .venv/bin/python -m mocap run clip.mp4 --preview
```

| parameter | current | candidate | what it does |
|---|---|---|---|
| `body.hampel_k` | 3 | 3.99 | spike rejection threshold on body joints (lower = more spikes removed) |
| `body.smooth_hz` | 6 | 4.07 | body joint smoothing cutoff |
| `body.conf_hz` | 2 | 1.27 | how fast tracked/guessed blend weights may change |
| `body.hold_s` | 1.5 | 1.12 | how long an unseen limb holds its last pose before relaxing |
| `body.sam_trust` | 0.8 | 0.928 | confidence given to SAM 3D Body for limbs MediaPipe can't see |
| `hands.sharp_hz` | 5 | 4.05 | hand rotation smoothing when well tracked |
| `hands.soft_hz` | 1.5 | 2.03 | hand rotation smoothing when guessed |
| `hands.shape_hz` | 5 | 5.42 | finger curl smoothing |
| `root.x_hz` | 2.5 | 1.4 | sideways travel smoothing |
| `root.depth_hz` | 0.7 | 0.544 | toward/away-from-camera travel smoothing |
| `root.z_hz` | 3 | 4.88 | vertical (jump) smoothing |
| `root.vert_hz` | 3 | 1.68 | vertical offset smoothing |
| `contacts.hz` | 4 | 6.1 | foot contact (lock) smoothing |

## Top candidates

| trial | cost | clips better | Gemma flags (cand / baseline / windows) | status |
|---|---|---|---|---|
| 51 | 0.870 | 5/5 | 0 / 0 / 0 | recommended |
| 57 | 0.883 | 4/5 | 0 / 0 / 0 |  |

## Per clip, trial 51 vs current

| clip | cost | pops | jitter | foot slide (m/s) | hand in head (m) | motion lost | body dir. error (deg) | face error |
|---|---|---|---|---|---|---|---|---|
| dance | 0.85 | 0.75 → 0.74 | 0.052 → 0.048 | 0.081 → 0.058 | 0.0000 → 0.0000 | 54% → 55% | 12.2 → 12.2 | 0.0120 → 0.0120 |
| excited | 0.90 | 1.32 → 1.25 | 0.083 → 0.078 | 0.289 → 0.242 | 0.0001 → 0.0001 | 43% → 45% | 12.0 → 12.0 | 0.0341 → 0.0341 |
| expressions | 0.82 | 0.15 → 0.12 | 0.024 → 0.021 | 0.053 → 0.041 | 0.0000 → 0.0000 | - | 11.5 → 11.5 | 0.0083 → 0.0083 |
| phone | 0.92 | 0.19 → 0.19 | 0.026 → 0.025 | 0.028 → 0.025 | 0.0000 → 0.0000 | 36% → 39% | 6.4 → 6.4 | 0.0086 → 0.0086 |
| winner | 0.86 | 0.40 → 0.33 | 0.078 → 0.070 | 0.118 → 0.100 | 0.0000 → 0.0000 | 31% → 32% | 8.7 → 8.7 | 0.0133 → 0.0133 |

## What Gemma noticed (candidate flagged, baseline not)

- skipped
- skipped
