# D4b: the pop gap (student + temporal head vs. the pipeline)

**Where it stands.** The real-clip pops of the student + causal head (3.47) did not get closer to the
offline pipeline's 1.67 without losing accuracy. But the offline pipeline sees the whole clip. The
live pipeline it replaces (incremental solver, causal, 30 fps) scores **12.66 pops** on the same 30
clips, and the student + head pops less on **30 of 30 clips**. The gap that remains is the gap to
hindsight.

## Where the pops are (30 real clips, judge pops per bone)

`tools/distill_bonepops.py student head_dec19_base_L1 pipeline livepipe`

| bone | student | head L1 | live pipeline (causal) | offline pipeline |
|---|---|---|---|---|
| upper_arm_l / r | 0.42 / 0.44 | 0.18 / 0.19 | 0.66 / 0.85 | 0.08 / 0.12 |
| forearm_l / r | 1.26 / 1.07 | 0.57 / 0.52 | 1.71 / 1.48 | 0.42 / 0.44 |
| hand_l / r | 1.67 / 1.52 | 0.77 / 0.75 | 2.82 / 2.68 | 0.23 / 0.25 |
| thigh_l / r | 0.12 / 0.10 | 0.05 / 0.03 | 0.33 / 0.10 | 0.00 / 0.00 |
| shin_l / r | 0.20 / 0.14 | 0.11 / 0.07 | 0.28 / 0.27 | 0.04 / 0.03 |
| foot_l / r | 0.25 / 0.22 | 0.14 / 0.15 | 0.64 / 0.80 | 0.04 / 0.04 |
| head, chest | 0.02 | 0.01 | 0.16 | 0.00 |
| **total** | **7.43** | **3.52** | **12.77** | **1.69** |

Hands are the largest gap to offline (3x); forearms are close. Pops are spiky: the top 5% of
frames hold 55% of the head's pop mass.

## What was tried (all L = 1, inputs keypoints + token, 20k steps, same data as D4)

| head | change | BEDLAM seq. mm | accel err | real pops | jitter | limbs vs pipeline |
|---|---|---|---|---|---|---|
| dec19_base_L1 (D4) | - | **49.3** | 7.6 | 3.47 | 0.162 | **16.1°** |
| pg_d1p2 | + direction-accel loss, pop hinge (unit directions) | stopped: val 244 mm at 2k steps | | | | |
| pg2_d1p2 | same, divided by ground-truth lengths | stopped: val 79 mm at 8k | | | | |
| pg3_d03p05 | same, lighter (0.3 / 0.5) | 61.4 | 7.7 | **2.70** | **0.139** | 24.9° |
| pg4_len | unit directions + segment-length loss | stopped: val 67 mm at 4k, rising | | | | |
| pg5_hw | velocity/accel weight x4 on hand points, x2 on elbows/wrists | 51.0 | 9.7 | 3.30 | 0.165 | 16.2° |
| head L1 + causal hand filter (One Euro, 1 Hz) | take-level, no retraining | - | - | 2.84 | - | - |

- **Direction-space losses get gamed through segment length.** A pop is the angle's acceleration,
  and for the same point noise a longer segment turns less. With unit directions the head lowers the
  loss by stretching segments; dividing by the ground-truth lengths turns it into shrinking them:
  pg3's hands are at 0.32-0.60 of their true length, its arms at 0.78
  (`segments(pred) / segments(gt)` on validation tracks; D4's head: 0.85-0.99). That is where its
  2.70 pops and its 61 mm come from. An explicit length loss (pg4) did not stop the drift.
- **Position-space weighting** (pg5) cannot be gamed but barely moves pops (3.47 -> 3.30) and costs
  body smoothness (accel err 7.6 -> 9.7).
- **A causal hand filter** works (3.47 -> 3.22 at 3 Hz, 2.84 at 1 Hz) but a 1 Hz cut-off delays a
  turning hand by ~150 ms. Not applied; for the live path it would be a per-viewer setting at most.

## Why: the student is chaotic on some frames

Found while checking the TensorRT engine (see the live card): on hard frames the student's 3D
moves up to **109 mm in fp32 when 0.6/255 of noise is added to the pixels** (frames 22-44 of
dance.mp4, centre crop; 2 mm on easy frames). Torch fp16 differs from fp32 by 1-8 mm on the same
frames. So a part of the per-frame noise the head has to remove is not in the image at all. It is
the student being sensitive, which smoothing with 1 frame of lookahead can only partly hide.
Directions this suggests, not tried yet:
- noise / jitter consistency in the student's training (the same crop, perturbed, should give the
  same pose);
- test-time averaging of 2 crops (the engine is 9 ms, so live could afford it).

## Reproduce

```
.venv-trt/bin/python -m mocap.distill.temporal train --name pg3_d03p05 --lookahead 1 --inputs kp+tok --dir-w 0.3 --pop-w 0.5
.venv-trt/bin/python -m mocap.distill.temporal train --name pg5_hw --lookahead 1 --inputs kp+tok --hand-w 4 --arm-w 2
.venv-trt/bin/python -m mocap.distill.stream_eval out/distill/runs/dec18_full/best.pt --head out/distill/temporal/runs/<run>/best.pt
.venv-trt/bin/python tools/distill_bonepops.py student head_dec19_base_L1 pipeline livepipe
.venv/bin/python tools/distill_livepipe_pops.py          # the live causal pipeline on the same clips
.venv/bin/python tools/distill_handfilt.py head_dec19_base_L1 1 0.1
```
Logs: `reviews/distill/d4b/`. All BEDLAM-derived data stays in `out/` (not committed).
