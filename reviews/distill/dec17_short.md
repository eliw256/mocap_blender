# First real training run: `dec17_short` (2026-12-17)

Commit 9604ef5 · DINOv2 ViT-B/14 @378 (pretrained) + single-pass head → 75 points (33 body + 2×21
hands), 3D hip-relative + 2D crop · BEDLAM v1 MP4s: 27 scenes (4.94 M body-frames) train, 3 scenes
held out (close-up, orbit, static; 2,100 fixed crops) · 36,000 steps × 12 crops (432k crops, about
9% of one pass) · 3.58 h on the RTX 2070 · 33.5 crops/s, loader wait 0.8%.
Full log: `dec17_short_log.jsonl`. Checkpoints: `out/distill/runs/dec17_short/{best,last}.pt` (not in git).

| step | body mm | hands mm | hands rel. wrist mm | body 2D px | hands 2D px |
|---|---|---|---|---|---|
| 200 (test run) | 218 | 320 | 118 | 39.6 | 56.0 |
| 2,000 | 176 | 258 | 103 | 27.3 | 41.4 |
| 10,000 | 118 | 160 | 63 | 17.0 | 22.8 |
| 20,000 | 96 | 135 | 53 | 12.5 | 17.7 |
| 30,000 | 82 | 115 | 48 | 10.6 | 15.0 |
| 36,000 | **78.7** | **110** | **46** | **10.2** | **14.4** |

Errors are mean per-point 3D distance (hip-relative, no alignment) and 2D distance at 384 px, on
held-out BEDLAM scenes. The people recur across BEDLAM scenes, so these are new scenes, cameras and
motions, not new people. They are not comparable with published 3DPW numbers.

**Still improving at the end:** −7 mm over the last 10k steps, with the learning rate already
decayed to its floor (0.1× from 26k on). No sign of a plateau or of overfitting, and the run saw
under a tenth of the data.

**Next, needs Eli's go-ahead:** a full-day run (about 6× the steps), with the schedule stretched
over the whole day. Before trusting the numbers: time DINOv2 @378 in TensorRT (729 tokens vs. the
576 timed in PR #6), and evaluate on real video (D5), not just BEDLAM.
