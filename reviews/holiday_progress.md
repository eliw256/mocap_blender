# Holiday progress log (Eli away Dec 22 – ~29)

The running log for the unsupervised build order: what's done, the numbers, what's blocked, what's next. It's
updated after each chunk of work. It is also the working session's memory across context compaction.

**Rules:**
- One card, one branch, one PR per step, all from main.
- Nothing merged, nothing pushed to main, no card moved to Done.
- No datasets in git; no datasets or takes deleted.
- Stop at anything needing Eli in person.

## Steps
| step | branch | PR | status |
|---|---|---|---|
| S1 first speed step (self-tracking crop, placement.py, lean live path) | claude/speed-step (stacked on claude/aistpp-eval, #15, for the AIST++ scorer) | – | offline bars pass; lean live path + latency next |
| S2 2D-first bake-off (EgoBody loader, student vs RTMPose + fitted skeleton) | – | – | EgoBody extracting |
| S3 AR1 first build (placement vs SAM cam_t, 30 clips) | – | – | waits for S1's placement.py |

## Log

### Dec 22
- **EgoBody disk check:**
  - `egocentric_color.zip` is 79 GB, against 196 GB free on the SSD. No HDD move needed: only the **val + test**
    recordings (60 of 125) are extracted in place, plus calibrations, kinect params and the interactee SMPL-X fits
    (train / val / test).
  - Train-split frames stay zipped. Nothing is deleted.
- **S1 plan:** `reviews/distill/s1_speed_step_plan.md` (branch `claude/speed-step`).
- **S1, offline bars, all passed** (`mocap/distill/selftrack_eval.py`; data in `out/distill/selftrack/v05s/`):

  | bar | result | target |
  |---|---|---|
  | AIST++ PA, head L0 | **58.85** | ≤ 59.8 (MediaPipe box every frame: 58.77) |
  | 30-clip pops | **3.877** | ≤ 3.89 (MediaPipe box: 3.887) |
  | placement root travel vs SAM 3D Body | **0.19 m** RMSE, closer on **24/30** clips | closer than the solver (0.31 m) |
  | absolute hip depth vs SAM | 15 cm median error, 0.6 cm bias | (AR1 reference) |
  | track-loss recovery | **0 s** in 10/10 trials | < 0.5 s |

  - MediaPipe re-detects on 3.3% of frames (median), 25.8% at most (expressions, a face close-up).
  - Full velocity extrapolation fed the student's noise back (pops 4.09). Half velocity plus a 3 Hz One-Euro
    filter on the box fixed it.
- **Next:** the lean live path (no FrameTracker, no solver), then latency by 30 fps replay (≤ 45/60 ms, ≥ 30 fps).
