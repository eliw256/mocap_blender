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
| S1 first speed step (self-tracking crop, placement.py, lean live path) | claude/speed-step | – | plan written, building |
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
