# S1: first speed step: results

Plan: `s1_speed_step_plan.md`. **Every bar passes.** Live capture → solved frame goes from **85/103 ms at 25 fps
to 19/22 ms at 30 fps** (face off), with the same accuracy and pops.

```
.venv/bin/python -m mocap.live --body student --lean [--face mediapipe]      # the lean live path
.venv-trt/bin/python -m mocap.distill.selftrack_eval run|aist|pops|sam|loss   # offline checks
.venv/bin/python tools/speed_replay.py --mode lean --face off                 # latency by replay
```

## Results against the bar

| bar | target | result |
|---|---|---|
| latency p50 / p95, 30 fps replay (6 clips) | ≤ 45 / 60 ms | **19.2 / 21.8 ms** (face off); 21.1 / 32.2 (MediaPipe face) |
| processing rate | ≥ 30 fps | **30.1 fps** (both) |
| AIST++ PA-MPJPE, head L0 | ≤ 59.8 mm | **58.85** (MediaPipe box every frame: 58.77) |
| 30-clip pops, head L0 | ≤ 3.89 | **3.877** (MediaPipe box: 3.887) |
| placement root vs SAM 3D Body | closer than the solver | travel error **0.19 m vs 0.31 m**, closer on **24 / 30** clips |
| track-loss recovery | < 0.5 s | **0 s** in 10 / 10 blanked-second trials |

**Latency by replay**, the same 6 clips each mode (dance, phone, winner, excited, two AIST), 30 fps, test port
8795:

| live mode | p50 ms | p95 ms | worst-clip p95 | fps | dropped |
|---|---|---|---|---|---|
| `--body student` today (MediaPipe pose + face + solver, head L0) | 85.2 | 103.4 | 105.7 | 25.3 | 16–18% |
| **`--body student --lean`, face off** | **19.2** | **21.8** | 23.2 | **30.1** | 2–4% |
| `--lean --face mediapipe` | 21.1 | 32.2 | 43.6 | 30.1 | 2–6% |

**Per frame (lean, face off, medians):**
- student 9.5 ms (TensorRT) + head 4.4 ms, 14.6 ms round trip through the sidecar;
- crop 0.4 ms;
- placement + head rotation 2.5 ms;
- total 18.4 ms.

MediaPipe pose runs only to (re)detect, in the background, on ~3% of frames (28 ms when it does). The latency is
capture timestamp → solved frame; webcam exposure and USB come on top, as before.

## What changed

1. **`mocap/distill/crop_track.py`, the student tracks its own crop:**
   - **Box:** the training rule (body points inside the image, ×1.2, square) on the student's 2D, with half the
     box's last-frame velocity and a 3 Hz One-Euro filter.
   - **Re-detect** with MediaPipe on box collapse, box leaving the image, points on the crop border, every 30
     frames, or a lost person.
   - **Detection share:** median **3.3%** of frames; 25.8% on a face close-up (expressions), where any crop cuts
     the person.
   - **The tuning that mattered:** full velocity extrapolation fed the student's own noise back into the crop
     (pops 4.09, a fail). Half velocity plus the box filter brought pops back to 3.877.

   | variant | AIST++ PA | accel err | pops |
   |---|---|---|---|
   | MediaPipe box every frame (today) | 58.77 | 23.21 | 3.887 |
   | self-track, full velocity | 58.84 | 24.63 | 4.091 |
   | self-track, no velocity + box filter | 58.89 | 23.45 | 3.924 |
   | **self-track, ½ velocity + box filter (default)** | **58.85** | **23.52** | **3.877** |

2. **`mocap/placement.py` replaces the solver's root and contacts:**
   - the hips' camera-space translation from the student's 3D + 2D and the focal length (linear least squares +
     Gauss–Newton, 0.46 ms);
   - camera pitch from the student's legs (origin moved on pitch changes, so the root never jumps);
   - world root in the take's convention, One-Euro filtered;
   - floor, contacts, airborne and vertical bounce with the solver's formulas.

   Against SAM 3D Body (30 clips, both with SAM's focal length): absolute hip depth **15 cm** median error
   (0.6 cm bias), lateral **2.5 cm**. The root's travel is 0.19 m RMSE, against 0.31 m for the incremental solver.
3. **Head rotation from the student's face points:** `solve.solve_head` on the student's body. `--face mediapipe`
   adds MediaPipe face blendshapes and its head matrix, in parallel, for +2 ms p50 and +10 ms p95.
4. **`mocap.live --body student --lean`:**
   - **Loop:** one loop on the newest frame. No FrameTracker per frame and no IncrementalSolver.
   - **Output:** the frame dict has the take's keys, so `/window.npz` and Blender are unchanged.
   - **Logged per frame:** crop stats (re-detect reasons, recovery).
   - **Sidecar:** now also returns the student's raw 2D (`StudentClient.push_box`).

## Caveats

- **Face off is a still face.** Blinks, visemes and gaze are only there with `--face mediapipe` (raw blendshapes,
  without the solver's blink and gaze logic). Hand contacts (`contact_w`) are zero.
- **Offline vs live detection:** the offline checks detect in line, while live detects in the background (the
  result lands one frame later). Not measured separately live.
- **Replay isn't a camera:** replay clips were 25–30 fps videos played as a 30 fps camera. A real webcam adds
  exposure and USB time, and the C525 delivered ~16 fps in Eli's room.
- **Depth scale:** absolute depth relies on the student's limb scale (+3–7%) and the solver's default focal
  length. AR1 passes the calibrated K.

Stacked on `claude/aistpp-eval` (#15) for the AIST++ scorer. Results are in `reviews/distill/s1/` (numbers only).
