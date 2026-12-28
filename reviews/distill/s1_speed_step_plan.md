# S1: first speed step: the student tracks itself (plan)

Holiday build order, step 1 (Eli away Dec 22 – ~29; approved unsupervised; nothing merges until he's back).

**Today** (`mocap.live --body student`, head L0; PR #12): 84/100 ms p50/p95, 26 fps. The time goes to:
- MediaPipe pose, every frame, just for the crop box: 27 ms;
- MediaPipe face: 17 ms (in parallel with pose);
- the incremental solver: 29 ms, which now only supplies root, contacts, head and face;
- pacing behind the solver's queue.

The student itself is 9 ms (TensorRT) + 4 ms head, and off the critical path.

**Pass bar:**
- ≤ 45/60 ms p50/p95 and ≥ 30 fps on 30 fps replays;
- AIST++ PA-MPJPE no more than 1 mm worse than 58.8 (≤ 59.8);
- 30-clip pops not worse than 3.89;
- the placement root closer to SAM 3D Body's camera translation than the solver's root;
- track-loss recovery < 0.5 s, with counts logged.

## What changes

1. **The student tracks its own crop** (`mocap/distill/crop_track.py`, `CropTracker`):
   - **Box:** the box for frame t+1 comes from the student's 2D at t: the bounding box of its body points (in image
     pixels via the crop transform), ×1.2, square, the same rule as training. It's shifted by the box's velocity.
     Because the student runs one frame behind (pipelined), the box for frame t is extrapolated from t−1's output.
   - **Re-detect** with MediaPipe pose (one call, 27 ms, on that frame only) when:
     - the 2D spread collapses (box side < 0.5× its 1 s median);
     - the box leaves the frame (< 50% inside);
     - the student's points pile up on the crop border (the person is walking out of it);
     - every 30 frames as a safety net;
     - no person was tracked last frame (startup and after a loss).
   - **Logged:** re-detect counts by reason, frames without a person, recovery time.
2. **`mocap/placement.py` replaces the solver's root and contacts.** Per frame, causal:
   - **Camera-space hip translation:** solve t so the student's 3D (hip-relative, camera axes, metres) projects
     onto its own 2D with focal f. f is the solver's `0.8 · max(W, H)` unless a calibration is given (AR1 will
     pass the real K). It's a linear least-squares start, then 3 Gauss–Newton steps, with torso and legs weighted
     up. Under 0.2 ms.
   - **Levelling:** camera pitch from the student's own 3D (ankle → hip direction while the legs are straight, as
     `level_camera`), re-estimated once a second.
   - **Root in the take's convention:** (x right, y depth, z up), metres, relative to the first frame. One-Euro
     filters per axis, with depth slower.
   - **Floor:** a running low percentile of the feet's world height.
   - **Contacts:** foot speed + height above the floor, using the solver's formulas on the student's points.
     Airborne and vertical bounce as in `_root`.
   - The solver stays available behind `--root solver`.
3. **Head rotation from the student's face points** (nose, eyes, ears: the pose part of `solve_head`). MediaPipe
   face (blendshapes, blinks, gaze) stays behind `--face mediapipe`. Measured both ways; face off means a neutral
   face.
4. **A lean live path:**
   - `mocap.live --body student --lean` runs no FrameTracker and no IncrementalSolver.
   - Per frame: capture → crop (from the tracker) → student + head (sidecar) → placement + head rotation → the
     frame dict (same keys as today, so `/window.npz` and Blender are unchanged).
   - The face, when on, runs in parallel on a head crop taken from the student's 2D.
5. **Latency by replay:** `tools/speed_replay.py` plays recorded clips through the real live server at 30 fps (on
   a spare port, never 8770) and collects `/history.json` for p50/p95 latency, fps, drops and the per-stage
   breakdown.

## How each bar is checked

| bar | how |
|---|---|
| ≤ 45/60 ms, ≥ 30 fps | `speed_replay` on 6 clips (dance, phone, winner + 3 AIST), 60 s each, face off and on |
| AIST++ PA ≤ 59.8 | the D5b scorer (`mocap.distill.aistpp eval`) on crops from the self-tracking replay (offline: the same `CropTracker`, causal, frame by frame) |
| pops ≤ 3.89 | `stream_eval`'s real-clip judge on takes built from those outputs, with placement roots |
| placement vs SAM | on the 30 clips: camera-space hip depth and lateral position vs. SAM's `cam_t` + hip (both with SAM's focal); the solver's depth from its own formula as the comparison |
| recovery < 0.5 s | the person removed for 1 s (frames blanked) in 10 places across clips; time until the box matches MediaPipe's again (IoU > 0.5); counts per reason |

## Risks

- **Drift:** self-tracking can lock onto a wrong region and never correct itself. Re-detects on spread collapse,
  border points and every 30 frames are the guard, and the counts will show it.
- **Depth:** depth from the student's metric limbs has a constant scale error (limbs 1.03–1.07×). It doesn't
  matter for relative travel, but it does for AR, so it's logged.
- **Face off:** a static face on the avatar. That's acceptable for speed numbers, but not for the final product.

Branch `claude/speed-step` from main. PR for Eli's review; nothing merges until he's back.
