# Live: the student + temporal head drive the avatar (body=student)

```
.venv/bin/python -m mocap.live --body student                      # or ?body=student on /session/start
.venv-trt/bin/python -m mocap.distill.live_student export out/distill/runs/dec18_full/best.pt   # once: TensorRT engine
```

## Results (RTX 2070 box, dance.mp4 fed as a 30 fps camera, test server on :8791)

| live mode | delay p50 / p95 | rate | real-clip pops* | BEDLAM seq. mm |
|---|---|---|---|---|
| pipeline (today's default) | 118 / 157 ms | 19 fps | 12.66 | - |
| student + head L1 (1 frame lookahead) | 122 / 139 ms | 25 fps | 3.47 | 49.3 |
| **student + head L0 (default)** | **84 / 100 ms** | **26 fps** | 3.89 | 50.5 |

\* 30 real clips through Blender and the judge; offline pipeline 1.67. Pipeline row: the incremental
solver replayed causally on the cached tracks (`tools/distill_livepipe_pops.py`). Student rows:
`mocap.distill.stream_eval`; the L0 row uses the TensorRT engine exactly as live does (`--trt`).

The delay is capture to avatar frame, counting the lookahead: with L1 the avatar shows the frame
before the newest. L0 is the default because it is the only mode inside the 100 ms budget. L1 is
`--student-head out/distill/temporal/runs/dec19_base_L1/best.pt`.

Per frame (L0, medians):
- tracking 33 ms: MediaPipe pose 27 (the student's box, the solver's root) and face 17, in parallel.
- solve 29 ms: the incremental solver still runs, for root, contacts, head and face.
- student 9.4 ms + head 4.4 ms (15 ms round trip through the sidecar). It runs on its own thread
  while the solver works, so it is not on the critical path (`student_wait` 0 ms).

## How it is wired

- **Sidecar.** mocap.live runs in `.venv` (MediaPipe, ONNX Runtime, no torch); the student needs
  `.venv-trt`. `mocap.distill.live_student` runs the student and the head in a `.venv-trt` process
  fed over a pipe:
  - in: a 384 px crop (442 KB) and its box;
  - out: the head's 3D for the frame L frames back.

  The sidecar is started on the first student session and kept for the next (about 15 s to load).
- **Crop.** The crop rule is the one the student and the head were trained and evaluated with: the
  box of the confidently tracked MediaPipe body points, ×1.2, square, holding the last box when
  nobody is tracked.
- **Frame contents.** The avatar frame is the solver's frame (root, head, face, contacts), with the
  student's body joints and hand orientation and shape (`student_pose`, shared with the offline
  `infer.to_take`).
- **Lookahead.** With L ≥ 1, the solver's frames wait L frames for the student's matching output.
- **Tracker.** Student mode turns RTMW3D and MediaPipe hands off; the student replaces both, and
  without them tracking drops from 54 to 33 ms.
- **Pacing.** The tracker takes a new camera frame only once the solver's queue is empty. With the
  student overlapped, the solver became the slowest stage, and frames queued behind it gave
  218 ms p50 before this change.

## TensorRT engine

The engine is an FP16 backbone with an FP32 decoder; DINOv2's resized position embedding is baked
in for the fixed input size. It runs in 9 ms (torch FP16: about 25 ms).
- **Per frame:** it differs from torch fp32 by 2 mm on easy frames and up to 58 mm on hard ones.
- **Not an engine bug:** on those same frames the student in fp32 moves up to 109 mm with 0.6/255
  of pixel noise (see `d4b_pop_gap.md`).
- **End to end it is equivalent:** 50.5 mm on BEDLAM sequences (torch 50.5) and 3.89 pops on real
  clips (torch 3.90).

## Not done / caveats

- **Frame rate.** The head was trained at 30 fps; live runs at 25–26. Its 31-frame window covers
  1.2 s instead of 1 s, and motion per frame is about 15% larger. Not measured. If it matters, train
  with random frame strides.
- **Webcam.** Measured on a video played as a camera only, not on a webcam, and not with Blender
  attached. `/window.npz` carries the student's frames (joints, hand_quat, hand_shape; checked).
- **Wasted solver work.** The solver still does its own body solve (29 ms) even though the student
  replaces it. A student-aware solver that skips it would cut the delay further.
