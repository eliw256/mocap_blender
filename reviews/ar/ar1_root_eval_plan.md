# S3: AR1's first build: the root solve vs. SAM 3D Body (plan)

Holiday build order, step 3. Offline only: nothing that needs the printed board or new recordings. Stacked on S1
(`claude/speed-step`, PR #19) for `mocap/placement.py`. The AR1 scope (PR #18) named this the first thing to
build.

**S1 already measured**, with SAM's focal length: root travel 0.19 m RMSE vs. 0.31 m for the solver; absolute hip
depth 15 cm median error (0.6 cm bias); lateral 2.5 cm. This step adds what the AR overlay needs to know before any
hardware.

## Questions

1. **Overlay error in pixels.** The student's hip-relative 3D, placed by the root solve and projected with the
   camera's K, against independent 2D: SAM 3D Body's own 2D (`kp2d`) and MediaPipe's (the cached track). This is
   the number AR1 scores live.
2. **Focal-length sensitivity.** What an uncalibrated camera costs: focal ×0.8 / 0.9 / 1.1 / 1.2 → depth error and
   overlay px. This tells AR1 how much the ChArUco calibration matters.
3. **Per-person scale.** Depth error is constant-ish per person (limb scale). Learn one scale per track over the
   first 2 s against … nothing (no ground truth live). Options:
   - (a) none;
   - (b) a known height entered once (simulated with SAM's limb lengths);
   - (c) the median limb length over the first 2 s vs. an average adult prior.

   Measure the depth error for each.
4. **Error vs. distance:** depth error by SAM depth bins (< 2 m, 2–3 m, 3–4 m, > 4 m).
5. **Ground plane:** is the floor from placement consistent? The foot-height spread while contacts are on.

## How

`mocap/ar/root_eval.py`, from S1's saved self-tracked outputs (`out/distill/selftrack/v05s/<clip>.npz`: head-L0
3D, student 2D) and `takes/<clip>.sam3d.npz` (`cam_t`, `kp3d`, `kp2d`, `focal`, `size`) on the 30 real clips. CPU
only, minutes.

Results: `reviews/ar/ar1_root_eval.md` + `reviews/ar/root_eval/*.json` (numbers only).
