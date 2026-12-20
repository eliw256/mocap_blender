# D5b: real-video ground truth on our own clips (AIST++)

These are the first accuracy numbers on real video. 25 of the 30 real clips we score with the judge are AIST Dance
Video Database videos. AIST++ (Google, **CC BY 4.0**, annotations only, no registration) gives 3D keypoints for
them, triangulated from 9 synchronised cameras and temporally smoothed (`keypoints3d_optim`, 60 fps), plus the
cameras.

```
.venv-trt/bin/python -m mocap.distill.aistpp align    # time-align clips to annotations
.venv-trt/bin/python -m mocap.distill.aistpp check    # reproject GT onto the video
.venv/bin/python tools/aistpp_offline_nosam.py        # the offline solver without SAM 3D Body
.venv-trt/bin/python -m mocap.distill.aistpp eval
```

Data is in `out/aistpp/` and not committed. The repo holds only the numbers here and in `d5b/`.
Attribution: AIST++ (Li et al., ICCV 2021), AIST Dance Video Database (Tsuchida et al., ISMIR 2019).

## Is the ground truth lined up?

- **Time.** Our clips are 29.97 fps cuts of the 59.94 fps originals in `downloads/aist_raw/`. The start offset was
  found by matching greyscale thumbnails: 0, 3 or 5 s, matching error 0.001 on every clip, so exact.
  Annotation k is time k/60 s.
- **Space.** GT was moved into camera c01's frame with AIST++'s calibration. Reprojected onto the clip it lands a
  **median 5–7 px** from MediaPipe's 2D points on 1080p frames (11 px on the worst clip). GT covers every frame.

## Results (25 clips, 9,372 frames, 12 limb joints, hip-midpoint centred)

| model | MPJPE mm | rotation-aligned mm | **PA-MPJPE mm** | **limb direction °** | **accel error** | accel (GT 13.8) |
|---|---|---|---|---|---|---|
| offline pipeline (trackers + **SAM 3D Body**, whole clip) | **76.2** | **55.3** | **44.7** | **10.2** | **12.8** | 12.0 |
| student + head L=1 | 98.5 | 66.4 | 57.2 | 14.2 | 19.1 | 18.3 |
| student + head L=0 (live default) | 99.9 | 67.4 | 58.8 | 14.6 | 23.2 | 22.5 |
| student per frame | 105.7 | 70.2 | 59.3 | 14.9 | 50.7 | 50.6 |
| offline solver **without** SAM 3D Body (whole clip) | 120.1 | 93.1 | 86.3 | 18.4 | 17.2 | 14.7 |
| live causal pipeline (today's `mocap.live`) | 124.5 | 96.3 | 89.4 | 19.6 | 32.5 | 30.9 |

Accel and accel error are in mm/frame² at 29.97 fps. PA = Procrustes-aligned (rotation + scale per frame).

| PA-MPJPE by routine | student | head L0 | head L1 | pipeline | offline, no SAM | live pipeline |
|---|---|---|---|---|---|---|
| basic (13 clips) | 53.9 | 53.5 | 52.2 | 40.2 | 82.4 | 84.0 |
| advanced (12 clips) | 65.2 | 64.5 | 62.6 | 49.6 | 90.4 | 95.2 |

Per clip:
- **Student + heads vs. the live pipeline:** better on **25 of 25** clips (PA).
- **Student + heads vs. the offline pipeline:** worse on 25 of 25 clips.

## What this says

1. **The offline pipeline's accuracy comes from SAM 3D Body, not from hindsight.**
   - Without SAM, the same offline solver (whole clip, past and future) scores 86 mm PA. That's barely better
     than the live causal pipeline (89).
   - With SAM it scores 45. The trackers alone are the weak part, so smoothing them with the future doesn't fix
     them.
2. **The student is far better than the trackers it replaces.** It's 30 mm better in PA than the trackers-only
   pipelines, live or offline, and 5° better on limb direction. It's 13 mm (4°) behind the SAM-anchored offline
   pipeline.
3. **The head improves accuracy as well as smoothness on real video.**
   - Acceleration error falls 50.7 → 19.1 (L1), and PA improves 2 mm.
   - The student + head still moves more than the truth (accel 18.3 vs. GT 13.8). The offline pipeline is slightly
     over-smooth (12.0).
   - This matches the pop picture (3.47 vs. 1.67): real excess motion, now measured against truth rather than
     against the pipeline.
4. **Limb lengths are close:** the student and heads are 1.03–1.07× GT, the pipeline 1.08×.

## Caveats

- **Hip definitions differ.** AIST++ hips are triangulated COCO hip detections, while our labels use SMPL-X hip
  joints (further in). This adds a constant to MPJPE for every model; PA-MPJPE and limb direction are less
  affected. Unaligned MPJPE also carries each model's own camera-axes convention. The pipelines' joints come from
  MediaPipe world coordinates, which are only roughly camera-aligned, so read PA and limb direction as the
  headline.
- **Scope.** Body only (COCO-17 has no fingers or feet points), and dance only: fast, full-body motion, front
  camera for most clips. The GT itself is a reconstruction (smoothed triangulation), not motion capture.
- **Not done here.** Judge pops of the GT (needs a full avatar take from 17 points); the 5 non-AIST clips.

## Next (suggested)

- **Close the 13 mm gap with the teacher.** SAM 3D Body is where the offline accuracy comes from. Its outputs on
  real video, which we already compute offline (`takes/*.sam3d.npz`), could serve as pseudo-labels to fine-tune
  the student on real footage. BEDLAM alone leaves a synthetic-to-real gap.
- **Smoothness:** the head still runs 1.3× GT acceleration. This gives the pop work a real target: matching GT
  accel (13.8), not the pipeline's.
