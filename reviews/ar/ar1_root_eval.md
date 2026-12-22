# S3 / AR1 first build: the root solve vs. SAM 3D Body (results)

Plan: `ar1_root_eval_plan.md`. Code: `mocap/ar/root_eval.py` (CPU, ~1 min). Numbers: `root_eval/root_eval.json`.
These are 30 real clips, with S1's self-tracked student + head L0 placed by `mocap/placement.py` and compared with
SAM 3D Body's camera-space hips and 2D. SAM is a strong estimate, **not ground truth**. EgoBody (S2) has real
depth.

## Overlay: what a window would show

| | median px, 12 limb joints inside the image |
|---|---|
| vs. SAM 3D Body's 2D | **6.1** |
| vs. MediaPipe's 2D | **7.0** |
| (person height, median) | 242 px |

That's ~2.5% of the person's height, inside AR1's target of < 3%. Most of these clips are AIST, people 4+ m away.
The **close-ups are the weak case**, counting only visible limbs:

| clip | px vs. SAM |
|---|---|
| dance | 13 |
| winner | 21 |
| phone | 37 |
| excited | 55 |
| expressions | 94 (a face close-up) |

## Focal length: what calibration buys

| focal used | depth error (median) | depth bias | overlay px vs. SAM |
|---|---|---|---|
| ×0.8 | 1.57 m | −1.57 m | 6.2 |
| ×0.9 | 0.76 m | −0.76 m | 6.1 |
| **×1.0 (SAM's)** | **0.15 m** | **+0.006 m** | **6.1** |
| ×1.1 | 0.77 m | +0.77 m | 6.1 |
| ×1.2 | 1.50 m | +1.50 m | 6.2 |

- **Depth scales with the focal error**, about 1:1 in relative terms.
- **The overlay hardly moves**, because the root solve fits the 2D whatever K it's given.
- **So:**
  - for a flat AR window, an uncalibrated camera is nearly free;
  - for anything that uses depth (occlusion, glasses' stereo, contact with real objects), ChArUco calibration is
    essential: 10% off is ~0.8 m at these distances.

## Per-person scale

| scale | depth error | bias |
|---|---|---|
| **none** (the student's own metric limbs; they're 0.97× SAM's) | **0.15 m** | +0.006 m |
| "known height" (SAM's limb lengths) | 0.26 m | +0.24 m |
| adult prior (average limb lengths, from the first 2 s) | 0.91 m | +0.91 m |

- **Neither correction helps against SAM.**
  - **The adult prior is wrong for these dancers.**
  - **"Known" with SAM's own limbs makes it worse.** That means SAM's depth isn't simply its limb lengths through
    its focal length. Without real ground truth, the right call is open.
- **Real-depth check:** S2's EgoBody arm A has true depth with the true K: 8.3 cm median error (+2.4 cm bias) at
  ~1.5–2.5 m with no scale correction. That's the better evidence: **no per-person scale is needed when K is
  calibrated.**

## Depth error by distance (focal ×1.0, no scale)

| SAM depth | clips | median error |
|---|---|---|
| < 2 m | 3 | 0.12 m |
| 2–3 m | 2 | 0.09 m |
| 3–4 m | 1 | 0.10 m |
| > 4 m | 25 | 0.17 m |

## Floor

The foot height spread (p10–p90) while a foot is in contact is a median **8.6 cm**: placement's floor is usable but
loose. A floor from the AprilTags (AR1) would pin it.

## For AR1

- The root solve is ready for the overlay as is.
- **Calibrate K;** it's the dominant depth error.
- Don't add a per-person scale.
- **Close-ups need work:** partly-visible people give 20–90 px errors. That's the student's weak case, not the
  root solve's.
- Next AR1 steps need Eli in person: print the ChArUco board and the tags, then record.
