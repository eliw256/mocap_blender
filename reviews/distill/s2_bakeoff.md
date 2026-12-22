# S2: 2D-first bake-off (results)

Plan: `s2_bakeoff_plan.md`. **Arm B fails at every N tried.** A fast 2D model with a fitted fixed-length
skeleton and the student every Nth frame doesn't match the student every frame. Fitting to RTMW's 2D buys
overlay accuracy on the upper body, but costs 3D shape, depth flips, root depth, smoothness and pops. Keeping the
student prior strong avoids that, but then the overlay and root depth get worse. On the 2070 it would save under
2 ms per frame anyway (it saves 2.6× FLOPs at N=3, which would matter on a headset).

## EgoBody loader (`mocap/distill/egobody.py`): verified

- **What it does:** the interactee's SMPL-X fit → our 75 points in the HoloLens2 PV camera, via
  P_pv = world2pv[ts] · kinect2holo · P_kinect.
- **Axes:** the PV axes are OpenGL-style (y and z flipped), found numerically. Projections land a median **8.8 px**
  from the shipped OpenPose 2D (1,107 joints); the other conventions are 406 px off or behind the camera.
- **Checked by eye:** 20 val frames (standing, walking, seated, crouching, arms out, 1.5–2.6 m), kept local (EgoBody
  licence).
- **Data used:** val (17 recordings, 25k frames) for tuning, test (43 recordings, 68k frames) held out. Only those
  were extracted (36 GB), and the train frames stay zipped.
- **Unverified:** EgoBody's `flat_hand_mean` convention; it only affects finger points.

## The arms

- **A:**
  - S1's self-tracking crop → student (TensorRT) → head L0 → placement with the recording's real K.
  - Re-detects use EgoBody's own OpenPose boxes, the role MediaPipe plays live.
- **B:**
  - **2D:** RTMW wholebody (official mmpose ONNX, `rtmw-dw-l-m` 256×192 → TensorRT FP16; `mocap/distill/rtmw_trt.py`) on
    a box tracked from its own 2D.
  - **Fit:** 75 camera-space points by Gauss–Newton (`fit_frame`), with confidence-weighted reprojection on in-frame
    points, fixed bone lengths, a pull toward the latest student 3D and a pull toward the previous frame.
  - **Student:** every Nth frame. Its first ~2 s of frames set the bone lengths, then they're locked; one variant
    uses ground-truth lengths.
  - Then placement.
  - **Sanity check:** RTMW's 2D is *better* than the student's on in-frame points (limbs 14.8 vs 22.5 px on val),
    and our 75-point mapping is verified. EgoBody's legs are often out of frame (only 57% of limb joints are in the
    image). RTMW can't place those, so they come from the student prior.

## Results

**EgoBody val (tuning; 17 recordings, 23,332 frames).** B is shown at both ends of its trade-off, chosen from a
sweep of the fit's weights:
- p0: 2D trusted;
- p5: student prior trusted.

| | N | overlay px | root depth | PA-MPJPE | MPJPE | depth flips | accel err |
|---|---|---|---|---|---|---|---|
| **A** | – | **28.4** | **8.3 cm** | **57.4** | **101.5** | 7.1% | **18.7** |
| B p0 | 1 / 3 / 5 / 10 | 19.2 / 19.4 / 19.4 / 19.8 | 11.9 / 11.9 / 11.6 / 11.3 | 89.9 / 91.6 / 92.0 / 95.5 | 117 / 118 / 120 / 124 | 19–22% | ~60 |
| B p5 | 1 / 3 / 5 / 10 | 38.4 / 39.1 / 40.1 / 42.7 | 21.6 / 22.0 / 22.3 / 23.3 | 63.7 / 65.3 / 67.3 / 72.8 | 107 / 108 / 110 / 117 | 6.7–8.7% | 22 → 18 |
| B p0, GT bones | 3 | 18.1 | 9.1 | 83.9 | 109.6 | 18.7% | 54.2 |
| B p5, GT bones (best case) | 3 | 39.3 | 20.6 | 60.3 | **101.6** | **6.7%** | 22.6 |
| B, upper body from RTMW only | 3 / 10 | 32.2 / 35.4 | 14.7 / 14.7 | 74.1 / 82.7 | 113 / 125 | 11–13% | 35 |

**Per joint (val, N=3; median overlay px in frame / 3D error mm, hip-centred):**

| | nose | shoulders | elbows | wrists | hips | knees | ankles | hand points |
|---|---|---|---|---|---|---|---|---|
| A | 18.6 / 84 | 27.4 / 76 | 32.7 / 80 | 28.9 / 90 | 26.2 / **19** | 26.7 / **73** | 30.9 / **122** | 42.1 / 107 |
| B p0 | **13.1 / 74** | 24.5 / 82 | **16.6** / 85 | **13.5 / 88** | 28.7 / 45 | 20.6 / 125 | 16.2 / 147 | **26.2 / 103** |
| B p5 | 28.1 / 92 | 35.7 / 84 | 35.3 / 88 | 33.5 / 103 | 45.3 / 22 | 48.8 / 80 | 43.0 / 122 | 47.6 / 118 |

**Where B fails:**
- **Where B wins:** fitted to 2D, it is clearly better on the upper body: overlay roughly halves on arms and hands,
  and 3D is equal or better on nose, wrists and hands.
- **Where it loses:** hips (COCO-style hips sit elsewhere than our joint centres: 45 vs 19 mm) and legs (knees 125
  vs 73, ankles 147 vs 122). Egocentric legs are often cut off or blurred, and fitting them to 2D bends them.
- **Splitting by body part doesn't help:** taking only the upper body from RTMW was worse than both.

**Held out: EgoBody test (43 recordings, 62k frames)**

| | overlay px | root depth | PA-MPJPE | MPJPE | depth flips | accel err |
|---|---|---|---|---|---|---|
| **A** | 35.6 | **7.7 cm** | **60.4** | **103.0** | **6.6%** | **20.8** |
| B p0, N=3 | **27.5** | 25.5 | 95.1 | 144.5 | 18.7% | 89.2 |
| B p0, N=10 | 27.8 | 25.8 | 97.8 | 149.5 | 19.7% | 87.6 |
| B p5, N=3 | diverged* | 22.5 | 71.5 | 116.5 | 7.7% | 33.4 |

\* On some test frames the p5 root solve diverged: the mean overlay is 3,697 px, a sign that the fitted shape and
the 2D disagree badly. Not chased further.

**Held out: AIST++ (25 clips, true K; 12 limb joints)**

| | overlay px | root depth | PA-MPJPE | MPJPE | flips | accel err | pops (judge) |
|---|---|---|---|---|---|---|---|
| **A** | 8.5 | **23.0 cm** | **59.7** | **99.8** | **10.2%** | **23.9** | **4.44** |
| B p0, N=3 | 8.5 | 31.1 | 68.2 | 113.1 | 12.0% | 61.4 | 9.29 |
| B p0, N=10 | 10.7 | 30.0 | 89.3 | 143.1 | 18.8% | 54.6 | – |
| B p5, N=3 | 17.1 | 31.8 | 94.7 | 141.8 | 11.7% | 51.2 | 9.70 |

**Pass rule:** B passes if at some N ≥ 3 it is no worse than A on px, root depth, flips and pops, and within 2 mm
on MPJPE.
- **No variant passes.** Every B setting loses on root depth and pops.
- **Tied on overlay:** at best on AIST++ (p0, N=3: 8.5 px).
- **Ahead on overlay** on EgoBody test (p0: 27.5 vs 35.6 px), but only while losing everything 3D.

## Compute (RTX 2070; GPU per frame, image decode excluded)

| | GPU ms | CPU ms (parallel) | GFLOPs |
|---|---|---|---|
| A: student (TensorRT) + head | 7.8 + 2.6 = **10.5** | – | ~156 |
| B, N=1 | 3.5 RTMW + 7.8 + 2.6 = 13.9 | 3.0 (fit) | ~164 |
| B, N=3 | 8.7 | 3.0 | ~60 |
| B, N=10 | 6.9 | 3.0 | ~24 |

FLOPs: student 155.6 (torch FlopCounter), RTMW-l 8.4, RTMW-x 35.0 (from the ONNX graph; `tools/count_flops.py`).
RTMW-x takes 6.0 ms and wasn't tried in B; its 2D wasn't better on val (13.9 vs 14.8 px on limbs).

## What this suggests

- **Keep the student every frame** (arm A) on the 2070. It's 10.5 ms, fine for the S1 lean path (19/22 ms end to end).
- **The real signal:**
  - **Upper body:** RTMW's 2D is better than the student's on arms and hands.
  - **Fix next:**
    - **Wrists and hands:** a 2D-refinement step for these only (where B won), feeding the student's 3D rather than
      replacing it. That's worth trying before giving up on 2D-first for the headset's FLOP budget.
    - **Hips:** a learned COCO → SMPL-X hip offset would remove the definition mismatch.
- **For a Quest-class budget:** 2D-first may still be needed. It would have to fix the legs (out of frame, blurred)
  and the hips before it can replace the student.

Results: `reviews/distill/s2/` (numbers only). Code: `mocap/distill/{egobody,bakeoff,rtmw_trt}.py`,
`tools/count_flops.py`.
