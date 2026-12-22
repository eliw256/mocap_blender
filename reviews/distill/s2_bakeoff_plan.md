# S2: 2D-first bake-off (plan)

Holiday build order, step 2. Offline only. Stacked on S1 (`claude/speed-step`, PR #19) for `placement.py` and the
AIST++ scorer.

**The question:** can a fast 2D model, plus a skeleton fitted to its 2D and the student only every Nth frame,
replace the student every frame without losing overlay quality? That's what an AR headset needs from the GPU
budget.

## 0. EgoBody loader first (`mocap/distill/egobody.py`)

EgoBody (ETH, research licence, never committed) has HoloLens2 egocentric video of an interactee whose SMPL-X fit
is known in the Kinect frame. It's the closest public data to "glasses looking at a friend".

- **Splits:** from `data_splits.csv`: tune on **val** (17 recordings), report on **test** (43, held out). Only
  val + test frames are extracted (`egobody/egocentric_color/`).
- **Frames:** `PV/<timestamp>_frame_<k>.jpg`, with intrinsics per frame (`*_pv.txt`: cx, cy, then fx, fy per
  timestamp) and `valid_frame.npz`.
- **Ground truth:** `smplx_interactee_<split>/<rec>/body_idx_*/results/frame_<k>/000.pkl`, with gendered SMPL-X,
  10 betas and PCA hands (12). It goes through our SMPL-X model to our 75 points (BEDLAM's definition), in the
  Kinect frame.
- **Into the egocentric camera:** P_pv = `trans_world2pv[timestamp]` · `trans_kinect2holo` · P_kinect
  (`transf_matrices_all_seqs.pkl`), then project with that frame's fx, fy, cx, cy.
- **The camera-axis sign is found, not assumed:** checked numerically against the shipped OpenPose 2D
  (`keypoints.npz`, BODY_25) on the val split.
- **Check by eye:** 20 frames with the projected joints drawn, kept local (EgoBody's terms), and inspected before
  any scoring.

## Arms

- **A (baseline):** student + temporal head L0 + placement, every frame. Crops from S1's self-tracking tracker.
- **B (2D-first):**
  - **2D model:** RTMPose wholebody (133 points; official mmpose weights via rtmlib's ONNX → TensorRT FP16) on
    every frame.
  - **Skeleton fit:** fixed bone lengths fitted to that 2D. Confidence-weighted reprojection, pulled toward the
    latest student 3D and the previous frame. A few Gauss–Newton steps, batched on the GPU.
  - **The student every Nth frame,** N ∈ {1, 3, 5, 10}. Joints RTMPose lacks come from the student prior.
  - Then the temporal head + placement.
- **Bone lengths:**
  - averaged from the student's 3D over the first ~2 s of each track, then locked;
  - one run with ground-truth lengths as the best case;
  - never the avatar's height.

## Scores (AIST++ held-out = the 25 D5b clips; EgoBody test)

- overlay error in px (2D of the solved 3D + placement vs GT 2D);
- root depth error (m);
- MPJPE and PA-MPJPE;
- depth flips vs GT (per limb segment, sign of its depth vs GT);
- pops;
- ms/frame on the 2070, and GFLOPs.

**B passes** if, at some N ≥ 3, it is no worse than A on px, root depth, flips and pops, and within 2 mm MPJPE.
Per-N and per-joint failures are reported either way.

## Order

1. The loader, with the 20-frame check and the sign check vs OpenPose.
2. Arm A on EgoBody val + test (and the existing AIST++ numbers).
3. RTMPose engine + timing.
4. The skeleton fit, tuned on val.
5. Arm B at each N.
6. Report.
