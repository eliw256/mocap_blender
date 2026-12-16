# BEDLAM for the distilled student: what to download, and how its labels meet the student

2026-12-16 · plan only, nothing downloaded or trained · follows PR #6 (`reviews/hmr_trt/report.md`):
a student with a ViT-B backbone at 384 px and a single-pass head would cost about 5–6 ms per frame on the 2070.

## 1. What Eli has to do (I can't: accounts and licences are his)

1. **BEDLAM account and licence.** Go to https://bedlam.is.tue.mpg.de/ → Sign In → Register
   (`register.php`). Confirm the email, log in, read and accept the licence. The download page
   (`download.php`) is only visible after that.
2. **SMPL-X account and licence**, needed to turn BEDLAM's SMPL-X parameters into joints.
   Register separately at https://smpl-x.is.tue.mpg.de/ and accept its licence.
3. **Check the sizes:** `bash tools/bedlam_fetch.sh sizes`. It asks for the two logins and prints
   the size of each file in the smoke subset and the full training set, downloading nothing.
   Your credentials stay in your terminal; the script posts them to
   download.is.tue.mpg.de exactly as BEDLAM's own `fetch_*.sh` scripts do.
4. If the sizes fit, `bash tools/bedlam_fetch.sh smoke` downloads only the smoke subset (§5) to
   `out/bedlam/` (gitignored), resumable.

Optional, later: BEDLAM 2.0 is a separate account and licence at https://bedlam2.is.tuebingen.mpg.de/.

**The licence decides what the result can be used for.** BEDLAM (v1 and 2.0) is licensed "for
non-commercial scientific research purposes" only. It allows training networks for that purpose,
but forbids commercial use and use in a commercial product or service, and the data can't be
redistributed. A student trained on BEDLAM inherits this: fine for this project as a research or
personal tool, not for anything sold or offered as a service. The teacher (SAM 3D Body / MHR)
has its own licence on outputs used as labels, so check it too before the teacher-label stage.
These are your calls.

## 2. Which BEDLAM, for what

| need | dataset | why |
|---|---|---|
| single-frame student (backbone + head), smoke test | **BEDLAM v1, 6 fps image tars + `all_npz_12_training.zip` labels** | the HMR-training-ready format: per-crop centre/scale, camera intrinsics/extrinsics, SMPL-X pose/shape, 2D keypoints. Split into ~27 scene tars, so a subset is easy |
| causal temporal head (1 s of history, 30 fps) | **BEDLAM 2.0 MP4s (160 GB for all 27,480 sequences) + its CSV/JSON camera and body ground truth** | v1's training images are 6 fps, every 5th frame, which is useless for a 30 fps temporal model. 2.0's videos are 30 fps, and the MP4s are 70× smaller than its 11 TB of PNGs |

Facts used here (from bedlam.is.tue.mpg.de, bedlam2.is.tuebingen.mpg.de and the
pixelite1201/BEDLAM repo):
- 1280×720, 30 fps renders.
- v1 ground truth: SMPL-X, gender-neutral, 11 shape components.
- 2.0 ground truth: SMPL-X locked head, 16 shape components.
- Label npz keys: `imgname, center, scale, pose_cam, pose_world, shape, trans_cam, trans_world,
  gtkps, cam_int, cam_ext, gender, proj_verts, motion_info, sub`.

**Not known until you log in: any file size.** No page outside the login gives per-file or v1
totals; `sizes` will. My estimate, unverified, is that the full v1 6 fps training images are a
few hundred GB.

**Disk:** 60 GB free on `/` (94% used). `out/hmr_trt/` holds 22 GB of ONNX files and engines from
PR #6; they rebuild in about 20 s each with `tools/hmr_trt_timing.py`, so they can go. The smoke
subset fits. The full set will need an external disk or a subset.

## 3. How SMPL-X ground truth meets the student: shared keypoints (recommended)

**Option A, recommended: train on 3D keypoints in the take's own format.** That's the 33 BlazePose
points plus 21 per hand, camera space, plus 2D projections.
- SMPL-X ground truth becomes these points with SMPL-X's joint set. It already has the nose,
  eyes, ears, mouth corners, heels, big toes and finger tips; the few BlazePose points without a
  twin (eye inner/outer, pinky/index knuckles on the body) come from mesh vertices.
- SAM 3D Body's MHR-70 keypoints map onto the same format today (`solve._SAM2MP`, `_SAM_HAND`).
- The offline solver's output is already in it.

Why this one:
- **Everything downstream already speaks it.** The solver, the retarget ("by direction, not
  position") and the judge all consume takes of keypoints. The student slots in where the
  trackers are, with no new retarget and **no rig call at run time** (saves the ~4 ms of one MHR
  call).
- **One target for every label source:** BEDLAM ground truth, SAM 3D Body as teacher, and the
  offline solver's cleaned takes. Each can be weighted by how much it's trusted.
- **Cost:** the SMPL-X account; about half a day to build and check the SMPL-X → 33+42-point
  mapping (project the points onto BEDLAM frames and look); a known caveat that "hip" means
  different points in SMPL-X, MHR and BlazePose. Handle that with a per-source offset learned on
  the hip/shoulder joints, or per-source output heads on a shared trunk.
- **What it gives up:** keypoints don't carry bone roll. That's today's situation too: roll comes
  from the hand quaternions and the retarget's bend-plane logic (PR #5). A rotation output can be
  added later from SMPL-X pose parameters, which BEDLAM has exactly.

**Option B: convert SMPL-X to MHR rig parameters and train the student to output MHR.**
- Needs a per-frame fit of MHR to SMPL-X meshes (an optimisation per frame for hundreds of
  thousands of frames), which adds fitting error to perfect labels.
- Ties the student to MHR's licence and its FP32-only rig (~4 ms per call).
- Still needs the MHR → keypoint step at run time.
- **Cost:** days of work plus compute, and worse labels. Not worth it unless the avatar is driven
  by MHR parameters directly, and it isn't.

## 4. Student (unchanged from PR #6's numbers)

- **Backbone:** ViT-B at 384 px, TensorRT FP16 4.5 ms. Pretrained weights: DINOv2 ViT-B/14 is open
  (Apache 2.0) but patch 14 means 729 tokens at 378 px, about 1.3× the time. DINOv3 ViT-B/16 weights
  are behind Meta's own licence and access form (your account). Distil the teacher's ViT-H features
  into it as well as the outputs.
- **Head:** single-pass HMR 2.0-style, about 1 ms. It outputs the keypoint set above plus a camera
  (weak-perspective scale and translation) for the 2D loss.

## 5. Smoke subset (a few GB) and what it proves

Files (names from BEDLAM's `fetch_training_data.sh` and `fetch_demo_data.sh`; sizes from `sizes`):
- `bedlam_labels/all_npz_12_training.zip`: labels for every scene (needed whole; the npz files are per scene).
- one 6 fps scene tar: `bedlam_images_train/20221013_3_250_batch01hand_static_bigOffice_6fps.tar`
  (static camera, indoor). If it's over ~15 GB, pick another from `sizes`.
- SMPL-X model: `models_smplx_v1_1.zip` (SMPL-X site; includes the neutral model).

Steps, about a day of work, no long training:
1. **Loader:** read that scene's npz rows, crop with `center`/`scale` to 384×384, and make
   targets: SMPL-X neutral (`pose_cam`, `shape`, `trans_cam`) → joints → the 33+42 points;
   project with `cam_int`.
2. **Check the labels by eye:** draw the projected points on 50 random crops. Then check that
   `gtkps` and the projected joints agree. This is where axis and units mistakes show up.
3. **Student forward/backward:** ViT-B@384 + head, 3D keypoint + 2D reprojection losses. Overfit
   200 crops to near zero (the pipeline can learn), then run a short pass on the scene to check
   loader throughput against a 2070 training step (batch size that fits in 8 GB, crops/s).
4. **Export check:** the trained student → ONNX → TensorRT FP16. Time it, and check its output
   matches PyTorch, as in PR #6.

**Done when:** labels drawn on crops look right, the overfit loss goes to about zero, loader
throughput isn't the bottleneck, and the TensorRT student keeps to ~6 ms. Real training waits for
the full-size decision.

## Open questions for you

- Non-commercial is fine for this project? (§1)
- Disk for the full set: external drive, or delete `out/hmr_trt/` and stay with subsets?
- BEDLAM 2.0 account now (for the temporal head later), or after the single-frame student works?
