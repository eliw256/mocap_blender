# D5a: EMDB eval, scope (plan only: nothing downloaded or run)

**Goal.** The first accuracy numbers on real video with real ground truth, for the student alone, the student +
temporal head (L=0, L=1) and today's offline pipeline. Until now, accuracy has been measured on BEDLAM (synthetic),
and real clips have been scored only by the judge, which has no ground truth. EMDB is used for evaluation only,
never for training.

## What Eli has to do (two registrations)

1. **EMDB:** apply at **https://emdb.ait.ethz.ch** (the online application form).
   - Use your institutional e-mail; the site rejects requests from others without notice.
   - Give a specific "Intended usage"; the form asks for more than "research". Suggested: *evaluating a
     real-time 3D pose estimator for a personal avatar on held-out real video; evaluation only, no training,
     no redistribution*.
   - The form also asks for a supervisor name and a US Entity List confirmation.
   - Approval comes by e-mail with download instructions.
2. **SMPL body model:** EMDB's ground truth is SMPL (24 joints, 10 betas, male/female/neutral), not SMPL-X. Only
   SMPL-X is on this machine (`out/bedlam/body_models/models/smplx`). Register at **https://smpl.is.tue.mpg.de**
   and download SMPL v1.1.0 (the male, female and neutral `.pkl` files).
   - Put them in `out/bedlam/body_models/models/smpl/`, which is the layout the `smplx` package and EMDB's
     `configuration.py` expect.

**License limits (EMDB):**
- Non-commercial academic use only. Using it to train AI systems for commercial use is prohibited.
- No redistribution, including converted model parameters. As with BEDLAM, we commit only aggregate numbers:
  no frames, no ground-truth arrays, no per-frame outputs.
- No de-identification; citation required; the license can be revoked on request.

## What EMDB ships (from its README / dataset.md)

- **Size:** 81 sequences, 10 subjects, 58 min, indoor and outdoor, filmed with a hand-held iPhone (recorded with the
  record3d app). Reference accuracy: 2.3 cm in position, 10.6° in angle (body-worn EM sensors).
- **Per sequence**, in `P0..P9/<seq>/`:
  - `images/00000.jpg …`: JPG frames, not a video.
  - `*_video.mp4`: the RGB frames side by side with the reference overlay (for viewing, not input).
  - `*_data.pkl`, which holds:
    - `smpl`: `poses_root` (n,3), `poses_body` (n,69), `trans` (n,3), `betas` (10), plus `gender`;
    - `camera`: `intrinsics` (3,3), per-frame `extrinsics` (n,4,4), `width`, `height`;
    - `good_frames_mask`: frames where the person is out of view or fully occluded are False;
    - `kp2d`: the 24 SMPL joints projected;
    - `bboxes`;
    - `emdb1` / `emdb2` flags.
- **Splits:** **EMDB 1** is the camera-frame test set (the paper's baselines) and the one we want. EMDB 2 is for
  global trajectories (later, for root motion).
- **Not stated** on their pages: frame rate, image resolution, download size. Check on arrival:
  - **frame rate:** 58 min ≈ 104k frames if 30 fps; sum `n_frames` and read the mp4's fps;
  - **resolution:** from `camera.width` / `camera.height`;
  - **size:** iPhone JPGs at about 0.3–0.5 MB each would be **≈ 30–55 GB**. elis-pc has **291 GB free**, so it
    fits either way. Unpack into `out/emdb/`, which is gitignored like `out/bedlam/`.
- **Their evaluation code:** `evaluate.py RESULT_ROOT` reports MPJPE, MPJAE, MVE and jitter, pelvis-aligned and
  Procrustes-aligned. It expects SMPL parameters per frame (HybrIK format), so it can't score our keypoints
  directly. We reuse their alignment conventions in our own scorer (below).

## Mapping SMPL ground truth to our 75-point target

Our labels are SMPL-X joints by name (`mocap/distill/bedlam.py: MP33`), so the mapping is by name. Running SMPL
through the `smplx` package gives the 24 kinematic joints plus vertex joints with the same names (nose, eyes, ears,
big toes, heels).

| our points | from SMPL | use |
|---|---|---|
| shoulders, elbows, wrists, hips, knees, ankles (12) | kinematic joints 16–21, 1–2, 4–5, 7–8 | **main score** |
| nose, eyes, ears, big toes, heels (9) | `smplx` vertex joints | extra |
| eye corners, mouth corners, pinky / index / thumb knuckles (12) | none in SMPL (no face landmarks, no fingers) | not scored |
| hands (42) | SMPL has no fingers | **not scored on EMDB** |

- **Root:** we centre on the hip midpoint in both, which is our convention. EMDB's pelvis joint 0 sits
  differently, so use our hip midpoint for both prediction and ground truth.
- **Small offsets:** SMPL and SMPL-X place joints slightly differently (≈1–2 cm at hips and shoulders), which
  adds a small constant to every model's MPJPE. To measure it: fit SMPL-X to a few EMDB frames' SMPL meshes (or use
  the `smplx` transfer tool) and report the SMPL→SMPL-X joint offset, so the floor is known.
- **Frame:** ground truth goes into the camera frame with the per-frame extrinsics, so it matches the student's
  camera-axes output. The 2D check uses the intrinsics against `kp2d`.

## Metrics (EMDB 1, `good_frames_mask` frames only, per sequence then averaged)

| metric | what it shows |
|---|---|
| MPJPE (hip-midpoint aligned), 12 and 21 joints | accuracy |
| PA-MPJPE (Procrustes) | pose shape without global rotation / scale |
| accel error vs. GT (mm/frame²) and accel of prediction vs. GT accel | smoothness against the truth (the D4 "4.4" number, on real video) |
| jitter (EMDB's definition) | comparable with the paper's tables |
| judge pops / jitter on the avatar, **for GT too** | real video has ground-truth pops at last: the floor that 3.47 should be compared with |
| limb direction error (deg), as in stream_eval | ties to our existing numbers |

## What to compare

| model | how | notes |
|---|---|---|
| student per frame | `infer.run_student` (TensorRT engine) | |
| student + head L=0 | live default | |
| student + head L=1 | | |
| offline pipeline | `mocap.track` + `solve` → take joints | PA-MPJPE only at first. Its joints are levelled in world (Blender) axes, not camera axes. With the camera rotation from the extrinsics, full MPJPE is possible too. |
| live causal pipeline (incremental solver) | replay on the same tracks | the 12.66-pops comparison, now with accuracy |
| SAM 3D Body (teacher) | optional | 0.65 s/frame: only on a subset |

Two box sources for the student:
- **EMDB's boxes:** an upper bound, but too easy, so not the headline.
- **MediaPipe pose boxes (the live rule):** the honest number.

## Frame rate

The head was trained on 30 fps sequences. If EMDB is 30 fps (likely for an iPhone, but unverified), there is no
mismatch. If it is not, resample to 30 fps for the head, both nearest-frame and with interpolated GT, and report
both. The live webcam ran at 16 fps today, so a 15 fps resample of EMDB would also measure how the head copes at
the live rate. Worth one extra run.

## Time on the 2070 (estimates, EMDB 1 first)

| step | cost | all 81 seqs (~104k frames) | EMDB 1 only (est. ⅓) |
|---|---|---|---|
| GT: SMPL forward, joints in camera frame | seconds | < 5 min | < 2 min |
| MediaPipe boxes (pose full, CPU, ~25 ms/frame) | | ~45 min | ~15 min |
| student (JPG decode ~8 ms + engine 9 ms) | ~20 ms/frame | ~35 min | ~12 min |
| head L=0 and L=1 | ~1.6 ms/frame batched | ~5 min | ~2 min |
| offline pipeline (tracking ~180 ms/frame + solve) | | ~5–6 h | ~2 h |
| live causal pipeline replay (on those tracks) | ~30 ms/frame | ~1 h | ~20 min |
| judge pops (Blender, ~10 s/sequence × models) | | ~1 h | ~20 min |
| SAM 3D Body teacher (0.65 s/frame) | | ~19 h, skip | ~6 h, subset only |

So the student, head and GT numbers on EMDB 1 take **under an hour** after download. With the pipeline and its
judge numbers it is **about 3 hours**: run it overnight, or on EMDB 1 only.

## Code (when the data is in)

- `mocap/distill/emdb.py`:
  - load a sequence;
  - SMPL → our 21 named points in camera frame;
  - an image-sequence reader (EMDB has JPGs; `infer.predict` reads video);
  - `predict` per model;
  - scoring;
  - writes `reviews/distill/d5a_emdb.md` (numbers only).
- Reuse: `infer.run_student`, `temporal.apply_track`, `stream_eval` scoring, `tools/distill_bonepops.py`, and
  `stream.replay` for the causal pipeline.
- A `check` subcommand draws GT and student points on a few frames, for alignment, and saves them **locally
  only**: EMDB images must not be committed.

## Open questions for Eli

- The application asks for a supervisor: whom to name is yours to decide.
- 3DPW (also on the D5 card) is the other common benchmark. It has its own registration and similar terms. Scope it after EMDB or skip it?
