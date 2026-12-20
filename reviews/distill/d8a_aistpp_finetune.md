# D8a: fine-tune on real video from AIST++ (the 5 dancers not in the eval)

The first real-video training of the student. Ground truth comes from AIST++ (CC BY 4.0) for the AIST Dance
Video Database dancers d08, d12, d15, d18 and d26. None of the D5b eval's 25 dancers, sequences or camera views
are used; a guard in `mocap/distill/aistpp_train.py` refuses them.

## Data

- **What:** 74 sequences (after AIST++'s ignore list) × 9 cameras, 13.8 min of motion. That gives **224,037 frames**
  at 29.97 fps, cut into 1,755 five-second 720p chunks, so the BEDLAM loader reads them unchanged.
- **Labels:** AIST++'s SMPL fits driven through *our* SMPL-X model (zero betas; AIST++'s uniform scale), so every
  label uses BEDLAM's exact 75-point definition. In particular the hips are SMPL-X joint centres.
  - SMPL and SMPL-X put the pelvis at different rest positions, which shifted every joint by a constant ~12 cm.
    It is removed per sequence against AIST++'s triangulated limb joints.
  - After that, labels agree with AIST++'s own 3D keypoints within **4.7 cm** on the limbs (1.5–2.4 cm on the
    face, 4–7 cm at elbows and wrists).
  - Drawn on training crops they sit on the dancers.
- **Masked out of the loss:** fingers (AIST++ has none) and the 6 knuckle points of the 33.

## Training

- `dec18_full/best.pt` → 20k steps, batch 16 (1.7 h on the 2070). Learning rate 5e-5 for the head, 5e-6 for the
  backbone; first 6 DINOv2 blocks frozen.
- **Mix:** half the decoded clips are AIST and half BEDLAM (`train.py --extra-scenes … --extra-weight 0.5`, with
  per-point loss masks).
- **BEDLAM val during training:** 53.5 (start) → 59.6 at 2k → 54.8 mm at 20k. It recovered as the learning rate
  decayed.
- **Heads:** retrained for the new student on the same 5,049 BEDLAM tracks as D4 (precompute 90 + 8 min, 25 min per
  head), with BEDLAM ground truth as the target.

## Results

**AIST++ eval (D5b: 25 clips, 12 limb joints; different dancers, same studio):**

| | PA-MPJPE mm | limb ° | accel error | accel (GT 13.8) |
|---|---|---|---|---|
| student per frame, before → after | 59.3 → **52.5** | 14.9 → **12.0** | 50.7 → 33.2 | 50.6 → 32.7 |
| + head L0 (live default), before → after | 58.8 → **56.4** | 14.6 → 13.4 | 23.2 → **16.6** | 22.5 → 14.2 |
| + head L1, before → after | 57.2 → **53.2** | 14.2 → 12.7 | 19.1 → **14.5** | 18.3 → 12.0 |
| (new student + *old* D4 heads: L0 / L1) | 56.2 / 53.8 | | 16.8 / 14.9 | |
| reference: SAM 3D Body per frame / offline pipeline | 46.1 / 44.7 | 10.5 / 10.2 | 26.2 / 12.8 | |

**30 real clips (judge) and BEDLAM held-out sequences (regression):**

| | pops (pipeline 1.67) | jitter (0.123) | BEDLAM seq. mm | BEDLAM accel |
|---|---|---|---|---|
| student per frame, before → after | 7.31 → **5.87** | 0.243 → 0.210 | 52.3 → 54.2 | 27.3 → 28.3 |
| + head L0, before → after | 3.89 → **2.93** | 0.171 → **0.150** | 50.5 → 51.5 | 9.8 → 10.1 |
| + head L1, before → after | 3.47 → **2.73** | 0.162 → **0.137** | 49.3 → 50.4 | 7.6 → 8.2 |

**Reading:**
- **AIST studio video got better on every measure.** For the live default (head L0): PA 58.8 → 56.4, acceleration
  error 23.2 → 16.6, 30-clip pops 3.89 → 2.93.
- **Not on the 5 non-AIST clips.** Their pops (head L0) are unchanged on average, 0.72 → 0.74:

  | clip | before | after | offline |
  |---|---|---|---|
  | dance | 0.23 | 0.17 | 0.05 |
  | excited | 1.21 | 1.40 | 0.90 |
  | expressions | 1.59 | 1.43 | 0.15 |
  | phone | 0.21 | 0.23 | 0.19 |
  | winner | 0.36 | 0.45 | 0.36 |

  - The whole 30-clip pop gain comes from the 25 AIST clips (4.52 → 3.37), which share the training studio.
  - **So this run shows the pipeline works and that real labels help where they match; it does not show a
    general real-world gain.** An earlier version of this report said non-AIST pops fell too. That was wrong:
    it hadn't been checked.
- **BEDLAM cost:** +1.0–1.1 mm with the heads, +1.9 per frame. Inside the ≤ +2 mm limit.
- **The heads now cost accuracy on real video.** The new student alone is 52.5 PA, but with a head it's 56.4 (L0)
  or 53.2 (L1). The heads also shrink limbs to 0.90× GT, against 0.94× for the student.
  - The heads learned only on BEDLAM's synthetic motion and student outputs. On real video they trade accuracy
    for smoothness more than they should.
  - The fix is obvious: the AIST++ training sequences are continuous 29.97 fps tracks with smooth ground truth,
    which is exactly what the head trains on. Mix them into the head's data.
- **The 50 mm target isn't reached.** The per-frame student gets there almost (52.5); the live chain doesn't yet.

## Caveats

- **Same studio.** AIST++ training and eval share the studio (backgrounds, lighting, camera rig), different dancers.
  The AIST++ gain is therefore an upper bound on what real-world footage would show. On the non-AIST clips there is
  no gain (above). EMDB (D5a, once registered) is the honest check.
- **Dance only, body only.** This doesn't teach the student about desks, seated poses, webcams or hands.

## Next (suggested)

1. **Head on real sequences:** add the AIST++ training tracks (with their smooth SMPL-X GT) to the head's data,
   and retrain L0 / L1 (~2 h). This should remove the head's accuracy cost on real video.
2. **Don't switch live to this student yet:** on non-AIST footage it is no better. Wait for non-studio real data
   (RICH / EgoBody, or Eli's own recordings), and judge on EMDB and the non-AIST clips.
3. RICH / EgoBody (registration) for non-dance, non-studio real footage: the variety AIST++ lacks.
4. Demo: `renders/aistpp_finetune_demo.mp4` (local): an AIST eval clip (7.71 → 4.40 pops), then `excited`
   (non-AIST, 1.21 → 1.40).

## Reproduce

```
.venv-trt/bin/python -m mocap.distill.aistpp_train check
.venv-trt/bin/python -m mocap.distill.aistpp_train build --views 9 --workers 10
.venv-trt/bin/python -m mocap.distill.train --name dec20_aist --init out/distill/runs/dec18_full/best.pt --steps 20000 \
    --batch 16 --lr 5e-5 --bb-lr-mult 0.1 --warmup 500 --freeze-blocks 6 --compile \
    --extra-scenes out/aistpp/train_scene --extra-weight 0.5
MOCAP_TEMPORAL_DATA=out/distill/temporal_aist .venv-trt/bin/python -m mocap.distill.temporal_data CKPT --split train   # and val
MOCAP_TEMPORAL_DATA=out/distill/temporal_aist .venv-trt/bin/python -m mocap.distill.temporal train --name aist_base_L1 --lookahead 1 --inputs kp+tok
.venv-trt/bin/python -m mocap.distill.live_student export CKPT
.venv-trt/bin/python -m mocap.distill.aistpp eval --ckpt CKPT --tag _aistnh --heads-dir out/distill/temporal_aist/runs
.venv-trt/bin/python -m mocap.distill.stream_eval CKPT --trt --head HEAD
```

Videos (AIST terms: academic use, no redistribution) and labels stay in `downloads/aist_train/` and
`out/aistpp/`. The repo holds numbers and logs only.
