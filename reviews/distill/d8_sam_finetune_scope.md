# D8: fine-tune the student on SAM 3D Body labels of real video (scope, plan only)

**Why.** On AIST++ ground truth (D5b) the offline pipeline is 44.7 mm PA-MPJPE and the student + head 57.2 / 58.8
(L1 / L0). The offline pipeline's lead is SAM 3D Body's: without SAM the same offline solver drops to 86.3. The
student learned from BEDLAM only (synthetic), so the remaining gap is plausibly synthetic-to-real. SAM 3D Body
labels on real footage are the cheapest way to move it.

## The ceiling, measured

SAM 3D Body's raw per-frame keypoints on the 25 AIST++ clips (already on disk, scored with the D5b scorer):

| | PA-MPJPE mm | limb ° | accel error | accel (GT 13.8) |
|---|---|---|---|---|
| SAM 3D Body, per frame (teacher) | **46.1** | 10.5 | 26.2 | 26.5 |
| offline pipeline (SAM + solver smoothing) | 44.7 | 10.2 | 12.8 | 12.0 |
| student per frame | 59.3 | 14.9 | 50.7 | 50.6 |
| student + head L0 / L1 | 58.8 / 57.2 | 14.6 / 14.2 | 23.2 / 19.1 | 22.5 / 18.3 |

- **Per-frame accuracy:** a student trained on SAM's labels learns its mistakes too, so about **46 mm PA is the
  ceiling** for the student alone. The headroom is **~13 mm**.
- **With the head:** student + head could land near the offline pipeline (~45) if the head's smoothing helps as
  much as the solver's does.
- **SAM labels are jittery** (accel error 26 vs. GT 13.8): fine for per-frame position targets, wrong for velocity
  or acceleration targets (see "The head" below).

## Keep the eval clean

- **AIST++ eval clips.** The 25 clips (D5b) and their `takes/*.sam3d.npz` never go into training.
- **Dancers.** The eval covers 25 of AIST's 30 dancers. Any other AIST video of those 25 dancers stays out too
  (same person, same studio).
- **Camera views.** Other camera views of an eval sequence (c02–c09 of the same `cAll` sequence) stay out:
  identical motion.
- **Eli's footage.** Split by **recording session**, not by frame: hold out 1–2 whole sessions as a non-dance test
  set. It's scored against SAM's labels, which measures fidelity to the teacher only. EMDB (D5a), once registered,
  is the real non-dance ground truth.

## Teacher-labelled real footage today

- **On disk:** 30 clips with `takes/*.sam3d.npz`, **6.2 min** in total.
- **Eval:** 5.2 min are the AIST++ eval clips.
- **Usable for training: 1.0 min** (dance, excited, expressions, phone, winner). That's nowhere near enough, so
  this card is mostly a **recording + labelling** job.

## What to record (Eli's real use is VRChat; the eval is dance)

Aim for **60–90 min of webcam footage over 5–8 sessions**, recorded with the C525 exactly as live runs it (640×480,
whatever fps it gives, the room's real lighting). Include:

- **The VRChat staples:**
  - standing and talking with gestures;
  - waving, pointing, thumbs-up;
  - hands near the face (hair, glasses, headset);
  - arms crossed, hands in pockets;
  - looking around and turning 90–180°.
- **Seated at the desk:** waist-up, legs hidden or cut by the frame, desk occluding.
- **Transitions:** sitting down and standing up, stepping toward and away from the camera, leaving and re-entering
  the frame.
- **Fast motion:** a few minutes of dancing (VRChat dancing, plus something AIST-like) so the fine-tune doesn't
  lose fast motion. This also keeps the AIST++ eval meaningful as a "didn't get worse at dance" check.
- **Variety:**
  - 2–3 outfits, including long sleeves and loose clothes;
  - day and evening light;
  - a couple of camera heights and distances, including partly out of frame.
- **Hands, deliberately:** finger counting, fists, spread hands, close to the camera. Hands are the biggest gap to
  the offline pipeline in pops (0.76 vs. 0.23 per hand), and SAM labels hands.

Overfitting to Eli is a feature here: it's Eli's avatar.

**Optional second source (real GT, not SAM):** AIST++ sequences of the **5 dancers not in the eval** (d08, d12,
d15, d18, d26), about 230 sequences × 9 views.
- **Labels:** true 3D labels (body only), better than SAM's.
- **Cost:** downloading those AIST videos (AIST terms of use; their downloader).
- **Risk:** same studio and backgrounds as the eval, which flatters the AIST++ score. Treat it as an ablation
  (with / without), not the main set.

## SAM labels → our 75-point target

- **Body.** The mapping already exists (`mocap/solve.py: _SAM2MP`, `_SAM_HAND`). It covers 27 of our 33 body points
  directly; eye and mouth corners are borrowed from the eye centres and nose, so mask those 6 out of the loss.
- **Hands.** All 42 hand points map directly.
- **Definition mismatch at the hips (and probably the shoulders).**
  - **The issue:** SAM's MHR70 hips are surface-style keypoints, like COCO's. Our BEDLAM labels are SMPL-X
    hip-joint centres. Mixing both unchanged would teach two definitions of "hip".
  - **Fix: a calibration step.** Run SAM on ~2k BEDLAM frames (about 25 min). Fit a per-keypoint correction from
    SAM's 70 keypoints and 127 MHR joints (`joints` in the npz) to our labels, in the body's local frame. Apply it to
    every SAM label.
  - **Bonus:** the same run gives **SAM's own error on BEDLAM**, a second ceiling number.
  - **Fallback:** mask the hips out of the SAM loss.
- **Bad frames.** Per-frame `valid`. Also drop frames where SAM and MediaPipe 2D disagree badly; the solver already
  aligns their sides.

## Training plan

- **Start:** `dec18_full/best.pt`, with the same recipe as D3 (first 6 DINOv2 blocks frozen, `torch.compile`,
  batch 16, ~57 crops/s).
- **Mix per batch:** about 1 real (SAM) : 1 BEDLAM. BEDLAM keeps the perfect labels and the hands' 3D; a rehearsal
  share this large is the standard guard against forgetting.
- **Loss:** the same per-keypoint L1 on 3D + 2D. SAM targets get a confidence weight (down-weight frames where SAM's
  2D reprojection disagrees with its own 3D). Masked points (eye/mouth corners, and the hips if not calibrated)
  are left out.
- **Learning rate:** 5e-5 head / 5e-6 backbone (10× lower than D3), cosine, 20–30k steps.
- **Crops:** the live rule (MediaPipe-pose box ×1.2, square) with the D4 tracker-like jitter, so training crops
  look like live crops. Decode only the labelled frames (the D3 lesson).

## The head

- **The issue:** after fine-tuning, the student's outputs shift, and the head was trained on the old student's
  outputs. Running the old head on the new student is the first check, and free.
- **Plan:** re-run the D4 precompute with the new student (86 min) and retrain the head (25 min), keeping
  **BEDLAM ground truth as the head's target**.
- **Don't train the head on SAM labels:** they jitter (accel error 26 vs. 13.8 for GT), so velocity and
  acceleration losses against them would teach the head SAM's noise. If real sequences are wanted in the head's
  data, use them as inputs only, with BEDLAM-style smooth targets (not available for real video), or weight them
  on position only.

## Time on the 2070

| step | time | notes |
|---|---|---|
| recording | Eli, 60–90 min over several days | |
| SAM labelling, `.venv-sam3d`, fp32 ~0.65 s/frame | 10 fps: 90 min → 54k frames → **~10 h** (overnight) | 15 fps → ~15 h. A TensorRT backbone (PR #6 timing: ~0.17 s/frame) would cut it to ~3 h but needs wiring into the labeller first. |
| SAM on 2k BEDLAM frames (calibration + ceiling) | ~25 min | |
| fine-tune, 25k steps × 16 at ~57 crops/s | **~2 h** | |
| head: precompute + retrain | ~2 h | optional if the old head holds up |
| eval (AIST++, BEDLAM sequences, 30-clip judge, Eli's test sessions) | ~20 min | |

Total machine time ≈ **one overnight labelling run + ~4 h**. Nothing here is longer than the D3 run.

## How success is judged

| check | now (student + head L0 / L1) | target |
|---|---|---|
| AIST++ PA-MPJPE (D5b) | 58.8 / 57.2 | **≤ 50** (ceiling ~46) |
| AIST++ limb direction | 14.6° / 14.2° | ≤ 12° |
| AIST++ accel error | 23.2 / 19.1 | no worse |
| BEDLAM sequences body mm (regression) | 50.5 / 49.3 | ≤ +2 mm |
| judge pops, 30 real clips | 3.89 / 3.47 | no worse |
| Eli's held-out sessions, PA vs. SAM labels | (measure before) | clearly better than before |
| live latency | 84/100 ms | unchanged (same network) |

An ablation table comes with it: SAM data only, SAM + AIST d08/12/15/18/26 GT, and with / without hip calibration.

## Order of work

1. Eli records (~90 min over a few sessions).
2. Write `mocap/distill/real_labels.py`: frames → MediaPipe box → SAM 3D Body → calibrated 75-point labels, plus the
   session split. Run it overnight.
3. Run the BEDLAM calibration run (~25 min).
4. Fine-tune (~2 h), then evaluate with the old head.
5. If the student moved a lot: precompute and retrain the head, then evaluate again.

Nothing in this plan is run yet. No footage is committed (it's Eli's likeness), and no SAM labels are committed:
numbers only, as with BEDLAM and AIST++.
