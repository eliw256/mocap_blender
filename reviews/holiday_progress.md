# Holiday progress log (Eli away Dec 22 – ~29)

The running log for the unsupervised build order: what's done, the numbers, what's blocked, what's next. It's
updated after each chunk of work. It is also the working session's memory across context compaction.

**Rules:**
- One card, one branch, one PR per step, all from main.
- Nothing merged, nothing pushed to main, no card moved to Done.
- No datasets in git; no datasets or takes deleted.
- Stop at anything needing Eli in person.

## Steps
| step | branch | PR | status |
|---|---|---|---|
| S1 first speed step (self-tracking crop, placement.py, lean live path) | claude/speed-step (stacked on #15) | #19 | **done, all bars pass**; board card e84 |
| S2 2D-first bake-off (EgoBody loader, student vs RTMPose + fitted skeleton) | claude/bakeoff-2d (stacked on S1) | #21 | **done: arm B fails at every N**; board card e86 |
| S3 AR1 first build (placement vs SAM cam_t, 30 clips) | claude/ar1-root-eval (stacked on S1) | #20 | **done**; board card e85 |

## Log

### Dec 22
- **EgoBody disk check:**
  - `egocentric_color.zip` is 79 GB, against 196 GB free on the SSD. No HDD move needed: only the **val + test**
    recordings (60 of 125) are extracted in place, plus calibrations, kinect params and the interactee SMPL-X fits
    (train / val / test).
  - Train-split frames stay zipped. Nothing is deleted.
- **S1 plan:** `reviews/distill/s1_speed_step_plan.md` (branch `claude/speed-step`).
- **S1, offline bars, all passed** (`mocap/distill/selftrack_eval.py`; data in `out/distill/selftrack/v05s/`):

  | bar | result | target |
  |---|---|---|
  | AIST++ PA, head L0 | **58.85** | ≤ 59.8 (MediaPipe box every frame: 58.77) |
  | 30-clip pops | **3.877** | ≤ 3.89 (MediaPipe box: 3.887) |
  | placement root travel vs SAM 3D Body | **0.19 m** RMSE, closer on **24/30** clips | closer than the solver (0.31 m) |
  | absolute hip depth vs SAM | 15 cm median error, 0.6 cm bias | (AR1 reference) |
  | track-loss recovery | **0 s** in 10/10 trials | < 0.5 s |

  - MediaPipe re-detects on 3.3% of frames (median), 25.8% at most (expressions, a face close-up).
  - Full velocity extrapolation fed the student's noise back (pops 4.09). Half velocity plus a 3 Hz One-Euro
    filter on the box fixed it.
- **S1 latency, passed:** `tools/speed_replay.py`, 6 clips at 30 fps, test port 8795.
  - lean, face off: **19.2 / 21.8 ms** p50/p95 at **30.1 fps**;
  - lean, MediaPipe face: 21.1 / 32.2 ms;
  - today's student mode: 85.2 / 103.4 ms at 25.3 fps.
- **S1 done: PR #19, card e84.** Report: `reviews/distill/s1_speed_step.md`.
- **Noted, not touched:** a live server on :8771 (body=student), started from the control panel about 2 days ago.
  It looks like Eli's, so it's left running.
- **S2: EgoBody loader done and verified** (`mocap/distill/egobody.py`).
  - Interactee SMPL-X → our 75 points in the HoloLens PV camera via `world2pv[ts] · kinect2holo`. The PV axes are
    OpenGL-style (y and z flipped).
  - Median **8.8 px** to the shipped OpenPose 2D; the other conventions are off by 406 px. 20 val frames checked
    by eye (local only: `out/egobody/check/val_20.jpg`).
- **S2 arm A on EgoBody val** (17 recordings, 23,332 frames):
  - overlay 28.4 px (body), 37.8 px (12 limbs);
  - root depth error 8.3 cm;
  - MPJPE 101 mm, PA-MPJPE 57.4 mm;
  - 7.1% depth flips;
  - accel error 18.7.

  The test split is running detached (`out/distill/bakeoff/a_test.log`).
- **S2 RTMW:** official mmpose ONNX (rtmw-dw-l-m 256×192 and rtmw-dw-x-l 384×288) → TensorRT FP16, **3.4 / 6.0 ms**
  per frame. `onnxconverter-common` was added to `.venv-trt` (uv, `--no-deps`).
  - On in-frame points RTMW's 2D beats the student's: limbs 14.8 vs 22.5 px. The mapping is verified.
  - Out-of-frame points (EgoBody's cut-off legs) can't be placed by RTMW, so they come from the student.
- **S2 arm B fit:** Gauss–Newton, 3.8 ms/frame on the CPU, 5.7 mm error on synthetic 3 px noise. The val
  precompute (RTMW + student on the same boxes) is running.
- **S3 / AR1 first build done: PR #20, card e85.**
  - **Overlay:** 6.1 px vs SAM's 2D, 7.0 px vs MediaPipe's (~2.5% of person height); close-ups 13–94 px.
  - **Focal ±10%** → ±0.8 m of depth (1:1), with the overlay unchanged: calibrate K for depth.
  - **Per-person scale:** none is best (0.15 m vs SAM; EgoBody's true depth gives 8.3 cm).
  - **Floor spread:** 8.6 cm.
  - The next AR1 steps need Eli in person (print the board and tags, record).
- **S2 arm A, held-out numbers:**

  | set | overlay | root depth | PA-MPJPE | depth flips | accel err |
  |---|---|---|---|---|---|
  | EgoBody test (43 recordings, 62k frames) | 35.6 px (body), 42.4 (limbs) | 7.7 cm | 60.4 mm | 6.6% | 20.8 |
  | AIST++ (true K) | 8.5 px (limbs) | 23 cm (+17 cm bias at 4–5 m) | 59.7 mm | 10% | 23.9 |

- **S2 arm B, first val results: no config beats A at N=3.**
  - **Trusting RTMW's 2D:** overlay 19 vs 28 px, but PA 92 vs 57, flips 20% vs 7%, accel 61 vs 19.
  - **Trusting the student prior:** flips 7%, but PA 65, overlay 39 px, root depth 22 vs 8 cm.
  - A val grid is running: p0 / p5 × N ∈ {1, 3, 5, 10}, plus ground-truth bone lengths at N=3. The test precompute
    is at 34/43; the AIST++ precompute is queued after it.
- **S2 done: PR #21, card e86. Arm B fails at every N tried** (1, 3, 5, 10; both ends of the fit's trade-off;
  ground-truth bones as the best case; upper body only).

  | held out | A | B (2D trusted, N=3) |
  |---|---|---|
  | EgoBody test: root depth / PA / flips / overlay | **7.7 cm** / **60.4** / **6.6%** / 35.6 px | 25.5 / 95.1 / 18.7% / **27.5** |
  | AIST++: pops / PA | **4.44** / **59.7** | 9.29 / 68.2 |

  - **Where B wins:** upper-body 2D (arms and hands overlay roughly halve).
  - **Where it loses:** hips (definition mismatch) and legs (out of frame) bend.
  - **Compute:** under 2 ms of GPU saved on the 2070; 2.6× fewer FLOPs at N=3.
  - **Next idea:** RTMW refinement of wrists and hands only.

## All three steps done (Dec 22)
- PRs #19 (S1), #20 (S3) and #21 (S2), all stacked on #15. Nothing merged.
- **Blocked on Eli:** AR1 printing and recording, the Quest.
- **Possible next unattended steps,** if wanted:
  - RTMW wrist/hand refinement on top of arm A;
  - a learned COCO → SMPL-X hip offset;
  - a student-aware solver path for face/blinks in the lean mode.

### Dec 22, afternoon: Eli's phone clip (requests relayed from the mocap channel)
- **Getting the clip here:** fetched from Eli's private artifact with the Artifact tool. Stored only in
  `takes/eli_raw/` (git-ignored). Variable frame rate (747 frames), converted to a steady 30 fps.
- **Side-by-side, old vs lean:** on a private artifact. Measured on the clip: old 79.7 / 97.7 ms at 27.6 fps; lean
  18.7 / 20.6 ms at 30.1 fps.
- **Out-of-frame test:** lean re-locks on the first frame back (0.37 s after the second gap).
- **Close-up failure found:** at the lens with legs cut, lean placed Eli 4–10 m away.
- **S1b fix: PR #22, card e87** (ScaleGuard: a live limb-scale check widens the next crop).
  - Failing stretch: 0.171 → 0.040 m median, 10.8 → 0.73 m max.
  - The 30 clips are unchanged; latency 18.9 / 20.8 ms.
  - A placement gate was tried first and dropped: it made the stretch worse.
- **Weasel overlay on the footage:** private artifact. The textured `skip4D_Chibi_Live.blend` is rendered from a
  camera matched to the phone (focal estimated at 950 px) and scaled to Eli's leg length.
- **EgoBody with the guard:** rerun, see below.

### Dec 22, evening: EgoBody rerun with the close-up fix ("Rerun EgoBody", relayed)
- **v1 hurt EgoBody.** It widened the crop unconditionally, and the self-tracking crop then followed a "body" found
  elsewhere in the wide view (egocentric, person at the image edge).
  - val: overlay 28.40 → 31.25 px, PA 57.40 → 57.93.
  - test: overlay 35.55 → 36.37 px; depth and PA flat.
- **v2 on PR #22** (commit d29d2ed): the guard now probes. After a 3-frame collapse the student runs on both crops,
  and the wider one is kept only if its body is ≥1.1× bigger. Live, the sidecar runs both and only the kept one
  enters the head history (`Q`).
  - val: overlay 28.72 px, depth 0.0830 m, PA 57.47.
  - test: overlay 35.70 px, depth 0.0767 m, PA 60.37.
  - Near neutral, slightly worse on overlay; the guard earns nothing on EgoBody.
  - Eli's clip offline is still fixed: stretch 0.034 m median, 0.122 m max.
- **Found:** a live replay of Eli's clip never collapses (live MediaPipe boxes cover the whole person), so the
  guard probes 0 times live there.
  - Live latency 19.1 / 20.9 ms on 6 clips.
- Report: `reviews/distill/s1b_closeup_fix.md`. PR body updated. Nothing merged.

### Dec 22, night: card M1, erase vs costume (Eli: "Build M1 please", relayed from the mocap channel)
- **Eli's answers to the masking plan:**
  - erase held objects too;
  - the plate must work with people in frame (an empty-room capture is only a fallback);
  - mask before pose is OK;
  - GPL/AGPL is OK.
- **Branch `claude/mask-m1`** from main; plan at `reviews/mask/m1_plan.md`; board card e88.
- **Built:**
  - masks: MediaPipe Pose (baseline), YOLO11s-seg plus held objects, YOLO × RVM;
  - the SAM 2.1-b reference;
  - a causal plate with MI-GAN (onnx2torch on the GPU) for never-seen pixels;
  - a chibi alpha render of every 3rd frame, plus a full-size capsule proxy;
  - leak sweeps over mask × lag 0–3 × dilation 0–15 px × motion dilation;
  - a GPU fast path and its timings.
- **Inputs from the lean path** (PR #22 code) are cached in `out/mask/m1/lean/`; no footage or masks in git.
- **M1 done: PR #23**, card e88 in Needs review. Side-by-side videos (Eli's clip, AIST, phone) are on a private results page.
  - **Erase beats costume.** The costume leaves a median 19% (30 clips) / 23% (Eli) of the person visible; erase
    leaves 0% median.
  - **Leak bar** (< 1% on ≥ 90% of frames at 67 ms lag, ≤ 15 px):
    - 30 clips pass at 91–93% with per-bone motion dilation;
    - Eli's clip fails at 75–77%, partly because SAM's reference took in wall beside him (checked by eye).
  - **Speed bar fails:** mask + fill is 23.6 ms p95 alone and 34.3 beside the lean path (bar 8). The lean path's
    p95 goes from 21.4 to 51.9 ms with the mask beside it.
  - **Fill:** the plate serves 88% of hole pixels at 50 dB; MI-GAN covers the rest at 15 dB, 58 ms (cached).
  - **Fixed along the way:** box-only SAM prompts sometimes segmented the wall, so the reference is now re-prompted
    with keypoints (65 frames); MI-GAN's seam (dilated hole).
- **Waiting on Eli:** M1 review (does he prefer erase in the side-by-side?) and the PR #22 v2 review.

### Dec 23: M1b, overlay accuracy (Eli: "Before the speed improvements, I want to achieve stronger accuracy")
- **PR #24** (stacked on #23), card e89. Private before/after page with the same clips.
- **Causes, measured first:**
  - Jumps and drift: the render used the VR-world placement (whole-take root blur, re-grounding, a pitch
    mismatch).
  - Too big: the chibi was scaled to leg length.
  - Re-entry float: the avatar stayed on screen while Eli was untracked, plus 2 collapsed frames at 3.5–6.4 m and
    the smoothing glide.
  - Erase traces: untracked frames weren't erased, exposure mismatch, blurred limbs, edge strips.
- **Fixes:**
  - camera-space overlay placement, with show/hide by tracking and body scale;
  - whole-body scale;
  - erase v2: gain map, change blobs touching the person, border snap, all persons when untracked.
- **Numbers:**
  - avatar-vs-person 0.15 → 0.01 (hips) on Eli's clip, 0.41 → 0.02 (feet) on AIST;
  - erase leak < 1% at 67 ms lag: 30 clips 0.913, Eli 0.894.
- **Left:**
  - a faint blurred-hand trace;
  - the floor shadow on the dance clip;
  - erase v2 is 320 ms a frame on the CPU (speed round).
- **Jitter follow-up** (Eli: "Why is it a lot more jittery now?" / "Yes, fix the jitter"):
  - **Cause, measured:** camera-space placement follows per-frame 2D noise that the old whole-take blur hid
    (hips and head 2–4× more shake).
  - **Fix:** a causal One-Euro on the overlay position (1.5 Hz, beta 0.7).
  - **Results:**
    - jitter is back to the old level (Eli's clip 0.56 → 0.19, old 0.18);
    - error to the person 2.6–3.3% (old 11–28%);
    - ≤ 1 frame extra lag on fast moves.
  - **Delivered:** the page has the new videos; added to PR #24.

### Dec 28: card T1, what breaks with two people (Eli: "Yes, send both" = T1 + the Harmony4D ballroom download)
- **PR #25** (on #24, with #19 merged in), card e90, private page with the worst crossings.
- **Data:**
  - BEDLAM held-out bigOffice: 201/250 sequences overlap, 405 events.
  - 24 pasted AIST crossings, true masks by construction.
  - Harmony4D ballroom: one approved zip, checksum OK, no masks, 4 cameras, PnP camera poses, research-only.
- **Results:**
  - **Identity breaks first:** today's single-pose MediaPipe re-detect gives every tracker the same person. True
    identity removes 370/381 identity failures.
  - **Erase both people with one shared mask:** 90/95% of frames under 1% visible.
  - **Residual is pose on the wrong body while overlapped:** 18/33/58% of events. The grey crop hurts.
  - **BoT-SORT** is already at 59/25 on BEDLAM.
- **Incident:** Ultralytics auto-installed `lap`. It was uninstalled, those results discarded, and the run redone
  with SciPy. Disclosed in the PR.

### Dec 30: card T2, two people (Eli: "Build T2 with BoT-SORT and one shared mask")
- **PR #26** (on #25), card e91, private before/after page with two avatars.
- **Built (`mocap/multi.py`):**
  - BoT-SORT tracks; SciPy matching, no installs;
  - one shared mask;
  - shared tilt;
  - far-to-near drawing;
  - hidden-person carry (the planning session's default, not Eli's);
  - unambiguous-only re-attach.
- **BEDLAM vs today's tracker:**
  - identity lost 381 → 26;
  - wrong-body pose 381 → 60 events;
  - depth order 33% → 98% (pass).
- **Failing:**
  - identity (bar 0);
  - right person 98.4% (bar 99%);
  - wrong-body frames 4–19%;
  - shared-mask leak 85% (bar 90%).
- **One-person guard passes:** erase 0.934 / 0.889 against a fresh baseline of 0.911 / 0.875.
- **Lessons:**
  - BoT-SORT drops tracks after 1 s, so re-attach is needed.
  - Looser re-attach rules grabbed partners or spectators on the ballroom.
- **Incident:** one command was blocked by the rm safety check and redone without the removal.

### Dec 30: card T3, identity swaps after T2 (Eli: "Identity swaps. Let's tackle those")
- **PR #27** (on #26), card e92, private page with T2-vs-T3 videos (where it helps and where it hurts).
- **Harness fix:** BoT-SORT state leaked between clips. With a per-sequence reset, T2's BEDLAM identity failures
  fall from 26 to 19.
- **Failure split:** 87% of the remaining failing tracks are tracker-caused, so the matcher was built: position plus
  session colour, a re-check at separation, bystanders never taken.
- **Results:** pasted 3 → 1, ballroom even (pose and order better), BEDLAM 19 → 26 (worse). The bar of 0
  tracker-caused failures is not met. I stopped tuning after v2.
- **One-person guard passes.**
- **Next:** tune on a held-out half, a hidden state during overlap, and the matcher only at separation and re-entry.

### Dec 30–31: card T4 (Eli: "Build T4: keep BoT-SORT's tracking, use the matcher only when people separate or come back, treat an avatar that loses its box in an overlap as hidden, and tune on half of BEDLAM, test on the other half.")
- **PR #28** (on #27), card e93.
- **Method:** split by sequence and committed first. Tuned on the tuning half with cached BoT-SORT output (box
  failures 15 → 7). Scored once on the test half.
- **Test half:** identity 11 vs T2's 11, with 0 events fixed and 0 newly broken. Doesn't beat T2, so stopped per
  plan.
- **Pasted / ballroom:** 1 and 3 identity failures (bars met); ballroom pose and order better.
- **One-person guard fails:** Eli isn't re-acquired (365 vs 659 frames), because the colour return check replaced
  T2's unambiguous re-attach.
- **Finding:** the separation check rarely fires in 4–8 s BEDLAM clips (no colour learned yet). The hard cases start
  overlapped at the hand assignment.
- **Recommendation:** keep the hidden state and restore T2's re-attach.
