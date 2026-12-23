# M1 results: erase vs costume (static camera, offline)

Plan: `reviews/mask/m1_plan.md`. The data is the 30 regression clips plus Eli's phone clip. Scoring uses every 3rd
frame (3,634 + 208 frames); masks, lag and the plate run on every frame. Footage, masks and the side-by-side stay
out of git; the side-by-side is on a private page.

## Verdict

| bar | result |
|---|---|
| Erase leak < 1% of person area on ≥ 90% of frames, at 2 frames (67 ms) lag, ≤ 15 px | **30 clips: pass**, every mask stack (91–93% of frames). **Eli's phone clip: fail**, 75–77% (re-entry window passes at 95%; arm-at-lens window 77–80%). |
| Mask + fill adds ≤ 8 ms p95 beside the lean path | **Fail.** Mask + fill alone: 23.6 ms p95. Beside a lean replay: 34.3 ms. The lean path's own p95 went from 21.4 to 51.9 ms. |
| Eli prefers erase in a side-by-side | **Eli's call.** Side-by-side on the private results page. |

**Erasing beats covering by a wide margin.** The costume leaves a median 19% of the person visible on the 30
clips, and 23% on Eli's clip; it hides the whole person (leak < 1%) on almost no frames (3% / 0%). With the
person erased, the median leak at 2 frames lag is 0%.

**Mask choice matters less than margin and motion dilation.**
- Moving from a plain 15 px margin to per-bone motion dilation (keypoint speed × lag) lifts the 30-clip pass share
  from ~76–83% to 91–93%.
- YOLO alone passes the most frames (93%), but its edges are the coarsest: 0.14 edge error vs 0.06–0.07 for
  YOLO × RVM.
- The live GPU form of YOLO × RVM ("fast", low-res YOLO masks upsampled on the GPU) scores the same as the offline
  one.

## Leak (% of the reference person area still visible), chibi avatar

Each cell: share of frames under 1% / median % / p90 %.

| 30 clips | lag 0, 10 px | lag 2, 15 px | lag 2, 15 px + motion |
|---|---|---|---|
| A costume (no mask) | 0.03 / 19.2 / 79.1 | | |
| B, MediaPipe pose mask | 0.99 / 0.0 / 0.0 | 0.76 / 0.0 / 3.1 | 0.91 / 0.0 / 0.9 |
| B, YOLO11s-seg | 0.99 / 0.0 / 0.0 | 0.80 / 0.0 / 2.7 | **0.93** / 0.0 / 0.7 |
| B, YOLO × RVM | 0.99 / 0.0 / 0.0 | 0.75 / 0.0 / 3.3 | 0.91 / 0.0 / 0.9 |
| B, YOLO × RVM fast (GPU) | 0.99 / 0.0 / 0.0 | 0.75 / 0.0 / 3.3 | 0.91 / 0.0 / 0.9 |

| Eli's phone clip | lag 0, 10 px | lag 2, 15 px | lag 2, 15 px + motion |
|---|---|---|---|
| A costume | 0.00 / 22.6 / 42.6 | | |
| B, MediaPipe | 0.84 / 0.0 / 3.6 | 0.60 / 0.5 / 6.6 | 0.72 / 0.3 / 4.6 |
| B, YOLO11s-seg | 0.88 / 0.0 / 1.9 | 0.67 / 0.3 / 5.2 | **0.76** / 0.1 / 3.9 |
| B, YOLO × RVM | 0.88 / 0.0 / 1.9 | 0.63 / 0.4 / 6.2 | 0.76 / 0.2 / 4.5 |

- **Full-size avatar proxy:** an adult-sized capsule body from the student's 3D. Costume leak is 18.4% median on
  the 30 clips and 21.2% on Eli's clip; erase numbers are within ±0.03 of the chibi rows.
- **Eli's clip windows** (yolo, lag 2, 15 px + motion):
  - re-entry 14–18 s: 0.95 under 1%;
  - arm at the lens 20.5–23.5 s: 0.77.
- **Why Eli's clip fails:**
  - Eli is close to the lens and moving fast, so a mask 2 frames old is far behind in pixels.
  - Part of the failure is the reference. 12% of frames leak > 1% even at lag 0. I checked 3 of those by eye, and
    in all 3 SAM's reference includes wall or door next to Eli. So the Eli numbers are an upper bound.

**Over-erase** (erased area outside the person, % of person area, lag 2, 15 px + motion):
- 87–96% on the 30 clips (small AIST dancers: 15 px is a lot relative to them);
- 25–30% on Eli's clip.

That's what the fill has to cover. On a static plate it costs nothing visible.

**Edge error and flicker** (10 px band; XOR on still frames, 791 frames):

| | edge error | flicker on still frames |
|---|---|---|
| MediaPipe | 0.08 | 4.9% |
| YOLO | 0.14 | 3.9% |
| YOLO × RVM | 0.07 | 3.8% |
| fast (GPU) | 0.06 | 3.8% |

## Fill

- **Background plate** (built from frames where nobody stood: Eli's answer 2):
  - It serves a median 88% of hole pixels (mean 73%).
  - On Eli's clip it serves 100% (he moves around).
  - On `phone` it serves only 5%: the person sits still for the whole clip, so the rest is MI-GAN.
- **Synthetic check** (a person-shaped hole cut into real background, filled, compared to the true pixels):
  - plate: 50.0 dB median;
  - MI-GAN alone: 15.1 dB, a believable texture rather than the right pixels.
- **MI-GAN** (onnx2torch on the GPU, 512 px crop) takes 58 ms. It runs only when the hole meets pixels the plate
  has never seen, and the result is cached in the plate.
- **The empty-room fallback** is implemented (`Plate(fallback=...)`). None of these clips has an empty-room
  capture, so it is untested on real data.

## Time on the 2070 (eli_phone_test, 1280×720, per frame)

| path | p50 | p95 |
|---|---|---|
| offline stack: YOLO TRT FP16 12.0, RVM 10.1, CPU combine 8.5, plate 2.1 | 32.7 | 33.3 ms |
| **fast GPU stack** (YOLO TRT 384×640, GPU upsample/dilate/hysteresis, RVM FP16 ratio 0.4, GPU plate + composite) | 23.4 | 23.6 ms |
| fast, RVM ratio 0.25 | 22.3 | 22.7 ms |
| fast, RVM every 2nd frame | 18.8 | 23.6 ms |
| fast, beside a lean replay (port 8797) | 31.9 | 34.3 ms |
| lean path alone → with the mask running beside it (3 clips) | 19.3 → 28.8 | 21.4 → 51.9 ms |

The mask is 3–4× over its 8 ms budget, and sharing the GPU hurts the pose path badly. **Next steps, cheapest
first:**
1. Call the YOLO engine directly instead of through ultralytics' per-call Python pre/post (not measured
   separately yet).
2. Run RVM as a TensorRT engine at a fixed size.
3. Run the mask on its own CUDA stream in the lean process instead of a second process.
4. Run YOLO every 2nd frame with motion dilation covering the gap. Motion dilation is what made 2-frame lag pass
   on the 30 clips.

## Notes

- **Reference:** SAM 2.1-b, box prompt. Where the box-only mask held < 60% of the visible body keypoints (50 frames
  on Eli's clip, 10 on `excited`, 5 on `winner`), it was re-prompted with keypoints; 1 frame was dropped. SAM
  leaves holes in hair and leaves out held objects, so erasing the phone counts as over-erase.
- **Held objects are erased** (Eli's answer 1). A non-person YOLO instance touching a hand keypoint and smaller
  than half the person: the phone in `phone` yes, the couch no.
- **Chibi avatar:** `skip4D_Chibi_Live.blend` rendered from a camera matched to each clip's placement focal and
  scaled to the person's leg length (the weasel-overlay pipeline), every 3rd frame.
  - **The full-size avatar is a proxy:** no full-size rigged avatar is in the repo.
  - The chibi's placement is the live pipeline's. On fast clips it sits visibly off the person, which is part of
    why the costume leaks.
- **Licences** (Eli: GPL/AGPL OK): YOLO11 AGPL-3.0, RVM GPL-3.0, MI-GAN MIT, SAM 2.1 Apache-2.0.
- **Reproduce:**
  1. `tools/mask_m1_lean.py`, with the lean-path branch on the path;
  2. `tools/mask_m1_render.py`;
  3. `tools/mask_m1.py mp | seg | refix | fastseg | metrics | fill | report | time | time_fast`.
