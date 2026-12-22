# M1 plan: erase vs costume leak test (static camera, offline)

Card M1 from the [live subject masking plan](https://claude.ai/artifact/HDDGDFx272c2e9XqYfNET7). Asked for by Eli on
Dec 22 ("Build M1 please"), with his answers to the plan's questions:
1. **Held objects:** erase them too for now (a held phone or cup would look disjoint from the avatar).
2. **Fill:** must work with people already in frame by default. The plate is built from frames where nobody stood
   on a pixel. A cached empty-room capture is only a fallback.
3. Mask before pose is fine (that's M5; nothing here depends on it).
4. GPL/AGPL licences are fine: YOLO11 is AGPL-3.0, RVM is GPL-3.0, MI-GAN is MIT.

One card, one branch (`claude/mask-m1`, from main), one PR. Nothing merges without Eli.

## The question

On a static camera, does erasing the person and drawing the avatar over a filled background (**B, erase**) hide
the real person better than drawing the avatar over the raw frame (**A, costume**)? Which mask stack gets there,
how much mask lag and margin can it take, and what does it cost on the 2070?

## Data

- **The 30 clips** of the regression set (`takes/*.track.npz` with a video in `stock_videos/`). They are 25 AIST
  dance clips plus dance, excited, expressions, phone and winner.
- **Eli's phone clip** (`eli_phone_test`, already converted to a steady 30 fps). It has close-ups, an arm at the
  lens and out-of-frame gaps.
  - Two windows are reported on their own: re-entry, 14–18 s; and arm-at-lens, frames where the reference person
    mask covers more than 35% of the image.
- **Footage and masks stay out of git** (the repo is public). Outputs go under `out/mask/m1/`. Any side-by-side goes
  on a private page.

## Inputs from the lean path

Avatar placement comes from the live student. The lean path (self-tracking crop, student + L0 head, placement) is
on PR #19 / #22, not on main. So M1 reads it as cached files, made once by `tools/mask_m1_lean.py` with that
branch on the path:
- per clip: rel 3D, image 2D, crop box and camera-space hips;
- a take for Blender.

## Masks (all per frame, at the clip's 1280 px working size)

| name | what |
|---|---|
| `mp` | MediaPipe Pose (full, as live) with `output_segmentation_masks`. The free baseline. |
| `yolo` | YOLO11s-seg person instance, matched to the tracked person by keypoints inside the mask + box IoU. Plus any non-person instance touching a wrist (held objects, Eli's answer 1). |
| `yolo_rvm` | `yolo` dilated 15 px × RVM (MobileNetV3) alpha, hysteresis 0.6 / 0.3. |
| `ref` | Offline reference: SAM 2.1-b prompted with the tracked box and the visible body keypoints. Scored frames only. |

The student's capsule silhouette (projected bones with limb radii) is also tried as a union into `yolo_rvm` to
catch motion-blurred limbs. This is the plan's "using our own body output".

## Fill (B)

- **Plate:** causal and per clip. A pixel enters the plate after 5 consecutive frames outside every dilated mask;
  after that it follows a slow running average (α = 0.05).
- **Never-seen pixels:** pixels the person never left are inpainted with MI-GAN (ONNX, CUDA), only inside the hole.
- **Fallback:** an empty-room capture, when one is cached, is used first for never-seen pixels. None of these clips
  has one, so the code path is tested on a synthetic plate only.

## Avatars (avatar alpha)

- **Chibi:** `skip4D_Chibi_Live.blend` rendered in Blender from a camera matched to the clip, scaled to the
  person's leg length. This is the weasel-overlay pipeline, alpha only.
- **Full-size:** there is no full-size rigged avatar in the repo. A full-size proxy is drawn instead: the student's
  3D joints projected as capsules with adult limb radii. It stands for "an avatar the person's size", and the
  report calls it a proxy.
- Both are scored every 3rd frame (that's where the reference and the chibi render exist). Masks and plate run on
  every frame, because lag and the plate need the history.

## Metrics

- **Leak** (% of the reference person area still showing):
  - A: `ref − avatar`;
  - B: `ref − (avatar ∪ erased)`, where erased = the mask from `lag` frames earlier, dilated.
  - Reported as the median, p90, and the share of frames with leak < 1%.
- **Sweeps:**
  - lag 0 / 1 / 2 / 3 frames (0–100 ms at 30 fps);
  - dilation 0 / 5 / 10 / 15 px, with and without per-bone motion dilation (keypoint speed × lag).
- **Over-erase:** erased area outside the reference, as % of the person area. This is what the fill has to cover.
- **Edge error:** mean |mask − ref| in a 10 px band around the reference edge, at lag 0.
- **Flicker:** XOR between consecutive masks, as % of the person area, on still frames (body keypoints move less
  than 2 px).
- **Fill:** share of hole pixels served by the plate vs. inpainted. There is no ground-truth background on real
  clips. A synthetic check pastes a person cut-out onto a person-free plate and reports PSNR of the fill.
- **Time on the 2070:** per part (YOLO TensorRT FP16, RVM FP16, plate, MI-GAN, composite), alone and beside a
  running lean-path replay (port 8797, never 8770). Also the lean path's own p50/p95 with the mask running.

## Pass bars (from the masking plan)

- Erase leak < 1% of person area on ≥ 90% of frames at 67 ms lag (2 frames), with ≤ 15 px dilation.
- Mask + fill adds ≤ 8 ms p95 on the 2070 beside the lean path.
- Eli prefers erase in a side-by-side. This one is his call: the side-by-side goes on a private page.

## Deliverables

- `mocap/mask/` (masks, plate, composite) and `tools/mask_m1.py` (the eval).
- `reviews/mask/m1_erase_vs_costume.md` with the tables.
- A private results page with a short side-by-side (A vs B, chibi), Eli's phone clip and one AIST clip.
- The PR, with eval numbers at the end of the board card. No video, frames or masks in git.
