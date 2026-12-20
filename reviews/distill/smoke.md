# D1 smoke test: BEDLAM MP4s → distilled student (2026-12-16)

Two BEDLAM v1 scenes, both checksum-verified against BEDLAM's list:
- `20221013_3_250_batch01hand_static_bigOffice`: static camera, 250 videos.
- `20221011_1_250_batch01hand_closeup_suburb_a`: portrait close-ups, 250 videos.

Code: `mocap/distill/bedlam.py` (labels, check), `mocap/distill/smoke.py` (overfit, throughput).
Results: `smoke_overfit.json`, `smoke_throughput.json`. Not a training run.

## 1. Labels: correct on both scene types

- 33 BlazePose points + 21 per hand, from SMPL-X neutral (11 shape components, BEDLAM's settings),
  in camera space (m) and image pixels. The maths is BEDLAM's own `df_full_body.py`.
- Two scenes: 161,468 body-frames, 154,642 valid (8+ body joints in frame, body in front of the camera).
  Built in 53 s on the GPU.
- **Checked by eye:** the labels drawn on decoded frames sit on the bodies (hands, feet, face) at
  early and late frames, in both a static scene and a close-up. The images are kept locally at
  `out/bedlam/checks/` and not committed: BEDLAM's licence forbids redistributing its frames.
  Remake them with `python -m mocap.distill.bedlam check <scene> <out.jpg>`.
- **One trap, fixed:** BEDLAM's PNGs store close-ups rotated, but **the MP4s are already upright
  720×1280**. Rotating them, as BEDLAM's PNG pipeline does, put every label on its side.

## 2. Loader: keeps up with training (5×)

| | crops/s |
|---|---|
| training step, DINOv2 ViT-B/14 @378 + head, FP16, batch 8 / 12 | 30.0 / 32.3 (4.5 / 5.6 GB; batch 16 doesn't fit in 8 GB) |
| loader, 8 workers, 32 crops per decoded clip | 162 |

Three fixes made the loader fast (it started at 31 crops/s):
1. Labels are loaded into memory once per worker. NumPy decompresses a whole npz array on every access.
2. FFmpeg decodes with one thread per worker.
3. Decoding stops at the last frame needed. The MP4s have one keyframe, so every frame costs decoding from the start.

A batch drawn from one clip is correlated: real training should mix clips with a shuffle buffer.

At 30 crops/s, one pass over all of BEDLAM v1 (about 2.5 M body-frames, estimated from these two
scenes) is about a day on the 2070.

## 3. Overfit 200 crops: the pipeline learns, not yet to zero

Student: ViT-B backbone + single-pass head (6 layers) → 75 points × (3D hip-relative + 2D crop).

| run | result on the 200 training crops |
|---|---|
| DINOv3 ViT-B/16, random init | stalls: loss 0.55 → 0.40, 279 mm |
| DINOv2 ViT-B/14 pretrained, backbone at the head's lr (1e-4) | stalls at loss ~0.4, 376 mm |
| **DINOv2 pretrained, backbone lr ×0.1, head with final LayerNorm** | **1,000 steps: 81 mm, 12 px; 2,500 steps (11 min): 50 mm, 8.8 px**, still falling |

What it took, each found by testing:
- **Pretrained weights.** A random-init ViT-B wouldn't fit even 16 crops at any learning rate
  (LayerScale 1e-5 at init; setting it to 1 didn't help either). DINOv2 is Apache 2.0 and
  downloads through `torch.hub`. DINOv3's weights need your licence form.
- **A final LayerNorm in the head, and position embeddings on the image tokens.** On frozen
  features a mean-pool MLP fit 16 crops to 0.005. My head without them reached only 0.11; with
  them, 0.045.
- **Backbone at a tenth of the head's learning rate.** At the same rate it lost its pretrained
  features. FP16 is fine: no skipped scaler steps.
- ResNet-18 memorised the same 16 crops to 0.02, which shows data, labels and loss are sound.

## What's next (needs your go-ahead)

- **A real but short training run:** all downloaded scenes, held-out scenes for validation,
  augmentation, shuffle buffer. Measure the validation error after a few hours before committing
  to a day.
- **Backbone:** DINOv2 ViT-B/14 at 378 px is 729 tokens. That's slower than the DINOv3 ViT-B/16
  @384 timed in PR #6 (576 tokens, 4.5 ms), so it should be re-timed in TensorRT. DINOv3 weights
  need your licence acceptance.
- **Still open:** hip definition offsets (SMPL-X vs. BlazePose); the teacher-label sources (SAM 3D
  Body, offline solver) for our own clips.
