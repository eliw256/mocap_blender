# One network instead of tracker + solver? HMR-class model on TensorRT, RTX 2070

2026-12-16 · RTX 2070 SUPER (8 GB) · torch 2.15 (CUDA 13.2) · TensorRT 11.5 · batch 1 ·
`tools/hmr_trt_timing.py` (results: `torch.json`, `export_512.json`, `sizes.json`, `head.json`, `loop_dance.json`)

The question: could one network replace today's tracker + solver at live rates? This measures an
off-the-shelf HMR-class model, SAM 3D Body (DINOv3 ViT-H/16+ backbone at 512x512, promptable
decoder, Meta's MHR body rig), with the backbone exported to TensorRT. It also times smaller
DINOv3 backbones and input sizes as distillation targets, and runs the whole thing inside a
capture loop on real frames.

## Off the shelf: too slow live, even with TensorRT

Per frame, dance.mp4 at 1280 px, body decoder only (75 frames after warm-up):

| stage | PyTorch FP32 | backbone in TensorRT FP16 |
|---|---|---|
| decode | 1.2 ms | 1.2 ms |
| crop + preprocess + upload | 11.7 ms | 8.7 ms |
| backbone (841 M params, 1024 tokens) | 530 ms | **55 ms** |
| decoder + rig + post (rig alone) | 102 ms (26 ms) | 108 ms (26 ms) |
| **whole frame** | **647 ms** | **173 ms (5.8 fps)** |
| 3D keypoints vs. PyTorch FP32 | | 1.4 mm mean, 2.2 mm p95 |

- **FP16 is safe.** The FP16 engine's features match FP32 at cosine 0.99995, and the 3D keypoints move 1.4 mm.
- **The backbone alone is 1.7 frames at 30 fps,** and the off-the-shelf decoder is worse still.
  It runs 6 layers of iterative keypoint updates in eager PyTorch and calls the MHR rig 6 times
  (25 ms). The rig needs FP32 (a sparse matmul has no half kernel).
- **With hands (`full`), it's much slower:** 863 ms per frame in PyTorch FP16. That's three backbone
  passes, the hand decoder, and 26 rig calls.
- **PyTorch FP16 autocast alone:** 227 ms per frame (backbone 101–114 ms).

## Distillation targets: the backbone is no longer the problem

TensorRT FP16 latency per crop. S, B and L use random weights, which doesn't change speed:

| backbone | params | 256 px (256 tokens) | 384 px (576) | 512 px (1024) |
|---|---|---|---|---|
| DINOv3 ViT-S/16 | 22 M | 1.3 ms | 1.9 ms | 3.7 ms |
| DINOv3 ViT-B/16 | 86 M | 2.8 ms | 4.5 ms | 8.1 ms |
| DINOv3 ViT-L/16 | 303 M | 6.9 ms | 12.4 ms | 23.3 ms |
| DINOv3 ViT-H/16+ (SAM 3D Body, trained) | 841 M | 16.4 ms | 29.2 ms | 54.6 ms |

TensorRT is 2–8× faster than PyTorch FP16 here, and the most for small models, where PyTorch is
mostly launch overhead (ViT-S stays at about 10 ms in PyTorch at any size).

## A single-pass head (HMR 2.0 design: one query cross-attending to the image tokens)

TensorRT FP16, random weights: 2 layers 0.3–0.4 ms; 6 layers 0.8–1.1 ms, with ViT-B or ViT-L
tokens at 256 or 384 px (`head.json`). FP16 vs. FP32 output cosine is 0.999995 or better.

## End-to-end budget for a distilled one-net pipeline, measured parts

| step | measured | source |
|---|---|---|
| capture + decode | 1–5 ms | this loop; live profile 4.7 ms |
| crop + resize + normalize + upload | 9 ms (CPU, off-the-shelf code) | this loop |
| backbone, ViT-B/16 @ 384 TRT FP16 | 4.5 ms | sizes |
| head: single-pass HMR 2.0-style, 6 layers, TRT FP16 | 1.1 ms (2 layers: 0.4 ms) | head |
| MHR rig, one call | ~4 ms (25 ms / 6 calls) | this loop |
| Blender pose step (live link, causal retarget) | 25–29 ms | live link; stream harness |
| **sum** | **~45–55 ms** | |

Against today's live path, which runs trackers plus solver: 89 ms p50 / 153 ms p95 capture to
solved at 10 fps, and only 16 fps when fed 30 fps.

## What this says

- **Off-the-shelf SAM 3D Body can't run live on the 2070.** It's 173 ms per frame with its
  backbone in TensorRT, and the decoder and rig are now the bigger half.
- **A distilled student fits the budget with room to spare.** A ViT-B or ViT-L backbone at
  256–384 px costs 3–12 ms, and a single-pass head about 1 ms (against the off-the-shelf
  iterative decoder's ~80 ms). The rest of the loop (decode, crop, one rig call, Blender) is
  about 40–45 ms. At 30 fps that's about 50 ms capture to pose, so one frame of lookahead
  (33 ms) would still fit under 100 ms.
- **Unmeasured:**
  - how close a student gets to the teacher's accuracy, which needs training data and training;
  - whether the Blender pose step can drop once the net outputs bone rotations directly.
