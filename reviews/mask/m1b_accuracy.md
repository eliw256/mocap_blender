# M1b results: overlay accuracy (jumps, size, re-entry, traces of the person)

Plan and measured causes: `reviews/mask/m1b_accuracy_plan.md`. Stacked on PR #23 (M1). The before/after videos
(Eli's phone clip, aist_WA_adv, phone, dance) are on a private page; no footage in git.

## The avatar on the footage

Errors are distances in the image as a fraction of the person's ankle-to-head length (median; worst p90 of the
three points).

| clip | before: hips / head / feet (worst p90) | after |
|---|---|---|
| Eli's phone clip | 0.146 / 0.110 / 0.175 (0.31) | **0.008 / 0.035 / 0.081 (0.20)** |
| aist_WA_adv | 0.294 / 0.262 / 0.405 (0.82) | **0.044 / 0.018 / 0.019 (0.08)** |
| phone | 0.025 / 0.326 / 0.093 (0.46) | **0.011 / 0.053 / 0.045 (0.08)** |
| dance | 0.094 / 0.146 / 0.132 (0.47) | **0.029 / 0.023 / 0.017 (0.05)** |

- **Jumps:** frames where the avatar's hips move more than 40 px while the person's move less than 20 fell from
  4 / 3 / 7 / 0 to 1 / 0 / 0 / 0. The demo videos are now 30 fps (they were 10).
- **Size:** the chibi is scaled to the person's ankle-to-head body length (pose-invariant, measured from the
  student per clip) and centred on the middle of the body. It was scaled to leg length, which with its big head
  made it 1.00–1.37× the person's height.
- **Re-entry, Eli's clip:**
  - The avatar was on screen while he was out of frame (135 frames); now it is hidden then (0 frames).
  - 8 re-entry frames with a collapsed body (placed 3.5–6.4 m away; SAM 3D Body says ~1.4 m) are hidden.
  - One frame where the student's 2D leapt 700 px holds the previous frame.
  - Depth smoothing restarts on re-entry, so nothing glides in.

**How:** `mocap/mask/overlay.py` places the avatar in camera space.
- The hips sit on the solved hip ray every frame, and only depth along that ray is smoothed (causal One-Euro).
- One constant pitch levels both the joints and the render camera.
- `tools/overlay_render.py` moves the armature each frame so the body's middle (or the hips, when the feet are
  out of frame) lands on the person's. This replaces the retarget's whole-take root blur and re-grounding, which
  suit a VR world but not footage.

## Traces of the person (erase v2)

| leak: share of frames < 1% of the person still visible | M1 (same lag 2, 10 px) | M1 best (15 px + motion) | **M1b** (10 px + change blobs) |
|---|---|---|---|
| 30 clips (3,692 frames) | 0.62–0.69 | 0.91–0.93 | **0.913** |
| Eli's phone clip (208) | 0.43–0.48 | 0.76 | **0.894** |
| Eli's phone clip, lag 0 | 0.88 | – | **0.899** (p90 leak 0.98%) |

The Eli rows are upper bounds: the SAM reference sometimes takes in wall beside him.

**What changed:**
- **Erase when nobody is tracked:** 35 frames of Eli's clip show him (a median 56% of the image) with tracking
  off. Every person YOLO sees is now erased there.
- **Local gain map:** the plate is matched to the current frame on an 18×32 grid, fitted twice so a blurred limb
  no mask caught can't tint it.
  - Background error on Eli's clip: 5.0 → 1.9 grey levels (no more pale silhouette).
  - Excited: 9.6 → 7.6. Static AIST clips: unchanged at ~0.5.
- **Change blobs:** pixels that differ from the gained plate and touch the person mask (within 20 px) are erased
  too, and kept out of the plate. This catches lagging limbs, motion blur, held objects and edge strips. A blob
  bigger than 3× the person is ignored, as an exposure blow-out.
- **Border snap:** an erase region within 48 px of an image edge is extended to the edge.

**Still visible:**
- **Eli's clip:** a faint trace near the left edge in one fast-arm frame (24.1 s).
- **Dance:** a few strands of fast hair, and her shadow on the ground beside her feet. She never leaves that spot,
  so the plate has never seen that floor without the shadow and takes it as background. Removing it needs the
  empty-room fallback or a shadow model. The dance clip's background error stays 15.8 grey levels, gain or not.
- **Lag 2 still misses on some AIST dancers** (0.59–0.89 on 10 clips): fast limbs move past both the mask and
  the plate.

## Timing (accuracy first; for the speed round)

| step | time |
|---|---|
| overlay placement | 1.6 ms / frame |
| erase v2 (CPU numpy, offline) | ~320 ms / frame, of which the two-pass gain map ~175 ms |

Nothing here is on the GPU yet. The gain map is 576 medians a frame and moves to the GPU easily.

## Shared code

- Untouched: the student, its temporal head, placement and the live server. EgoBody (arm A), AIST++ PA (58.85) and
  the 30-clip pops (3.877) depend only on those, so they can't move. They weren't rerun.
- `mocap/mask/overlay.py` is new and only the overlay render uses it.

## Reproduce

- `tools/overlay_m1b.py place`
- `blender -b skip4D_Chibi_Live.blend --python tools/overlay_render.py -- TAKE OVERLAY OUT REPO 1 chain mid`
- `tools/mask_m1.py yall`
- `ERASE_THR=10 LAG=0|2 tools/mask_m1.py fill2`

## Jitter (Eli's follow-up: "Why is it a lot more jittery now?")

**Cause, measured.** Camera-space placement follows each frame's 2D noise, which the old whole-take root blur had
hidden. The avatar's hips and head shook 2–4× more than in the M1 render, about as much as the student's own 2D.
Hand jitter was the same as before, so the joint rotations were not the new part.

**Fix:** a causal One-Euro filter (past frames only) on the armature's per-frame position in
`tools/overlay_render.py`: 1.5 Hz minimum cutoff, beta 0.7. It restarts when the avatar reappears, so nothing
glides in.

| clip | jitter: M1 / unfiltered / filtered | off the person: M1 / unfiltered / filtered | best-aligned shift on fast moves (unfiltered → filtered) |
|---|---|---|---|
| Eli's phone clip | 0.18 / 0.56 / **0.19** | 12.9 / 2.2 / **2.6%** | 0 → 1 frame |
| aist_WA_adv | 0.42 / 0.75 / **0.37** | 27.7 / 3.2 / **3.1%** | 1 → 1 |
| phone | 0.17 / 0.50 / **0.17** | 25.1 / 2.9 / **3.3%** | 0 → 0 |
| dance | 0.20 / 0.41 / **0.18** | 11.2 / 2.6 / **2.7%** | 3 → 3 |

- **Jitter:** the median frame-to-frame acceleration of the avatar's hips and head, % of body length.
- **Stronger settings** (1.0 / 0.5, 0.6 / 0.3) barely lower jitter further (0.16–0.38) and add more error on the
  fastest 10% of frames.
- **Erase numbers are unchanged:** Eli's clip at lag 0 is 0.899 under 1%.
