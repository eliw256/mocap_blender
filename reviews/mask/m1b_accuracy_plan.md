# M1b plan: overlay accuracy before speed

Eli (Dec 23), after the M1 side-by-side:
- the avatar jumps;
- it feels a lot closer to the camera than he is;
- in his phone clip it floats back in when he re-enters;
- "there should not be any artifacts of the original person".

Accuracy comes before speed; timings are still reported. Stacked on PR #23 (M1): it changes M1's mask and plate code.

## Causes (measured on eli_phone_test, aist_WA_adv, phone, dance)

**1. Jumps.**
- **The render pipeline, not placement.** Placement's solved hips land within 0.9–1.2% of body height of the
  person's 2D hips. The rendered avatar's hips are 0.03–0.30 body heights off (p90 0.15–0.80), and that offset
  changes by up to 117 px in one frame (Eli's clip: 24 frames over 40 px).
  - The Blender retarget treats the take as a world-space performance: it Gaussian-blurs the root over the whole
    take (non-causal) and re-grounds the hips on the avatar's own floor.
  - The overlay camera uses one pitch, while the root was built with a pitch that drifts by 6–16° during a clip.
  - The M1 inputs levelled the joints with the solver take's pitch instead of placement's.
- **Depth along the camera ray jitters:** median 1–4 cm per frame; more than 20 cm in a frame 23 times on
  aist_WA_adv and 9 times on Eli's clip. It isn't body-scale noise: locking the scale made it worse (23 → 104).
- **The demo videos ran at 10 fps** (every 3rd frame rendered).

**2. Looks closer than the person.**
- The chibi is scaled to match the person's leg length; with its big head and body that makes it 1.00–1.37× the
  person's height and 1.15–1.98× their area (IoU 0.34–0.56). Bigger reads as nearer.
- The re-grounding also puts its hips 47–66 px lower than the person's.

**3. Floats back in on re-entry** (Eli's clip, 15.5–16.3 s).
- While he is out of frame the pose and root are held, so the avatar stays on screen.
- The first re-entry frames have a collapsed body scale (0.44–0.72× his own running reference). Those frames are
  placed 3.5–6.4 m away, and that is held through a 0.3 s tracking gap. SAM 3D Body says 1.3–1.5 m.
- The smoothed root then glides to the right spot (smoothing lag median 5–7 cm).

**4. Traces of the person after the erase.**
- **No tracking, no erase:** 35 frames of Eli's clip show him (a median 56% of the image) with tracking off, and
  the mask is tied to the tracked person.
- **The plate doesn't match the current exposure** (phone auto-exposure): |frame − plate| on clean background is a
  median 5.7, p90 15 grey levels. So the filled hole shows as a pale silhouette. A global gain only brings it to
  5.0; the change is local.
- **Shadows and the person's effect on the room** are not in any person mask. Clean background differs from the
  plate by a median 17 (dance) and 10 (excited) grey levels. The camera is static (phase correlation ≤ 0.5 px
  median).
- **Strips of the person** remain at the image border and at fast limbs.

## Fixes

1. **Overlay placement** (`mocap/mask/overlay.py`), camera-space and causal:
   - The avatar's hips sit on the solved hip ray every frame. Depth is smoothed along the ray only (One-Euro), so
     the 2D stays locked.
   - One constant pitch is used for both the joint levelling and the render camera.
   - The Blender render overrides the retarget's root and grounding with this placement (armature location per
     frame).
2. **Size:** compare leg-length scale with whole-height scale anchored at the body's vertical middle; keep
   whichever matches the person's silhouette better (IoU, height and area ratios). The height comes from the
   student's own 3D, measured per clip (no tuning to a person).
3. **Re-entry:** the avatar shows only when the person is tracked and the frame's limb scale is at least 0.75× the
   running reference (the ScaleGuard rule; history kept across gaps). Depth smoothing restarts on re-entry, so
   nothing glides in.
4. **Erase v2:**
   - **Local gain map:** the plate is matched to the current frame on a coarse grid (per channel, median ratio on
     clean pixels) before filling.
   - **Change detection attached to the person:** pixels that differ from the gained plate and connect to the
     person mask are erased too. That covers lag, edge strips, motion blur, shadows and held objects. The same
     pixels are kept out of the plate.
   - **No tracking:** every person YOLO sees is erased.
   - **Render every frame:** 30 fps renders and videos.

## Checks

- **Same clips, before vs after, on a private page.**
- **Overlay numbers:**
  - hip offset (body heights);
  - per-frame offset change;
  - IoU, height and area ratio vs the reference mask;
  - frames shown while untracked;
  - re-entry depth vs SAM 3D Body.
- **Erase numbers:**
  - the M1 leak sweep;
  - residue left after the erase (pixels different from the gained plate, near the person);
  - fill error on clean background.
- **Shared code:** EgoBody, AIST++ PA and the 30-clip pops are rerun only if a fix touches code they use (student,
  head, placement). The fixes above don't; the report states that, and why.
- **Timing of every new step** on the 2070.
