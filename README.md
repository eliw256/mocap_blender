# Video → VRChat avatar mocap for Blender

Turn any video of a person into a Blender animation on a VRChat avatar: body, fingers,
facial expressions, blinks, eye gaze, lip sync, and movement through the room.

```
video.mp4 ──► 1 TRACK ──► .track.npz ──► 2 SOLVE ──► .take.npz ──► 3 RETARGET (Blender) ──► out/*.blend
             neural nets              cleanup, inference,        any avatar, via a
             on every frame           smoothing, world motion     profile .json
```

## Setup (macOS or Linux)

```bash
./setup.sh            # tracking environment + MediaPipe models
./setup.sh --sam3d    # also SAM 3D Body (needs approved Hugging Face access + `hf auth login`)
.venv/bin/python -m mocap.devices    # shows which hardware each piece will use
```

Needs `uv`, `ffmpeg`, `git`, `curl` and Blender. The tool picks the fastest working
hardware for each step:

| step | macOS (Apple Silicon) | Linux + NVIDIA | Linux, no GPU |
|---|---|---|---|
| video decode | VideoToolbox | NVDEC (`cuda`) | software |
| MediaPipe | Metal GPU | CPU (GPU opt-in: `MOCAP_MP_GPU=1`) | CPU |
| RTMW3D | CoreML | CUDA (`onnxruntime-gpu`) | CPU |
| SAM 3D Body | MPS (+ CPU for the body rig) | CUDA, optional `--fp16` | CPU (slow) |
| Blender | `/Applications/Blender.app` | `blender` on PATH, `/snap`, `/usr/bin` | same |

Every choice can be overridden with an environment variable: `MOCAP_DECODE`,
`MOCAP_MP_GPU`, `MOCAP_ONNX`, `BLENDER` (see `mocap/devices.py`). MediaPipe's GPU path
runs a one-frame self-test and falls back to the CPU if it fails.

Expected on an RTX 2070 (estimated, not yet measured): SAM 3D Body about 0.3–0.6 s/frame
instead of ~2 s on an M2, so a 16 s clip takes about 5–7 minutes instead of ~20. Add
`--fp16` for half precision on the tensor cores, and `--sam3d-full` for the detailed
hand pass.

## Quick start

```bash
cd mocap_blender
.venv/bin/python -m mocap run stock_videos/dance.mp4 --profile profiles/skip4d_chibi.json --preview
```

You get `out/dance.blend`, a **copy** of the avatar file with the animation on it (your
original .blend is never modified), plus `renders/dance_body.mp4` if you pass `--preview`.
For a three-panel review (source | body | face close-up):

```bash
./review.sh dance
```

### A different avatar

```bash
.venv/bin/python -m mocap profile path/to/Other.blend          # writes profiles/Other.json
.venv/bin/python -m mocap run my_clip.mp4 --blend path/to/Other.blend --profile profiles/Other.json
```

Open the JSON and check it. It's short and readable (see *Profiles* below). Leaving out
`--profile` auto-detects one on the fly.

### Inside Blender

Edit → Preferences → Add-ons → Install from Disk → `blender/vrc_mocap.py`. A **Mocap** tab
appears in the 3D View sidebar (N panel) with these buttons:
- **Track Video**: runs stages 1–2 using this folder's `.venv`.
- **Auto-detect Profile**
- **Apply Take**

### Clothes from the video (cloth layer)

```bash
.venv/bin/python -m mocap.garment takes/clip.track.npz        # -> takes/clip.garment.json
blender -b avatar.blend --python blender/mocap_cloth.py -- bake \
    --garment takes/clip.garment.json --take takes/clip.take.npz \
    --profile profiles/skip4d_chibi.json --save out/clip_cloth.blend
```

`mocap.garment` reads what the person wears: MediaPipe's multiclass segmenter labels
clothes and skin, and walking the tracked skeleton through that labelling gives sleeve
length, leg length, skirt vs. pants and two colours. On 30 hand-labelled clips
(`--eval reviews/garment/labels.json`) it gets the top 29/30 and the bottom 25/29 right.
It misses wide-leg trousers and crouched jeans, which it calls skirts.

`blender/mocap_cloth.py` cuts the garments from the avatar's own skin (no garment
assets), builds a skirt as a tube around the hips, and runs a small position-based
cloth solver against the skinned pose: loose parts swing, and tight parts stay put.
Live, set **Clothes** in the Mocap panel before **Start Live**. The cloth adds
7 ms per frame for a shirt and trousers and 11 ms for a top and skirt (RTX 2070 box, 10 fps).

### Speed (M2, 16 GB)

| stage | time |
|---|---|
| track | 20–40 fps of video (a 16 s clip takes ~15–25 s) |
| solve | ~1–2 s |
| retarget + keyframes | well under a second |
| preview render | ~40 ms/frame (Workbench) |

---

## Design decisions (and why)

### 1. Three stages with files in between
Tracking is the only slow step. Solving and retargeting take seconds. With the
intermediate results saved, you can re-tune smoothing, edit a profile, or move the same
performance onto five different avatars without re-running a single neural network. The
take file describes the *human*, not any avatar, so it's reusable.

### 2. MediaPipe, and which models
- **PoseLandmarker (heavy)**: 33 body joints, in pixels *and* in metric 3D.
- **FaceLandmarker**: 478 face points plus **52 ARKit blendshapes**. The avatar has exactly
  those ARKit shape keys, so face capture maps one-to-one.
- **HolisticLandmarker** for hands, with a per-hand **HandLandmarker** as fallback.

Why not a research model like WHAM or GVHMR? They're excellent but need CUDA and the
license-gated SMPL body model. MediaPipe runs natively on Apple Silicon, needs no account,
and covers face and fingers too, which those models don't.

### 3. Crops, and a second opinion for hands
In a full-body shot the face is ~40 px tall. The body skeleton already says where the head
and wrists are, so the face model gets an enlarged crop around the head. For hands, the
standalone hand model's palm detector missed most blurry, side-on dancing hands (~20%). The
Holistic model finds hands *from the skeleton* instead, which tripled coverage on some
clips. MediaPipe's own "Left/Right" hand label assumes a mirrored selfie camera, so it's
ignored: each hand is assigned to whichever body wrist it's closest to.

### 4. Speed: GPU, hardware decode, parallel chunks
- The **Metal GPU delegate** took pose inference from 62 ms to 11 ms per frame. It only
  accepts RGBA, so ffmpeg outputs RGBA directly.
- **ffmpeg + VideoToolbox** decodes and downscales in one step, so a 4K clip never exists
  as 4K arrays in Python.
- Two **worker processes** each track half the video: one decodes and crops while the other
  uses the GPU. More workers just queue for the same GPU (measured).
- Blender keyframes are written in bulk with `foreach_set`, about 100× faster than
  `keyframe_insert` per bone per frame.

### 5. Inferring what the camera can't see
Each joint gets a confidence: *(inside the frame?) × (model says visible?)*. Each limb
segment blends the tracked direction with a **relaxed prior**: arms hang under gravity with
a soft elbow, shins hang from the knee, feet point forward. The weight is smoothed over time
so limbs ease in and out of view. That single rule produces:

| clip | what's visible | result |
|---|---|---|
| expressions | head and shoulders | arms rest at the sides; fists lift when they enter frame |
| excited | mid-thigh up | legs standing; arms and phone gestures tracked |
| phone | seated, feet cut off | thighs tracked forward, shins hang down → the avatar sits |
| dance, winner | full body | everything tracked |

Fingers fall back to the body model's rough hand orientation and ease into a relaxed curl
during long gaps. The head falls back to an ear/nose estimate when hair hides the face. If
the face stays hidden for a while, **natural blinks are synthesized** (every 2.5–5.5 s) so
the avatar never stares.

Chains are rebuilt with **constant bone lengths** (MediaPipe's limb lengths wobble from
frame to frame; real bones don't).

### 6. Zero-phase smoothing, because we're offline
Real-time filters (One-Euro, Kalman) can only look backwards, so smoothing always adds lag.
We have the whole clip, so every filter runs forward *and* backward: jitter is gone and
nothing arrives late. Spikes are deleted first (a Hampel filter replaces any sample far from
its neighbours' median), then a Gaussian smooths. A Gaussian never overshoots, so a sharp
stop doesn't bounce. Each channel gets its own cutoff:
- blinks: 12 Hz (they last ~120 ms)
- face: 8 Hz
- body: 6–8 Hz
- camera depth: 1 Hz (noisiest)

Quaternions are kept on one hemisphere before filtering. Otherwise a limb can spin 360°
the long way round, the classic mocap "flip".

### 7. Retargeting by direction, not position
Copying a human's joint positions onto a chibi would tear it apart. Instead each bone is
**rotated so it points the way the human's bone points**:
- Torso, hands and feet get full orientation frames built from landmarks. The *same*
  builder runs on the avatar's rest pose, so the two frames are comparable.
- Limbs aim at the next joint, plus a **hinge twist**: the upper arm/thigh rotates about its
  own axis so the elbow/knee bends in the measured plane. Without this, elbows bend
  sideways.
- 50% of wrist twist is shared with the forearm to avoid "candy-wrapper" wrists.

Each bone's world rotation is converted to Blender's local pose with
`R_rest⁻¹ · (Q_parent⁻¹ · Q_bone) · R_rest`. That formula doesn't care about bone roll
conventions, which is what makes arbitrary VRChat rigs work.

### 8. Moving through the world
A pinhole camera makes something of real length *L* at depth *Z* appear *f·L/Z* pixels
long. MediaPipe provides both metric and pixel lengths, so several body segments vote on
the depth, weighted by how face-on each one is. Camera pans and zooms are measured from
background optical flow (with the person masked out) and subtracted. The trajectory is then
**scaled by avatar leg length ÷ human leg length** (0.58 for this chibi), so a short avatar
takes short steps. The 0.58 comes from the measured legs: 0.44 m on the chibi vs. the
dancer's ~0.8 m. Finally:
- **Grounding** keeps the lowest foot on the floor every frame.
- **Jump detection** compares the camera-measured hip height with the skeleton's hip-over-foot
  height. When the floor estimate rises, both feet have left the ground.
- **Foot locking**: during each detected contact the ankle is pinned and the leg is solved
  with analytic two-bone IK, so feet don't skate.

### 9. Lip sync: see first, hear second
- **Visual**: ARKit mouth shapes → VRChat visemes (jawOpen → aa, funnel → oh,
  pucker → ou, wide lips → E/ih, pressed → PP…). This works on silent video, and all five
  stock clips turned out to have silent audio tracks.
- **Audio** (when there is speech): classical phonetics, no ML. Vowels come from formants
  F1/F2 (LPC), normalized per speaker so high and low voices map the same way; s/sh/f come
  from noise bands.
- **Fusion**: a sliding correlation between voice loudness and on-screen mouth opening
  decides how much to trust the audio. Background music doesn't correlate with the mouth,
  so it gets ignored (tested: mismatched speech was used on only 5% of frames).
- A pout with a closed jaw is treated as an expression, not an "ou".

### 10. Swapping avatars: profiles
`python -m mocap profile X.blend` detects the rig **by structure first, names second**.
Names vary wildly across rigs (`Hips`, `hips`, `J_Bip_C_Hips`, `mixamorig:Hips`, `pelvis`),
but every humanoid has the same shape: a root with two chains going down and one going up,
a branch bone with a neck and two arms, hands with five fingers. It also detects:
- ARKit shapes, `vrc.v_*` visemes, and common blink/expression names (including MMD
  Japanese names)
- eye bones
- separate accessory armatures

A profile is plain JSON. Shape keys map to **formulas** over the tracked channels:

```json
"browDownLeft": "clamp(browDownLeft * 2.2)",
"Blush": "smooth(max(mouthSmileLeft, mouthSmileRight) * max(eyeSquintLeft, eyeSquintRight), 0.25, 0.6) * 0.6",
"vrc.v_aa": "v_aa"
```

Formulas are parsed with a whitelist (arithmetic, `max`, `min`, `clamp`, `smooth`), so a
profile can't run arbitrary code. Other knobs:
- `gaze` angles
- `neck_share`, `shoulder_share`, `forearm_twist_share`
- `lipsync.mode`: `visemes` or `arkit`
- `foot_lock`, `root_motion`
- `attach`: pins separate accessory armatures to bones

I chose the programmatic route over handing the setup to an agent because it's
deterministic, instant and free. When a rig is unusual, any agent (or you) can edit the
JSON. The notes in `profiles/skip4d_chibi.json` show what's worth tuning.

### 11. This model specifically (skip4D Chibi Base v1.2.1)
- **Unmerged parts.** The file is the *un-optimized* base: ears, hair, cheek fluff and tail
  each live on their own armature. On their own they'd stay frozen in place. The profile's
  `attach` adds a Child Of constraint to `head`/`hips` with the inverse set at rest, the
  same parenting the base's own Optimize tool does.
- **Visemes own speech.** The ARKit mouth shapes are subtle on this model (funnel moves
  0.009 vs. 0.027–0.036 for visemes), so speech goes through `vrc.v_*`. `jawOpen` is left
  to the visemes so the jaw doesn't open twice.
- **Gaze uses the artist's `eyeLook*` shape keys.** The eye bones pivot about 20 cm behind
  the eye, so even small rotations pushed the pupils off the eyeball (see section 12).
- **Brow gain.** MediaPipe under-reports frowning, so `browDown` gets ×2.2.
- **Stylized expressions.** Blush, BIG SMILE, Angry and Sad are layered on lightly from
  formulas.

### 12. Version 2: from "choppy and twisty" to natural (measured, then fixed)
The first version *looked* fine in still frames but played back badly. Instead of guessing,
I measured: `blender -b out/X.blend --python blender/vrc_mocap.py -- report` prints each
bone's biggest turn per frame. A real limb rarely turns more than ~20° in one frame at
30 fps; values near 180° are flips. On dance.mp4, 1,593 bone-frames went over 20° and
many hit 180°. Every cause, and its fix:

| symptom | cause found in the data | fix |
|---|---|---|
| body/hips flip | MediaPipe re-guesses front vs back every frame; it swapped the dancer's left/right shoulders every few frames while she faced the camera | **Whole-clip Viterbi** over 4 readings per frame (as-is / L-R swap / depth mirror / both). The face tracker knows which eye is which, and the head can't face 180° from the chest. Greedy frame-by-frame choice got stuck on the wrong reading. |
| limbs snap | a limb pointing at the camera is ambiguous (wrist in front of or behind elbow?); MediaPipe's 3D even contradicted its own 2D | **Weak-perspective lifting**: limb direction from the accurate 2D points, depth from bone length (`√(L²−l²)`), only the front/behind sign from 3D, made consistent by a per-limb Viterbi |
| sudden collapses | 2–3 frames where the whole 3D skeleton caved in (shoulders 29 → 9 cm) | **Bone-length check**: bones don't change length, so frames that disagree are discarded and bridged |
| side-on jitter | turning sideways shrinks the hip/shoulder/ear lines to a few cm, so their direction is noise | direction weighted by line length, filled from neighbouring frames |
| wrist spins | mirror-image hands from the hand model (thumb on the pinky side, fingers bending backward) | reject anatomically impossible hands; check against the arm's own estimate |
| out-of-view hands spin | the relaxed fallback had no defined sideways axis | fallback = "palm toward the thigh, thumb forward" |
| arms snap when crossing the body | each frame's swing was computed fresh from the T-pose; near 180° the shortest swing is ambiguous | **temporal retargeting**: upper arms and thighs start from their own pose last frame; twist corrections rate-limited to 20°/frame |
| prior blending glitches | averaging "arm up" (tracked) with "arm down" (prior) gives ~zero, a random direction | spherical blending (rotate from one toward the other) |
| broken wrists and fingers | my own joint-limit code read a 277° quaternion (= −83°) as over the limit and "clamped" it into a half-turn | normalize to the short way round; **soft** (tanh) limits so joints decelerate into them |
| head pops | isolated single-frame face detections yanked the head | blend weight = detection *density* over ~0.6 s; less-certain stretches are smoothed harder |
| eyes leave the eye | 22° rotation about a pivot ~20 cm behind the eye, plus blinks read as "looking down" | gaze via the model's bounded `eyeLook*` shapes; blink frames bridged; spikes removed; soft limit |

The general lessons:
- **Judge each frame using the whole clip, not just its neighbours.**
- **Trust 2D over a single-image 3D guess.**
- **Use anatomy as evidence.**
- **The less certain an estimate, the less it should be allowed to move.**
- **Measure before and after every change.**

Frames over 20°/frame, before → after:

| clip | before | after |
|---|---|---|
| dance | 1,593 | 165 |
| excited | 920 | 74 |
| winner | 421 | 79 |
| phone | 539 | 4 |
| expressions | 144 | 12 |

Most of what remains on dance is real: whip-fast arm swings with motion blur. Every new
knob is in the profile: `smoothing` (Hz per bone group), `limits` (degrees), and `gaze`.

### 13. Version 3: a second AI model, and matching what the video shows
Feedback on v2 listed concrete mismatches. Each was traced in the data before fixing:

| reported | what the data showed | fix |
|---|---|---|
| arms lost at the end of winner | MediaPipe placed the raised wrists correctly but reported 16% visibility, so they were treated as unseen and dropped to "hanging" | **RTMW3D** (OpenMMLab, whole-body 133 keypoints with metric depth) runs alongside MediaPipe on CoreML (36 ms/frame); per-joint fusion keeps the more confident model's answer (75% here). Out-of-frame limbs now **hold their last seen pose** relative to the torso and ease to relaxed only after ~1.5 s |
| arms raised overhead went through the head | a chibi's head (21 cm) is wider than its shoulders (17 cm), so human arm directions pass straight through it | arms are steered around a head sphere measured from the mesh, ramping in smoothly |
| no jumping (excited, winner) | the jump detector needed visible feet; excited never shows them, yet the hips bounce 15–25 cm in the image | vertical hip motion from the camera (relative to a rolling 3 s baseline) is used when the feet are unseen; a dip **bends the knees with planted feet**, a rise lifts them off the floor |
| body gets lost in phone | inferred legs of a seated person wobble, so per-frame grounding made the avatar sink out of frame | when the feet aren't visible, hip height follows the legs only slowly (0.3 Hz) |
| head flips backwards in dance | 35 frames where the head's up axis pointed down | anatomical head limits relative to the chest (65° nod/tilt, 85° turn), soft |
| eyes blink separately | per-eye values differ mainly by noise | both eyes share one blink curve; asymmetry survives only when large and held (a real wink) |
| hands don't reach the face (phone at ear) | copying arm directions can't reach a chibi's oversized head; and in 3D the phone hand was placed 10 cm *behind* the head | **semantic face contacts**, judged in the image: 2D distance from the hand's points to eight face-mesh anchors (ears, mouth, nose, chin, eyes, forehead). The avatar's hand is then placed on the *same named spot* of its own head and the arm is solved with IK. Phone clip: left hand on `ear_l` in 361/363 frames. Strength 0.85 (`contact_strength`) |
| head flips back when the face is hidden | with hair over the face, only an ear/nose guess was left | the head's allowed range scales with confidence: 65° with a tracked face, 25° from the chest when guessing |
| torso doesn't lean into the crouch | limbs were rebuilt from 2D, the torso wasn't | the torso is lifted from 2D too: its image length vs. true length gives the forward lean |
| everything leans forward | MediaPipe's 3D is in camera axes; a camera aimed slightly down makes people lean 4–13° | **camera tilt** estimated from standing legs (or the spine) and removed |

Frames over 20°/frame after v3:

| clip | v3 |
|---|---|
| phone | 34 |
| expressions | 61 |
| winner | 235 |
| excited | 294 |
| dance | 474 |

All of these clips now track far more (hands, raised arms, contacts, crouches). The
remaining fast frames are mostly real motion: dance arm whips, excited's gestures.

What I learned building the contact IK (it took several attempts):
- Solving each frame from raw targets made elbows swing wildly. The targets are now
  planned in a first pass over the whole clip, smoothed, and solved in a second pass.
- The IK result is built as a full orientation (bone direction + hinge axis), never as
  "the shortest turn from the copied arm". Those two can be nearly opposite, where the
  shortest turn is ambiguous.
- Elbow direction comes from the person's own elbow, kept at its true size (a barely bent
  arm gives a tiny, noisy offset). Continuity with the previous frame acts as the prior.
- Contacts that map very close to a chibi's shoulder (under ~25% of arm length) have no
  stable arm solution, so they fade out there.
- Decide *whether* a hand touches the face in 2D, where the tracker is accurate; use 3D
  only as a loose sanity check.

Also fixed: the fingers were aimed from the take's raw hand orientation while the hand
bone had been adjusted (wrist limit, contact). Every adjustment showed up as fake finger
motion. Fingers now follow the final hand.

### 14. Version 4: SAM 3D Body as the body model
Meta's SAM 3D Body (2026) recovers a complete 3D body (the Momentum Human Rig: body,
feet and hands) from each frame, and is trained to infer parts that are hidden or cut
off by the frame. MediaPipe and RTMW mostly *see* joints; SAM 3D Body *infers a whole
body*. It is now the main body estimate. MediaPipe still drives the face, blinks and
gaze; RTMW still sharpens hands and 2D.

How it's wired:
- **Its own environment.** `.venv-sam3d` (Python 3.11) with Meta's official code in
  `third_party/sam-3d-body`. [mocap/sam3d_runner.py](mocap/sam3d_runner.py) runs as a
  separate process and writes `takes/<clip>.sam3d.npz`. The solver picks it up
  automatically when the file exists.
- **Apple Silicon without editing Meta's code.** The repo hard-codes NVIDIA's `cuda`; the
  runner redirects those calls to Apple's GPU (MPS) at import time. Meta's body rig
  computes in 64-bit floats, which Apple's GPU can't, so just that small step runs on
  the CPU and hands its results back.
- **Body-only mode by default:** 2.0 s/frame vs 6.6 s with the extra hand pass
  (`--full`), since fingers already come from MediaPipe/RTMW. A 16 s clip takes about
  18 minutes.
- **Camera-space output.** Its keypoints use the same axes as MediaPipe's 3D, and
  adding its camera translation reprojects exactly onto its 2D (verified to the pixel).
  So it also supplies hip depth for world motion.
- **In the solver:** it replaces MediaPipe's 3D guess. The flip Viterbi, bone-length
  check and depth-sign check stay as safety nets. 2D limb lifting is skipped (its limbs
  already match the image within a few px). Hidden limbs use its inferred pose instead
  of "hang under gravity". Its hands are a third source after MediaPipe and RTMW.

Frames over 20°/frame, v3 → v4 (SAM 3D Body):

| clip | v3 | v4 |
|---|---|---|
| dance | 474 | 184 |
| excited | 294 | 84 |
| winner | 235 | 131 |
| expressions | 61 | 44 |
| phone | 34 | 17 |

Also on winner: hand frames tracked went from 111/148 (left/right) to 175/191, and
face-mesh vs body head-turn agreement went from r = 0.90 to 0.99.

Visible differences:
- dance poses follow the video frame by frame (arm heights, leans, stance), and the head
  no longer tips back
- excited's crouch bends the knees with the hand at the face
- phone keeps a seated forward lean (camera-tilt removal now skips seated people)

Also added for this rig: when the person's wrists are clearly above their own head, the
avatar's paws go to the top of its head with elbows out, instead of crossing its face.

Running it on a new clip:
```bash
.venv/bin/python -m mocap track my.mp4            # MediaPipe + RTMW
.venv-sam3d/bin/python mocap/sam3d_runner.py my.mp4 takes/my.track.npz takes/my.sam3d.npz
.venv/bin/python -m mocap run my.mp4 --profile profiles/skip4d_chibi.json --preview
```
Weights are gated (SAM License): request access at
huggingface.co/facebook/sam-3d-body-dinov3, then `hf auth login`.

### 15. Version 5: fine-tuning against the video
| reported | cause found | fix |
|---|---|---|
| expressions: arms flip out before the hands appear | face "contacts" fired while both hands were below the frame (a tracker's false hand near the face), and the IK yanked the arm up | a hand can only touch the face if its wrist is actually visible |
| blinks too frequent and sporadic (excited), eyes too often small (winner) | the tracker's "eye closed" value rises with squinting, laughing and bright sun: excited read 63% closed with eyes open, giving 100 blinks/min and half-shut eyes 37% of the time | **event-based blinks**: a blink is a quick close-and-open standing out from the eye's resting level, redrawn as one clean lid motion; ≥ 0.8 s apart; rate capped at 30/min; the slow part drives the squint shapes instead of the lids; long squinting gaps get natural fill-in blinks. Now 11–29 blinks/min, half-closed ≤ 6% |
| dance: full body twists at the end | SAM 3D Body's hip direction was smooth, but the left/right flip fixer "corrected" frames 458–470 into a wrong reading | the flip fixer strongly trusts SAM 3D Body; MediaPipe's 2D sides are aligned with SAM 3D Body's own 2D |
| dance: one arm twists | upper arms rolled up to 156° about their own axis (real limit ~90°), from elbow-plane alignment with arms overhead | soft roll limits: upper arms ±80°, thighs ±50° (`limits` in the profile) |
| dance: arms snap too soon | the arms-overhead rule fired on arms raised out to the side (171 frames, only 19 truly overhead), and its time-smoothing ramped in before the motion | only when the hand is over the head; shorter smoothing windows for contact and overhead weights |
| excited: movement should be more exaggerated | short chibi legs scale bounces to ~54%, and nothing amplified the dance | `exaggerate` in the profile: `motion` amplifies each bone's deviation from its own slow average (0.35 = 35% bigger swings, poses don't drift); `vertical` boosts bounces/crouches/jumps (1.8). Excited's crouch now drops 16 cm on the avatar |

Turn `exaggerate.motion` to 0 for literal motion, or up to ~0.6 for a bouncier,
cartoonier performance.

### 16. Overnight tuning: a judge, a search, and Gemma as a second opinion
The solver's smoothing and blending knobs ([mocap/params.py](mocap/params.py)) can be tuned
unattended:

```bash
.venv/bin/python -m mocap.tune --hours 8          # resumable; re-run the same command after a crash
```

Each candidate solves all cached clips (no neural nets run), is retargeted in Blender, and
is scored by [mocap/judge.py](mocap/judge.py) in about 7 s for five clips. In the morning,
`reviews/tuning/<date>/report.md` lists the recommendation, what changed, per-clip numbers,
and `videos/<clip>_compare.mp4` (current solver | candidate). Nothing changes until you
adopt it:

```bash
MOCAP_PARAMS=reviews/tuning/<date>/best.json .venv/bin/python -m mocap run clip.mp4 --preview
```

- **The goal is appeal**, measured on the avatar as Blender evaluates it: pops (sudden
  changes in a bone's speed), jitter, feet sliding while planted, feet through the floor,
  hands sinking into the head. Validated by planting 9 glitches in a take: cost rose 15x
  and the worst-frame list found 8 of the 9.
- **Fidelity is a guardrail, not the goal.** Without one, the search learns that a mushy,
  over-smoothed avatar has no glitches. Each candidate may lose only a little against the
  current solver (limb directions vs. the raw 2D tracking, the share of tracked motion
  kept, face and finger curl vs. raw tracking) before a steep penalty. The motion-kept
  check was added after a test run pushed body smoothing to the edge of its range while
  the direction check didn't notice.
- **Only knobs the judge can see on both sides are searched** (`params.TUNABLE`). Face,
  gaze and head smoothing have no appeal metric or no fidelity check, so tuning them would
  just produce random values.
- **Gemma (local `gemma4:e4b`) is a second opinion, never the score.** Tested alone it
  couldn't tell real person/avatar pose pairs from shuffled ones (description-based
  separation +0.015; asked directly it rated a plainly wrong pairing 5/5). On 9-frame
  filmstrips with thinking on, it caught 5 of 9 planted glitches (all 3 facing flips) with
  3 false alarms in 9. So it only looks at the top candidates' worst moments next to the
  baseline at the same frames, and can only demote a candidate it flags clearly more
  often. Its notes are in the report.
- A candidate is recommended only if it beats the current solver by 2%+, improves at least
  all clips but one, and isn't demoted by Gemma.
- **Caveat:** five clips is a small set to tune on. Add more clips before trusting large
  changes: `python -m mocap take clip.mp4` (not `track`, which skips SAM 3D Body, so the
  tuner would optimise a different body path from the one real runs use). Every
  `takes/*.track.npz` is picked up automatically. The set now includes 10 clips from the
  [AIST Dance Video Database](https://aistdancedb.ongaaccel.jp/) (front camera, research
  use only; see `stock_videos/AIST_SOURCE.txt`), for 15 in all; a trial takes ~25 s.
- **SAM 3D Body and working size:** `mocap take --max-side N` now passes N on to the SAM 3D
  runner too. Before, a clip tracked at 1920 px got SAM boxes drawn at 1280 px scale, so SAM
  looked beside the dancer and the solver saw jumps everywhere (fixed; the runner and the
  solver both rescale if the sizes still differ).

### 17. Fixing what human marks found
On 2026-12-01 the user reviewed all 15 tuner comparison videos and marked 10 moments. Every
mark was on *both* sides (current solver and candidate), i.e. structural flaws that no
smoothing knob could reach. Each was traced to its stage and fixed, checked on all 15 clips:

| mark | cause | fix | worst arm step at mark (deg/frame) |
|---|---|---|---|
| aist_PO 151 "body twist" | a face detected on the *back* of a dancer walking away; its eye sides outvoted SAM 3D Body in `fix_pose_flips`, turning the body for 9 frames | ignore face eye sides when SAM says the nose is behind the ears (facing: 12 cm in front; away: 8-13 cm behind) | 80 to 8 |
| aist_JB 107, dance 155 "elbow twist / arms suddenly bend" | a straight arm swept past the ear *in the image* and read as a hand-to-face touch; the avatar's contact IK folded the elbow to 120 degrees | `solve_contacts`: no touch unless the elbow is bent past ~60 degrees (phone calls ~130) | 101 to 24, 61 to 18 |
| aist_JB 24/189, dance 196 "arm jolts" | head avoidance ramps over 5 cm, so a fast arm snapped around the chibi head in 1-2 frames | avoidance is now planned over the clip like contacts: recorded in pass 1, widened 0.15 s and smoothed (1.5 Hz) for pass 2 | 40/27/20 to 30/24/18 (softer, not gone) |
| expressions 20/53 "should not levitate" | see below | see below | floating 0.095 to 0 |

Pops: aist_PO 1.57 to 0.03, dance 0.75 to 0.06, aist_JB 2.48 to 0.49, excited 1.32 to 0.89,
aist_WA 5.85 to 5.09. Fidelity unchanged or better everywhere; jump heights identical.
Real contacts kept (phone call 358 frames, excited 226/154).

#### Floating without jumping
Marks on `expressions.mp4` ("should not levitate") showed a flaw the judge couldn't see. With
the legs out of frame, the camera-seen hip bob of someone talking (at most 2.2 cm) was
turned into the avatar's feet leaving the floor, made bigger by the profile's 1.8x vertical
exaggeration. Dips were already absorbed by bending the knees; rises had no such limit.

- **Solver** (`gate_small_rises` in `mocap/solve.py`): each rise of the camera-seen hips is
  judged as one event by its peak. With the legs unseen (SAM-inferred legs count as unseen),
  events peaking below 2.5 cm are dropped and events above 5 cm are kept *exactly*, so jumps
  keep their shape and height. Clips with visible legs are unchanged.
- **Checked on all 15 clips**: `expressions` floating 0.095 to 0 (hip bob 1.2 to 0.4 cm);
  jump heights unchanged: winner 25.5 cm, excited 10.3 to 10.5, dance 11.0, krump 20.3.
- **Judge**: new `levitate` cost (both feet off the floor while the legs are unseen and the
  take shows no jump; airborne or clear rises, plus 6 frames of take-off and landing, are
  excused). New guardrail `jump_height` (the hips' biggest rises) may lose at most 10%
  against the current solver, so the search can't cure floating by flattening jumps.

### 18. Your eye as ground truth: glitch marks
The judge and Gemma are proxies for what looks wrong to you. To measure how good the proxies
are, mark the moments that look wrong in the tuner's videos:

```bash
.venv/bin/python -m mocap.label          # then open http://localhost:8765
```

Pick a video (compare videos are current solver | candidate). Click the side that looks
wrong (or <kbd>A</kbd> left, <kbd>D</kbd> right, <kbd>S</kbd> both; <kbd>M</kbd> on single
videos), step with the arrow keys, and optionally note the body part. Press **Done** once
you've watched the whole video: only Done videos count, because that's what makes the
unmarked frames trustworthy as clean. Marks are saved to `reviews/labels/labels.json`.

```bash
.venv/bin/python -m mocap.label --report  # writes reviews/labels/report.md
```

The report re-runs the judge on each reviewed solve and shows where your marked moments
rank among its worst frames and how many its worst windows would have caught. It asks
Gemma about each mark plus as many clean frames, for a hit rate and a false-alarm rate on
your own judgement rather than on planted glitches. Gemma's answers are cached, so
re-running after adding marks only asks about the new frames. With enough marks this is
what to tune the judge's weights and thresholds against, and the source of examples to
show Gemma.

### 19. Toward live: the stream-replay harness
Live at 10 fps gives 100 ms per frame and only the past, while most of the offline
quality comes from seeing the whole clip (sections 5, 6, 8). Before changing the solver,
this measures what being live costs:

```bash
.venv/bin/python -m mocap.stream                        # all cached clips at 10 fps
.venv/bin/python -m mocap.stream dance --fps 10 15 30 --lag 0.3 --name lag03
.venv/bin/python -m mocap.stream --sam3d oracle         # as if SAM 3D Body kept up
```

Each cached track is resampled to the stream rate and pushed into a live solver one
frame at a time, timing every push. The frames the solver commits to make a take, scored
at the stream rate against **the offline take** (full rate, whole clip, SAM 3D Body):
plain errors (bone directions, root travel, head, face, fingers) and the overnight judge
on the avatar (1.00 = as good as offline). The offline solver run on the resampled clip
is scored too, so the report separates the cost of the frame rate from the cost of being
causal. Results go to `reviews/stream/<name>/report.md`. Tracking cost isn't included
(tracks are cached), and live visemes are visual only.

The reference live solver (`--solver window`) re-runs the offline solver on the last 3 s
at every frame and commits to the frame 0.5 s behind live. First run, 30 clips at 10 fps
on the RTX 2070 SUPER box:

| | judge vs. offline take | body error | head error | compute p95 |
|---|---|---|---|---|
| live, no SAM 3D Body (what can run today) | 15.1 (median 9.7) | 35° | 31° | 54 ms |
| offline at 10 fps, no SAM 3D Body | 14.2 (median 9.3) | 35° | 25° | |
| live, SAM 3D Body every frame (oracle) | 2.21 (median 2.0) | 4.5° | 20° | 56 ms |
| offline at 10 fps, SAM 3D Body | 1.89 (median 1.4) | 3.8° | 12° | |

What it said: losing SAM 3D Body was most of the gap. Chasing that gap found the
no-SAM solver path, not the trackers, was losing the quality (measured 2D fidelity:
MediaPipe's raw 3D 16 deg, after the solver 15 deg, SAM 3D Body 8 deg). Three fixes (the first two only on the no-SAM path):

- `lift_from_2d` now also rebuilds the end segments (hand points, thumbs, heels, toes)
  from 2D. MediaPipe's 3D was 19-51 deg off there. Fidelity 15.2 -> 6.2 deg.
- A "face" found on the back of the head (AIST back views) no longer turns the whole
  body around: without SAM, MediaPipe's and RTMW3D's own depths say which way the head
  faces. aist2_PO_sFM_c05 had every frame left/right swapped.
- RTMW hand fills whose fingertips reach 3+ palm lengths are rejected (depth noise
  around a tiny palm; seen live with fingertips 8 palms out). This one is on the SAM
  path too: the offline takes had 152 such hand-frames, now 0.

Live without SAM 3D Body, judge vs. offline take (30 clips, 10 fps): **15.1 -> 2.68** at
0.5 s lag (median 2.03; offline at 10 fps: 2.39). With a 100 ms total delay target the
solver can't wait at all: at zero lag (`--solver causal`, `--lag 0`) it is **4.41**,
mostly foot slide. Smoothing or spike-gating the zero-lag output made it worse (any
smoothing trails the tracking, which the fidelity terms see).

The judge retargets in Blender, and the retarget looks at the whole take (foot lock pins
each plant at its mean, ground and root are smoothed over the clip, the hand-to-face plan
too). `apply --causal-window 3` retargets each frame from only the 3 s before it, and the
harness now uses it for live takes (`--causal-retarget 0` for the old behaviour). It did
not flatter live after all: with it the zero-lag judge cost is **3.33** (median 2.15)
instead of 4.40, because live root travel drifts (it is built from per-frame steps) and
one floor and root path fitted to the whole drifting take put the feet in the wrong
place; windows adapt to the drift (planted foot-frames 5.7% -> 8.2%, offline 11.7%;
slide while planted 67 -> 48 cm/s, offline 26).

Two skeleton scores (before Blender, so the retarget's look-ahead can't flatter them),
against the offline solve of the same frames; the offline self-check reads exactly 1.00
and 0 deg:

- **sk_cost**: how clean the motion is, as a ratio to offline: pops (angle jumps over
  a 6 deg dead zone across the 18 limb segments) + 0.5 x jitter (wrists, ankles, nose) +
  judge.py's fidelity penalties. judge.py's formula on the skeleton.
- **dev**: how far the pose shape drifts from offline: the mean 3D angle between live and
  offline directions over the 18 segments, per frame (mean and p95). Delay doesn't count
  (frames are matched by capture time); a skipped frame does (it shows the last pose).

Pops' frame-to-frame step is per frame, not per second, so raw pops can't be compared
across frame rates: on the same motion, 6.8% of segment-frames cross the dead zone at
30 fps, 16.9% at 10 fps. Compare each rate with offline at the same rate.

Windows that were counted in frames (spike filters in the solver and the retarget, the
foot lock's 3-frame minimum plant and 5-frame ramp) are now durations: the frame count
they had at 30 fps (`filters.frames()`), and the two flip-fixing Viterbis weigh their
per-frame evidence by 30/fps. Takes at 30 fps are unchanged bit for bit (25 fps clips
move by up to 1 cm). Offline at 10 fps now agrees better with offline at 30 fps on the
same frames (sk_cost 4.28 -> 3.66, dev 8.0 -> 7.1 deg; 15 fps: 1.81 -> 1.55, 5.3 -> 5.0), and
live at zero lag improves at 10 fps (8 clips: sk_cost 2.46 -> 2.20, dev 7.5 -> 6.9 deg).
Live sk_cost still rises with fps (10: 2.2, 15: 3.6, 30: 7.3) because offline at 30 fps
is much cleaner than at 10 fps while a zero-lag solver can't use the extra samples, so
"equal sk_cost at every fps" isn't reachable by settings alone.

**SAM 3D Body as an anchor.** SAM 3D Body costs ~0.65 s/frame on the RTX 2070 SUPER
(fp32; `--fp16` currently crashes in a sparse layer), so live it can only run in the
background on every ~7th frame at 10 fps, each result 0.65 s late (`--sam3d anchor[:DELAY]`
simulates exactly that). Swapping its body in on those frames made the skeleton jump
between two estimates (sk_cost 2.7 -> 12.7). So sparse SAM is evidence instead
(`add_sam_anchors`): it outvotes MediaPipe/RTMW on each limb's depth direction in the 2D
lift and in the depth-flip Viterbi (which then trusts MediaPipe's own sign less), and
says which way the torso faces in the pose-flip Viterbi. Without SAM, 18.8% of limbs
pointing clearly toward/away from the camera have their depth backwards (a 2D check
can't see this). Live, 30 clips, zero lag:

| | main limbs vs. SAM take | depth backwards | judge (median) |
|---|---|---|---|
| no SAM | 18.5 deg | 18.8% | 3.06 (2.26) |
| SAM anchors (default) | 18.0 deg | 17.5% | 2.79 (2.12) |
| + calibration (`MOCAP_ANCHOR_CAL=1`) | 17.6 deg | 16.1% | 3.09 (2.56) |

Offline with the same anchor frames on time reaches 13.6% (10.7% calibrated): the 0.65 s
delay costs most of what SAM could give, so a faster SAM is the lever.

**Live path profile** (`python -m mocap.profile_live`): every stage, one frame at a time,
reading the video as a 10 fps camera, on the RTX 2070 SUPER box (3 clips x 120 frames):

| stage | p50 ms | with SAM 3D Body in the background |
|---|---|---|
| decode (NVDEC) | 5 | 5 |
| MediaPipe pose (heavy, CPU) | 64 | 61 |
| RTMW3D (CUDA) | 44 | 71 |
| face crop + FaceLandmarker | 14 | 13 |
| hands: Holistic | 38 | 40 |
| hands: crop fallback (only when Holistic misses; p95 30) | 0 | 0 |
| camera flow | 3 | 3 |
| solve (zero-lag causal solver) | 54 | 55 |
| retarget (causal, Blender) | 27 | 28 |
| **total, sequential** | **253** | **278** |

Found on the way: RTMW3D had been running on the CPU (154 ms) because onnxruntime-gpu
was missing CUDA 13 / cuDNN 9 and fell back silently; `setup.sh` now installs them as
wheels (`onnxruntime-gpu[cuda,cudnn]`) and the tracker preloads them (31 ms isolated, 44
in the pipeline). MediaPipe's GPU delegate on this Linux box passes its blank-frame
self-test but then fails on the first real frame ("Failed to create custom tensor
buffer"), so `MOCAP_MP_GPU=1` would crash tracking here; it stays on the CPU.

Where the 153 ms over budget can come from: Holistic re-runs a pose model just to find
hands (38 ms; the per-side hand crops already seeded by the pose wrists are the
cheaper route); the solver re-solves a 3 s window every frame (54 ms; an incremental
solver needs a few ms); the retarget re-runs Blender's whole retarget per frame (27 ms;
a numpy port is angle 6); MediaPipe pose heavy on the CPU (64 ms; full/lite model or
RTMW alone); and the stages run one after another although pose, RTMW, face and hands
only need the frame (and last frame's crops), so on separate threads the critical path is
the slowest of them, not the sum. SAM 3D Body in the background costs RTMW3D 27 ms of
GPU contention.

**Hands in the live path.** Holistic looked like waste (it re-runs a body-pose model to
find hands) but measured as the cheapest good option at 10 fps: wrist crops alone find
hands about half as often and cost more (a palm detector per side per frame); RTMW3D's
hands alone save the ~42 ms, are closer to SAM 3D Body in 2D, but their depth makes the
solved 3D fingers much worse (`FrameTracker(hands=...)`, `mocap.live --hands`). Holistic stays.

**Parallel trackers (live).** In the viewport the four expensive models (MediaPipe pose,
RTMW3D, face, Holistic) run on threads at once; the ones that need to know where the body
is use last frame's pose, and which-hand-is-which, the fallback hand crops and the
camera-motion mask use this frame's after they finish (`FrameTracker(parallel=True)`;
offline stays sequential and unchanged). 10 fps, 4 clips: tracking 178 -> 71 ms/frame
(p95 ~120), same hands, RTMW3D's body within 0.6-7.5 px, faces found on 0-6% fewer
frames. In the viewport (`dance`, 35 s): capture->solved 280 -> **181 ms**, 4.3 -> 7.2
fps processed, dropped frames 57% -> 29% (`--sequential` for the old way).

**Faster solver.** The flip-fixing Viterbis and the MediaPipe/RTMW3D fusion did their
per-frame work in Python loops; they now compute every frame's candidates and costs as
arrays (the small Viterbi recursion stays a loop). Output is bit-identical on all 30
clips (with SAM, without SAM at 30 and 10 fps, and the sparse SAM-anchor path). A 3 s
live window solve: 54 -> **29 ms**. Viewport on `dance`: capture->solved 181 -> 161 ms,
7.2 -> 8.6 fps processed, drops 29% -> 19%.

**Faster body pose (live).** MediaPipe's pose model was the slowest tracker on the 2070's
CPU. Tracked at 10 fps on 8 clips with each model and solved (no SAM), against the SAM
offline take: heavy 60 ms, main limbs 19.1 deg off, depth backwards 15.5%; **full 25 ms,
18.6 deg, 12.9%**; lite 19 ms, 18.7 deg, 14.4% (fidelity to their own 2D: 3.8 / 4.4 / 4.9
deg). The live path now uses full (`--pose-model`); offline keeps heavy. Viewport on
`dance`: capture->solved 164 -> **142 ms**, 9.6 fps processed, drops 19% -> 8%.

**Solve: hidden, not shrunk.** The 3 s window solve is ~29 ms of fixed per-call overhead
(~40k small numpy calls): a shorter window barely helps (1.5 s: 25 ms) and costs quality
(sk_cost 4.40 at 3 s, ~5.8 at 1.5-2.5 s), and vectorising gap filling (bit-identical)
saved ~1 ms. Getting it under 20 ms needs an incremental solver. But the delay was mostly
waiting: processing (~95 ms) nearly filled the 100 ms between frames, so a new frame
waited ~44 ms for the last one. Now tracking and solving are pipelined (the solver runs
on its own thread, one frame behind the tracker; `--no-pipeline` for the old way).
Viewport on `dance`: capture->solved 141 -> **96 ms** p50 (p95 205 -> 162), every
frame processed, drops 8% -> 1%.

**Incremental solver** (`mocap/incremental.py`, `--solver incremental`). Instead of
re-solving 3 s every frame, it keeps running state and does each frame's work once:
forward Viterbis for the pose and depth flips, fusion / 2D lift / bone directions /
hands on the new frame only, running bone lengths and camera tilt, and the same
smoothing filters as single calls on the recent history (so the newest frame comes
out as the window solver's newest frame would; things the window solver computes for
past frames with later frames in view - "was this limb seen", root depth, floor and
contacts - are recomputed from the current history the same way). Face, head and
contacts still run the offline stage code on the last 1.5 s.
30 clips, 10 fps, zero lag, vs. the window solver: judge 3.25 vs 3.06 mean (median
2.20 vs 2.26), sk_cost median 1.81 vs 1.96, dev 7.1 vs 7.0 deg, main limbs vs SAM 18.6
vs 18.5 deg; ~0.6x the time per frame (about 16-18 ms vs 28 on a quiet machine). The
mean judge is held up by a few clips (aist2_BR_sBM_c01 foot slide, expressions hands).
It is the viewport's default (`--solver`, or `solver=` on `/session/start`, or the page's
solver menu; `window` for the old one). Viewport on `dance`, two sessions each:
capture->solved p50 95-96 -> **85 ms**, p95 152-154 -> 135-139 ms, solve 34 -> 22 ms.

**Live viewport** (`python -m mocap.live`, then open http://localhost:8770): a source (a
webcam, or a video played as one) -> trackers -> the zero-lag causal solver, always on the
newest frame (frames that arrive while it is busy are dropped and counted). The page shows
the camera with the tracked 2D overlay, the solved skeleton from the front and side, and
ms per stage against the 100 ms budget. The same data is there for agents and scripts:
`GET /frame.json` (newest frame: timings, capture-to-solved latency, drops, 2D pose,
solved joints, contacts), `GET /frame.jpg` (overlay image), `GET /history.json?n=50`, and
every frame in `reviews/live/<run>/frames.jsonl`.

**Sessions.** The server stays up; a session is one source with its options and its own
run folder (`reviews/live/<run>/`: `config.json`, `frames.jsonl`, and `summary.json` when it
stops). Without `--camera`/`--video` the server starts idle; with them it starts that
session right away, as before. The bar at the top of the page picks the source (the
webcams that opened at startup, the videos in `stock_videos/`, or any file path) and the
options (fps, pose model, hands, loop), with **Start** / **Stop** and the status (idle,
starting, running, stopping, error with its message); **Recent sessions** lists the last
runs (start, source, duration, frames, fps, capture->solved p50/p95, drops). Stop releases
the webcam, kills ffmpeg and closes the trackers; start/stop cycles leave the thread count,
child processes and memory where they were. The same over HTTP (errors are 4xx with
`{"error": ...}`; 409 when a session is already running, or none is):

    GET /session/start?source=video&path=stock_videos/dance.mp4&fps=10&loop=1&pose_model=full&hands=holistic
    GET /session/start?source=camera&camera=0
    GET /session/stop
    GET /session.json        status, the session (config, run dir, live numbers), cameras, videos
    GET /sessions.json?n=10  recent sessions with their summary numbers

While no session runs, `/frame.json` is `{"status": "idle"}`, `/window.npz` is 204,
`/frame.jpg` 503 and `/history.json` `[]`. Frame numbers carry on from one session to the
next, so the Blender live link simply picks up the next session's frames.

**A ready-to-drive avatar file.** `blender -b skip4D_Chibi_Base_MAMMAL_V1.2.1.blend --python
blender/setup_live_avatar.py -- --out skip4D_Chibi_Live.blend` writes a copy with the
textures in `blender/` packed in (body `Chibi_Base_color.png`, cheeks/hair
`CheeksnHair_Master.png`, ears/tails `EarsnTails_MAMMAL.png`, colour + alpha), the Mocap
panel filled in (profile, live server, folder), the ear/hair/tail armatures attached to
the rig, the rig at rest, and everything unused removed: the customization menu and the
variants it hides (78 objects), zero-valued shape keys the profile doesn't drive (197 ->
70 on the body), orphaned materials and images, and other add-ons' scene leftovers; the
13 drivers on what stays are frozen first, so the avatar looks the same. It is built in
a factory-settings file, so the UI is Blender's default layout, with the 3D view in
Material Preview framed on the avatar. 11 MB -> 3.7 MB. Open it, press Start Live.

**The avatar, live, in Blender.** With the viewport running, open the avatar .blend,
and in the Mocap tab press **Start Live** (Live server: `http://127.0.0.1:8770`). Blender
fetches the last 3 s of solved frames whenever there is a new one (`/window.npz`), runs
the causal retarget (the same as `apply --causal-window 3`) and poses the bones and face
shape keys of the newest frame directly, without keyframes; **Stop Live** gives the
avatar its animation back. It reports each frame it shows (`/avatar`), so the page and
`/frame.json` show how many frames behind the avatar is and its retarget time (~22-28
ms). Headless, for testing: `blender -b AVATAR.blend --python blender/vrc_mocap.py --
live --profile P.json --seconds 20 --render still.png` logs every frame shown. With a
video source, the page has playback controls (restart, play/pause with space, one frame
with the right arrow, a seek bar, 0.25-2x speed, loop), also scriptable as
`GET /control?action=pause|play|toggle|step|seek&value=S|speed&value=X|loop&value=0/1`.
Playing slower leaves the solver time for every frame; a seek or a loop restarts the
solver (about 1 s to warm up), because the frames on either side don't connect. Today it
started at ~4-5 fps and ~300 ms capture-to-solved on the 2070; with the changes below
it is ~8.6 fps and ~160 ms.

`mocap/stream_tune.py` tunes solver parameters for the live path at zero lag on sk_cost
(train/validation split by performer). `mocap/sam_lite.py` is a negative result kept as a starting point: a
per-frame MLP trained to predict SAM 3D Body from the trackers did no better than
MediaPipe's own 3D (18 deg vs. 18 deg limb error, cross-validated by performer).

To add a solver, subclass `LiveSolver` in `mocap/stream.py` and register it in `SOLVERS`.

`mocap/lag_sweep.py` replays every clip through the window solver at each fixed lookahead L
(frame t is output once frames up to t + L are in; default L = 0 to 1 s) and reports sk_cost
and dev against L, all lags scored on the same frames, with a table and `lag_sweep.svg`
(`reviews/stream/dec15_lag_sweep/`). At 10 fps one frame of lookahead takes the median
sk_cost from 1.88 to 1.04, and the curve is flat past ~0.4 s. Even one frame is over the
100 ms live budget, though.

**Why the live avatar jumped on phone.mp4 while the skeleton looked right** (Dec 16):
- *Whole-body drops.* On a few frames RTMW scores a limb joint above 1 (its range is 0..1),
  and those frames are wrong as a whole: an ankle at torso height, hips and elbows 60-140 px
  off. The fusion took them, and grounding dropped the avatar 29 cm for a frame. Such frames
  are now dropped (`fuse_wholebody`; 0.5% of frames on the 30 clips; face points don't count,
  since RTMW scores close-up eyes above 1 correctly). Live, a leg joint that was unseen also
  needs two frames in a row before it counts (half of all leg onsets lasted one frame).
- *Spinning right arm.* The live depth-flip Viterbi decides at the newest frame, so a
  one-frame sign flip costs it one transition instead of two; the right forearm's depth
  sign flipped on 26 of 135 frames. Arm sign switches now cost 3x (`live.flip_switch`;
  legs stay at 1, `live.flip_switch_legs`, because 3 doubled foot slide on one clip).
- *Folded arm at the ear.* The contact IK measured the elbow across the person's
  shoulder-to-hand line, which is a few cm long with the hand at the ear, and aimed at a
  target closer than the arm can fold. Both swung ~10-24 deg a frame. It now uses the upper
  arm's own direction and keeps last frame's aim in proportion to how far inside the fold
  the target is.
- *The judge couldn't see it.* `pops` looks at bone directions only. `roll_pops` applies the
  same formula to each bone's roll about its own axis (`export_motion` writes `xaxes`).

30 clips, 10 fps, live vs. merged main: judge (old formula) 2.98 -> 2.63, no clip >10% worse;
offline@fps 2.45 -> 2.40; phone.mp4 judge 7.79 -> 4.26, pops 7.41 -> 2.44, roll_pops 15.3 -> 5.4
(`reviews/stream/dec16_phone_pops/`). Live roll_pops are still 5.5x offline (18.9 vs. 3.5),
mostly hand roll from the tracker.

## Files

| path | what |
|---|---|
| `mocap/track.py` | stage 1: MediaPipe on GPU, crops, hand fallback, camera-motion flow |
| `mocap/solve.py` | stage 2: confidence, priors, smoothing, head/hands/face, root motion, contacts |
| `mocap/audio.py` | visemes from mouth shapes plus formant analysis and AV-sync fusion |
| `mocap/filters.py` | zero-phase filters, gap filling, quaternion utilities |
| `blender/vrc_mocap.py` | stage 3: add-on and CLI: auto-profile, retarget, IK, keyframes, previews |
| `tools_take_report.py` | numeric health check of takes (largest jumps per channel) |
| `mocap/params.py` | tunable solver knobs, their defaults and search ranges |
| `mocap/judge.py` | appeal metrics + fidelity guardrail used by the tuner |
| `mocap/tune.py` | overnight parameter search and morning report |
| `mocap/stream.py` | stream-replay harness: live (causal) solvers scored against the offline take |
| `mocap/lag_sweep.py` | sk_cost and dev of the fixed-lag window solver against lookahead L |
| `mocap/profile_live.py` | ms per stage of the live path at the stream's frame rate |
| `mocap/live.py`, `mocap/live_viewer.html` | live viewport: camera -> trackers -> causal solver, in a browser and as JSON |
| `mocap/glitch_check.py` | Gemma filmstrip glitch check (second opinion only) |
| `mocap/label.py`, `mocap/label_ui.html` | glitch-marking page and the marks-vs-judge/Gemma report |
| `mocap/gemma_review.py` | earlier Gemma pose-comparison reviewer (kept for reference; its control check shows it isn't reliable) |
| `profiles/skip4d_chibi.json` | tuned profile for this avatar (`auto_skip4d.json` is the raw auto-detect) |
| `takes/` | cached tracking and takes |
| `out/` | animated .blend copies |
| `renders/` | review videos |

## Known limits
- **One person per video** (the most prominent one).
- **Camera tilt:** a tilted camera reads as a leaning person.
- **Depth is the weakest axis** of world motion. Use `--focal` if you know the lens
  (fraction of the long image side: ~0.8 for a phone's main camera).
- **No physics:** tail, ear and hair dynamics (VRChat PhysBones) aren't simulated. Add
  Blender's Spring Bones / Wiggle 2 on top if you want follow-through.
- **Audio lip sync is untested on real speech**, since the stock clips' audio tracks are
  silent. Visual lip sync is what drove these results.
