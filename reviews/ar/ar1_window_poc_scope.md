# AR1: "AR in a window", PC proof of concept (scope, plan only)

**New end goal (Eli, Dec 20):** AR glasses that show friends as their VRChat avatars in real life. The prototype is
a friend's Quest 3 streaming to the 2070. This card is the step before that, on the PC:

> A webcam (held by hand) looks at a friend; a desktop app draws the friend's avatar over the live video, on
> their body, and it stays there when the camera or the friend moves.

Everything here is chosen so it carries over to the Quest: a pluggable camera-pose source, the root solve, Unity
rendering, the zero-lookahead head. D8 (webcam/VRChat fine-tune, PR #16) is on hold because of the goal change.

## The pipeline

```
webcam frame ─┬─ AprilTags ──────────────► camera pose (world ← camera)      [pluggable: tags | static | phone/Quest]
              └─ box ─► student (TRT) ─► head L0 ─► 75 pts, hip-relative, camera axes
                                                    │
                    intrinsics K ──► root solve ◄───┘   (camera-space root translation, metric)
                                         │
                       world root = camera pose × root          (stays put when the camera moves)
                                         │
             UDP pose packet + shared-memory frame ──► Unity: background = the same frame,
                                                       avatar (humanoid) posed from the 75 points, drawn with K
```

## 1. Webcam calibration

- **Board:** a **ChArUco** board (OpenCV `CharucoDetector`, printed on A4 or Letter) rather than a plain
  checkerboard. It works when partly out of frame, which makes it faster to collect good views.
- **Capture:** 25–40 views at the resolution live will use.
- **Fit:** `cv2.calibrateCamera` → K and distortion, saved as `out/ar/cam_<name>_<WxH>.json`. Report the RMS
  reprojection error, aiming for < 0.5 px.
- **Autofocus:** the C525 has autofocus, which changes the focal length as it hunts. Lock it before calibrating
  and keep it locked live: `v4l2-ctl -c focus_automatic_continuous=0 -c focus_absolute=N`, or the same through
  OpenCV's `CAP_PROP_AUTOFOCUS`. Otherwise the overlay will drift in scale.
- **Tool:** `python -m mocap.ar.calib capture|solve|check`. `check` draws the board's axes on live video, so the
  fit can be seen.

## 2. Camera tracking: AprilTags on the walls (pluggable)

- **Tags:** AprilTag 36h11 (`cv2.aruco.DICT_APRILTAG_36h11`, available in this OpenCV 5.1). Print 8–12 at a
  measured 15–18 cm and tape them flat, some on the floor.
- **Tag map, made once:** walk the camera past all tags. The pairwise poses of tags seen together are chained,
  then refined in a small bundle adjustment of tag poses. Tag 0 (on the floor) defines the world: y up, metres.
  The floor plane comes free.
- **Per frame:** all visible tag corners → `solvePnP` (IPPE, then a refine with RANSAC over tags) → world ← camera.
  A light One-Euro filter is applied, then the source reports reprojection RMS and the number of tags. With no
  tag in view it holds the last pose and flags it. About 5–8 ms at 720p on the CPU, run in parallel with the
  student on the GPU.
- **Interface:** `CameraPoseSource.pose(frame, t) -> (T_world_cam, quality)`, with three implementations:
  - `AprilTagSource`;
  - `StaticSource`: identity, for a tripod;
  - later `StreamedPoseSource`: phone ARKit/ARCore, or the Quest's own head pose.

  Nothing downstream knows which source it got.

## 3. Root solve (the new piece; the Quest needs it too)

- **What the student gives:** 3D points hip-relative in camera axes, in metres, plus 2D points in the crop. Through
  the crop box those 2D points become image pixels.
- **What's missing:** the translation t of the hips in camera space.
- **Solve:**
  - minimise the weighted reprojection error Σ w_j ‖π(K, P_j + t) − uv_j‖² over the body points;
  - start from the linear (DLT-style) solution, then refine with 3–5 Gauss–Newton steps on 3 unknowns;
  - weights from 2D confidence, with the torso and legs favoured;
  - well under 1 ms.
- **Depth:** it comes from the student's metric limb lengths against their pixel size.
  - On AIST++ the student's limbs are 1.03–1.07× true length, so expect ~3–7% depth error: 10–20 cm at 3 m.
  - A per-person scale learned over the first seconds (or a measured height entered once) removes the constant part.
- **Smoothing:** a constant-velocity Kalman filter on t, in **world** space, so camera motion isn't smoothed away.
  Contact help: if a foot is within ~3 cm of the floor plane from the tags, pin its height. This is the same idea
  as the solver's contacts and kills most of the vertical bob.
- **The avatar isn't the friend's size:**
  - scale the avatar uniformly so its hip height matches the person's estimated leg length;
  - place it at the person's root;
  - this is the overlay convention most AR try-ons use, so the feet land on the floor and the torso on the torso.
- **Try it with no hardware first.** The 30 real clips have SAM 3D Body's own camera translation
  (`takes/*.sam3d.npz: cam_t, focal`). Run the root solve with SAM's focal on the student's output and compare
  the depth and 2D fit. That's the first thing to build.

## 4. Rendering in Unity, and getting poses there

- **Unity on the PC, not Blender:** Blender's pose step is 25–29 ms, and Unity code carries over to the Quest. Use
  Unity 6 LTS, with the avatar imported as a **Humanoid** rig.
- **Retargeting:**
  - a C# port of the Blender add-on's keypoint → bone logic: aim each bone at its child point, with twist from
    the side vectors and the hands from the hand frames;
  - about 200 lines, testable against the Blender output on recorded takes;
  - it reads the avatar's own bones, so any humanoid VRC avatar works.
- **Avatars:**
  - Start with Eli's own chibi model, exported to FBX from the existing `.blend`.
  - Friends' VRChat avatars need their files and their OK. Many are purchased assets with licences, and many use
    Poiyomi or lilToon shaders, which have to be installed in the project. The VRChat SDK isn't needed just to
    render.
- **Python → Unity:**
  - **Pose:** one UDP packet per frame on localhost, ~1.3 KB, containing:
    - frame id and capture timestamp;
    - camera pose;
    - K;
    - world root;
    - the 75 points;
    - tracking quality.
  - **Video:** the same frame goes into a **shared-memory ring** (raw RGB, 3–4 slots). Unity draws the slot with
    the matching frame id as the background, so the avatar is always drawn on the frame it was computed from. That
    is video see-through: the window is about 80 ms late, but aligned.
  - **"Live" mode:** Unity draws the newest frame and the latest pose. The avatar then lags the body by the full
    delay, which is exactly what a Quest passthrough view will show. Both modes are worth seeing.
- **Latency budget (capture → pixels)**, targeting < 100 ms, with what live measures today:

  | step | ms |
  |---|---|
  | webcam exposure + USB (C525, 30 fps) | 33–45 |
  | person box: MediaPipe pose, CPU | 27 |
  | student (TensorRT) + head L0 | 9 + 2 (GPU) |
  | AprilTag camera pose | 5–8 (CPU, parallel) |
  | root solve + filters | < 1 |
  | packet + shared memory | < 1 |
  | Unity render + vsync | 5–16 |
  | **total** | **~75–100** |

  - **Not needed for AR:** the incremental solver (29 ms) and Blender. The root solve replaces the solver's root,
    and the head and face come from the student's points.
  - **Next cut:** the MediaPipe box can be replaced by the previous frame's student 2D (−27 ms), with MediaPipe
    re-run only when the person is lost.

## 5. Scoring

- **Test set:** 6–8 recorded clips, saved raw with timestamps by `mocap.ar.record`. They cover:
  - tripod;
  - handheld, slow and fast;
  - the friend walking toward and away;
  - turning around;
  - sitting down;
  - partly out of frame.

  All with tags in view. The friend wears **one extra AprilTag on the chest** for depth ground truth.
- **Metrics:**

  | metric | how | target |
  |---|---|---|
  | **overlay error (px)** | the avatar's keypoints as Unity rendered them (exported per frame), and the solved 3D reprojected with K, vs. independent 2D: MediaPipe live, SAM 3D Body offline on the test clips | median < 3% of the person's height in pixels |
  | **root depth error (cm)** | solved hip position vs. the chest tag's metric position (minus a fixed chest-to-hip offset fitted per clip) | < 10 cm at 2–3 m |
  | **world stability** | friend stands still, camera moves by hand: jitter and drift of the world root | < 3 cm jitter, no drift |
  | **foot–floor error** | foot height above the tag floor plane while standing | < 3 cm |
  | **end-to-end delay** | software timestamps capture → Unity frame; once, a photon check (phone slow-mo filming a blinking LED and the screen) | < 100 ms |
  | **camera tracking quality** | tag reprojection RMS, % frames with a pose | logged |

- **Order of the scores:** they separate the errors on purpose. If the overlay slides, tag quality and world
  stability tell whether it's camera tracking, the chest tag tells whether it's depth, and the 2D overlay tells
  whether it's the body.

## 6. Scope decisions

- **Head:** L=0 (no lookahead). Every frame of lookahead is 33 ms of visible lag in AR. Use the current student
  (`dec18_full`), not the D8a fine-tune, which doesn't generalise outside the AIST studio.
- **Single person first.** The student, root solve and avatar are per person, so multi-person slots in as:
  - a person detector with stable IDs (MediaPipe `num_poses`, or a small detector + tracker);
  - one student pass per person (~9 ms each; 3 people fit the budget);
  - one root solve and one avatar per ID.

  Plan for it in the packet format now: a list of people.
- **Masking the real person:**
  - a person mask (MediaPipe's selfie segmenter is already in `mocap/models`);
  - fill in behind them from a background plate, built while the camera is tracked;
  - in this window it's a shader pass over the background.

  That's the step after a good overlay. The Quest's passthrough will need its own approach.
- **Not in the POC:** face and expressions, finger animation polish, occlusion by real objects, multiple cameras.

## What Eli does

1. **Print:**
   - one ChArUco board (the tool generates the PDF);
   - 8–12 AprilTags (generated PDF);
   - one more tag for the friend's chest.

   Measure the printed tag size with a ruler (printers scale). Tape them flat on the walls and floor where the
   camera will see 2–3 at a time.
2. **Install:**
   - Unity Hub + Unity 6 LTS (free Personal licence, ~10 GB);
   - `sudo apt install v4l-utils` (to lock the webcam's focus).
3. **Avatars:** export his own chibi avatar to FBX (or let me script it from the `.blend`). Friends who want to
   appear send their avatar package, with their permission.
4. **Record:** the 6–8 test clips with a friend (~30 min together), using the record tool. Plug the webcam into a
   rear USB port directly: it dropped off USB three times on Dec 19.

**Nothing to buy.** The webcam, PC and printer are enough. A second webcam isn't needed.

## What I'd build first (in this order)

1. **`mocap/ar/root.py` + an offline eval against SAM 3D Body's cam_t** on the 30 existing clips. Needs no
   hardware and settles whether depth from the student is good enough.
2. **`mocap/ar/calib.py`** (ChArUco + focus lock) and **`mocap/ar/tags.py`**: tag PDFs, tag map,
   `CameraPoseSource`. Testable as soon as the prints are up.
3. **`mocap/ar/stream.py`:** capture → student sidecar → head L0 → root → camera pose → UDP + shared memory. Plus
   **`mocap/ar/record.py`** and **`mocap/ar/score.py`**.
4. **Unity project `unity/ARWindow/`:** receiver, background from shared memory, keypoint → humanoid retarget, K as
   the projection, per-frame export of the avatar's screen keypoints for scoring.

Machine time is small: no training. Calibration and tag mapping take minutes; scoring runs on recorded clips.
