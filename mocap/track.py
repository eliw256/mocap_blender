"""Stage 1 - TRACK: video in, raw per-frame measurements out.

What runs per frame
-------------------
1. PoseLandmarker (heavy) on the whole frame -> 33 body landmarks, both in image
   pixels and in metric "world" space (hip-centred, camera-aligned axes).
2. FaceLandmarker on a *crop* around the head -> 478 face points, 52 ARKit
   blendshape scores, and a head-pose matrix.
3. HandLandmarker on a crop around *each* wrist -> 21 points per hand.
4. Background optical flow -> how the camera itself moved (pan/zoom).

Why crops? In a full-body shot (dance.mp4) the face is ~40 px tall and the hands
are ~30 px. The face/hand models first have to *find* the region, and their
detectors miss tiny targets. The body model already tells us where the head and
wrists are, so we cut out those regions, enlarge them, and hand the detectors an
easy, centred target. This is the single biggest accuracy win for wide shots.

Why one hand tracker per side? MediaPipe's own "Left/Right" label assumes a
mirrored selfie camera, so it is wrong for ordinary footage. Cropping around the
body's left wrist and only accepting a hand whose wrist lands there makes the
side assignment come from the body skeleton, which is reliable.

Why parallel chunks? Each worker process decodes and tracks its own slice of
the video. Tracking state resets at chunk boundaries (one extra detection), which
costs nothing visible, and throughput scales with CPU cores.
"""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .video import VideoInfo, probe, read_frames

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# The ARKit blendshape names MediaPipe outputs (index 0 is "_neutral").
ARKIT = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]

CROP_FACE = 320   # px side of the square face crop fed to FaceLandmarker
CROP_HAND = 256   # px side of each hand crop


# --------------------------------------------------------------------------- crops
def _crop(frame: np.ndarray, cx: float, cy: float, side: float, out: int):
    """Square crop centred at (cx, cy) with edge length `side` (source px), resized to
    out x out. Areas outside the frame are padded. Returns (crop, affine back to frame)."""
    s = out / side
    m = np.array([[s, 0, out / 2 - s * cx], [0, s, out / 2 - s * cy]], np.float32)
    crop = cv2.warpAffine(frame, m, (out, out), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.ascontiguousarray(crop), (cx - side / 2, cy - side / 2, side / out)


def _face_box(pose_px, prev_face):
    """Where to crop the face: last frame's face if we had one, else from the body."""
    if prev_face is not None:
        lo, hi = prev_face[:, :2].min(0), prev_face[:, :2].max(0)
        c = (lo + hi) / 2
        return c[0], c[1], max(hi - lo) * 1.9
    if pose_px is None or pose_px[0, 4] < 0.3:
        return None
    head = pose_px[0:11, :2]
    c = head.mean(0)
    ear = np.linalg.norm(pose_px[7, :2] - pose_px[8, :2])
    sh = np.linalg.norm(pose_px[11, :2] - pose_px[12, :2])
    side = max(ear * 2.6, sh * 1.0, 64)
    return c[0], c[1], side


def _hand_box(pose_px, side_idx, prev_hand):
    if prev_hand is not None:
        lo, hi = prev_hand[:, :2].min(0), prev_hand[:, :2].max(0)
        c = (lo + hi) / 2
        return c[0], c[1], max(max(hi - lo) * 1.7, 40)
    if pose_px is None:
        return None
    w, p, i = (15, 17, 19) if side_idx == 0 else (16, 18, 20)
    if min(pose_px[w, 4], pose_px[w, 3]) < 0.2:
        return None
    wrist = pose_px[w, :2]
    knuckles = (pose_px[p, :2] + pose_px[i, :2]) / 2
    d = np.linalg.norm(knuckles - wrist)
    sh = np.linalg.norm(pose_px[11, :2] - pose_px[12, :2])
    c = wrist + 1.0 * (knuckles - wrist)
    # Generous box: the palm detector needs the whole hand plus context, and the
    # body model's "knuckle" points are rough. (Measured on dance.mp4: 4x -> 10%
    # detection, 8x -> 22%.)
    return c[0], c[1], max(d * 7.0, sh * 0.6, 48)


# --------------------------------------------------------------------------- RTMW3D
class WholeBody3D:
    """Second opinion from a different model family: RTMW3D-x (OpenMMLab, 2024).

    MediaPipe and RTMW were trained on different data with different designs, so
    their mistakes are largely independent - where one loses a raised wrist or gets
    confused by motion blur, the other often doesn't. RTMW predicts 133 whole-body
    keypoints (body, feet, face, both hands) in 2D, plus a metric root-relative
    depth for each. It runs through ONNX Runtime's CoreML provider (~36 ms/frame on
    an M2 vs ~260 ms on CPU). We hand it the person box MediaPipe already found, so
    both models always look at the same person."""

    def __init__(self):
        from rtmlib import RTMPose3d, Wholebody3d
        from .devices import onnx_device
        if onnx_device() == "cuda":
            # onnxruntime-gpu needs CUDA 13 + cuDNN 9; without them it silently falls back
            # to the CPU (measured: 154 ms/frame instead of 31). setup.sh installs them as
            # pip wheels ([cuda,cudnn] extra); preload_dlls() makes them findable.
            try:
                import onnxruntime as ort
                ort.preload_dlls()
            except Exception:
                pass
        self.pose = RTMPose3d(Wholebody3d.MODE["balanced"]["pose"], model_input_size=(288, 384),
                              backend="onnxruntime", device=onnx_device())
        self._det = None

    def det(self, img):
        if self._det is None:
            from rtmlib import YOLOX, Wholebody3d
            # Never CoreML: ONNX Runtime's CoreML provider mis-shapes this detector's
            # output (CUDA is fine). It only runs when MediaPipe hasn't boxed the person.
            from .devices import detector_device
            self._det = YOLOX(Wholebody3d.MODE["balanced"]["det"], model_input_size=(640, 640),
                              backend="onnxruntime", device=detector_device())
        b = self._det(img)
        if len(b) == 0:
            return None
        areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        return b[int(np.argmax(areas))]

    def __call__(self, rgb, pose_px):
        bgr = np.ascontiguousarray(rgb[..., [2, 1, 0]])
        H, W = bgr.shape[:2]
        box = None
        if pose_px is not None:
            pts = pose_px[pose_px[:, 4] > 0.2, :2]
            if len(pts) >= 6:
                lo, hi = pts.min(0), pts.max(0)
                pad = (hi - lo) * 0.12 + 8
                box = np.array([lo[0] - pad[0], lo[1] - pad[1] * 2.0, hi[0] + pad[0], hi[1] + pad[1]])
        if box is None:
            box = self.det(bgr)
        if box is None:
            return None
        kp, sc, _, kp2 = self.pose(bgr, bboxes=[box])
        return np.concatenate([kp2[0], kp[0][:, 2:3], sc[0][:, None]], 1).astype(np.float32)  # (133, 4)


# --------------------------------------------------------------------------- worker
def _make_landmarkers(gpu: bool = True, pose_model: str = "heavy"):
    """GPU (Metal) delegate: pose drops from ~62 ms to ~11 ms per frame on an M2."""
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions as _BO
    V = vision.RunningMode.VIDEO
    dlg = _BO.Delegate.GPU if gpu else _BO.Delegate.CPU

    def BaseOptions(model_asset_path):
        return _BO(model_asset_path=model_asset_path, delegate=dlg)
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, f"pose_landmarker_{pose_model}.task")),
        running_mode=V, num_poses=1, min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, "face_landmarker.task")),
        running_mode=V, num_faces=1, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.4, min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4))

    def hand():
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, "hand_landmarker.task")),
            running_mode=V, num_hands=1, min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))
    holistic = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, "holistic_landmarker.task")),
        running_mode=V, min_hand_landmarks_confidence=0.3))
    return pose, face, hand(), hand(), holistic


class FrameTracker:
    """All per-frame trackers for one video stream, one frame at a time (offline chunks
    and the live viewport share it). Frames are uint8 H x W x C at the tracking size,
    C = self.channels (4 on a GPU delegate, else 3). __call__ returns that frame's
    fields (the same as one row of a .track.npz); with timing=True, self.last_ms holds
    milliseconds per stage for it."""

    def __init__(self, W, H, gpu, timing=False, hands="holistic", parallel=False, pose_model="heavy", rtm=True):
        """hands: where MediaPipe hands come from.
          "holistic"  Holistic first, wrist crops for what it misses (offline default).
          "crops"     wrist crops only. Measured at 10 fps on 6 clips: finds hands about
                      half as often as Holistic AND costs more (a palm detector per side
                      per frame, ~50 ms vs ~42).
          "none"      no MediaPipe hands; the solver takes RTMW3D's (computed anyway).
                      Saves the ~42 ms hand stage. In 2D RTMW3D's finger curl is closer to
                      SAM 3D Body's than MediaPipe's (0.24 vs 0.32), but its depth is poor:
                      the solved 3D finger curl moves far from the offline take (0.06-0.18
                      -> 0.32-0.42 on 4 of 5 clips). So Holistic stays the default, live too;
                      its cost is better hidden by running it beside the body pose.
        parallel=True (live): the expensive models run on threads at once; crops that
        need the body's position use last frame's. Offline stays sequential."""
        import mediapipe as mp
        if hands not in ("holistic", "crops", "none"):
            raise ValueError(f"hands must be holistic, crops or none, not {hands!r}")
        self.mp, self.W, self.H, self.timing, self.hands_mode = mp, W, H, timing, hands
        try:
            self.pose_lm, self.face_lm, hand_l, hand_r, self.holo = _make_landmarkers(gpu, pose_model)
            if gpu:
                # A GPU delegate can load fine and still fail on the first frame (common on
                # Linux without a working EGL setup), so prove it on a blank frame first.
                blank = mp.Image(image_format=mp.ImageFormat.SRGBA, data=np.zeros((256, 256, 4), np.uint8))
                self.pose_lm.detect_for_video(blank, 0)       # real frames start at 1 ms,
                self.holo.detect_for_video(blank, 0)          # so the same models are reused
        except Exception:
            gpu = False
            self.pose_lm, self.face_lm, hand_l, hand_r, self.holo = _make_landmarkers(False, pose_model)
        try:
            self.wb3d = WholeBody3D() if rtm else None     # rtm=False: live with the student's body
        except Exception as e:                       # rtmlib missing: MediaPipe only
            print(f"[track] RTMW3D unavailable ({e}); continuing with MediaPipe only")
            self.wb3d = None
        self.gpu = gpu
        self.channels = 4 if gpu else 3
        self.FMT = mp.ImageFormat.SRGBA if gpu else mp.ImageFormat.SRGB
        self.hands = (hand_l, hand_r)
        self.prev_face = None
        self.prev_hand = [None, None]
        self.prev_gray = None
        self.prev_mask = None
        self.flow_scale = min(1.0, 480 / max(W, H))
        self.last_ms = {}
        self.parallel = parallel
        self.prev_pose = None
        if parallel:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(4, thread_name_prefix="track")

    @staticmethod
    def empty():
        return {
            "pose_px": np.full((33, 5), np.nan, np.float32),   # x, y (px), z, visibility, presence
            "pose_world": np.full((33, 3), np.nan, np.float32),
            "face_px": np.full((478, 3), np.nan, np.float32),
            "face_bs": np.full((len(ARKIT),), np.nan, np.float32),
            "face_mat": np.full((4, 4), np.nan, np.float32),
            "hand_px": np.full((2, 21, 3), np.nan, np.float32),
            "hand_world": np.full((2, 21, 3), np.nan, np.float32),
            "hand_score": np.zeros((2,), np.float32),
            "cam": np.zeros((4,), np.float32),                   # dx, dy, log-scale, valid
            "rtm": np.full((133, 4), np.nan, np.float32),       # RTMW3D: x, y (px), depth (m), score
        }

    def _lap(self, name, t0):
        now = time.perf_counter()
        if self.timing:
            self.last_ms[name] = (now - t0) * 1e3
        return now

    def _gray(self, frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGBA2GRAY if self.channels == 4 else cv2.COLOR_RGB2GRAY),
                          None, fx=self.flow_scale, fy=self.flow_scale, interpolation=cv2.INTER_AREA)

    def prime(self, frame):
        """A frame before the first tracked one: only for camera motion."""
        self.prev_gray = self._gray(frame)

    # ---- one helper per stage (the sequential and the parallel path share them)
    def _pose(self, img, t_ms):
        pr = self.pose_lm.detect_for_video(img, t_ms)
        if not pr.pose_landmarks:
            return None, None
        lms = pr.pose_landmarks[0]
        pose_px = np.array([[l.x * self.W, l.y * self.H, l.z * self.W, l.visibility or 0, l.presence or 0] for l in lms],
                           np.float32)
        return pose_px, [[l.x, l.y, l.z] for l in pr.pose_world_landmarks[0]]

    def _rtm(self, frame, pose_px):
        if self.wb3d is None:
            return None
        try:
            return self.wb3d(frame[..., :3], pose_px)
        except Exception:
            return None              # a second opinion must never stop tracking

    def _face(self, frame, pose_px, t_ms):
        """Crop from last frame's face if there was one, else from pose_px."""
        box = _face_box(pose_px, self.prev_face)
        self.prev_face = None
        if box is None:
            return None
        crop, (ox, oy, sc) = _crop(frame, *box, CROP_FACE)
        fr = self.face_lm.detect_for_video(self.mp.Image(image_format=self.FMT, data=crop), t_ms)
        if not fr.face_landmarks:
            return None
        f = np.array([[l.x, l.y, l.z] for l in fr.face_landmarks[0]], np.float32) * CROP_FACE
        f[:, 0] = f[:, 0] * sc + ox
        f[:, 1] = f[:, 1] * sc + oy
        f[:, 2] *= sc
        self.prev_face = f
        bs = {c.category_name: c.score for c in fr.face_blendshapes[0]}
        return f, [bs.get(k, 0.0) for k in ARKIT], np.array(fr.facial_transformation_matrixes[0], np.float32)

    def _put_face(self, res, out):
        if out is not None:
            res["face_px"], res["face_bs"], res["face_mat"] = out

    def _holistic_assign(self, hr, pose_px, res, got):
        """Holistic finds hands from the body skeleton instead of a palm detector, so it
        copes far better with blurry or side-on hands. Sides come from the body's wrists."""
        sh = np.linalg.norm(pose_px[11, :2] - pose_px[12, :2]) + 1e-6
        for lms, wl in ((hr.left_hand_landmarks, hr.left_hand_world_landmarks),
                        (hr.right_hand_landmarks, hr.right_hand_world_landmarks)):
            if not lms:
                continue
            h = np.array([[l.x * self.W, l.y * self.H, l.z * self.W] for l in lms], np.float32)
            # assign by distance to the body's wrists, not by the model's label
            dists = [np.linalg.norm(h[0, :2] - pose_px[w, :2]) for w in (15, 16)]
            side = int(np.argmin(dists))
            if got[side] or dists[side] > 0.6 * sh:
                continue
            got[side] = True
            res["hand_px"][side] = h
            res["hand_world"][side] = [[l.x, l.y, l.z] for l in wl]
            res["hand_score"][side] = 1.0
            self.prev_hand[side] = h

    def _hand_crops(self, frame, pose_px, t_ms, res, got):
        """Per-side crop + dedicated HandLandmarker for any hand Holistic missed."""
        for side in (0, 1):
            if got[side] or self.hands_mode == "none":
                continue
            box = _hand_box(pose_px, side, self.prev_hand[side])
            self.prev_hand[side] = None
            if box is None:
                continue
            crop, (ox, oy, sc) = _crop(frame, *box, CROP_HAND)
            hr = self.hands[side].detect_for_video(self.mp.Image(image_format=self.FMT, data=crop), t_ms)
            if not hr.hand_landmarks:
                continue
            h = np.array([[l.x, l.y, l.z] for l in hr.hand_landmarks[0]], np.float32) * CROP_HAND
            h[:, 0] = h[:, 0] * sc + ox
            h[:, 1] = h[:, 1] * sc + oy
            h[:, 2] *= sc
            # Accept only if this hand's wrist is near the body's wrist for this side.
            if pose_px is not None:
                wi = 15 if side == 0 else 16
                sh = np.linalg.norm(pose_px[11, :2] - pose_px[12, :2]) + 1e-6
                if np.linalg.norm(h[0, :2] - pose_px[wi, :2]) > 0.6 * sh:
                    continue
            res["hand_px"][side] = h
            res["hand_world"][side] = [[l.x, l.y, l.z] for l in hr.hand_world_landmarks[0]]
            res["hand_score"][side] = hr.handedness[0][0].score if hr.handedness else 1.0
            self.prev_hand[side] = h

    def _flow(self, gray, pose_px, res):
        """Camera motion: track background corners (person masked out)."""
        mask = np.full(gray.shape, 255, np.uint8)
        if pose_px is not None:
            pts = pose_px[pose_px[:, 4] > 0.3, :2] * self.flow_scale
            if len(pts):
                lo, hi = pts.min(0), pts.max(0)
                pad = (hi - lo) * 0.25 + 10
                x0, y0 = np.maximum(lo - pad, 0).astype(int)
                x1, y1 = (hi + pad).astype(int)
                mask[y0:y1, x0:x1] = 0
                mask[y0:, x0:x1] = 0  # legs/feet often below the last confident point
        if self.prev_gray is not None:
            m = self.prev_mask if self.prev_mask is not None else mask
            p0 = cv2.goodFeaturesToTrack(self.prev_gray, 300, 0.01, 8, mask=m)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
                good = st.ravel() == 1
                if good.sum() >= 10:
                    A, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC,
                                                         ransacReprojThreshold=1.5)
                    if A is not None and inl is not None and inl.sum() >= 8:
                        s = math.hypot(A[0, 0], A[1, 0])
                        res["cam"] = (A[0, 2] / self.flow_scale, A[1, 2] / self.flow_scale, math.log(s), 1)
        self.prev_gray, self.prev_mask = gray, mask

    def __call__(self, frame, t_ms):
        if self.parallel:
            return self._call_parallel(frame, t_ms)
        self.last_ms = {}
        t0 = time.perf_counter()
        gray = self._gray(frame)
        img = self.mp.Image(image_format=self.FMT, data=frame)
        res = self.empty()
        pose_px, pose_world = self._pose(img, t_ms)
        if pose_px is not None:
            res["pose_px"], res["pose_world"] = pose_px, pose_world
        t0 = self._lap("mediapipe_pose", t0)
        r = self._rtm(frame, pose_px)
        if r is not None:
            res["rtm"] = r
        t0 = self._lap("rtmw3d", t0)
        self._put_face(res, self._face(frame, pose_px, t_ms))
        t0 = self._lap("face_crop", t0)
        got = [False, False]
        if pose_px is not None and self.hands_mode == "holistic":
            self._holistic_assign(self.holo.detect_for_video(img, t_ms), pose_px, res, got)
        t0 = self._lap("hands_holistic", t0)
        self._hand_crops(frame, pose_px, t_ms, res, got)
        t0 = self._lap("hands_crop", t0)
        self._flow(gray, pose_px, res)
        self._lap("camera_flow", t0)
        return res

    def _call_parallel(self, frame, t_ms):
        """Live: body pose, RTMW3D, face and Holistic start together. Those that need to
        know where the body is (RTMW3D's box, the face crop when the face was lost) use
        LAST frame's body; the steps that need this frame's (which Holistic hand is which
        side, the fallback hand crops, the camera-motion mask) run after."""
        self.last_ms = {}
        clock = time.perf_counter
        t0 = clock()
        img = self.mp.Image(image_format=self.FMT, data=frame)
        hint = self.prev_pose

        def timed(name, fn, *a):
            t = clock()
            out = fn(*a)
            if self.timing:
                self.last_ms[name] = (clock() - t) * 1e3
            return out
        jobs = {"pose": self.pool.submit(timed, "mediapipe_pose", self._pose, img, t_ms),
                "rtm": self.pool.submit(timed, "rtmw3d", self._rtm, frame, hint),
                "face": self.pool.submit(timed, "face_crop", self._face, frame, hint, t_ms)}
        if self.hands_mode == "holistic":
            jobs["holo"] = self.pool.submit(timed, "hands_holistic", self.holo.detect_for_video, img, t_ms)
        gray = self._gray(frame)
        out = {k: f.result() for k, f in jobs.items()}
        t1 = clock()
        if self.timing:
            self.last_ms["parallel_wall"] = (t1 - t0) * 1e3
        res = self.empty()
        pose_px, pose_world = out["pose"]
        if pose_px is not None:
            res["pose_px"], res["pose_world"] = pose_px, pose_world
        self.prev_pose = pose_px
        if out["rtm"] is not None:
            res["rtm"] = out["rtm"]
        self._put_face(res, out["face"])
        got = [False, False]
        if pose_px is not None and "holo" in out:
            self._holistic_assign(out["holo"], pose_px, res, got)
        t = clock()
        self._hand_crops(frame, pose_px, t_ms, res, got)
        t = self._lap("hands_crop", t)
        self._flow(gray, pose_px, res)
        self._lap("camera_flow", t)
        return res

    def close(self):
        if self.parallel:
            self.pool.shutdown()
        for lm in (self.pose_lm, self.face_lm, self.hands[0], self.hands[1], self.holo):
            lm.close()


def _track_chunk(args):
    """args: (path, max_side, start, count, gpu[, out_fps[, timing]]). out_fps reads the
    video as a slower camera would deliver it; timing records ms per stage per frame in
    out["_timing"] (mocap/profile_live.py)."""
    path, max_side, start, count, gpu = args[:5]
    out_fps = args[5] if len(args) > 5 else None
    timing = len(args) > 6 and bool(args[6])
    info = probe(path)
    W, H = info.scaled_size(max_side)
    ft = FrameTracker(W, H, gpu, timing)
    n = count
    out = {k: np.repeat(v[None], n, 0) for k, v in FrameTracker.empty().items()}
    tm = {}
    # Decode one frame *before* the chunk so camera motion at the boundary is known.
    pre = 1 if start > 0 else 0
    fps_in = out_fps or info.fps
    frames_it = read_frames(info, max_side, start - pre, count + pre, channels=ft.channels, out_fps=out_fps)
    while True:
        t0 = time.perf_counter()
        try:
            fi, frame = next(frames_it)
        except StopIteration:
            break
        li = fi - start
        if li < 0:
            ft.prime(frame)
            continue
        decode_ms = (time.perf_counter() - t0) * 1e3
        t_ms = int(round(fi * 1000.0 / fps_in)) + 1  # strictly increasing; 0 is the GPU self-test
        res = ft(frame, t_ms)
        for k, v in res.items():
            out[k][li] = v
        if timing:
            tm.setdefault("decode", []).append(decode_ms)
            for k, v in ft.last_ms.items():
                tm.setdefault(k, []).append(v)
    ft.close()
    if timing:
        out["_timing"] = tm
        out["_gpu"] = ft.gpu
    return start, out


# --------------------------------------------------------------------------- driver
def track_video(path: str, out_path: str, max_side: int = 1280, workers: int | None = None,
                gpu: bool | None = None, log=print) -> str:
    from .devices import mediapipe_gpu, summary
    if gpu is None:
        gpu = mediapipe_gpu()
    log(f"[track] devices: {summary()}")
    info = probe(path)
    W, H = info.scaled_size(max_side)
    n = info.n_frames
    if workers is None:
        # With the GPU doing inference, 2 processes keep it busy (one decodes/crops
        # while the other infers); more just queue up on the same GPU.
        workers = 2 if gpu else max(1, min(4, (os.cpu_count() or 4) // 2))
    # chunks of >= 60 frames so the per-chunk model load is amortised
    n_chunks = max(1, min(workers * 2, n // 60))
    bounds = np.linspace(0, n, n_chunks + 1).astype(int)
    jobs = [(path, max_side, int(a), int(b - a), gpu) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    log(f"[track] {os.path.basename(path)}: {n} frames @ {info.fps:.2f} fps, "
        f"{info.width}x{info.height} -> {W}x{H}, {len(jobs)} chunks on {workers} workers")
    t0 = time.time()
    parts = {}
    if workers == 1:
        for j in jobs:
            s, o = _track_chunk(j)
            parts[s] = o
    else:
        with ProcessPoolExecutor(workers) as ex:
            for s, o in ex.map(_track_chunk, jobs):
                parts[s] = o
                log(f"[track]   chunk @{s} done ({time.time() - t0:.1f}s)")
    keys = parts[jobs[0][2]].keys()
    merged = {k: np.concatenate([parts[j[2]][k] for j in jobs])[:n] for k in keys}
    # ffprobe's frame count can overshoot by a frame or two; trim trailing empties
    real = int(np.max(np.nonzero(~np.isnan(merged["pose_px"][:, 0, 0]) | (merged["cam"][:, 3] > 0))[0],
                      initial=n - 1)) + 1 if n else 0
    real = max(real, min(n, int(info.duration * info.fps) - 1))
    merged = {k: v[:real] for k, v in merged.items()}
    dt = time.time() - t0
    np.savez_compressed(out_path, **merged, fps=info.fps, size=np.array([W, H]), src_size=np.array([info.width, info.height]),
                        video=os.path.abspath(path), arkit=np.array(ARKIT))
    found = lambda a: int((~np.isnan(a)).reshape(len(a), -1).any(1).sum())
    log(f"[track] done in {dt:.1f}s ({real / dt:.1f} fps). body {found(merged['pose_px'])}/{real}, "
        f"face {found(merged['face_bs'])}/{real}, L-hand {found(merged['hand_px'][:, 0])}, "
        f"R-hand {found(merged['hand_px'][:, 1])}")
    return out_path
