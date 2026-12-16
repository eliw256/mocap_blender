"""Stage 2 - SOLVE: raw, noisy, gappy tracking  ->  a clean, complete "take".

The take is independent of any avatar. It describes the *human*: joint positions,
hand shapes, head rotation, face weights, gaze, visemes, world trajectory and foot
contacts. Stage 3 (inside Blender) retargets it onto a specific model, so one take
can be applied to any number of avatars without re-tracking.

How unseen body parts are inferred
----------------------------------
Every joint gets a confidence:  (is it inside the frame?) x (does the model say it's
visible?). For each limb segment we blend two directions:
    tracked  - what MediaPipe measured, and
    prior    - what that segment would do if relaxed: hanging under gravity with a
               slight natural bend (arms hang at the sides, shins hang from the knee,
               feet point forward).
The blend weight is the confidence, smoothed over time so limbs ease in and out of
view rather than popping. Chains are then rebuilt with constant bone lengths
(MediaPipe's limb lengths wobble frame to frame; real bones don't).

This one rule covers every case in the stock clips:
  * expressions.mp4 (head and shoulders): arms and legs hang naturally; the fists
    take over when they rise into frame.
  * excited.mp4 (mid-thigh up): legs are standing; the arms and phone gestures are
    tracked.
  * phone.mp4 (seated, feet cut off): thighs are tracked forward, shins hang from
    the knees, so the avatar sits.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import params as prm
from .filters import (frames, average_quat, fill_gaps, frame_from_axes, gap_distance, gauss_smooth,
                      hampel, lowpass, make_continuous, mat_to_quat, normalize, quat_angle,
                      quat_conj, quat_mul, quat_to_mat, slerp, smooth_quats, smoothstep)

# MediaPipe pose landmark indices (person's own left/right)
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB = 17, 18, 19, 20, 21, 22
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32

# Segments rebuilt from the torso outwards: (parent, child, prior-kind)
SEGMENTS = [
    (L_SH, L_EL, "upper"), (L_EL, L_WR, "fore"), (L_WR, L_INDEX, "handpt"), (L_WR, L_PINKY, "handpt"),
    (L_WR, L_THUMB, "thumbpt"),
    (R_SH, R_EL, "upper"), (R_EL, R_WR, "fore"), (R_WR, R_INDEX, "handpt"), (R_WR, R_PINKY, "handpt"),
    (R_WR, R_THUMB, "thumbpt"),
    (L_HIP, L_KNEE, "thigh"), (L_KNEE, L_ANK, "shin"), (L_ANK, L_HEEL, "heel"), (L_ANK, L_TOE, "toe"),
    (R_HIP, R_KNEE, "thigh"), (R_KNEE, R_ANK, "shin"), (R_ANK, R_HEEL, "heel"), (R_ANK, R_TOE, "toe"),
]
LEFT_JOINTS = {L_SH, L_EL, L_WR, L_PINKY, L_INDEX, L_THUMB, L_HIP, L_KNEE, L_ANK, L_HEEL, L_TOE}

# Typical adult segment lengths (m), used only when a segment is never seen.
TYPICAL_LEN = {"upper": 0.28, "fore": 0.25, "handpt": 0.085, "thumbpt": 0.06, "thigh": 0.42,
               "shin": 0.40, "heel": 0.07, "toe": 0.15}
TYPICAL_SHOULDER_W = 0.33

VISEMES = ["sil", "pp", "ff", "th", "dd", "kk", "ch", "ss", "nn", "rr", "aa", "e", "ih", "oh", "ou"]


def mp_to_blender(a: np.ndarray) -> np.ndarray:
    """MediaPipe camera axes (x right, y down, z away from camera) -> Blender world
    axes for a camera standing at -Y looking toward +Y (x right, y away, z up).
    A person facing the camera then faces -Y, which is Blender's 'front'."""
    return np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)


# ------------------------------------------------------------------ confidence
def joint_confidence(pose_px: np.ndarray, size) -> np.ndarray:
    W, H = size
    x, y = pose_px[..., 0], pose_px[..., 1]
    m = 0.02 * max(W, H)
    # 1 well inside the frame, fading to 0 just outside it
    inside = (smoothstep(-2 * m, m, x) * smoothstep(-2 * m, m, W - x) *
              smoothstep(-2 * m, m, y) * smoothstep(-2 * m, m, H - y))
    vis = np.minimum(np.nan_to_num(pose_px[..., 3]), np.nan_to_num(pose_px[..., 4]))
    return np.nan_to_num(inside) * smoothstep(0.25, 0.65, vis)


# ------------------------------------------------------------------ body
def body_frame(P):
    lat = normalize((P[:, L_SH] - P[:, R_SH]) + (P[:, L_HIP] - P[:, R_HIP]))
    up = normalize((P[:, L_SH] + P[:, R_SH]) / 2 - (P[:, L_HIP] + P[:, R_HIP]) / 2)
    fwd = normalize(np.cross(lat, up))
    return lat, up, fwd


def prior_direction(kind, side, lat, up, fwd, parent_dir):
    """Relaxed-pose direction for a segment. side=+1 left, -1 right."""
    down = np.array([0.0, 0.0, -1.0])
    s = side * lat
    # keep 'forward' horizontal so a leaning torso doesn't swing hanging limbs
    f = normalize(fwd * np.array([1, 1, 0]) + 1e-6)
    if kind == "upper":
        d = down + 0.22 * s + 0.05 * f
    elif kind == "fore":
        d = down + 0.35 * f + 0.06 * s
    elif kind in ("handpt",):
        d = parent_dir
    elif kind == "thumbpt":
        d = normalize(parent_dir) + 0.6 * f
    elif kind == "thigh":
        d = down + 0.08 * s
    elif kind == "shin":
        d = down + 0.02 * s
    elif kind == "heel":
        d = down * 0.6 - 0.5 * f
    elif kind == "toe":
        d = 0.9 * f + 0.35 * down
    else:
        d = down
    return normalize(np.broadcast_to(d, lat.shape))


# MediaPipe left/right twins: eyes, ears, mouth corners, then every limb landmark.
_LR = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(a, a + 1) for a in range(11, 33, 2)]
_PERM = np.arange(33)
for _a, _b in _LR:
    _PERM[_a], _PERM[_b] = _b, _a


def _head_forward(trk):
    """Unit forward vector of the face (Blender axes) per frame, NaN when no face."""
    fm = trk["face_mat"].astype(np.float64)
    R = fm[:, :3, :3] / np.maximum(np.linalg.norm(fm[:, :3, :3], axis=1, keepdims=True), 1e-9)
    R = np.einsum("ij,njk,lk->nil", _GL_TO_BL, R, _GL_TO_BL)
    return -R[:, :, 1]


def fix_pose_flips(trk, log=print):
    """Undo MediaPipe's front/back and left/right confusions - over the WHOLE clip.

    From one image, a body seen from the front and from the back look alike, and
    MediaPipe re-guesses every frame. On dance.mp4 it swapped the dancer's left and
    right shoulders every few frames while she faced the camera the entire time.

    Each frame has four possible readings (as tracked / left-right swapped /
    front-back mirrored / both). Instead of choosing greedily frame by frame (which
    gets stuck once it starts on the wrong reading) we choose the best *sequence*
    with the Viterbi algorithm:
        total cost = sum over frames of  'how implausible is this reading'
                   + sum over neighbours of 'how far did the body jump'
    Implausibility comes from evidence MediaPipe's body model ignores:
      * the face tracker knows which eye is which - when the face is visible, the
        person's left shoulder/hip must be on the same image side as their left eye;
      * the head can't face more than ~100 degrees away from the chest.
    A real turn is gradual and keeps continuity cheap; a glitch is not.
    """
    world = trk["pose_world"].astype(np.float64)
    px = trk["pose_px"].astype(np.float64)
    face = trk["face_px"].astype(np.float64)
    n = len(world)
    per_frame = 30.0 / float(trk.get("fps", 30.0))
    anchor_fwd = _torso_fwd(trk["anchor_P"].astype(np.float64)) if "anchor_P" in trk else None
    head_f = _head_forward(trk)
    limbs = list(range(11, 33))
    mirror = np.array([1, 1, -1.0])
    states = [(False, False), (True, False), (False, True), (True, True)]
    valid = ~np.isnan(world[:, 0, 0])

    # every candidate reading of every frame at once: (n, 4, 33, ...)
    Wc = np.stack([world, world[:, _PERM], world * mirror, world[:, _PERM] * mirror], 1)
    Qc = np.stack([px, px[:, _PERM], px, px[:, _PERM]], 1)
    sam_v = trk.get("sam_valid")
    # A 'face' found while SAM 3D Body says the nose is BEHIND the ears is the back of
    # the head (aist_PO_basic 151: a dancer walking away; the false face's eye sides
    # outvoted SAM and turned the body around for 9 frames). Facing the camera the nose
    # is ~12 cm in front of the ears, walking away 8-13 cm behind.
    back_of_head = np.zeros(n, bool)
    nose_d = world[:, 0, 2] - (world[:, 7, 2] + world[:, 8, 2]) / 2
    if sam_v is not None:
        back_of_head = np.asarray(sam_v, bool)[:n] & (nose_d > 0.04)
    else:
        # Without SAM 3D Body, MediaPipe's and RTMW3D's own depths vote. Both get facing
        # right on AIST's back views (nose ~10 cm behind the ears; facing the camera ~8-11
        # cm in front), where a handful of false faces had turned whole clips around
        # (aist2_PO_sFM_c05: every frame left/right swapped).
        votes = [nose_d]
        if "rtm" in trk:
            r = trk["rtm"].astype(np.float64)
            votes.append(r[:, 0, 2] - (r[:, 3, 2] + r[:, 4, 2]) / 2)
        st = np.stack(votes)
        cnt = np.isfinite(st).sum(0)
        back_of_head = np.nansum(st, 0) / np.maximum(cnt, 1) > 0.04

    # unary cost of each reading (vectorised; same terms as one frame at a time)
    U = np.tile(np.array([0.02 * sum(st_) for st_ in states]), (n, 1))
    if sam_v is not None:
        U += np.where(np.asarray(sam_v, bool)[:n, None] & (np.arange(4) != 0)[None], 1.5, 0.0)  # SAM rarely flips
    with np.errstate(invalid="ignore"):
        # the face tracker knows which eye is which: the person's left shoulder/hip must be
        # on the same image side as their left eye (unless that face is the back of a head)
        eye_side = np.where(~np.isnan(face[:, 0, 0]) & ~back_of_head,
                            np.sign(face[:, 263, 0] - face[:, 33, 0]), 0.0)
        tor = np.linalg.norm((Qc[..., 11, :2] + Qc[..., 12, :2]) / 2 - (Qc[..., 23, :2] + Qc[..., 24, :2]) / 2,
                             axis=-1) + 1e-6
        for a_, b_ in ((L_SH, R_SH), (L_HIP, R_HIP)):
            dx = (Qc[..., a_, 0] - Qc[..., b_, 0]) / tor
            U += np.where(eye_side[:, None] != 0, 1.5 * np.maximum(0.0, -dx * eye_side[:, None]), 0.0)
        # the head can't face more than ~100 degrees away from the chest
        BB = mp_to_blender(Wc)
        hf_ok = ~np.isnan(head_f[:, 0]) & ~((sam_v is None) & back_of_head)
        fwd = _torso_fwd(BB)
        dot = (normalize(fwd[..., [0, 1]]) * normalize(head_f[:, None, [0, 1]])).sum(-1)
        U += np.where(hf_ok[:, None], np.maximum(0.0, -dot - 0.2), 0.0)
        if anchor_fwd is not None:
            # SAM 3D Body (an anchor frame) says which way the torso faces
            ad = (fwd * anchor_fwd[:, None]).sum(-1)
            U += np.where(np.isfinite(anchor_fwd[:, :1]), 3.0 * np.maximum(0.0, -ad), 0.0)
    U = np.where(valid[:, None], U * per_frame, 0.0)   # tuned at 30 fps: same weight per second

    # Viterbi over valid frames; transition = how far the body jumps between readings
    idx = np.nonzero(valid)[0]
    if len(idx) == 0:
        return trk
    W0, W1 = Wc[idx[:-1]][:, :, None, limbs], Wc[idx[1:]][:, None, :, limbs]
    Q0, Q1 = Qc[idx[:-1]][:, :, None, limbs, :2], Qc[idx[1:]][:, None, :, limbs, :2]
    tor0 = np.linalg.norm(Qc[idx[:-1], :, 11, :2] - Qc[idx[:-1], :, 23, :2], axis=-1) + 1e-6
    T_all = (np.linalg.norm(W1 - W0, axis=-1).mean(-1) * 4.0
             + 0.5 * np.linalg.norm(Q1 - Q0, axis=-1).mean(-1) / tor0[:, :, None])
    D = U[idx[0]].copy()
    back = np.zeros((len(idx), 4), int)
    for t in range(1, len(idx)):
        tot = D[:, None] + T_all[t - 1]
        back[t] = tot.argmin(0)
        D = tot.min(0) + U[idx[t]]
    path = np.zeros(len(idx), int)
    path[-1] = int(D.argmin())
    for t in range(len(idx) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    out_w, out_px = world.copy(), px.copy()
    out_w[idx] = Wc[idx, path]
    out_px[idx] = Qc[idx, path]
    lr_n = int(sum(states[k][0] for k in path))
    dm_n = int(sum(states[k][1] for k in path))
    if lr_n or dm_n:
        log(f"[solve] fixed pose flips (whole-clip Viterbi): {lr_n} left/right, {dm_n} front/back frames")
    trk["pose_world"] = out_w.astype(np.float32)
    trk["pose_px"] = out_px.astype(np.float32)
    return trk


# RTMW (COCO-WholeBody) index -> MediaPipe pose index, for the joints both models have
_RTM2MP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24,
           13: 25, 14: 26, 15: 27, 16: 28, 17: 31, 19: 29, 20: 32, 22: 30,
           91 + 17: 17, 91 + 5: 19, 91 + 2: 21, 112 + 17: 18, 112 + 5: 20, 112 + 2: 22}
_RTM_LR = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]
RTM_BODY_N = 23                     # COCO-WholeBody body (0-16) + feet (17-22)
RTM_LIMB0 = 5                       # 0-4 are the face (nose, eyes, ears)


# SAM 3D Body (MHR-70 keypoints) -> MediaPipe pose index
_SAM2MP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 62: 15, 41: 16, 9: 23, 10: 24,
           11: 25, 12: 26, 13: 27, 14: 28, 17: 29, 20: 30, 15: 31, 18: 32,
           61: 17, 40: 18, 49: 19, 28: 20, 43: 21, 22: 22}
# MHR hand keypoints -> MediaPipe 21-point hand order (wrist, thumb CMC..tip, index MCP..tip, ...)
_SAM_HAND = {
    0: [62, 45, 44, 43, 42, 49, 48, 47, 46, 53, 52, 51, 50, 57, 56, 55, 54, 61, 60, 59, 58],   # left
    1: [41, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29, 36, 35, 34, 33, 40, 39, 38, 37],   # right
}


def apply_sam3d(trk, sam, log=print):
    """Make SAM 3D Body's 3D the body estimate.

    SAM 3D Body fits a complete body model to each frame, inferring parts that are
    hidden or outside the frame from everything else it sees. Its keypoints use the
    same camera axes as MediaPipe's 3D (x right, y down, z away), so they drop in:
    hip-centred to match MediaPipe's convention. Adding its camera translation gives
    each joint's true position in front of the camera, used later for depth."""
    v = sam["valid"].astype(bool)
    n = len(trk["pose_world"])
    # SAM's 2D points and focal length are in its own working frame; bring them into
    # the track's pixel frame if the two were run at different sizes.
    sx = sy = 1.0
    if "size" in sam and "size" in trk:
        sx, sy = (float(t) / float(s_) for t, s_ in zip(trk["size"], sam["size"]))
        if abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3:
            log(f"[solve] SAM 3D Body ran at {sam['size'][0]}x{sam['size'][1]}, track at "
                f"{trk['size'][0]}x{trk['size'][1]}: rescaling its 2D points")
    v = v[:n] if len(v) >= n else np.r_[v, np.zeros(n - len(v), bool)]
    kp = np.full((n, 70, 3), np.nan)
    kp[: len(sam["kp3d"])] = sam["kp3d"][:n]
    world = trk["pose_world"].astype(np.float64).copy()
    hip = (kp[:, 9] + kp[:, 10]) / 2
    for si, mi in _SAM2MP.items():
        world[v, mi] = kp[v, si] - hip[v]
    for mi, src in ((1, 2), (3, 2), (4, 5), (6, 5), (9, 0), (10, 0)):   # eye corners, mouth ~ eyes/nose
        world[v, mi] = world[v, src]
    trk["pose_world"] = world.astype(np.float32)
    # Align MediaPipe's 2D left/right labels with SAM 3D Body's own 2D keypoints, so
    # the 2D and 3D always agree on which side is which.
    if "kp2d" in sam:
        k2 = np.full((n, 70, 2), np.nan)
        k2[: len(sam["kp2d"])] = sam["kp2d"][:n] * np.array([sx, sy])
        px = trk["pose_px"].astype(np.float64).copy()
        swaps = 0
        pairs = [(5, 6, 11, 12), (7, 8, 13, 14), (62, 41, 15, 16), (9, 10, 23, 24), (11, 12, 25, 26), (13, 14, 27, 28)]
        for f in np.nonzero(v)[0]:
            if np.isnan(px[f, 0, 0]):
                continue
            keep = sum(np.linalg.norm(px[f, ml, :2] - k2[f, sl]) + np.linalg.norm(px[f, mr, :2] - k2[f, sr])
                       for sl, sr, ml, mr in pairs)
            swap = sum(np.linalg.norm(px[f, mr, :2] - k2[f, sl]) + np.linalg.norm(px[f, ml, :2] - k2[f, sr])
                       for sl, sr, ml, mr in pairs)
            if swap < 0.7 * keep:
                px[f] = px[f][_PERM]
                swaps += 1
        trk["pose_px"] = px.astype(np.float32)
        if swaps:
            log(f"[solve] aligned MediaPipe 2D sides with SAM 3D Body on {swaps} frames")
    cam = np.full((n, 3), np.nan)
    cam[: len(sam["cam_t"])] = sam["cam_t"][:n]
    trk["sam_hip_cam"] = (hip + cam).astype(np.float32)          # metres, camera axes
    trk["sam_focal"] = float(np.nanmedian(sam["focal"])) * (sx * sy) ** 0.5
    trk["sam_valid"] = v
    hands = np.full((n, 2, 21, 3), np.nan)
    for side, idx in _SAM_HAND.items():
        hands[v, side] = kp[v][:, idx] - kp[v][:, idx[:1]]
    trk["sam_hands"] = hands.astype(np.float32)
    log(f"[solve] SAM 3D Body: full-body 3D on {v.sum()}/{n} frames is the body estimate")
    return trk


HAND_CALIB_DEG = float(os.environ.get("MOCAP_HAND_CALIB_DEG", "80"))   # tracked wrist vs. arm-based guess
HAND_SPIKE_DEG = float(os.environ.get("MOCAP_HAND_SPIKE_DEG", "40"))   # tracked wrist vs. its smooth curve
# Which hand readings must pass the wrist-angle gates (vs. the arm, vs. a smooth curve):
# "all" or only the backup "fills" (RTMW3D, SAM 3D Body). Offline keeps "all": at 30 fps with
# look-ahead smoothing the gates cost little and dropping them made 8% of seen frames turn
# faster than 900 deg/s. Live (incremental.py) uses "fills": at 10 fps the gates threw away
# a third of the clearly seen hands (finger error 0.18 -> 0.09 without them).
HAND_GATE = os.environ.get("MOCAP_HAND_GATE", "all")
HAND_GATE_LIVE = os.environ.get("MOCAP_HAND_GATE_LIVE", "fills")
CONFIRM_TURNS = os.environ.get("MOCAP_CONFIRM_TURNS", "half")         # live wrist turns > 900 deg/s: half|hold|off
UNMIRROR_HANDS = os.environ.get("MOCAP_UNMIRROR_HANDS", "1") == "1"   # 0 = old behaviour (for A/B)

ANCHOR_W = 5.0          # cost of a depth reading that disagrees with a SAM anchor frame
ANCHOR_TRUST_MP = 0.1   # with anchors, how much the depth fixer still trusts MediaPipe's own sign
ANCHOR_CALIBRATE = os.environ.get("MOCAP_ANCHOR_CAL", "0") == "1"   # bone lengths, metres-per-pixel from anchors (more accurate, less clean)


def add_sam_anchors(trk, sam, log=print):
    """Sparse SAM 3D Body (live: one frame now and then, arriving late) as EVIDENCE, not
    as the body: swapping SAM's 3D in on a few frames makes the skeleton jump between two
    estimates (measured: worse than no SAM at all). Instead its body on those frames
    (Blender axes, hip-centred, NaN elsewhere) tells the flip fixers which way the body
    faces and which way each limb points in depth; continuity carries that forward."""
    v = np.asarray(sam["valid"], bool)
    n = len(trk["pose_world"])
    v = v[:n] if len(v) >= n else np.r_[v, np.zeros(n - len(v), bool)]
    kp = np.full((n, 70, 3), np.nan)
    kp[: len(sam["kp3d"])] = sam["kp3d"][:n]
    w = np.full((n, 33, 3), np.nan)
    hip = (kp[:, 9] + kp[:, 10]) / 2
    for si, mi in _SAM2MP.items():
        w[v, mi] = kp[v, si] - hip[v]
    trk["anchor_P"] = mp_to_blender(w).astype(np.float32)
    log(f"[solve] SAM 3D Body anchors on {int(v.sum())}/{n} frames")
    return trk


def _torso_fwd(bb):
    """Forward direction of a body (Blender axes, (..., 33, 3))."""
    lat = (bb[..., L_SH, :] - bb[..., R_SH, :]) + (bb[..., L_HIP, :] - bb[..., R_HIP, :])
    up = (bb[..., L_SH, :] + bb[..., R_SH, :] - bb[..., L_HIP, :] - bb[..., R_HIP, :]) / 2
    return normalize(np.cross(lat, up))


def fuse_wholebody(trk, log=print):
    """Combine MediaPipe with RTMW3D, joint by joint.

    Each model reports a confidence per joint. Where both are confident and agree,
    their 2D positions are averaged by confidence. Where they disagree, the more
    confident one wins. The fused confidence is the larger of the two, which is what
    fixes 'losing the arms' at the end of winner.mp4: MediaPipe placed the raised
    wrists correctly but reported visibility 0.16, while RTMW was 75% sure.
    Each model's depth is kept too, so both can vote on in-front-or-behind later."""
    if "rtm" not in trk or np.isnan(trk["rtm"]).all():
        trk["rtm_z33"] = np.full(trk["pose_px"].shape[:2], np.nan, np.float32)
        return trk
    px = trk["pose_px"].astype(np.float64).copy()
    rtm = trk["rtm"].astype(np.float64).copy()
    n = len(px)
    # RTMW's scores live in 0..1; a score above that on a shoulder, elbow, wrist, hip or
    # leg joint marks a failed frame. On phone.mp4 such frames put an ankle at torso height
    # and moved the hips and elbows 60-140 px for one frame, which dropped the live avatar
    # 29 cm. Face points are left out of the test: on close-ups RTMW scores the eyes above
    # 1 while they sit 5 px from MediaPipe. A failed frame is dropped whole (body, face and
    # hands), and MediaPipe stands alone for it.
    with np.errstate(invalid="ignore"):
        sc = rtm[:, RTM_LIMB0:RTM_BODY_N, 3]
        failed = np.nanmax(np.where(np.isnan(sc), -1, sc), axis=1) > 1.0
    rtm[failed] = np.nan                 # the whole frame: body, feet, face and hands
    # RTMW can swap sides too: align its labels with MediaPipe's (already
    # flip-corrected over the whole clip) wherever swapping fits better.
    keep = np.zeros(n)
    swap = np.zeros(n)
    nrm = lambda v: np.sqrt((v * v).sum(-1))
    for a, b in _RTM_LR[:6]:
        ma, mb = _RTM2MP[a], _RTM2MP[b]
        keep = keep + (nrm(rtm[:, a, :2] - px[:, ma, :2]) + nrm(rtm[:, b, :2] - px[:, mb, :2]))
        swap = swap + (nrm(rtm[:, b, :2] - px[:, ma, :2]) + nrm(rtm[:, a, :2] - px[:, mb, :2]))
    with np.errstate(invalid="ignore"):
        sel = ~np.isnan(rtm[:, 0, 0]) & ~np.isnan(px[:, 0, 0]) & (swap < 0.7 * keep)
    for a, b in _RTM_LR:
        rtm[sel, a], rtm[sel, b] = rtm[sel, b].copy(), rtm[sel, a].copy()
    l_hand, r_hand = rtm[sel, 91:112].copy(), rtm[sel, 112:133].copy()
    rtm[sel, 91:112], rtm[sel, 112:133] = r_hand, l_hand
    swaps = int(sel.sum())
    z33 = np.full((n, 33), np.nan)
    agree = disagree = 0
    # Joint by joint in _RTM2MP order, batched: a batch ends after each torso joint
    # (11, 12, 23, 24) is updated, because the torso size the later joints are judged by
    # is measured from the already-fused torso (same results as one joint at a time).
    items = list(_RTM2MP.items())
    batches, cur = [], []
    for ri, mi in items:
        cur.append((ri, mi))
        if mi in (L_SH, R_SH, L_HIP, R_HIP):
            batches.append(cur)
            cur = []
    batches.append(cur)
    for batch in batches:
        if not batch:
            continue
        ris = [ri for ri, _ in batch]
        mis = [mi for _, mi in batch]
        R, M = rtm[:, ris], px[:, mis]                       # (n, b, 4) / (n, b, 5)
        r_ok = ~np.isnan(R[..., 0])
        m_ok = ~np.isnan(M[..., 0])
        wm = np.where(m_ok, np.minimum(np.nan_to_num(M[..., 3]), np.nan_to_num(M[..., 4])), 0)
        wr = np.where(r_ok, np.nan_to_num(R[..., 3]), 0)
        tor = np.linalg.norm(np.nan_to_num((px[:, 11, :2] + px[:, 12, :2]) / 2 - (px[:, 23, :2] + px[:, 24, :2]) / 2), axis=1) + 1
        Rn, Mn = np.nan_to_num(R[..., :2]), np.nan_to_num(M[..., :2])
        d = np.linalg.norm(Rn - Mn, axis=-1)
        far = (d > 0.18 * tor[:, None]) & r_ok & m_ok
        both = r_ok & m_ok
        avg = (wm[..., None] * Mn + wr[..., None] * Rn) / np.maximum(wm + wr, 1e-6)[..., None]
        pick = np.where((wr > wm)[..., None], Rn, Mn)
        new = np.where(far[..., None], pick, avg)
        new = np.where((~m_ok & r_ok)[..., None], R[..., :2], new)
        upd = both | (~m_ok & r_ok)
        c = np.maximum(wm, wr)
        for j, mi in enumerate(mis):
            u = upd[:, j]
            px[u, mi, :2] = new[u, j]
            px[u, mi, 3] = c[u, j]
            px[u, mi, 4] = np.maximum(np.nan_to_num(px[u, mi, 4]), wr[u, j])
            z33[:, mi] = np.where(r_ok[:, j], R[:, j, 2], np.nan)
        agree += int((both & ~far).sum())
        disagree += int(far.sum())
    trk["pose_px"] = px.astype(np.float32)
    trk["rtm"] = rtm.astype(np.float32)
    trk["rtm_z33"] = z33.astype(np.float32)
    log(f"[solve] fused MediaPipe + RTMW3D: {agree} joint-frames agree, {disagree} disagree "
        f"(more confident model wins), {swaps} RTMW side swaps aligned")
    return trk


def level_camera(trk, log=print):
    """Remove camera tilt. MediaPipe's 3D is in camera axes, so a camera aimed slightly
    down makes an upright person look like they lean toward it (every stock clip read
    8-13 deg 'forward lean'). Gravity estimate: the direction from the ankles to the
    hips in frames where the legs are visible and straight; if they're never visible,
    half the median spine lean (people do lean a little). The tilt is then rotated
    out of everything measured in 3D."""
    w = trk["pose_world"].astype(np.float64)
    px = trk["pose_px"]
    ok = ~np.isnan(w[:, 0, 0])
    vis = lambda j: np.nan_to_num(np.minimum(px[:, j, 3], px[:, j, 4]))
    hip = (w[:, 23] + w[:, 24]) / 2
    ank = (w[:, 27] + w[:, 28]) / 2
    knee = (w[:, 25] + w[:, 26]) / 2
    leg = hip - ank
    straight = np.einsum("ij,ij->i", normalize(hip - knee), normalize(knee - ank)) > 0.97
    legs_ok = ok & straight & (np.minimum.reduce([vis(j) for j in (23, 24, 27, 28)]) > 0.7)
    if legs_ok.sum() > 10:
        v = leg[legs_ok]
        src = "standing legs"
        k = 1.0
    else:
        v = ((w[:, 11] + w[:, 12]) / 2 - hip)[ok]
        src = "spine (no straight legs visible)"
        k = 0.5
        # A seated person really does lean forward; don't mistake that for camera
        # tilt. Seated = thighs closer to horizontal than vertical (SAM 3D Body
        # infers the legs even when they're out of frame).
        th = normalize(knee - hip)[ok]
        if np.median(np.abs(th[:, 1])) < 0.6:          # MP axes: y is vertical
            k = 0.0
            src = "none (person is seated)"
    # MP axes: y down, z away. Lean of 'up' toward +z (away) is atan2(z, -y).
    pitch = float(np.median(np.arctan2(v[:, 2], -v[:, 1]))) * k
    pitch = float(np.clip(pitch, np.radians(-20), np.radians(20)))
    c, s_ = np.cos(-pitch), np.sin(-pitch)
    R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])      # rotation about the camera x axis

    def rot(a):
        return np.einsum("ij,...j->...i", R, a)
    trk["pose_world"] = rot(w).astype(np.float32)
    trk["hand_world"] = rot(trk["hand_world"].astype(np.float64)).astype(np.float32)
    # face matrix lives in OpenGL camera axes (y up, z toward camera); same rotation
    # about x, with the sign of the angle flipped because y and z are both flipped
    fm = trk["face_mat"].astype(np.float64)
    Rg = np.array([[1, 0, 0], [0, c, s_], [0, -s_, c]])
    fm[:, :3, :3] = np.einsum("ij,njk->nik", Rg, fm[:, :3, :3])
    trk["face_mat"] = fm.astype(np.float32)
    trk["camera_pitch_deg"] = np.degrees(pitch)
    log(f"[solve] camera tilt {np.degrees(pitch):+.1f} deg removed (from {src})")
    return trk


def stabilize_lateral(P, fps):
    """Hip and shoulder lines: trust each frame's direction in proportion to its length.

    When someone turns side-on, MediaPipe's depth guess collapses and the 20 cm hip
    line can shrink to 6 cm, so its direction (which decides which way the pelvis
    faces) becomes noise. We take the direction from a confidence-weighted average
    over neighbouring frames (long lines count, short ones barely), then rebuild both
    joints around their midpoint at the median width."""
    P = P.copy()
    for a, b in ((L_HIP, R_HIP), (L_SH, R_SH), (L_EAR, R_EAR)):
        v = P[:, a] - P[:, b]
        L = np.linalg.norm(v, axis=1)
        width = np.median(L)
        w = smoothstep(0.35 * width, 0.75 * width, L)[:, None] + 1e-3
        d = gauss_smooth(normalize(v) * w, 3.0, fps) / gauss_smooth(w, 3.0, fps)
        d = normalize(d)
        mid = (P[:, a] + P[:, b]) / 2
        P[:, a] = mid + d * width / 2
        P[:, b] = mid - d * width / 2
    return P


_TORSO_SEGS = [(L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP)]
_LIMB_SEGS = [(L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
              (L_HIP, L_KNEE), (L_KNEE, L_ANK), (R_HIP, R_KNEE), (R_KNEE, R_ANK)]


def reject_collapsed(P, valid, log=print):
    """Bone-length sanity check. Real bones don't change length, so when MediaPipe's
    3D guess collapses (on dance.mp4 the shoulder line shrank from 29 cm to 9 cm for
    two frames and the elbow dropped below the shoulder), the measured lengths give
    it away. Torso collapse discards the whole frame; a bad limb segment discards
    that segment's outer joint. Discarded samples are bridged from the good frames
    on either side."""
    P = P.copy()
    n = len(P)
    bad_frame = np.zeros(n, bool)
    bad_joint = np.zeros((n, 33), bool)
    for a, b in _TORSO_SEGS:
        L = np.linalg.norm(P[:, a] - P[:, b], axis=1)
        r = L / max(np.median(L[valid]), 1e-6)
        bad_frame |= (r < 0.6) | (r > 1.5)
    for a, b in _LIMB_SEGS:
        L = np.linalg.norm(P[:, a] - P[:, b], axis=1)
        r = L / max(np.median(L[valid]), 1e-6)
        bad_joint[:, b] |= (r < 0.55) | (r > 1.6)
    good = valid & ~bad_frame
    if good.sum() > 10 and bad_frame.any():
        P = fill_gaps(P, good)
    for j in range(33):
        g = good & ~bad_joint[:, j]
        if g.sum() > 10 and (bad_joint[:, j] & good).any():
            P[:, j] = fill_gaps(P[:, j], g)
    nb = int((bad_frame & valid).sum())
    nj = int((bad_joint & good[:, None]).sum())
    if nb or nj:
        log(f"[solve] bone-length check: {nb} collapsed frames, {nj} bad limb samples bridged")
    return P


# limb segments in parent->child order, with every joint further down each chain
_CHAINS = [
    (L_SH, L_EL, [L_EL, L_WR, L_INDEX, L_PINKY, L_THUMB]), (L_EL, L_WR, [L_WR, L_INDEX, L_PINKY, L_THUMB]),
    (R_SH, R_EL, [R_EL, R_WR, R_INDEX, R_PINKY, R_THUMB]), (R_EL, R_WR, [R_WR, R_INDEX, R_PINKY, R_THUMB]),
    (L_HIP, L_KNEE, [L_KNEE, L_ANK, L_HEEL, L_TOE]), (L_KNEE, L_ANK, [L_ANK, L_HEEL, L_TOE]),
    (R_HIP, R_KNEE, [R_KNEE, R_ANK, R_HEEL, R_TOE]), (R_KNEE, R_ANK, [R_ANK, R_HEEL, R_TOE]),
]
_END_SEGS = [
    # lift_from_2d also rebuilds the end segments: MediaPipe's 3D is worst exactly here (measured against the 2D,
    # hand points 19-51 deg off, heels 30-36 deg; SAM 3D Body ~10), while the 2D sees them
    # well. Lifting them took no-SAM fidelity from 15.2 to 6.2 deg (SAM 3D Body: 8.0).
    (L_WR, L_INDEX, [L_INDEX]), (L_WR, L_PINKY, [L_PINKY]), (L_WR, L_THUMB, [L_THUMB]),
    (R_WR, R_INDEX, [R_INDEX]), (R_WR, R_PINKY, [R_PINKY]), (R_WR, R_THUMB, [R_THUMB]),
    (L_ANK, L_HEEL, [L_HEEL]), (L_ANK, L_TOE, [L_TOE]), (R_ANK, R_HEEL, [R_HEEL]), (R_ANK, R_TOE, [R_TOE]),
]


def lift_from_2d(P, px, conf2d, valid, fps, log=print, rtm_z=None, anchor=None):
    """Weak-perspective lifting (Taylor 2000): rebuild each limb from the 2D image.

    MediaPipe's 2D keypoints are far more accurate than its 3D guess (measured: a
    forearm whose 3D direction pointed right while the wrist was plainly left of the
    elbow in the image). So for every limb segment:
      * its direction across the image plane comes from the 2D points,
      * its length in the image, compared with the true bone length, says how much
        it points toward/away from the camera:  depth = sqrt(L^2 - l^2),
      * only the SIGN of that depth (in front or behind) is taken from MediaPipe's
        3D - and fix_depth_flips() then makes that sign consistent over the clip.
    Blended by 2D confidence, so occluded joints keep the 3D/prior estimate."""
    P = P.copy()
    n = len(P)
    q = fill_gaps(px[..., :2].astype(np.float64))
    # metres per pixel at the body, from torso + shoulder segments, smoothed in time
    segs = [(L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP)]
    wl = sum(np.linalg.norm(P[:, a] - P[:, b], axis=1) for a, b in segs)
    pl = sum(np.linalg.norm(q[:, a] - q[:, b], axis=1) for a, b in segs)
    mpp = gauss_smooth(hampel(wl / np.maximum(pl, 1), frames(5, fps), 2.5), 1.0, fps)
    lengths_a = {}
    if anchor is not None and ANCHOR_CALIBRATE:
        # SAM 3D Body's body size is far better than MediaPipe's: rescale metres-per-pixel
        # by their torso ratio on the anchor frames, and take bone lengths from SAM
        wa = sum(np.linalg.norm(anchor[:, a] - anchor[:, b], axis=1) for a, b in segs)
        r = wa / np.maximum(wl, 1e-6)
        if np.isfinite(r).sum() >= 2:
            mpp = mpp * float(np.nanmedian(r))
        for p_, c_, _k in _CHAINS + _END_SEGS:
            la = np.linalg.norm(anchor[:, c_] - anchor[:, p_], axis=1)
            if np.isfinite(la).sum() >= 2:
                lengths_a[(p_, c_)] = float(np.nanmedian(la))
    changed = 0
    # Torso first: a body bending toward the camera looks SHORT in the image (excited.mp4
    # leans in while crouching); its known length says by how much. The hip centre is the
    # pivot; shoulders, head and both arms move with the corrected torso.
    hip_c = (P[:, L_HIP] + P[:, R_HIP]) / 2
    sh_c = (P[:, L_SH] + P[:, R_SH]) / 2
    v = sh_c - hip_c
    Lw = np.linalg.norm(v, axis=1)
    L = float(np.median(Lw[valid])) if valid.any() else float(np.median(Lw))
    qh_ = (q[:, L_HIP] + q[:, R_HIP]) / 2
    qs_ = (q[:, L_SH] + q[:, R_SH]) / 2
    u = qs_ - qh_
    x, z = u[:, 0] * mpp, -u[:, 1] * mpp
    l = np.minimum(np.hypot(x, z), L)
    sc = l / np.maximum(np.hypot(x, z), 1e-9)
    x, z = x * sc, z * sc
    vote = v[:, 1] + (np.nan_to_num(rtm_z[:, 11] + rtm_z[:, 12] - rtm_z[:, 23] - rtm_z[:, 24]) / 2 if rtm_z is not None else 0)
    if anchor is not None:                       # SAM 3D Body's torso depth outvotes both
        a = (anchor[:, L_SH, 1] + anchor[:, R_SH, 1] - anchor[:, L_HIP, 1] - anchor[:, R_HIP, 1]) / 2
        vote = np.where(np.isfinite(a), a * 10, vote)
    depth = np.sign(vote + 1e-9) * np.sqrt(np.maximum(L * L - l * l, 0))
    v2 = np.stack([x, depth, z], 1)
    w = np.minimum.reduce([conf2d[:, j] for j in (L_SH, R_SH, L_HIP, R_HIP)])[:, None] * 0.8
    new = normalize(w * normalize(v2) + (1 - w) * normalize(v)) * Lw[:, None]
    delta = new - v
    upper = list(range(0, 23))
    P[:, upper] += delta[:, None, :]
    for p, c, kids in _CHAINS + _END_SEGS:
        v = P[:, c] - P[:, p]
        Lw = np.linalg.norm(v, axis=1)
        L = float(np.median(Lw[valid])) if valid.any() else float(np.median(Lw))
        L = lengths_a.get((p, c), L)
        u = q[:, c] - q[:, p]
        x = u[:, 0] * mpp
        z = -u[:, 1] * mpp
        l = np.hypot(x, z)
        over = l > L
        scale = np.where(over, L / np.maximum(l, 1e-9), 1.0)
        x, z, l = x * scale, z * scale, np.minimum(l, L)
        vote = v[:, 1].copy()                       # MediaPipe's depth difference (m)
        if rtm_z is not None:
            dz = rtm_z[:, c] - rtm_z[:, p]               # RTMW3D's depth difference (m)
            vote = vote + np.nan_to_num(dz)              # two independent votes
        if anchor is not None:                           # SAM 3D Body outvotes both
            a = anchor[:, c, 1] - anchor[:, p, 1]
            vote = np.where(np.isfinite(a), a * 10, vote)
        depth = np.sign(vote + 1e-9) * np.sqrt(np.maximum(L * L - l * l, 0))
        v2 = np.stack([x, depth, z], 1)
        w = np.minimum(conf2d[:, p], conf2d[:, c])[:, None] * 0.9
        new = normalize(w * normalize(v2) + (1 - w) * normalize(v)) * Lw[:, None]
        delta = new - v
        for k in kids:
            P[:, k] += delta
        changed += int((w[:, 0] > 0.5).sum())
    log(f"[solve] 2D-anchored limb lifting on {changed} segment-frames")
    return P


def fix_depth_flips(P, log=print, fps=30.0, anchor=None):
    """When a limb points nearly at (or away from) the camera, one image can't tell
    whether the far end is in front of or behind the near end, and MediaPipe flips
    its guess frame to frame (measured: forearms swinging 124 deg in one frame).

    For each limb segment there are two readings per frame: as tracked, or with its
    depth component mirrored (same image, other side of the joint). Viterbi picks
    the sequence that turns least over the whole clip; a small cost keeps
    MediaPipe's own reading when both are equally smooth. Corrections are carried
    down the chain (fixing the elbow moves the wrist and hand with it)."""
    P = P.copy()
    n = len(P)
    flips = 0
    mirror = np.array([1.0, -1.0, 1.0])      # Blender Y is depth from the camera
    for p, c, kids in _CHAINS:
        v = P[:, c] - P[:, p]
        cand = np.stack([v, v * mirror], 1)              # (n, 2, 3)
        d = normalize(cand)
        L = np.linalg.norm(v, axis=1) + 1e-9
        U = np.zeros((n, 2))
        U[:, 1] = 0.15 + 2.0 * np.abs(v[:, 1]) / L       # flipping a strongly-deep segment is a big claim
        U *= 30.0 / fps            # per-frame evidence was tuned at 30 fps: same weight per SECOND
        if anchor is not None:
            U *= ANCHOR_TRUST_MP
            # SAM 3D Body anchor frames: the reading whose depth disagrees with SAM's (where
            # SAM sees the segment clearly toward/away from the camera) costs a lot
            a = anchor[:, c, 1] - anchor[:, p, 1]
            La = np.linalg.norm(anchor[:, c] - anchor[:, p], axis=1)
            sure = np.isfinite(a) & (np.abs(np.nan_to_num(a)) > 0.15 * np.nan_to_num(La, nan=1.0))
            sa = np.sign(np.nan_to_num(a))
            U[:, 0] += np.where(sure & (np.sign(v[:, 1]) != sa), ANCHOR_W, 0.0)
            U[:, 1] += np.where(sure & (np.sign(-v[:, 1]) != sa), ANCHOR_W, 0.0)
        D = U[0].copy()
        back = np.zeros((n, 2), int)
        ANG = np.arccos(np.clip(np.einsum("tik,tjk->tij", d[:-1], d[1:]), -1, 1))   # (n-1, 2, 2)
        for t in range(1, n):
            ang = ANG[t - 1]
            tot = D[:, None] + ang * 3.0
            back[t] = tot.argmin(0)
            D = tot.min(0) + U[t]
        path = np.zeros(n, int)
        path[-1] = int(D.argmin())
        for t in range(n - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        sel = path == 1
        if sel.any():
            delta = cand[sel, 1] - cand[sel, 0]
            for k in kids:
                P[sel, k] += delta
            flips += int(sel.sum())
    if flips:
        log(f"[solve] limb depth flips corrected: {flips} segment-frames")
    return P


def adaptive_quat_smooth(q, conf, fps, sharp_hz, soft_hz):
    """Confidence-adaptive smoothing: well-tracked stretches keep detail (sharp_hz),
    guessed stretches are smoothed hard (soft_hz). The less sure we are, the less we
    let the estimate move."""
    q = make_continuous(q)
    q = hampel(q, frames(3, fps), 3.0)
    a = normalize(gauss_smooth(q, sharp_hz, fps))
    b = normalize(gauss_smooth(q, soft_hz, fps))
    w = np.clip(np.asarray(conf, float), 0, 1)
    return slerp(b, a, w)


def slerp_dirs(a, b, t, hint):
    """Rotate unit vectors a toward b by fraction t (per row). Unlike a weighted
    average this never collapses: averaging an arm that points up with a prior that
    points down gives ~zero, whose direction is noise. Opposite vectors rotate about
    an axis built from `hint`, so the path is consistent from frame to frame."""
    a, b = normalize(a), normalize(b)
    dot = np.clip((a * b).sum(1), -1, 1)
    th = np.arccos(dot)
    axis = np.cross(a, b)
    weak = np.linalg.norm(axis, axis=1) < 1e-3
    alt = np.cross(a, hint)
    axis = np.where(weak[:, None], alt, axis)
    axis = normalize(axis)
    ang = th * t
    c, s_ = np.cos(ang)[:, None], np.sin(ang)[:, None]
    # Rodrigues rotation of a about axis by ang
    out = a * c + np.cross(axis, a) * s_ + axis * (axis * a).sum(1, keepdims=True) * (1 - c)
    return normalize(out)


def solve_body(trk, fps, log=print):
    n = len(trk["pose_px"])
    size = tuple(trk["size"])
    raw = mp_to_blender(trk["pose_world"].astype(np.float64))
    valid = ~np.isnan(raw[:, 0, 0])
    if valid.sum() == 0:
        raise RuntimeError("No person detected in this video.")
    conf = joint_confidence(trk["pose_px"], size)
    conf[~valid] = 0
    P = fill_gaps(raw, valid)
    P = reject_collapsed(P, valid, log)  # drop frames whose bones change length
    sam_v = trk.get("sam_valid")
    if sam_v is None or sam_v.mean() < 0.5:
        P = lift_from_2d(P, trk["pose_px"], joint_confidence(trk["pose_px"], size), valid, fps, log,
                         rtm_z=trk.get("rtm_z33"), anchor=trk.get("anchor_P"))
    # (with SAM 3D Body the limbs already reproject onto the image within a few pixels,
    #  so re-deriving them from 2D would only add the 2D trackers' noise)
    anc = trk.get("anchor_P")
    P = fix_depth_flips(P, log, fps, None if anc is None else anc.astype(np.float64))
    P = hampel(P, frames(3, fps), prm.get("body.hampel_k"))          # delete one-frame glitches first...
    P = gauss_smooth(P, prm.get("body.smooth_hz"), fps)  # ...then smooth (zero-phase, no overshoot)
    P = stabilize_lateral(P, fps)
    conf = np.clip(lowpass(conf, prm.get("body.conf_hz"), fps), 0, 1)   # slow weights -> no popping

    # bone lengths: robust median over frames where both ends are clearly seen
    sw = np.linalg.norm(P[:, L_SH] - P[:, R_SH], axis=1)
    good = (conf[:, L_SH] > 0.7) & (conf[:, R_SH] > 0.7)
    shoulder_w = float(np.median(sw[good])) if good.sum() > 5 else TYPICAL_SHOULDER_W
    scale = shoulder_w / TYPICAL_SHOULDER_W
    lengths = {}
    for p, c, kind in SEGMENTS:
        L = np.linalg.norm(P[:, c] - P[:, p], axis=1)
        g = (conf[:, p] > 0.7) & (conf[:, c] > 0.7)
        lengths[(p, c)] = float(np.median(L[g])) if g.sum() > 10 else TYPICAL_LEN[kind] * scale
    # left/right symmetry: average the pairs (helps when one side is rarely seen).
    # MediaPipe numbers every right-side landmark as its left twin + 1.
    for (p, c, k) in SEGMENTS:
        if p in LEFT_JOINTS:
            a, b = lengths[(p, c)], lengths[(p + 1, c + 1)]
            lengths[(p, c)] = lengths[(p + 1, c + 1)] = (a + b) / 2

    lat, up, fwd = body_frame(P)
    basis = np.stack([lat, up, fwd], -1)          # torso frame, columns = axes
    out = P.copy()
    tracked_w = np.zeros((n, 33))
    for p, c, kind in SEGMENTS:
        side = 1 if c in LEFT_JOINTS else -1
        d_trk = normalize(P[:, c] - P[:, p])
        parent_seg = next(((pp, cc) for pp, cc, _ in SEGMENTS if cc == p), None)
        parent_dir = normalize(out[:, p] - out[:, parent_seg[0]]) if parent_seg else -up
        d_pri = prior_direction(kind, side, lat, up, fwd, parent_dir)
        cseg = conf[:, c]
        if sam_v is not None:
            # SAM 3D Body infers hidden limbs from the whole body (sitting, crouching,
            # arms raised out of frame) - a far better guess than 'hang under gravity'
            cseg = np.maximum(cseg, prm.get("body.sam_trust") * gauss_smooth(sam_v.astype(float), 2.0, fps))
        w = smoothstep(0.1, 0.5, cseg)[:, None]
        # Persistence: when a limb leaves the frame it most likely keeps doing what it
        # was doing (arms raised overhead stay raised). Hold its last well-seen
        # direction relative to the torso, easing to the relaxed prior only after it
        # has been gone a while (~1.5 s), instead of dropping it immediately.
        seen = conf[:, c] > 0.5
        if seen.sum() >= 3 and (~seen).any():
            loc = np.einsum("nji,nj->ni", basis, d_trk)       # direction in torso frame
            loc = fill_gaps(np.where(seen[:, None], loc, np.nan), seen)
            d_hold = normalize(np.einsum("nij,nj->ni", basis, loc))
            gap = gap_distance(seen) / fps
            a = np.exp(-gap / prm.get("body.hold_s"))
            d_pri = slerp_dirs(d_pri, d_hold, a, fwd)
        d = slerp_dirs(d_pri, d_trk, w[:, 0], fwd)
        out[:, c] = out[:, p] + d * lengths[(p, c)]
        tracked_w[:, c] = w[:, 0]
    for j in (L_SH, R_SH, L_HIP, R_HIP, NOSE, L_EAR, R_EAR):
        tracked_w[:, j] = conf[:, j]
    return out, tracked_w, conf, lengths


# ------------------------------------------------------------------ hands
def relaxed_hand(side: int) -> np.ndarray:
    """A procedurally built relaxed hand in the hand-local frame used below
    (y: wrist->middle knuckle, x: toward the index side, z = x cross y).
    side 0 = left, 1 = right; the palm faces -z on a left hand, +z on a right hand
    (measured: tracked fingertips curl that way in every stock clip)."""
    palm = -1.0 if side == 0 else 1.0
    pts = np.zeros((21, 3))
    bases = {5: (0.30, 0.95), 9: (0.0, 1.0), 13: (-0.22, 0.94), 17: (-0.42, 0.84)}
    seglen = {5: (0.42, 0.25, 0.2), 9: (0.46, 0.28, 0.2), 13: (0.43, 0.27, 0.2), 17: (0.33, 0.2, 0.18)}
    curl = (np.radians(22), np.radians(35), np.radians(20))
    for b, (x, y) in bases.items():
        pts[b] = (x, y, 0)
        ang = 0.0
        p = pts[b].copy()
        for k in range(3):
            ang += curl[k]
            d = np.array([0.04 * x, np.cos(ang), palm * np.sin(ang)])
            p = p + normalize(d) * seglen[b][k]
            pts[b + 1 + k] = p
    # thumb: CMC, MCP, IP, tip
    th = [(0.22, 0.18, 0.05), (0.42, 0.38, 0.12), (0.55, 0.55, 0.2), (0.62, 0.72, 0.26)]
    for k, (x, y, z) in enumerate(th):
        pts[1 + k] = (x, y, palm * z)
    return pts


def hand_frame(pts: np.ndarray) -> np.ndarray:
    """(...,21,3) hand points -> (...,3,3) orientation. Same builder is used on the
    avatar's finger bones in Blender, so the two frames are comparable."""
    y = pts[..., 9, :] - pts[..., 0, :]
    x = pts[..., 5, :] - pts[..., 17, :]
    return frame_from_axes(y, x)


def pose_hand_frame(P, side, jconf=None):
    """Coarse hand orientation from the body model's wrist/index/pinky points.
    When those points aren't really seen they're just priors that all hang the same
    way, which leaves the sideways axis undefined (the hand would spin). So the
    sideways axis blends toward 'thumb forward, palm toward the thigh' - the relaxed
    hand pose - by how well the wrist is seen."""
    w, i, p, e = (L_WR, L_INDEX, L_PINKY, L_EL) if side == 0 else (R_WR, R_INDEX, R_PINKY, R_EL)
    fore = normalize(P[:, w] - P[:, e])
    y = normalize((P[:, i] + P[:, p]) / 2 - P[:, w])
    x = P[:, i] - P[:, p]
    _, _, fwd = body_frame(P)
    c = (np.ones(len(P)) if jconf is None else jconf[:, w])[:, None]
    # even when seen, the body model's knuckle points are rough; lean on the forearm
    y = normalize(0.5 * c * y + (1 - 0.5 * c) * fore)
    x_len = np.linalg.norm(x, axis=1, keepdims=True)
    x = c * normalize(x) * smoothstep(0.01, 0.04, x_len) + (1 - c * smoothstep(0.01, 0.04, x_len)) * fwd
    return frame_from_axes(y, x)


def hand_plausible(h, side):
    """(..., 21, 3) hands in Blender axes -> (...,) bool: thumb on the thumb side,
    fingers not bent backwards, no fingertip 3 palm lengths from the wrist. RTMW's hand,
    when small in the image, can be mostly depth noise around a tiny palm (seen live:
    fingertips 8 palms out, aist2_JS_sBM_c04)."""
    h = np.nan_to_num(np.asarray(h, np.float64))
    R_ = hand_frame(h)
    lc = np.einsum("...ji,...kj->...ki", R_, h - h[..., :1, :])
    pl = np.linalg.norm(lc[..., 9, :], axis=-1) + 1e-9
    reach = np.linalg.norm(lc[..., [4, 8, 12, 16, 20], :], axis=-1).max(-1) / pl
    sign = -1.0 if side == 0 else 1.0
    return (lc[..., 4, 0] / pl > -0.05) & (sign * lc[..., [8, 12, 16, 20], 2].mean(-1) / pl > -0.12) & (reach < 3.0)


def unmirror_hands(h, side):
    """Repair depth-mirrored hands instead of throwing them away.

    A single camera can't tell a hand from its mirror image in depth (palm toward vs.
    away from the camera): both look the same in the picture. MediaPipe picks the wrong
    one often enough that 28% of its hands on the 30 cached clips failed the plausibility
    test (thumb on the pinky side, fingers bent backwards), and the solver dropped them for
    a guessed relaxed hand - which then disagreed with what the camera saw. 69% of those
    pass once their depth is mirrored, and the mirrored hand still matches the picture
    exactly. Frames already plausible, or still implausible mirrored, are left alone.
    Returns (hands, mask of repaired frames)."""
    h = np.asarray(h, np.float64)
    m = h.copy()
    m[..., 1] = 2 * m[..., :1, 1] - m[..., 1]          # mirror depth (Blender y) about the wrist
    fin = np.isfinite(h[..., 0, 0])
    fix = fin & ~hand_plausible(h, side) & hand_plausible(m, side)
    return np.where(fix[..., None, None], m, h), fix


def solve_hands(trk, body, fps, log=print, jconf=None):
    n = len(trk["hand_world"])
    quats = np.zeros((n, 2, 4))
    shapes = np.zeros((n, 2, 21, 3))
    conf = np.zeros((n, 2))
    # RTMW's hands as a second source (same 21-point layout as MediaPipe). Its 2D is
    # converted to metres with the body's metres-per-pixel, its depth is already metric.
    rtm = trk.get("rtm")
    have_rtm = rtm is not None and not np.isnan(rtm).all()
    if have_rtm:
        q = fill_gaps(trk["pose_px"][..., :2].astype(np.float64))
        tor_px = np.linalg.norm((q[:, 11] + q[:, 12]) / 2 - (q[:, 23] + q[:, 24]) / 2, axis=1) + \
            np.linalg.norm(q[:, 11] - q[:, 12], axis=1)
        tor_w = np.linalg.norm((body[:, 11] + body[:, 12]) / 2 - (body[:, 23] + body[:, 24]) / 2, axis=1) + \
            np.linalg.norm(body[:, 11] - body[:, 12], axis=1)
        mpp = gauss_smooth(hampel(tor_w / np.maximum(tor_px, 1), frames(5, fps), 2.5), 1.0, fps)
    rtm_src = {0: np.zeros(n, bool), 1: np.zeros(n, bool)}
    no_mp_hands = bool(np.isnan(trk["hand_world"]).all())
    for side in (0, 1):
        hw = mp_to_blender(trk["hand_world"][:, side].astype(np.float64))
        valid = ~np.isnan(hw[:, 0, 0])

        def plausible(h):
            return hand_plausible(h, side)
        if UNMIRROR_HANDS:
            hw, fixed = unmirror_hands(hw, side)
            if fixed.any():
                log(f"[solve] hand {'LR'[side]}: {int(fixed.sum())} depth-mirrored MediaPipe hands repaired")
        if have_rtm:
            k0 = 91 if side == 0 else 112
            hr = rtm[:, k0:k0 + 21].astype(np.float64)
            sc = np.nan_to_num(hr[:, :, 3]).mean(1)
            hw_r = np.stack([hr[:, :, 0] * mpp[:, None], hr[:, :, 2], -hr[:, :, 1] * mpp[:, None]], -1)
            hw_r = hw_r - hw_r[:, :1]
            if UNMIRROR_HANDS:
                hw_r = unmirror_hands(hw_r, side)[0]
            ok_r = (sc > 0.55) & ~np.isnan(hw_r[:, 0, 0]) & plausible(hw_r)
            ok_m = valid & plausible(hw)
            use_r = ok_r & ~ok_m
            if use_r.any():
                hw = np.where(use_r[:, None, None], hw_r, hw)
                valid = ok_m | use_r
                rtm_src[side] = use_r
                log(f"[solve] hand {'LR'[side]}: RTMW3D fills {int(use_r.sum())} frames MediaPipe missed")
        sh = trk.get("sam_hands")
        if sh is not None:
            hw_s = mp_to_blender(sh[:, side].astype(np.float64))
            if UNMIRROR_HANDS:
                hw_s = unmirror_hands(hw_s, side)[0]
            ok_s = ~np.isnan(hw_s[:, 0, 0]) & plausible(hw_s)
            use_s = ok_s & ~valid
            if use_s.any():
                hw = np.where(use_s[:, None, None], hw_s, hw)
                valid = valid | use_s
                rtm_src[side] = rtm_src[side] | use_s
                log(f"[solve] hand {'LR'[side]}: SAM 3D Body fills {int(use_s.sum())} remaining frames")
        R_pose = pose_hand_frame(body, side, jconf)
        q_pose = mat_to_quat(R_pose)
        palm_sign = -1.0 if side == 0 else 1.0
        if valid.sum() >= 3:
            # --- reject impossible hands. MediaPipe sometimes returns a mirror-image
            # hand (thumb on the pinky side, fingers bending backwards) or swaps palm
            # and back; either spins the avatar's wrist 180 degrees for that frame.
            R_raw = hand_frame(np.nan_to_num(hw))
            loc_raw = np.einsum("nji,nkj->nki", R_raw, np.nan_to_num(hw) - np.nan_to_num(hw)[:, :1])
            palm = np.linalg.norm(loc_raw[:, 9], axis=1) + 1e-9
            thumb_ok = loc_raw[:, 4, 0] / palm > -0.05
            curl = palm_sign * loc_raw[:, [8, 12, 16, 20], 2].mean(1) / palm
            curl_ok = curl > -0.12
            ok = valid & thumb_ok & curl_ok
            # with HAND_GATE == "fills", MediaPipe's own hands (mirror-repaired above) are
            # kept even when the wrist turns far or fast; only the backup fills (RTMW3D,
            # SAM 3D Body: small, partly hidden hands) must agree with the arm and with
            # their neighbours
            exempt = ~rtm_src[side] if HAND_GATE == "fills" else np.zeros(n, bool)
            q_raw = mat_to_quat(R_raw)
            q_off = np.array([1.0, 0, 0, 0])
            for _ in range(2):               # calibrate, reject disagreeing frames, repeat
                if ok.sum() < 3:
                    break
                rel = quat_mul(quat_conj(q_pose[ok]), q_raw[ok])
                q_off = average_quat(make_continuous(rel))
                q_fb_ = quat_mul(q_pose, np.broadcast_to(q_off, q_pose.shape))
                ok = ok & ((np.degrees(quat_angle(q_fb_, q_raw)) < HAND_CALIB_DEG) | exempt)
            # temporal spikes: far from a smooth curve through the accepted frames
            if ok.sum() >= 5:
                qs = make_continuous(fill_gaps(make_continuous(np.where(ok[:, None], q_raw, np.nan)), ok))
                ref = normalize(gauss_smooth(qs, 2.0, fps))
                ok = ok & ((np.degrees(quat_angle(ref, q_raw)) < HAND_SPIKE_DEG) | exempt)
            rejected = int(valid.sum() - ok.sum())
            valid = ok
        if valid.sum() >= 3:
            hw_f = fill_gaps(hw, valid)
            R_h = hand_frame(hw_f)
            q_h = make_continuous(mat_to_quat(R_h))
            rel = quat_mul(quat_conj(q_pose[valid]), q_h[valid])
            q_off = average_quat(make_continuous(rel))
            q_fallback = quat_mul(q_pose, np.broadcast_to(q_off, q_pose.shape))
            dist = gap_distance(valid) / fps
            # density of good detections around each frame (isolated hits count little)
            # RTMW's hands are noisier than MediaPipe's: they count half, so stretches
            # filled by RTMW get smoothed harder (adaptive smoothing below)
            # (with no MediaPipe hands at all - the live tracker's hands="none" - RTMW3D is
            # the only source and counts fully: measured against SAM 3D Body its finger curl
            # is closer than MediaPipe's, and it is no jumpier)
            dens = valid.astype(float) * np.where(rtm_src[side], 1.0 if no_mp_hands else 0.5, 1.0)
            w = smoothstep(0.3, 0.75, gauss_smooth(dens, 1.5, fps))
            q = slerp(q_fallback, q_h, w)
            # finger shapes in the hand's own frame, normalised to unit palm length
            local = np.einsum("nji,nkj->nki", R_h, hw_f - hw_f[:, :1])
            palm_len = np.linalg.norm(local[:, 9], axis=1)[:, None, None]
            local = local / np.maximum(palm_len, 1e-6)
            local = fill_gaps(np.where(valid[:, None, None], local, np.nan), valid)
            a = smoothstep(0.25, 0.7, dist)[:, None, None]   # ease to relaxed in long gaps
            local = (1 - a) * local + a * relaxed_hand(side)
            shapes[:, side] = gauss_smooth(hampel(local, frames(2, fps), 3.0), prm.get("hands.shape_hz"), fps)
            conf[:, side] = w
            log(f"[solve] hand {'LR'[side]}: {valid.sum()}/{n} frames tracked ({rejected} implausible rejected)")
        else:
            q = q_pose
            shapes[:, side] = relaxed_hand(side)
            log(f"[solve] hand {'LR'[side]}: not tracked, using arm direction + relaxed fingers")
        c = conf[:, side] if valid.sum() >= 3 else np.zeros(n)
        quats[:, side] = adaptive_quat_smooth(q, c, fps, prm.get("hands.sharp_hz"), prm.get("hands.soft_hz"))
    return quats, shapes, conf


# ------------------------------------------------------------------ head / face
_GL_TO_BL = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)  # (x,y,z)gl -> (x,-z,y)


def solve_head(trk, body, fps, log=print):
    n = len(body)
    lat_head = body[:, L_EAR] - body[:, R_EAR]
    ear_mid = (body[:, L_EAR] + body[:, R_EAR]) / 2
    # head frame from the body model: X = ear->ear, Y = backwards (nose->ears), Z up
    back = ear_mid - body[:, NOSE]
    x = normalize(lat_head)
    y = normalize(back - (back * x).sum(1, keepdims=True) * x)
    R_pose = np.stack([x, y, np.cross(x, y)], -1)
    q_pose = mat_to_quat(R_pose)

    fm = trk["face_mat"].astype(np.float64)
    valid = ~np.isnan(fm[:, 0, 0])
    if valid.sum() >= 3:
        R_gl = fm[:, :3, :3]
        R_gl = R_gl / np.linalg.norm(R_gl, axis=1, keepdims=True)  # strip scale
        R_face = np.einsum("ij,njk,lk->nil", _GL_TO_BL, R_gl, _GL_TO_BL)
        q_face = mat_to_quat(np.where(valid[:, None, None], R_face, np.eye(3)))
        for _ in range(2):
            rel = quat_mul(quat_conj(q_pose[valid]), q_face[valid])
            q_off = average_quat(make_continuous(rel))
            q_fb = quat_mul(q_pose, np.broadcast_to(q_off, q_pose.shape))
            valid = valid & (np.degrees(quat_angle(q_fb, q_face)) < 50)
            if valid.sum() < 3:
                break
        # weight = how consistently the face has been seen around this frame, so a
        # single isolated detection can't yank the head toward it
        w = smoothstep(0.35, 0.8, gauss_smooth(valid.astype(float), 1.5, fps))
        q_face = make_continuous(fill_gaps(make_continuous(np.where(valid[:, None], q_face, np.nan)), valid))
        q = slerp(q_fb, q_face, w)
        # Sanity check on the axis conversion: the face-mesh and body-model head
        # yaws should agree. Logged so a wrong convention would be obvious.
        yaw_f = np.degrees(np.arctan2(R_face[valid][:, 0, 1], R_face[valid][:, 1, 1]))
        yaw_p = np.degrees(np.arctan2(R_pose[valid][:, 0, 1], R_pose[valid][:, 1, 1]))
        if valid.sum() > 20 and np.std(yaw_p) > 2:
            log(f"[solve] head yaw agreement face-vs-body: r={np.corrcoef(yaw_f, yaw_p)[0, 1]:.2f}")
    else:
        q = q_pose
        w = np.zeros(n)
    return adaptive_quat_smooth(q, w, fps, prm.get("head.sharp_hz"), prm.get("head.soft_hz")), w


def blink_lid(n, centers, fps, amp=None):
    """A natural blink: fast close (~70 ms), brief hold, slower open (~140 ms)."""
    k = np.arange(n, dtype=np.float64)
    lid = np.zeros(n)
    for j, c in enumerate(centers):
        a = 1.0 if amp is None else amp[j]
        rise = np.exp(-0.5 * ((k - c) / (0.035 * fps)) ** 2)
        fall = np.exp(-0.5 * ((k - c) / (0.07 * fps)) ** 2)
        lid = np.maximum(lid, a * np.where(k < c, rise, fall))
    return lid


def blink_events(raw2, valid, fps, out, idx, log=print):
    """Eyelids from blink EVENTS rather than the raw per-frame signal.

    The tracker's 'eye closed' value also rises when someone squints, laughs or faces
    bright sun (excited.mp4 read 63% 'closed' with her eyes open), so every flicker
    became a blink: 100 blinks/min, eyes half-shut 37% of the time. People blink about
    15-20 times a minute. So:
      * a blink is a quick close-and-open (~70-400 ms) that stands out from the eye's
        current resting level (a rolling median),
      * each detected blink is redrawn as one clean lid motion,
      * blinks are at least 0.8 s apart, and the threshold rises automatically if a
        clip would otherwise blink at an unnatural rate (> 30/min),
      * the slow part - squinting, laughing eyes - drives the SQUINT shapes instead of
        half-closing the lids; only long, deep closures shut the eyes,
      * both eyes blink together (winks need a large, held difference)."""
    from scipy.signal import find_peaks
    n = len(raw2)
    r = raw2.mean(1)
    win = int(fps * 0.75)
    base = np.array([np.median(r[max(0, i - win):i + win + 1]) for i in range(n)])
    d = gauss_smooth(r - base, min(10.0, fps * 0.4), fps)
    mad = np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-3
    dur_min = n / fps / 60
    prom = max(0.15, 2.0 * mad)
    for _ in range(12):
        pk, props = find_peaks(d, prominence=prom, width=(0.06 * fps, 0.45 * fps), distance=int(0.8 * fps))
        pk = pk[valid[pk]] if valid.any() else pk
        if len(pk) / max(dur_min, 1e-6) <= 30:
            break
        prom *= 1.2
    # Squinting stretches can hide blinks entirely; rather than stare for 10 s,
    # fill gaps longer than 5 s with natural blinks every 3.5-5 s.
    rng = np.random.default_rng(7)
    marks = [0] + sorted(int(p) for p in pk) + [n - 1]
    fill = []
    for a_, b_ in zip(marks[:-1], marks[1:]):
        if (b_ - a_) / fps > 5.0:
            t_ = a_ + rng.uniform(1.5, 3.0) * fps
            while t_ < b_ - 1.5 * fps:
                fill.append(int(t_))
                t_ += rng.uniform(3.5, 5.0) * fps
    lid = blink_lid(n, list(pk) + fill, fps)
    # long, deep closures (eyes shut while laughing) still close the lids
    shut = smoothstep(0.82, 0.95, gauss_smooth(r, 2.0, fps)) * smoothstep(0.5, 0.75, gauss_smooth(base, 1.0, fps))
    lid = np.maximum(lid, shut)
    # the slow, partial part becomes squint
    sq = np.clip(smoothstep(0.35, 0.85, gauss_smooth(base, 1.0, fps)) * 0.7, 0, 0.7)
    for k in ("eyeSquintLeft", "eyeSquintRight"):
        out[:, idx[k]] = np.maximum(out[:, idx[k]], sq)
    # winks: keep a large, sustained left/right difference
    asym = gauss_smooth(raw2[:, 0] - raw2[:, 1], 1.0, fps)
    keep = smoothstep(0.35, 0.55, np.abs(asym)) * smoothstep(0.6, 0.85, np.maximum(raw2[:, 0], raw2[:, 1]))
    wl = np.clip(lid + keep * np.clip(asym, 0, 1), 0, 1)
    wr = np.clip(lid + keep * np.clip(-asym, 0, 1), 0, 1)
    log(f"[solve] blinks: {len(pk)} detected + {len(fill)} filled in long gaps "
        f"({(len(pk) + len(fill)) / max(dur_min, 1e-6):.0f}/min)")
    return np.stack([wl, wr], 1)


def blink_causal(raw2, valid, fps):
    """Eyelids for a live (zero-lag) solve: every frame decided from that frame and the
    ones before it, so the newest frame of a window is final when it is shown.

    blink_events() needs the far side of a blink (the eye opening again) before it can
    call it one, which a zero-lag solver never has: live, the avatar never blinked (0 of
    29 true blinks on the close-up clips). Here a frame is 'closing' when the tracker's
    eye-closed value stands out from the eye's own recent resting level (the 25th
    percentile of the last 1.5 s) and is high in absolute terms. The lid shuts on the
    first such frame and opens again when the value drops. A closure that lasts past
    0.4 s is not a blink but a squint or a laugh: the lid eases open again (the squint
    shapes take it over) unless the eye reads almost fully shut. Both eyes blink
    together. Returns (lid (n, 2), squint (n,))."""
    n = len(raw2)
    r = np.where(valid, raw2.mean(1), np.nan)
    w = max(3, int(round(1.5 * fps)))
    hold = max(1, int(round(0.4 * fps)))
    lid = np.zeros(n)
    base = np.zeros(n)
    run = 0
    last = np.nan
    for i in range(n):
        past = r[max(0, i - w):i]
        past = past[np.isfinite(past)]
        b = float(np.percentile(past, 25)) if len(past) >= 3 else 0.15
        base[i] = b
        x = r[i] if np.isfinite(r[i]) else last
        if not np.isfinite(x):
            run = 0
            continue
        last = x
        closing = (x - b > 0.2) and (x > 0.35)
        run = run + 1 if closing else 0
        if closing:
            lid[i] = 1.0 if run <= hold else max(smoothstep(0.82, 0.95, x), 1.0 - (run - hold) / max(1, hold))
        elif i > 0 and lid[i - 1] > 0.5:
            lid[i] = 0.35                    # opening: one frame half-open
    squint = np.clip(smoothstep(0.35, 0.85, base) * 0.7, 0, 0.7)
    return np.stack([lid, lid], 1), squint


def solve_face(trk, fps, seed=0, log=print, causal=False):
    from .track import ARKIT
    bs = trk["face_bs"].astype(np.float64)
    n = len(bs)
    valid = ~np.isnan(bs[:, 0])
    if valid.sum() == 0:
        bs = np.zeros_like(bs)
        dist = np.full(n, np.inf)
    else:
        dist = gap_distance(valid) / fps
        bs = fill_gaps(bs, valid)
    # long gaps (face hidden) relax toward neutral instead of freezing an expression
    fade = smoothstep(0.4, 1.0, dist)[:, None]
    bs = bs * (1 - fade)
    idx = {k: i for i, k in enumerate(ARKIT)}

    # Blinks are fast (100-150 ms) so they get their own, much higher cutoff.
    blink_i = [idx["eyeBlinkLeft"], idx["eyeBlinkRight"]]
    other = [i for i in range(len(ARKIT)) if i not in blink_i]
    out = np.zeros_like(bs)
    out[:, other] = lowpass(bs[:, other], prm.get("face.hz"), fps)
    if causal:                    # live, zero lag: the newest frame must be final
        lid, sq = blink_causal(bs[:, blink_i], valid, fps)
        out[:, blink_i] = lid
        for k in ("eyeSquintLeft", "eyeSquintRight"):
            out[:, idx[k]] = np.maximum(out[:, idx[k]], sq)
    else:
        out[:, blink_i] = blink_events(bs[:, blink_i], valid, fps, out, idx, log)

    # When the face is hidden for a while (hair, turned away), add natural blinks so
    # the avatar doesn't stare: every 2.5-5.5 s, ~150 ms each.
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.5, 2.0)
    synth = np.zeros(n)
    while t < n / fps:
        c = t * fps
        k = np.arange(n)
        synth = np.maximum(synth, np.exp(-0.5 * ((k - c) / (0.045 * fps)) ** 2))
        t += rng.uniform(2.5, 5.5)
    hidden = smoothstep(0.6, 1.2, dist)
    for i in blink_i:
        out[:, i] = np.maximum(out[:, i], synth * hidden)

    # Gaze, head-relative, in [-1, 1]: +yaw = toward the person's left, +pitch = up.
    # Built from the RAW blendshapes, then cleaned:
    #  * during a blink the tracker can't see the iris and reports "looking down";
    #    those frames are discarded and bridged from the frames around them,
    #  * spikes are removed, then the result is smoothed (eyes move in quick
    #    saccades, so ~4 Hz keeps the darts but drops the shimmer),
    #  * a soft limit keeps the pupils inside the eye.
    raw = fill_gaps(trk["face_bs"].astype(np.float64), valid) if valid.any() else np.zeros_like(bs)
    r = lambda k: raw[:, idx[k]]
    yaw = ((r("eyeLookOutLeft") - r("eyeLookInLeft")) + (r("eyeLookInRight") - r("eyeLookOutRight"))) / 2
    pitch = (r("eyeLookUpLeft") + r("eyeLookUpRight") - r("eyeLookDownLeft") - r("eyeLookDownRight")) / 2
    blink = np.maximum(r("eyeBlinkLeft"), r("eyeBlinkRight"))
    eyes_ok = valid & (blink < max(0.35, float(np.percentile(blink[valid], 30)) + 0.12) if valid.any() else valid)
    g = np.stack([yaw, pitch], 1)
    if eyes_ok.sum() >= 3:
        g = fill_gaps(np.where(eyes_ok[:, None], g, np.nan), eyes_ok)
        g = g - np.median(g[eyes_ok], axis=0) * 0.5   # half-remove a constant bias (camera above/below eye line)
    else:
        g = np.zeros_like(g)
    g = gauss_smooth(hampel(g, frames(3, fps), 2.5), prm.get("gaze.hz"), fps)
    g = 0.8 * np.tanh(g / 0.8)
    gaze = g * (1 - fade[:, :1])
    face_conf = 1 - fade[:, 0]
    return np.clip(out, 0, 1), gaze, face_conf


# ------------------------------------------------------------------ world motion
def gate_small_rises(vert, leg_conf, lo=0.025, hi=0.05):
    """Drop small rises of the camera-seen hips when the legs aren't visible.

    With the feet out of frame, a rise in `vert` can only be shown by lifting the
    avatar's feet off the floor. A talking head bobs 1-2 cm (expressions.mp4 peaks at
    2.2 cm) and the avatar's vertical exaggeration made that float; real bounces and
    jumps rise 5-20 cm (excited, winner). Each rise is judged as one event by its
    peak, so a jump keeps its exact shape: events peaking below `lo` are removed,
    above `hi` kept untouched, faded in between. Where the legs are seen, the
    retargeter grounds the feet from the legs themselves, so nothing changes there.
    Dips (crouches) are never touched; the retargeter bends the knees for those."""
    out = vert.copy()
    legs_seen = smoothstep(0.6, 0.85, leg_conf)   # SAM-inferred legs (0.55) count as unseen
    pos = vert > 0
    i, n = 0, len(vert)
    while i < n:
        if not pos[i]:
            i += 1
            continue
        j = i
        while j < n and pos[j]:
            j += 1
        keep = smoothstep(lo, hi, vert[i:j].max())        # 0 = bob, 1 = real rise
        seen = legs_seen[i:j].mean()
        out[i:j] *= keep + (1 - keep) * seen
        i = j
    return out


def solve_root(trk, body, conf, fps, focal_scale=0.8, log=print):
    """World trajectory from 2D image position + apparent size.

    Pinhole camera: an object of real length L at depth Z appears f*L/Z pixels long.
    MediaPipe gives metric world lengths and pixel lengths, so Z = f * L / L_px.
    Several body segments vote (weighted by confidence and by how face-on each one
    is), which keeps depth stable when the person turns sideways.
    """
    n = len(body)
    W, H = trk["size"]
    f = focal_scale * max(W, H)
    sam_v = trk.get("sam_valid")
    use_sam = sam_v is not None and sam_v.mean() > 0.5
    if use_sam:
        f = trk["sam_focal"]            # stay consistent with SAM 3D Body's camera
    cx, cy = W / 2, H / 2
    px = fill_gaps(trk["pose_px"][..., :2].astype(np.float64))
    # --- undo camera motion (pan/zoom) measured from the background
    cam = trk["cam"].astype(np.float64)
    d = cam[:, :2] * cam[:, 3:4]
    s = np.exp(cam[:, 2] * cam[:, 3])
    moving = np.median(np.abs(d)) > 0.15 or np.median(np.abs(np.log(s))) > 1e-3
    S = np.ones(n)
    D = np.zeros((n, 2))
    if moving:
        for i in range(1, n):
            S[i] = s[i] * S[i - 1]
            D[i] = s[i] * D[i - 1] + d[i]
        log(f"[solve] camera motion compensated (total pan {np.abs(D[-1]).round(0)} px, zoom x{S[-1]:.2f})")
    px = (px - D[:, None, :]) / S[:, None, None]

    raw_world = mp_to_blender(fill_gaps(trk["pose_world"]).astype(np.float64))
    segs = [(L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP), (L_SH, L_EL), (R_SH, R_EL)]
    Zs, Ws = [], []
    for a, b in segs:
        v = raw_world[:, a] - raw_world[:, b]
        plane = np.linalg.norm(v[:, [0, 2]], axis=1)          # extent parallel to the image
        frac = plane / np.maximum(np.linalg.norm(v, axis=1), 1e-6)
        lpx = np.linalg.norm(px[:, a] - px[:, b], axis=1) * S  # raw pixels of this frame
        Lw = np.median(np.linalg.norm(body[:, a] - body[:, b], axis=1))
        Z = f * Lw * frac / np.maximum(lpx, 1)
        Zs.append(Z)
        Ws.append(conf[:, a] * conf[:, b] * frac ** 2)
    Zs, Ws = np.array(Zs).T, np.array(Ws).T + 1e-6
    Z = (Zs * Ws).sum(1) / Ws.sum(1)
    if use_sam:
        # SAM 3D Body places the whole body model in front of the camera; its hip
        # depth uses every visible body part at once rather than a few segments
        zs = trk["sam_hip_cam"][:, 2].astype(np.float64)
        Z = np.where(sam_v & ~np.isnan(zs), zs, Z)
        log("[solve] depth from SAM 3D Body's camera-space body")
    Z = gauss_smooth(hampel(fill_gaps(Z), frames(5, fps), 2.5), 0.7, fps)

    # anchor: hip centre in pixels; if hips are off-screen, project from shoulders
    hip_c = conf[:, [L_HIP, R_HIP]].min(1)
    hip_px = (px[:, L_HIP] + px[:, R_HIP]) / 2
    sh_px = (px[:, L_SH] + px[:, R_SH]) / 2
    torso = ((body[:, L_HIP] + body[:, R_HIP]) - (body[:, L_SH] + body[:, R_SH])) / 2
    est = sh_px + np.stack([torso[:, 0], -torso[:, 2]], 1) * (f / Z)[:, None]
    anchor = hip_c[:, None] * hip_px + (1 - hip_c[:, None]) * est
    X = (anchor[:, 0] - cx) * Z / f
    Yup = -(anchor[:, 1] - cy) * Z / f
    root = np.stack([X - X[0], Z - Z[0], Yup], 1)
    root[:, 0] = gauss_smooth(hampel(root[:, 0], frames(4, fps), 3.0), prm.get("root.x_hz"), fps)
    root[:, 1] = gauss_smooth(root[:, 1], prm.get("root.depth_hz"), fps)
    root[:, 2] = gauss_smooth(hampel(root[:, 2], frames(4, fps), 3.0), prm.get("root.z_hz"), fps)

    # --- ground & jumps. Hip height above the lowest foot comes from the 3D skeleton;
    # the hip's height in the room comes from the camera. Their difference is the floor
    # level; when it rises above its recent baseline, both feet have left the ground.
    feet = [L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE]
    foot_low = body[:, feet, 2].min(1)
    leg_conf = conf[:, [L_ANK, R_ANK, L_TOE, R_TOE]].mean(1)
    if use_sam:
        leg_conf = np.maximum(leg_conf, 0.55 * sam_v)    # inferred legs: half-trusted
    floor_est = root[:, 2] + foot_low
    win = int(fps * 1.5)
    base = np.array([np.percentile(floor_est[max(0, i - win):i + win], 15) for i in range(n)])
    airborne = np.clip(floor_est - base - 0.04, 0, None) * smoothstep(0.5, 0.8, leg_conf)
    airborne = gauss_smooth(airborne, 4.0, fps)

    # Vertical motion seen by the camera, for when the feet are out of frame
    # (excited.mp4 bounces and crouches by 15-25 cm with no feet in view). Relative
    # to a rolling 3 s baseline, so slow drifts (walking toward a tilted camera)
    # cancel; what's left is bounce, crouch and jump. Retargeting turns a dip into
    # bent knees with planted feet and a rise into feet leaving the floor.
    w3 = int(fps * 1.5)
    zb = np.array([np.median(root[max(0, i - w3):i + w3, 2]) for i in range(n)])
    vert = gauss_smooth(hampel(root[:, 2] - zb, frames(3, fps), 3.0), prm.get("root.vert_hz"), fps)
    vert = gate_small_rises(vert, leg_conf)

    # --- foot contacts (for foot locking in Blender)
    contacts = np.zeros((n, 2))
    for side, ids in enumerate(([L_ANK, L_HEEL, L_TOE], [R_ANK, R_HEEL, R_TOE])):
        fz = body[:, ids, 2].min(1)
        pos = root[:, :2] + body[:, ids[0], :2]
        vel = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1)] * fps
        vel = lowpass(vel, 4.0, fps)
        h = fz - foot_low
        c = smoothstep(0.45, 0.2, vel) * smoothstep(0.07, 0.03, h) * (airborne < 0.03)
        c *= smoothstep(0.5, 0.8, conf[:, ids].mean(1))
        contacts[:, side] = np.clip(lowpass(c, prm.get("contacts.hz"), fps), 0, 1)
    return root, airborne, contacts, leg_conf, vert


# ------------------------------------------------------------------ face contacts
CONTACT_ANCHORS = ["ear_l", "ear_r", "mouth", "nose", "chin", "eye_l", "eye_r", "forehead"]


def solve_contacts(trk, body, fps, log=print):
    """Which named spot on the face is each hand touching, frame by frame?

    Judged in the IMAGE, where it's reliable: 3D depth put a phone held to the ear
    10 cm behind the head, which made it look farther from the face than a hand
    gesturing at chest height. For each hand we take its tracked points (MediaPipe
    hand, else RTMW hand, else the body model's wrist/fingers) and measure 2D distance
    to eight face anchors from the face mesh (both ears, mouth, nose, chin, both eyes,
    forehead), in units of face width. A loose depth check rejects hands that are far
    in front of the face. The retargeter then puts the avatar's hand on the SAME named
    spot of its own head - phone at the left ear goes to the avatar's left ear."""
    n = len(body)
    fpx = trk["face_px"].astype(np.float64)
    ppx = fill_gaps(trk["pose_px"][..., :2].astype(np.float64))
    face_ok = ~np.isnan(fpx[:, 0, 0])
    A = np.full((n, len(CONTACT_ANCHORS), 2), np.nan)
    fm = lambda i: fpx[:, i, :2]
    A[face_ok, 0] = fm(454)[face_ok]
    A[face_ok, 1] = fm(234)[face_ok]
    A[face_ok, 2] = ((fm(13) + fm(14)) / 2)[face_ok]
    A[face_ok, 3] = fm(1)[face_ok]
    A[face_ok, 4] = fm(152)[face_ok]
    A[face_ok, 5] = ((fm(386) + fm(374)) / 2)[face_ok]
    A[face_ok, 6] = ((fm(159) + fm(145)) / 2)[face_ok]
    A[face_ok, 7] = fm(10)[face_ok]
    nf = ~face_ok                                  # fallback: body-model face points
    A[nf, 0], A[nf, 1] = ppx[nf, 7], ppx[nf, 8]
    A[nf, 2] = (ppx[nf, 9] + ppx[nf, 10]) / 2
    A[nf, 3] = ppx[nf, 0]
    A[nf, 4] = A[nf, 2] + (A[nf, 2] - A[nf, 3])
    A[nf, 5], A[nf, 6] = ppx[nf, 2], ppx[nf, 5]
    A[nf, 7] = (ppx[nf, 2] + ppx[nf, 5]) / 2 + (ppx[nf, 2] + ppx[nf, 5]) / 2 - A[nf, 2]
    fw = np.linalg.norm(A[:, 0] - A[:, 1], axis=1)
    fw = gauss_smooth(fill_gaps(np.where(fw > 5, fw, np.nan)), 1.0, fps)
    hpx = trk["hand_px"].astype(np.float64)
    rtm = trk.get("rtm")
    weights = np.zeros((n, 2, len(CONTACT_ANCHORS)))
    for side in (0, 1):
        pts = hpx[:, side, :, :2]                                   # (n, 21, 2)
        if rtm is not None:
            k0 = 91 if side == 0 else 112
            r = rtm[:, k0:k0 + 21].astype(np.float64)
            use = np.isnan(pts[:, 0, 0]) & (np.nan_to_num(r[:, :, 3]).mean(1) > 0.4)
            pts = np.where(use[:, None, None], r[:, :, :2], pts)
        pw = [15, 17, 19, 21] if side == 0 else [16, 18, 20, 22]
        miss = np.isnan(pts[:, 0, 0])
        fallback = np.full((n, 21, 2), np.nan)
        fallback[:, :4] = ppx[:, pw]
        pts = np.where(miss[:, None, None], fallback, pts)
        d = np.linalg.norm(pts[:, :, None, :] - A[:, None, :, :], axis=-1)   # (n, 21, K)
        dmin = np.nanmin(np.where(np.isnan(d), np.inf, d), axis=1) / np.maximum(fw, 1)[:, None]
        w = smoothstep(0.6, 0.22, dmin)                                     # (n, K)
        # the hand must actually be SEEN: a wrist below the frame can't be touching
        # the face, whatever a tracker's false detection near the face says
        # (expressions.mp4: 'contacts' while both hands were out of view)
        wconf = joint_confidence(trk["pose_px"], tuple(trk["size"]))[:, L_WR if side == 0 else R_WR]
        w *= smoothstep(0.35, 0.65, gauss_smooth(wconf, 2.0, fps))[:, None]
        # depth sanity: wrist within ~25 cm of the head's depth
        ear_d = (body[:, L_EAR, 1] + body[:, R_EAR, 1]) / 2
        wd = body[:, L_WR if side == 0 else R_WR, 1]
        w *= smoothstep(0.35, 0.2, np.abs(wd - ear_d))[:, None]
        # a straight arm can't reach its own face: touching the ear, mouth or eyes needs
        # the elbow bent well past 60 degrees (phone call ~130). dance.mp4 frame 155:
        # an arm bent 13 degrees swept past the ear IN THE IMAGE, read as a touch, and
        # the avatar's elbow folded to 120 degrees for six frames.
        sh, el, wr = (body[:, j] for j in ((L_SH, L_EL, L_WR) if side == 0 else (R_SH, R_EL, R_WR)))
        u, f = el - sh, wr - el
        bend = np.degrees(np.arccos(np.clip((u * f).sum(1) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(f, axis=1), 1e-9), -1, 1)))
        w *= smoothstep(35.0, 60.0, bend)[:, None]
        weights[:, side] = np.clip(gauss_smooth(w, 5.0, fps), 0, 1)
        top = weights[:, side].max(1)
        if (top > 0.5).any():
            best = np.bincount(weights[:, side].argmax(1)[top > 0.5], minlength=len(CONTACT_ANCHORS))
            log(f"[solve] hand {'LR'[side]} touches the face on {(top > 0.5).sum()} frames, mostly "
                f"{CONTACT_ANCHORS[int(best.argmax())]}")
    return weights


# ------------------------------------------------------------------ driver
def solve_arrays(trk: dict, sam: dict | None = None, focal: float = 0.8, log=print, audio: bool = True) -> dict:
    """The whole solve on in-memory arrays: a track dict (as in .track.npz) and, if any,
    SAM 3D Body's arrays. Returns the take's arrays (as in .take.npz). Uses the active
    solver parameters (params.load). audio=False skips reading the clip's sound track
    (visual-only visemes), as a live stream would have no file to read."""
    from .audio import visemes_for_take
    trk = dict(trk)
    fps = float(trk["fps"])
    if sam is not None and np.asarray(sam["valid"], bool).mean() < 0.5:
        trk = add_sam_anchors(trk, sam, log)       # sparse (live): evidence, not the body
    elif sam is not None:
        trk = apply_sam3d(trk, sam, log)
    trk = fix_pose_flips(trk, log)
    trk = fuse_wholebody(trk, log)
    trk = level_camera(trk, log)
    n = len(trk["pose_px"])
    body, tracked_w, conf, lengths = solve_body(trk, fps, log)
    hand_q, hand_shape, hand_conf = solve_hands(trk, body, fps, log, tracked_w)
    head_q, head_conf = solve_head(trk, body, fps, log)
    face, gaze, face_conf = solve_face(trk, fps, log=log)
    root, airborne, contacts, leg_conf, vert = solve_root(trk, body, conf, fps, focal_scale=focal, log=log)
    vis, vis_info = visemes_for_take(str(trk["video"]) if audio else "", face, fps, n, log=log)
    contact_w = solve_contacts(trk, body, fps, log)

    leg_len = lengths[(L_HIP, L_KNEE)] + lengths[(L_KNEE, L_ANK)]
    return dict(
        fps=fps, n=n, joints=body.astype(np.float32), joint_conf=tracked_w.astype(np.float32),
        hand_quat=hand_q.astype(np.float32), hand_shape=hand_shape.astype(np.float32),
        hand_conf=hand_conf.astype(np.float32), head_quat=head_q.astype(np.float32),
        head_conf=head_conf.astype(np.float32), face=face.astype(np.float32),
        face_names=np.array(__import__("mocap.track", fromlist=["ARKIT"]).ARKIT),
        face_conf=face_conf.astype(np.float32), gaze=gaze.astype(np.float32),
        visemes=vis.astype(np.float32), viseme_names=np.array(VISEMES),
        root=root.astype(np.float32), airborne=airborne.astype(np.float32),
        contacts=contacts.astype(np.float32), leg_conf=leg_conf.astype(np.float32),
        vert=vert.astype(np.float32), camera_pitch_deg=float(trk.get("camera_pitch_deg", 0.0)),
        contact_w=contact_w.astype(np.float32), contact_names=np.array(CONTACT_ANCHORS),
        human_leg_len=leg_len, video=str(trk["video"]),
        solver_params=json.dumps(prm.active(), sort_keys=True), _vis_info=vis_info)


def solve_take(track_path: str, out_path: str, focal: float = 0.8, log=print, params=None) -> str:
    """params: dict or JSON path of solver overrides (see params.py); None uses
    $MOCAP_PARAMS if set, else the defaults."""
    used = prm.load(params)
    changed = {k: v for k, v in used.items() if v != prm.DEFAULTS[k]}
    if changed:
        log(f"[solve] parameter overrides: {changed}")
    trk = dict(np.load(track_path, allow_pickle=False))
    sam_path = track_path.replace(".track.npz", ".sam3d.npz")
    sam = dict(np.load(sam_path)) if os.path.exists(sam_path) else None
    out = solve_arrays(trk, sam, focal=focal, log=log)
    vis_info = out.pop("_vis_info")
    np.savez_compressed(out_path, **out)
    n, leg_conf, root, airborne, contacts = (out[k] for k in ("n", "leg_conf", "root", "airborne", "contacts"))
    log(f"[solve] take written: {n} frames, leg conf {leg_conf.mean():.2f}, "
        f"root travel {np.ptp(root[:, 0]):.2f} m (x) {np.ptp(root[:, 1]):.2f} m (depth), "
        f"airborne frames {(airborne > 0.03).sum()}, contacts L {(contacts[:, 0] > .5).mean():.0%} "
        f"R {(contacts[:, 1] > .5).mean():.0%}; visemes: {vis_info}")
    return out_path
