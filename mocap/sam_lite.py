"""SAM-lite: SAM 3D Body's body estimate, predicted from the fast trackers.

SAM 3D Body is most of today's quality (README section 14), but it costs ~0.65 s/frame on
the RTX 2070 and live has 100 ms. This is a small network trained on the cached SAM 3D
Body takes to predict, for one frame, what SAM 3D Body would have said from what
MediaPipe and RTMW3D saw in that frame. Its output has SAM 3D Body's own format
(.sam3d.npz fields), so the solver uses it unchanged through apply_sam3d.

Per frame, causal, ~1 ms in numpy: it fits the live path.

This file is numpy only (it runs in .venv); training uses torch from .venv-sam3d:
  .venv-sam3d/bin/python -m mocap.sam_lite_train            # cross-validated + final model
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models_lite", "sam_lite.npz")
SAM_FOCAL = 1.147          # SAM 3D Body's focal length, as a fraction of the long image side
RTM_KEEP = list(range(23)) + list(range(91, 133))     # body + feet + both hands (no face)
N_KP = 70


def _hip_px(px):
    return (px[:, 23, :2] + px[:, 24, :2]) / 2


def features(trk: dict) -> np.ndarray:
    """(n, F) float32 input features, one row per frame, from one frame each."""
    px = trk["pose_px"].astype(np.float64)                       # x, y, z, vis, presence
    n = len(px)
    hip = _hip_px(px)
    sh = (px[:, 11, :2] + px[:, 12, :2]) / 2
    scale = np.linalg.norm(sh - hip, axis=1)
    rt = trk["rtm"].astype(np.float64)[:, RTM_KEEP]
    # fall back to RTMW's own torso when MediaPipe has none
    rhip = (rt[:, 11, :2] + rt[:, 12, :2]) / 2
    rsh = (rt[:, 5, :2] + rt[:, 6, :2]) / 2
    bad = ~np.isfinite(scale) | (scale < 5)
    hip[bad] = rhip[bad]
    scale[bad] = np.linalg.norm(rsh - rhip, axis=1)[bad]
    scale = np.where(np.isfinite(scale) & (scale > 5), scale, np.nan)
    norm2 = lambda p: (p - hip[:, None]) / scale[:, None, None]
    W = max(trk["size"])
    f = [norm2(px[:, :, :2]).reshape(n, -1), px[:, :, 3:5].reshape(n, -1),
         trk["pose_world"].astype(np.float64).reshape(n, -1),
         norm2(rt[:, :, :2]).reshape(n, -1), rt[:, :, 2:4].reshape(n, -1),
         trk["hand_world"].astype(np.float64).reshape(n, -1) * 10,
         trk["hand_score"].astype(np.float64).reshape(n, -1),
         ((hip - np.asarray(trk["size"]) / 2) / W), (scale / W)[:, None]]
    X = np.concatenate(f, 1)
    miss = ~np.isfinite(X)
    X[miss] = 0
    # one flag per block of missing data (person, MP pose, RTM, each hand)
    flags = np.stack([~np.isfinite(scale), np.isnan(px[:, 0, 0]), np.isnan(rt[:, 0, 0]),
                      np.isnan(trk["hand_world"][:, 0, 0, 0]), np.isnan(trk["hand_world"][:, 1, 0, 0])], 1)
    return np.concatenate([X, flags], 1).astype(np.float32)


def targets(sam: dict) -> tuple[np.ndarray, np.ndarray]:
    """SAM 3D Body keypoints, hip-centred (as apply_sam3d uses them), and validity."""
    kp = sam["kp3d"].astype(np.float64)
    hip = (kp[:, 9] + kp[:, 10]) / 2
    return (kp - hip[:, None]).reshape(len(kp), -1).astype(np.float32), sam["valid"].astype(bool)


def load(path=MODEL):
    m = dict(np.load(path))
    return m


def mlp(X, m):
    h = (X - m["x_mu"]) / m["x_sd"]
    i = 0
    while f"W{i}" in m:
        h = h @ m[f"W{i}"] + m[f"b{i}"]
        if f"W{i + 1}" in m:
            h = np.maximum(h, 0)
        i += 1
    return h * m["y_sd"] + m["y_mu"]


def predict_sam(trk: dict, m=None) -> dict:
    """A SAM 3D Body-format dict for these frames, from the trackers only."""
    m = m if m is not None else load()
    X = features(trk)
    n = len(X)
    kp = mlp(X, m).reshape(n, N_KP, 3)
    valid = (X[:, -5] < 0.5) & (X[:, -4] < 0.5)          # a person and a MediaPipe pose
    W = float(max(trk["size"]))
    f = SAM_FOCAL * W
    # depth: put the predicted body at the distance where it matches its 2D size
    px = trk["pose_px"].astype(np.float64)
    hip2 = _hip_px(px)
    pairs = [(11, 23), (12, 24), (11, 12), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28)]
    mp2sam = {11: 5, 12: 6, 23: 9, 24: 10, 25: 11, 26: 12, 27: 13, 28: 14}
    l2 = sum(np.linalg.norm(px[:, a, :2] - px[:, b, :2], axis=1) for a, b in pairs)
    l3 = sum(np.linalg.norm(kp[:, mp2sam[a], :2] - kp[:, mp2sam[b], :2], axis=1) for a, b in pairs)
    z = f * l3 / np.maximum(l2, 1e-6)
    cx, cy = np.asarray(trk["size"], float) / 2
    hip_cam = np.stack([(hip2[:, 0] - cx) * z / f, (hip2[:, 1] - cy) * z / f, z], 1)
    hip3 = (kp[:, 9] + kp[:, 10]) / 2
    cam_t = hip_cam - hip3
    valid &= np.isfinite(cam_t).all(1)
    kp[~valid] = np.nan
    cam_t[~valid] = np.nan
    return {"valid": valid, "kp3d": kp.astype(np.float32), "cam_t": cam_t.astype(np.float32),
            "focal": np.full((n, 1), f, np.float32), "size": np.asarray(trk["size"])}
