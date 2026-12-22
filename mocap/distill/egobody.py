"""EgoBody (ETH; research licence, never committed): HoloLens2 egocentric video of an interactee whose SMPL-X fit is
known, as our 75-point ground truth in the egocentric camera. The closest public data to "glasses looking at a friend".

  .venv-trt/bin/python -m mocap.distill.egobody sign      which camera-axis convention lands on the shipped OpenPose 2D
  .venv-trt/bin/python -m mocap.distill.egobody check     20 val frames with the projected joints drawn (local only)

Data (egobody/ in the repo folder, val + test extracted):
  egocentric_color/<rec>/<date>/PV/<ts>_frame_<k>.jpg     1920x1080 frames; <date>_pv.txt: cx, cy, w, h, then per
                                                          frame ts, fx, fy, pv2world (16)
  egocentric_color/<rec>/<date>/valid_frame.npz           imgname, valid (person in view / fit usable)
  egocentric_color/<rec>/<date>/keypoints.npz             the interactee's OpenPose BODY_25 2D (imgname, keypoints)
  smplx_interactee_<split>/<rec>/body_idx_*/results/frame_<k>/000.pkl   SMPL-X (gender, 10 betas, PCA hands 12),
                                                          in the Kinect master camera
  transf_matrices_all_seqs.pkl                            per recording: trans_kinect2holo (4x4) and
                                                          trans_world2pv {ts: 4x4}
Chain: P_pv = world2pv[ts] @ kinect2holo @ P_kinect; then the HoloLens PV camera's axis sign (found by `sign`).
"""
from __future__ import annotations

import argparse
import csv
import functools
import glob
import os
import pickle
import re
import sys

import numpy as np

REPO = "/home/eli/Documents/mocap_blender"
EGO = os.path.join(REPO, "egobody")
CHECK = os.path.join(REPO, "out", "egobody", "check")
# OpenPose BODY_25 -> our 33 (BlazePose order): nose, shoulders, elbows, wrists, hips, knees, ankles
OP2MP = {0: 0, 2: 12, 3: 14, 4: 16, 5: 11, 6: 13, 7: 15, 9: 24, 10: 26, 11: 28, 12: 23, 13: 25, 14: 27}
# the camera-axis sign of the PV frame, as `sign` found it: points in front of the camera have -z (OpenGL style)
FLIP = np.array([1.0, -1.0, -1.0])


def split(name):
    rows = list(csv.reader(open(os.path.join(EGO, "data_splits.csv"))))
    col = rows[0].index(name)
    return [r[col] for r in rows[1:] if len(r) > col and r[col]]


@functools.lru_cache(maxsize=4)
def _transf():
    return pickle.load(open(os.path.join(EGO, "transf_matrices_all_seqs.pkl"), "rb"))


def split_of(rec):
    for s in ("train", "val", "test"):
        if rec in split(s):
            return s
    raise KeyError(rec)


class Recording:
    """One recording: frames (in order), intrinsics, ground truth (our 75 points in the PV camera, metres)."""

    def __init__(self, rec):
        self.rec = rec
        d = glob.glob(os.path.join(EGO, "egocentric_color", rec, "*/"))
        if not d:
            raise FileNotFoundError(f"{rec}: no extracted frames")
        self.dir = d[0].rstrip("/")
        lines = open(glob.glob(os.path.join(self.dir, "*_pv.txt"))[0]).read().split("\n")
        cx, cy, w, h = (float(v) for v in lines[0].split(","))
        self.c, self.size = (cx, cy), (int(w), int(h))
        self.f = {}
        for l in lines[1:]:
            if l.strip():
                v = l.split(",")
                self.f[v[0]] = (float(v[1]), float(v[2]))
        vf = np.load(os.path.join(self.dir, "valid_frame.npz"), allow_pickle=True)
        valid = {os.path.basename(str(n)): bool(v) for n, v in zip(vf["imgname"], vf["valid"])}
        self.frames = []                                  # (k, ts, path, valid)
        for p in sorted(glob.glob(os.path.join(self.dir, "PV", "*.jpg"))):
            m = re.match(r"(\d+)_frame_(\d+)\.jpg", os.path.basename(p))
            ts, k = m.group(1), int(m.group(2))
            self.frames.append((k, ts, p, valid.get(os.path.basename(p), False)))
        self.frames.sort()
        t = _transf()[rec]
        self.k2h, self.w2pv = np.asarray(t["trans_kinect2holo"], np.float64), t["trans_world2pv"]
        self.split = split_of(rec)

    def fit_path(self, k):
        g = glob.glob(os.path.join(EGO, f"smplx_interactee_{self.split}", self.rec, "body_idx_*", "results",
                                   f"frame_{k:05d}", "*.pkl"))
        return g[0] if g else None

    def K(self, ts):
        fx, fy = self.f[ts]
        return np.array([[fx, 0, self.c[0]], [0, fy, self.c[1]], [0, 0, 1.0]])

    def to_cam(self, P_kinect, ts):
        """(n, 3) Kinect-frame points -> PV camera axes (x right, y down, z forward, like ours)."""
        T = np.asarray(self.w2pv[ts], np.float64) @ self.k2h
        P = np.c_[P_kinect, np.ones(len(P_kinect))] @ T.T
        return P[:, :3] * FLIP

    def openpose(self):
        z = np.load(os.path.join(self.dir, "keypoints.npz"), allow_pickle=True)
        return {os.path.basename(str(n)): k for n, k in zip(z["imgname"], z["keypoints"])}


class Fits:
    """EgoBody SMPL-X fits -> our 75 points (bedlam.keypoint_index), one gendered model each."""

    def __init__(self, device="cuda"):
        import smplx
        import torch
        from . import bedlam as B
        self.torch, self.dev, self.models, self.smplx, self.B = torch, device, {}, smplx, B

    def model(self, gender):
        if gender not in self.models:
            m = self.smplx.create(os.path.join(self.B.ROOT, "body_models", "models"), model_type="smplx", gender=gender,
                                  ext="npz", num_betas=10, use_pca=True, num_pca_comps=12, flat_hand_mean=True).to(self.dev)
            with self.torch.no_grad():
                rest = m(betas=self.torch.zeros(1, 10, device=self.dev)).joints[0].cpu().numpy()
            self.models[gender] = (m, self.B.keypoint_index(rest))
        return self.models[gender]

    def points(self, pkl_path):
        d = pickle.load(open(pkl_path, "rb"))
        m, ix = self.model(str(d.get("gender", "neutral")))
        t = self.torch
        a = {k: t.as_tensor(np.asarray(d[k]), dtype=t.float32, device=self.dev)
             for k in ("betas", "global_orient", "transl", "body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose",
                       "leye_pose", "reye_pose", "expression")}
        with t.no_grad():
            J = m(**a).joints[0].cpu().numpy().astype(np.float64)
        return J[ix]                                      # (75, 3) Kinect frame, metres


def project(P, K):
    z = np.maximum(P[:, 2], 1e-6)
    return np.stack([K[0, 0] * P[:, 0] / z + K[0, 2], K[1, 1] * P[:, 1] / z + K[1, 2]], 1)


def gt(rec, fits=None, step=1):
    """[(k, ts, path, P_cam (75,3) or None, uv (75,2) or None, K)] for a recording's valid frames."""
    R = rec if isinstance(rec, Recording) else Recording(rec)
    fits = fits or Fits()
    out = []
    for k, ts, p, ok in R.frames[::step]:
        fp = R.fit_path(k) if ok else None
        if fp is None or ts not in R.f:
            continue
        P = R.to_cam(fits.points(fp), ts)
        K = R.K(ts)
        out.append((k, ts, p, P, project(P, K), K))
    return out


def sign(a):
    """Try the four sign conventions of the PV axes on val frames; report the median px error to OpenPose."""
    global FLIP
    fits = Fits()
    errs = {}
    for flip in ([1, 1, 1], [1, -1, -1], [-1, -1, 1], [1, 1, -1]):
        FLIP = np.array(flip, float)
        e = []
        for rec in split("val")[:4]:
            R = Recording(rec)
            op = R.openpose()
            for k, ts, p, P, uv, K in gt(R, fits, step=25):
                o = op.get(os.path.basename(p))
                if o is None or P[:, 2].min() <= 0:
                    continue
                for oi, mi in OP2MP.items():
                    if o[oi, 2] > 0.5:
                        e.append(np.linalg.norm(uv[mi] - o[oi, :2]))
        errs[str(flip)] = (round(float(np.median(e)), 1) if e else None, len(e))
        print(flip, errs[str(flip)], flush=True)


def check(a):
    import cv2
    from .bedlam import BONES
    os.makedirs(CHECK, exist_ok=True)
    fits = Fits()
    rng = np.random.default_rng(0)
    recs = split("val")
    tiles, errs = [], []
    for i in range(20):
        R = Recording(recs[i % len(recs)])
        op = R.openpose()
        rows = gt(R, fits, step=1)
        k, ts, p, P, uv, K = rows[int(rng.integers(len(rows)))]
        img = cv2.imread(p)
        o = op.get(os.path.basename(p))
        for a_, b_ in BONES:
            cv2.line(img, tuple(int(v) for v in uv[a_]), tuple(int(v) for v in uv[b_]), (0, 255, 0), 3)
        for q in uv[:33]:
            cv2.circle(img, tuple(int(v) for v in q), 5, (0, 0, 255), -1)
        if o is not None:
            for oi, mi in OP2MP.items():
                if o[oi, 2] > 0.5:
                    cv2.circle(img, tuple(int(v) for v in o[oi, :2]), 9, (255, 0, 0), 2)
                    errs.append(np.linalg.norm(uv[mi] - o[oi, :2]))
        cv2.putText(img, f"{R.rec} k={k} depth={P[23:25, 2].mean():.2f} m", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (255, 255, 255), 3)
        tiles.append(cv2.resize(img, (480, 270)))
    sheet = np.vstack([np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(5)])
    cv2.imwrite(os.path.join(CHECK, "val_20.jpg"), sheet)
    print("median px to OpenPose (13 joints, conf > 0.5):", round(float(np.median(errs)), 1), "n", len(errs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sign", "check"])
    a = ap.parse_args(argv)
    {"sign": sign, "check": check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
