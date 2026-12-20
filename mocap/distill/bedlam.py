"""BEDLAM v1 (MP4 + ground truth) -> labels in the take's keypoint format, for the distilled student.

Every body in every video frame gets the 33 BlazePose-order points plus 21 per hand (left, then
right), in camera space (metres; x right, y down, z forward, as MediaPipe's 3D) and in pixels of
the upright frame. The camera and body maths are BEDLAM's own (pixelite1201/BEDLAM,
data_processing/df_full_body.py), kept as written so the labels match the dataset's reference:
video frame i <-> camera row i <-> motion frame start_frame + i. Close-up scenes are portrait:
their MP4s are upright 720x1280 (the PNG release stores them rotated; read_clip handles both).

  .venv-trt/bin/python -m mocap.distill.bedlam labels SCENE_DIR [...]   # -> SCENE_DIR/labels.npz
  .venv-trt/bin/python -m mocap.distill.bedlam check SCENE_DIR OUT.jpg  # labels drawn on frames

Data layout (out/bedlam/, gitignored): scenes/<scene>/{be_seq.csv, ground_truth/camera, mp4},
smplx_gt/neutral_ground_truth_motioninfo/<person>/<motion>/motion_seq.npz,
body_models/models/smplx/SMPLX_NEUTRAL.npz.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = "/home/eli/Documents/mocap_blender/out/bedlam"
GT = os.path.join(ROOT, "smplx_gt", "neutral_ground_truth_motioninfo")
MODELS = os.path.join(ROOT, "body_models", "models")

# --- the take's 33 BlazePose points from SMPL-X joint names ("left" = the person's left)
MP33 = ["nose", "EYE_INNER_L", "left_eye", "EYE_OUTER_L", "EYE_INNER_R", "right_eye", "EYE_OUTER_R",
        "left_ear", "right_ear", "MOUTH_L", "MOUTH_R", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_pinky1", "right_pinky1", "left_index1",
        "right_index1", "left_thumb2", "right_thumb2", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel", "left_big_toe",
        "right_big_toe"]
# MediaPipe hand order: wrist, thumb CMC MCP IP TIP, index MCP PIP DIP TIP, middle, ring, pinky
HAND = ["{s}_wrist", "{s}_thumb1", "{s}_thumb2", "{s}_thumb3", "{s}_thumb", "{s}_index1", "{s}_index2",
        "{s}_index3", "{s}_index", "{s}_middle1", "{s}_middle2", "{s}_middle3", "{s}_middle",
        "{s}_ring1", "{s}_ring2", "{s}_ring3", "{s}_ring", "{s}_pinky1", "{s}_pinky2", "{s}_pinky3", "{s}_pinky"]
N_KP = 33 + 42


def keypoint_index(rest_joints):
    """Indices into SMPL-X's 127 output joints for the 75 points. Eye and mouth corners come from
    the face landmarks, picked by geometry on the rest pose (inner = nearer the nose)."""
    from smplx.joint_names import JOINT_NAMES
    names = JOINT_NAMES[:len(rest_joints)]
    ix = {n: i for i, n in enumerate(names)}
    J = rest_joints
    nose = J[ix["nose"]]

    def corners(prefix, k):
        cand = [ix[f"{prefix}{d}"] for d in range(1, 7) if f"{prefix}{d}" in ix]   # eye contour landmarks
        d = np.linalg.norm(J[cand] - nose, axis=1)
        return cand[int(np.argmin(d))] if k == "inner" else cand[int(np.argmax(d))]

    def mouth(side):
        cand = [ix[n] for n in names if n.startswith(f"{side}_mouth_")]
        sgn = 1 if side == "left" else -1        # SMPL-X +x is the person's left
        return cand[int(np.argmax(sgn * J[cand, 0]))]
    special = {"EYE_INNER_L": corners("left_eye", "inner"), "EYE_OUTER_L": corners("left_eye", "outer"),
               "EYE_INNER_R": corners("right_eye", "inner"), "EYE_OUTER_R": corners("right_eye", "outer"),
               "MOUTH_L": mouth("left"), "MOUTH_R": mouth("right")}
    # the bare "left_eye"/"right_eye" points are the eye centres (vertex joints), not landmarks
    out = [special[n] if n in special else ix[n] for n in MP33]
    out += [ix[h.format(s=s)] for s in ("left", "right") for h in HAND]
    return np.array(out)


# --- BEDLAM's maths (df_full_body.py), vectorised over frames where it is per-frame there
def _rod(v):
    return cv2.Rodrigues(np.asarray(v, np.float64).reshape(3, 1))[0]


def unreal2cv2(p):
    return np.roll(p, 2, 1) * np.array([1.0, -1.0, 1.0])


def cam_int(fl, sw, sh, w, h):
    return np.array([[fl / sw * w, 0, w / 2], [0, fl / sh * h, h / 2], [0, 0, 1.0]])


def scene_layout(scene_dir):
    """be_seq.csv -> [(seq_name, [body dicts])] and the close-up flag."""
    df = pd.read_csv(os.path.join(scene_dir, "be_seq.csv"))
    seqs, cur = [], None
    for _, r in df.iterrows():
        c = str(r["Comment"])
        if "sequence_name" in c:
            cur = (c.split(";")[0].split("=")[-1], [])
            seqs.append(cur)
        elif "start_frame" in c and cur is not None:
            parts = str(r["Body"]).split("_")
            cur[1].append({"person": "_".join(parts[:-1]), "motion": parts[-1],
                           "start": int(c.split(";")[0].split("=")[-1]),
                           "xyz": [r["X"], r["Y"], r["Z"]], "yaw": float(r["Yaw"])})
    return seqs, "closeup" in os.path.basename(scene_dir.rstrip("/"))


class Labeler:
    def __init__(self, device="cuda"):
        import smplx
        import torch
        self.torch, self.dev = torch, device
        self.model = smplx.create(MODELS, model_type="smplx", gender="neutral", ext="npz", num_betas=11,
                                  flat_hand_mean=True, use_pca=False).to(device)
        with torch.no_grad():
            rest = self.model(betas=torch.zeros(1, 11, device=device)).joints[0].cpu().numpy()
        self.kp_ix = keypoint_index(rest)

    def smplx(self, poses, betas, transl):
        """poses (n, 165), betas (11,), transl (n, 3) -> joints (n, 127, 3), vertices min z per frame."""
        t = self.torch
        f = lambda a: t.as_tensor(np.asarray(a), dtype=t.float32, device=self.dev)
        n = len(poses)
        with t.no_grad():
            o = self.model(betas=f(np.tile(betas, (n, 1))), global_orient=f(poses[:, :3]), body_pose=f(poses[:, 3:66]),
                           jaw_pose=f(poses[:, 66:69]), leye_pose=f(poses[:, 69:72]), reye_pose=f(poses[:, 72:75]),
                           left_hand_pose=f(poses[:, 75:120]), right_hand_pose=f(poses[:, 120:165]), transl=f(transl),
                           expression=t.zeros(n, 10, device=self.dev))
        return o.joints.cpu().numpy().astype(np.float64), o.vertices.cpu().numpy()

    def body(self, motion, start, n_frames, cam, xyz, body_yaw, rotate):
        """One body over a sequence: (frame index, kp3d cam (75,3), kp2d (75,2), center, scale, valid)."""
        idx = np.arange(n_frames) + start
        ok = idx < len(motion["poses"])
        idx, fr = idx[ok], np.arange(n_frames)[ok]
        if not len(fr):
            return None
        poses = motion["poses"][idx].astype(np.float64)
        transl = motion["trans"][idx].astype(np.float64)
        beta = motion["betas"].astype(np.float64)
        if rotate:
            SW, SH, W, H = 20.25, 36.0, 720, 1280
        else:
            SW, SH, W, H = 36.0, 20.25, 1280, 720
        j_rest, _ = self.smplx(np.zeros((1, 165)), beta, np.zeros((1, 3)))
        j0 = j_rest[0, 0]                                 # pelvis: depends on shape only
        T = np.diag([1.0, -1.0, -1.0])
        pose_cam, c_trans, cam_t, K = poses.copy(), np.zeros((len(fr), 3)), np.zeros((len(fr), 3)), []
        for k, i in enumerate(fr):
            pitch, yaw = -cam["pitch"][i], -cam["yaw"][i]
            roll = -cam["roll"][i] + (90 if rotate else 0)
            K.append(cam_int(cam["focal_length"][i], SW, SH, W, H))
            # get_cam_rotmat + get_cam_trans
            r_ct = _rod([0, 0, np.radians(roll)]) @ _rod([np.radians(pitch), 0, 0]) @ _rod([0, np.radians(yaw), 0])
            ct = unreal2cv2(np.array([xyz]) / 100) - unreal2cv2(np.array([[cam["x"][i], cam["y"][i], cam["z"][i]]]) / 100)
            cam_t[k] = (r_ct @ ct.T).T[0]
            # get_global_orient
            tb = _rod([0, np.radians(body_yaw - 90 + yaw), 0]) @ T
            final = _rod([0, 0, np.radians(roll)]) @ _rod([np.radians(pitch), 0, 0])
            w_go = cv2.Rodrigues(tb @ _rod(poses[k, :3]))[0][:, 0]
            l_tr = tb @ j0 + tb @ transl[k]
            pose_cam[k, :3] = cv2.Rodrigues(final @ _rod(w_go))[0][:, 0]
            c_trans[k] = final @ l_tr - j0
        K = np.array(K)
        J, V = self.smplx(pose_cam, beta, c_trans)
        P = J[:, self.kp_ix] + cam_t[:, None]              # camera space, metres
        z = np.maximum(P[..., 2:], 1e-6)
        uv = np.einsum("nij,nkj->nki", K, P / z)[..., :2]
        # BEDLAM's box: SMPL-X body joints 0-21 inside the image, x1.2, scale = side/200
        Jb = J[:, :22] + cam_t[:, None]
        uvb = np.einsum("nij,nkj->nki", K, Jb / np.maximum(Jb[..., 2:], 1e-6))[..., :2]
        inside = (uvb[..., 0] >= 0) & (uvb[..., 0] <= W) & (uvb[..., 1] >= 0) & (uvb[..., 1] <= H)
        lo = np.where(inside[..., None], uvb, np.inf).min(1)
        hi = np.where(inside[..., None], uvb, -np.inf).max(1)
        center = (lo + hi) / 2
        scale = (hi - lo).max(1) / 200 * 1.2
        front = (V[..., 2] + cam_t[:, 2:3]).min(1) > 0
        valid = (inside.sum(1) >= 8) & front
        return fr, P.astype(np.float32), uv.astype(np.float32), center.astype(np.float32), scale.astype(np.float32), valid, K


def build_scene(scene_dir, lab):
    seqs, rotate = scene_layout(scene_dir)
    out = {k: [] for k in ("seq", "frame", "body", "kp3d", "kp2d", "center", "scale", "valid", "K")}
    seq_names = []
    for si, (name, bodies) in enumerate(seqs):
        cam = pd.read_csv(os.path.join(scene_dir, "ground_truth", "camera", f"{name}_camera.csv")).to_dict("list")
        n = len(cam["x"])
        seq_names.append(name)
        for bi, b in enumerate(bodies):
            m = np.load(os.path.join(GT, b["person"], b["motion"], "motion_seq.npz"), allow_pickle=True)
            r = lab.body(m, b["start"], n, cam, b["xyz"], b["yaw"], rotate)
            if r is None:
                continue
            fr, P, uv, c, s, v, K = r
            for k, val in (("seq", np.full(len(fr), si)), ("frame", fr), ("body", np.full(len(fr), bi)), ("kp3d", P),
                           ("kp2d", uv), ("center", c), ("scale", s), ("valid", v), ("K", K)):
                out[k].append(val)
        if si % 50 == 0:
            print(f"[bedlam] {os.path.basename(scene_dir)}: {si + 1}/{len(seqs)} sequences", flush=True)
    arr = {k: np.concatenate(v) for k, v in out.items()}
    path = os.path.join(scene_dir, "labels.npz")
    np.savez_compressed(path, seq_names=np.array(seq_names), rotate=rotate, **arr)
    print(f"[bedlam] {path}: {len(arr['frame'])} body-frames, {int(arr['valid'].sum())} valid, "
          f"{len(seq_names)} sequences", flush=True)
    return path


def labels_mm(scene_dir):
    """labels.npz as memory-mapped .npy files (written once to scene_dir/labels_mm/), so loader
    workers share one copy through the page cache instead of each holding all 5 M rows; plus
    valid rows grouped by sequence: vrows[voff[i]:voff[i+1]] are sequence vseq[i]'s valid rows."""
    d = os.path.join(scene_dir, "labels_mm")
    if not os.path.exists(os.path.join(d, "voff.npy")):
        os.makedirs(d, exist_ok=True)
        with np.load(os.path.join(scene_dir, "labels.npz")) as z:
            for k in z.files:
                np.save(os.path.join(d, k + ".npy"), z[k])
            v = np.flatnonzero(z["valid"])
            seq = z["seq"][v]
        order = np.argsort(seq, kind="stable")
        v, seq = v[order], seq[order]
        starts = np.r_[0, np.flatnonzero(np.diff(seq)) + 1]
        np.save(os.path.join(d, "vrows.npy"), v.astype(np.int64))
        np.save(os.path.join(d, "vseq.npy"), seq[starts].astype(np.int64))
        np.save(os.path.join(d, "voff.npy"), np.r_[starts, len(v)].astype(np.int64))
    return {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d) if f.endswith(".npy")}


def read_clip(scene_dir, seq_name, rotate, last=None, threads=0, keep=None):
    """Frames 0..last (default: all) of one video, upright, RGB. The MP4s have one keyframe, so
    any frame costs decoding from the start; stop at the last one needed. threads: FFmpeg decode
    threads (1 in loader workers, so they don't oversubscribe the CPU)."""
    path = os.path.join(scene_dir, "mp4", seq_name + ".mp4")
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads]) if threads else cv2.VideoCapture(path)
    keep = None if keep is None else {int(k) for k in keep}
    if keep is not None and last is None:
        last = max(keep)
    frames, i = ({} if keep is not None else []), 0
    while last is None or i <= last:
        ok, f = cap.read()
        if not ok:
            break
        if keep is None or i in keep:              # keep=: only the frames that will be used
            if rotate and f.shape[1] > f.shape[0]:      # PNG layout: portrait stored rotated
                f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)      # (the MP4s are already upright 720x1280)
            f = f[..., ::-1]
            if keep is None:
                frames.append(f)
            else:
                frames[i] = f
        i += 1
    return frames


BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28), (27, 29), (27, 31), (28, 30), (28, 32), (0, 7), (0, 8)]


def check(scene_dir, out_path, n=8, seed=0):
    """Labels drawn on n random valid body-frames (full frame + the 384 crop), tiled."""
    L = np.load(os.path.join(scene_dir, "labels.npz"))
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.flatnonzero(L["valid"]), n, replace=False)
    tiles = []
    for p in pick:
        name = str(L["seq_names"][L["seq"][p]])
        img = read_clip(scene_dir, name, bool(L["rotate"]))[int(L["frame"][p])].copy()[..., ::-1].copy()
        uv = L["kp2d"][p]
        for a, b in BONES:
            cv2.line(img, tuple(int(x) for x in uv[a]), tuple(int(x) for x in uv[b]), (0, 255, 0), 2)
        for k in range(N_KP):
            cv2.circle(img, tuple(int(x) for x in uv[k]), 2, (0, 0, 255) if k < 33 else (255, 0, 0), -1)
        c, s = L["center"][p], L["scale"][p] * 200
        crop = crop_square(img, c, s, 384)
        h = 384
        full = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
        cv2.putText(full, f"{name} f{int(L['frame'][p])} b{int(L['body'][p])}", (8, 24), 0, 0.7, (255, 255, 255), 2)
        tiles.append(np.concatenate([full, crop], 1))
    w = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0))) for t in tiles]
    cv2.imwrite(out_path, np.concatenate(tiles, 0))
    print("[bedlam] check ->", out_path)


def crop_square(img, center, side, res):
    """Square crop of `side` px around `center`, resized to res (zero padding outside the image)."""
    s = res / side
    M = np.array([[s, 0, res / 2 - s * center[0]], [0, s, res / 2 - s * center[1]]])
    return cv2.warpAffine(img, M, (res, res), flags=cv2.INTER_LINEAR, borderValue=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("labels")
    a.add_argument("scenes", nargs="+")
    c = sub.add_parser("check")
    c.add_argument("scene")
    c.add_argument("out")
    c.add_argument("--n", type=int, default=8)
    args = ap.parse_args(argv)
    if args.cmd == "labels":
        lab = Labeler()
        for s in args.scenes:
            build_scene(s, lab)
    else:
        check(args.scene, args.out, args.n)


if __name__ == "__main__":
    sys.exit(main())
