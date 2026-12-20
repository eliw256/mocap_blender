"""Real-video training data from AIST++: the 5 dancers that are NOT in the D5b eval (d08, d12, d15, d18, d26).

  .venv-trt/bin/python -m mocap.distill.aistpp_train check            label sanity vs. AIST++'s own 3D keypoints
  .venv-trt/bin/python -m mocap.distill.aistpp_train build [--views 9]   write the training "scene"

Labels come from AIST++'s SMPL fits (motions/*.pkl: 72 pose params, a translation and one uniform scale per
sequence, no betas) driven through OUR SMPL-X model (zero betas, the shared 21 body joints; SMPL's two hand
joints dropped). So every label uses exactly the BEDLAM definition of the 75 points (SMPL-X joint names, hip
JOINT centres) and the student isn't taught a second meaning of "hip". Fingers aren't in AIST++, so hand points
(and the knuckle points 17-22 of the 33) are masked out of the loss (per-scene `mask`).

The scene has the BEDLAM layout mocap.distill.train reads (labels.npz + mp4/<seq>.mp4, see bedlam.build_scene):
each 59.94 fps 1080p original is cut into 5 s chunks of every 2nd frame (29.97 fps), 1280x720, so a loader
worker never decodes a long 1080p file to reach a frame. Out: out/aistpp/train_scene/ (not committed; AIST's terms
forbid redistributing the videos or anything derived from them).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import os
import pickle
import re
import subprocess
import sys

import cv2
import numpy as np

from . import aistpp as A

REPO = A.REPO
VID = os.path.join(REPO, "downloads", "aist_train")
SCENE = os.path.join(A.DATA, "train_scene")
DANCERS = ("d08", "d12", "d15", "d18", "d26")
CHUNK = 150                                      # frames per chunk at 29.97 fps (5 s)
W, H = 1280, 720


def sequences():
    ign = {l.strip() for l in open(os.path.join(A.DATA, "ignore_list.txt")) if l.strip()}
    out = []
    for p in sorted(glob.glob(os.path.join(A.DATA, "motions", "*.pkl"))):
        s = os.path.basename(p)[:-4]
        if any(f"_{d}_" in s for d in DANCERS) and s not in ign:
            out.append(s)
    return out


def assert_not_eval(seqs):
    """No sequence, dancer or view of the D5b eval may be in the training set."""
    src = open(os.path.join(A.STOCK, "AIST_SOURCE.txt")).read()
    eval_dancers = set(re.findall(r"_(d\d\d)_", src))
    eval_seqs = {A.seq_name(r) for r in A.clip_sources().values()}
    for s in seqs:
        d = re.search(r"_(d\d\d)_", s).group(1)
        assert d not in eval_dancers, f"{s}: dancer {d} is in the eval"
        assert s not in eval_seqs, f"{s} is an eval sequence"


class SMPLXFromAIST:
    def __init__(self):
        from . import bedlam as B
        self.lab = B.Labeler()

    def world_points(self, seq):
        """(n, 75, 3) cm in AIST++ world coordinates, at the annotation rate (60 fps)."""
        m = pickle.load(open(os.path.join(A.DATA, "motions", seq + ".pkl"), "rb"))
        poses72 = np.asarray(m["smpl_poses"], np.float64).reshape(-1, 72)
        sc = float(np.asarray(m["smpl_scaling"]).reshape(-1)[0])
        trans = np.asarray(m["smpl_trans"], np.float64)
        poses = np.zeros((len(poses72), 165))
        poses[:, :66] = poses72[:, :66]                  # global + 21 body joints (SMPL 22/23 = hands: dropped)
        out = []
        for i in range(0, len(poses), 2048):
            J, _ = self.lab.smplx(poses[i:i + 2048], np.zeros(11), trans[i:i + 2048] / sc)
            out.append(J[:, self.lab.kp_ix] * sc)       # AIST++'s convention: the model scaled uniformly
        P = np.concatenate(out)
        # SMPL and SMPL-X put the pelvis at different rest positions, so the same translation lands every
        # joint ~12 cm off (a constant world vector, spread 0.5 cm across sequences). Remove it per sequence:
        # the median offset to AIST++'s triangulated limb joints (not hips: COCO hips are another definition).
        K = pickle.load(open(os.path.join(A.DATA, "keypoints3d", seq + ".pkl"), "rb"))["keypoints3d_optim"]
        n = min(len(P), len(K))
        lim = [5, 6, 7, 8, 9, 10, 13, 14, 15, 16]
        off = np.median((P[:n][:, [A.COCO2MP[c] for c in lim]] - K[:n][:, lim]).reshape(-1, 3), axis=0)
        return P - off


def check(a):
    """Our SMPL-X labels vs. AIST++'s triangulated COCO keypoints, per joint (cm), on training sequences."""
    seqs = sequences()
    assert_not_eval(seqs)
    conv = SMPLXFromAIST()
    per = {i: [] for i in range(17)}
    for s in seqs[:: max(1, len(seqs) // 12)]:
        P = conv.world_points(s)
        K = pickle.load(open(os.path.join(A.DATA, "keypoints3d", s + ".pkl"), "rb"))["keypoints3d_optim"]
        n = min(len(P), len(K))
        for ci, mi in A.COCO2MP.items():
            per[ci].append(np.linalg.norm(P[:n, mi] - K[:n, ci], axis=-1).mean())
    names = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
             "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank"]
    for ci in range(17):
        print(f"{names[ci]:6s} {np.mean(per[ci]):5.1f} cm")
    print("limbs (sho/elb/wri/kne/ank) mean %.1f cm" % np.mean([np.mean(per[c]) for c in (5, 6, 7, 8, 9, 10, 13, 14, 15, 16)]))


def cut(video, out_dir, stem):
    """Every 2nd frame, 1280x720, in CHUNK-frame H.264 pieces: [(name, n_frames)]."""
    cap = cv2.VideoCapture(video)
    chunks, i, kept, proc, n_in = [], 0, 0, None, 0

    def close():
        if proc is not None:
            proc.stdin.close()
            proc.wait()
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % 2 == 0:
            if kept % CHUNK == 0:
                close()
                name = f"{stem}_{kept // CHUNK:03d}"
                proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                         "-s", f"{W}x{H}", "-r", "30000/1001", "-i", "-", "-c:v", "libx264",
                                         "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                                         os.path.join(out_dir, name + ".mp4")], stdin=subprocess.PIPE)
                chunks.append([name, 0])
            proc.stdin.write(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA).tobytes())
            chunks[-1][1] += 1
            kept += 1
        i += 1
    close()
    cap.release()
    return chunks, i


def build_view(args):
    seq, view, P_world = args
    raw = seq.replace("_cAll_", f"_{view}_")
    video = os.path.join(VID, raw + ".mp4")
    if not os.path.exists(video):
        return None
    cam = A.camera(raw)
    chunks, n_raw = cut(video, os.path.join(SCENE, "mp4"), raw)
    Kc = cam["K"].copy()
    Kc[:2] *= W / cam["size"][0]                         # 1920x1080 -> 1280x720
    rows = []
    g = 0
    for name, n in chunks:
        j = np.arange(n) + g                             # kept-frame index -> raw frame 2j -> annotation
        k = np.round(2 * j / 59.94 * 60).astype(int)
        ok = k < len(P_world)
        Pc = np.full((n, 75, 3), np.nan)
        Pc[ok] = (np.einsum("ij,nkj->nki", cam["R"], P_world[k[ok]]) + cam["t"]) / 100.0      # metres
        uv = np.full((n, 75, 2), np.nan)
        if ok.any():
            pts, _ = cv2.projectPoints((Pc[ok] * 100).reshape(-1, 3), np.zeros(3), np.zeros(3), Kc, cam["dist"])
            uv[ok] = pts.reshape(-1, 75, 2)
        rows.append((name, Pc, uv, ok))
        g += n
    return rows


def build(a):
    seqs = sequences()
    assert_not_eval(seqs)
    os.makedirs(os.path.join(SCENE, "mp4"), exist_ok=True)
    conv = SMPLXFromAIST()
    views = [f"c{c:02d}" for c in range(1, a.views + 1)]
    names, cols = [], {k: [] for k in ("seq", "body", "frame", "valid", "kp3d", "kp2d", "center", "scale")}
    jobs = []
    for s in seqs:
        P = conv.world_points(s)
        jobs += [(s, v, P) for v in views]
    print(f"[aistpp_train] {len(seqs)} sequences x {len(views)} views", flush=True)
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(build_view, jobs):
            if res is None:
                continue
            for name, Pc, uv, ok in res:
                si = len(names)
                names.append(name)
                n = len(Pc)
                # BEDLAM's box rule: body points inside the image, x1.2, scale = side / 200 (here: the 33 body points)
                b = uv[:, :33]
                inside = (b[..., 0] >= 0) & (b[..., 0] <= W) & (b[..., 1] >= 0) & (b[..., 1] <= H) & ok[:, None]
                lo = np.where(inside[..., None], b, np.inf).min(1)
                hi = np.where(inside[..., None], b, -np.inf).max(1)
                center = (lo + hi) / 2
                scale = (hi - lo).max(1) / 200 * 1.2
                valid = ok & (inside.sum(1) >= 8) & (Pc[:, :33, 2] > 0.2).all(1)
                for k_, v_ in (("seq", np.full(n, si)), ("body", np.zeros(n)), ("frame", np.arange(n)),
                               ("valid", valid), ("kp3d", np.nan_to_num(Pc)), ("kp2d", np.nan_to_num(uv)),
                               ("center", np.nan_to_num(center)), ("scale", np.nan_to_num(scale))):
                    cols[k_].append(v_)
            print(f"[aistpp_train] {len(names)} chunks", flush=True)
    mask = np.ones(75, np.float32)
    mask[33:] = 0                                        # no fingers in AIST++
    mask[17:23] = 0                                      # knuckle points of the 33 come from the (flat) fingers
    np.savez(os.path.join(SCENE, "labels.npz"), seq=np.concatenate(cols["seq"]).astype(np.int32),
             body=np.concatenate(cols["body"]).astype(np.int16), frame=np.concatenate(cols["frame"]).astype(np.int32),
             valid=np.concatenate(cols["valid"]).astype(bool), kp3d=np.concatenate(cols["kp3d"]).astype(np.float32),
             kp2d=np.concatenate(cols["kp2d"]).astype(np.float32),
             center=np.concatenate(cols["center"]).astype(np.float32),
             scale=np.concatenate(cols["scale"]).astype(np.float32), seq_names=np.array(names), rotate=np.array(False),
             mask=mask)
    v = np.concatenate(cols["valid"])
    print(f"[aistpp_train] done: {len(names)} chunks, {len(v)} frames, {int(v.sum())} valid -> {SCENE}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    b = sub.add_parser("build")
    b.add_argument("--views", type=int, default=9)
    b.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    {"check": check, "build": build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
