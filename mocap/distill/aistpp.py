"""Ground truth for our AIST real clips from AIST++ (Google, CC BY 4.0): accuracy, not just the judge.

  .venv-trt/bin/python -m mocap.distill.aistpp align             time-align each clip to its annotations
  .venv-trt/bin/python -m mocap.distill.aistpp check             reprojection vs. MediaPipe 2D (sanity)
  .venv-trt/bin/python -m mocap.distill.aistpp eval              score every model, write the report

25 of the 30 real clips in mocap.distill.stream_eval are AIST Dance Video Database videos (stock_videos/
AIST_SOURCE.txt). AIST++ gives 3D keypoints for them (COCO-17, cm, 60 fps, triangulated from 9 cameras with
temporal smoothing: `keypoints3d_optim`) and the cameras. Data in out/aistpp/ (never committed: AIST's terms
forbid redistributing derived video data; only aggregate numbers go in the repo).

Timing: our clips are 29.97 fps cuts of the 59.94 fps originals in downloads/aist_raw/ at unknown start
offsets. `align` finds each offset by matching small greyscale thumbnails of the clip against the original;
AIST++ annotation k is time k/60 s of the original.

Joints scored (COCO-17 -> our BlazePose-order 33): shoulders, elbows, wrists, hips, knees, ankles (12) and
nose/eyes/ears (5). Both sides are hip-midpoint centred. AIST++ hips are triangulated 2D detections (COCO hip
keypoints), not SMPL(-X) joint centres like our labels, so MPJPE has a constant definitional offset at the hips
for every model; PA-MPJPE and the per-limb numbers are less affected.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys

import cv2
import numpy as np

REPO = "/home/eli/Documents/mocap_blender"
DATA = os.path.join(REPO, "out", "aistpp")
RAW = os.path.join(REPO, "downloads", "aist_raw")
STOCK = os.path.join(REPO, "stock_videos")
WORK = os.path.join(REPO, "out", "distill", "stream_eval")
OUT = os.path.join(DATA, "work")

# COCO-17 index -> our 33-point index
COCO2MP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25,
           14: 26, 15: 27, 16: 28}
LIMB12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]          # COCO indices of the 12 limb joints
HEAD5 = [0, 1, 2, 3, 4]
L_HIP, R_HIP = 11, 12                                         # COCO


def clip_sources():
    """{clip name: raw video stem} from stock_videos/AIST_SOURCE.txt."""
    txt = open(os.path.join(STOCK, "AIST_SOURCE.txt")).read()
    out = {}
    for raw, clip in re.findall(r"^(g\w+?)\s*->\s*stock_videos/(\w+)\.mp4", txt, re.M):
        out[clip] = raw
    firsts = re.findall(r"^(g(\w\w)_s(\w)M_c01_\S+?)\.mp4", txt, re.M)
    for raw, genre, kind in firsts:                     # aist_<genre>_basic (sBM) / _adv (sFM)
        out[f"aist_{genre}_{'basic' if kind == 'B' else 'adv'}"] = raw
    return out


def seq_name(raw):
    return re.sub(r"_c\d\d_", "_cAll_", raw)


def camera(raw):
    cam = re.search(r"_(c\d\d)_", raw).group(1)
    setting = dict(l.split() for l in open(os.path.join(DATA, "cameras", "mapping.txt")) if l.strip())[seq_name(raw)]
    for c in json.load(open(os.path.join(DATA, "cameras", setting + ".json"))):
        if c["name"] == cam:
            R = cv2.Rodrigues(np.asarray(c["rotation"], np.float64))[0]
            return {"K": np.asarray(c["matrix"]), "dist": np.asarray(c["distortions"]), "R": R,
                    "t": np.asarray(c["translation"], np.float64), "size": c["size"]}
    raise KeyError(cam)


def keypoints(raw):
    d = pickle.load(open(os.path.join(DATA, "keypoints3d", seq_name(raw) + ".pkl"), "rb"))
    return np.asarray(d["keypoints3d_optim"], np.float64)            # (n, 17, 3) cm, world


def thumbs(path, step=1, size=(48, 27)):
    cap = cv2.VideoCapture(path)
    out = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32)
            out.append((g - g.mean()) / (g.std() + 1e-6))
        i += 1
    return np.stack(out), cap.get(cv2.CAP_PROP_FPS)


def align_one(clip, raw):
    """Raw-video frame index of clip frame 0, and the clip's raw-frame step (2 for 29.97 from 59.94)."""
    c, cfps = thumbs(os.path.join(STOCK, clip + ".mp4"))
    r, rfps = thumbs(os.path.join(RAW, raw + ".mp4"))
    step = rfps / cfps
    m = min(len(c), 90)
    idx = np.round(np.arange(m) * step).astype(int)
    best = (1e9, 0)
    for off in range(0, len(r) - int(idx[-1]) - 1):
        e = float(np.mean(np.abs(r[off + idx] - c[:m])))
        if e < best[0]:
            best = (e, off)
    # check the whole clip at that offset
    idx_all = np.round(np.arange(len(c)) * step).astype(int) + best[1]
    ok = idx_all < len(r)
    err_all = float(np.mean(np.abs(r[idx_all[ok]] - c[ok])))
    return {"clip": clip, "raw": raw, "offset_raw_frames": best[1], "step": step, "raw_fps": rfps, "clip_fps": cfps,
            "match_err": round(best[0], 4), "match_err_all": round(err_all, 4), "n_clip": len(c), "n_raw": len(r)}


def align(a):
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for clip, raw in sorted(clip_sources().items()):
        res[clip] = align_one(clip, raw)
        print(json.dumps(res[clip]), flush=True)
    json.dump(res, open(os.path.join(OUT, "align.json"), "w"), indent=1)


def gt_camera(clip, al=None):
    """(n_clip, 17, 3) metres in the clip's camera frame (OpenCV axes: x right, y down, z forward), NaN where
    the annotation doesn't cover the frame."""
    al = al or json.load(open(os.path.join(OUT, "align.json")))[clip]
    raw = al["raw"]
    X = keypoints(raw)
    cam = camera(raw)
    t_raw = (al["offset_raw_frames"] + np.arange(al["n_clip"]) * al["step"]) / al["raw_fps"]
    k = np.round(t_raw * 60.0).astype(int)
    out = np.full((al["n_clip"], 17, 3), np.nan)
    ok = (k >= 0) & (k < len(X))
    Xc = np.einsum("ij,nkj->nki", cam["R"], X[k[ok]]) + cam["t"]
    out[ok] = Xc / 100.0
    return out, cam


def project(Xc_m, cam, out_size):
    """camera-frame metres -> pixels in a frame of out_size (W, H), the AIST camera being 1920x1080."""
    pts, _ = cv2.projectPoints(Xc_m.reshape(-1, 3) * 100.0, np.zeros(3), np.zeros(3), cam["K"], cam["dist"])
    s = out_size[0] / cam["size"][0]
    return pts.reshape(*Xc_m.shape[:-1], 2) * s


def check(a):
    """GT reprojected onto the clip vs. MediaPipe's 2D (takes/<clip>.track.npz): median px error per clip."""
    al = json.load(open(os.path.join(OUT, "align.json")))
    rows = {}
    for clip in sorted(al):
        tp = os.path.join(REPO, "takes", clip + ".track.npz")
        if not os.path.exists(tp):
            continue
        trk = np.load(tp)
        px, size = trk["pose_px"], [float(v) for v in trk["size"]]
        gt, cam = gt_camera(clip, al[clip])
        uv = project(gt, cam, size)
        n = min(len(uv), len(px))
        mp = px[:n][:, [COCO2MP[i] for i in range(17)], :2]
        vis = px[:n][:, [COCO2MP[i] for i in range(17)], 3] > 0.7
        e = np.linalg.norm(uv[:n] - mp, axis=-1)
        e[~vis] = np.nan
        rows[clip] = {"median_px": round(float(np.nanmedian(e)), 1), "p90_px": round(float(np.nanpercentile(e, 90)), 1),
                      "frame_h": size[1], "gt_cover": round(float(np.isfinite(gt[:, 0, 0]).mean()), 3)}
        print(clip, rows[clip], flush=True)
    json.dump(rows, open(os.path.join(OUT, "check.json"), "w"), indent=1)


# ------------------------------------------------------------------ evaluation
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]   # COCO limb bones
MODELS = ["student", "head_L0", "head_L1", "pipeline", "offline_nosam", "livepipe"]
CKPT = os.path.join(REPO, "out", "distill", "runs", "dec18_full", "best.pt")
HEADS = {"head_L0": os.path.join(REPO, "out", "distill", "temporal", "runs", "dec19_base_L0", "best.pt"),
         "head_L1": os.path.join(REPO, "out", "distill", "temporal", "runs", "dec19_base_L1", "best.pt")}


def blender_to_cam(P, pitch_deg):
    """Inverse of infer.to_take / student_pose: Blender-axes levelled joints -> camera axes."""
    mp = np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)
    pitch = np.radians(float(pitch_deg))
    c, s_ = np.cos(-pitch), np.sin(-pitch)
    R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    return np.einsum("ji,...j->...i", R, mp)                         # R^T


def predictions(clip, n, ckpt=None, tag="", heads=None):
    """{model: (n, 17, 3) camera-axes metres in COCO order (NaN = no output)}, cached in out/aistpp/work."""
    out = {}
    ckpt = ckpt or CKPT
    cache = os.path.join(OUT, f"{clip}_pred{tag}.npz")
    idx = [COCO2MP[i] for i in range(17)]
    if os.path.exists(cache):
        z = np.load(cache)
        return _add_nosam(clip, n, {k: z[k] for k in z.files}, idx)
    from . import infer
    from .live_student import EngineStudent
    from .temporal import load_head
    global _ENG, _HEADS
    if "_ENG" not in globals():
        _ENG = EngineStudent(ckpt)
        _HEADS = {k: load_head(v) for k, v in (heads or HEADS).items()}
    rel = infer.predict(ckpt, clip, model=_ENG)
    out["student"] = rel[:n, idx]
    for k, h in _HEADS.items():
        out[k] = infer.predict(ckpt, clip, model=_ENG, head=h)[:n, idx]
    for k in ("pipeline", "livepipe"):
        p = os.path.join(WORK, f"{clip}_{k}.take.npz")
        if not os.path.exists(p):
            continue
        t = np.load(p, allow_pickle=True)
        J = blender_to_cam(t["joints"].astype(np.float64), t["camera_pitch_deg"])[:, idx]
        pad = n - len(J)                                  # the live solver emits nothing while it warms up
        out[k] = np.concatenate([np.full((max(pad, 0), 17, 3), np.nan), J])[:n]
    for k in out:
        if len(out[k]) < n:
            out[k] = np.concatenate([out[k], np.full((n - len(out[k]), 17, 3), np.nan)])
    np.savez(cache, **out)
    return _add_nosam(clip, n, out, idx)


def _add_nosam(clip, n, out, idx):
    """The offline solver without SAM 3D Body (tools/aistpp_offline_nosam.py writes these takes)."""
    p = os.path.join(OUT, f"{clip}_offline_nosam.take.npz")
    if os.path.exists(p):
        t = np.load(p, allow_pickle=True)
        J = blender_to_cam(t["joints"].astype(np.float64), t["camera_pitch_deg"])[:n, idx]
        out["offline_nosam"] = np.concatenate([J, np.full((n - len(J), 17, 3), np.nan)]) if len(J) < n else J
    return out


def centre(X):
    return X - (X[:, L_HIP] + X[:, R_HIP])[:, None] / 2


def procrustes(P, G, scale=True):
    """Per frame: P aligned to G (rotation [+ scale]) about their centroids."""
    out = np.empty_like(P)
    for i in range(len(P)):
        p, g = P[i] - P[i].mean(0), G[i] - G[i].mean(0)
        U, S, Vt = np.linalg.svd(p.T @ g)
        d = np.sign(np.linalg.det(U @ Vt))
        D = np.diag([1, 1, d])
        R = U @ D @ Vt
        sc = (S * np.diag(D)).sum() / (p ** 2).sum() if scale else 1.0
        out[i] = sc * p @ R + G[i].mean(0)
    return out


def score(P, G):
    ok = np.isfinite(P).all((1, 2)) & np.isfinite(G).all((1, 2))
    P, G = centre(P[ok]), centre(G[ok])
    L = LIMB12
    err = lambda A: float(np.linalg.norm(A[:, L] - G[:, L], axis=-1).mean() * 1000)
    m = {"frames": int(ok.sum()), "mpjpe12": err(P), "mpjpe17": float(np.linalg.norm(P - G, axis=-1).mean() * 1000),
         "r_mpjpe12": err(_al(P, G, False)),
         "pa_mpjpe12": err(_al(P, G, True))}
    u = lambda X, a, b: (X[:, b] - X[:, a]) / np.linalg.norm(X[:, b] - X[:, a], axis=-1, keepdims=True)
    ang = [np.degrees(np.arccos(np.clip((u(P, a, b) * u(G, a, b)).sum(-1), -1, 1))) for a, b in BONES]
    m["limb_deg"] = float(np.mean(ang))
    # smoothness on consecutive valid frames only (ok was contiguous in practice; guard anyway)
    aP, aG = np.diff(P[:, L], 2, axis=0), np.diff(G[:, L], 2, axis=0)
    m["accel_err"] = float(np.linalg.norm(aP - aG, axis=-1).mean() * 1000)
    m["accel"] = float(np.linalg.norm(aP, axis=-1).mean() * 1000)
    m["accel_gt"] = float(np.linalg.norm(aG, axis=-1).mean() * 1000)
    bl = lambda X: np.mean([np.linalg.norm(X[:, b] - X[:, a], axis=-1).mean() for a, b in BONES])
    m["limb_len_ratio"] = float(bl(P) / bl(G))
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()}


def _al(P, G, scale):
    """Align the 12 limb joints rotation(+scale)-only per frame, return a full array with them replaced."""
    A = P.copy()
    A[:, LIMB12] = procrustes(P[:, LIMB12], G[:, LIMB12], scale)
    return A


def evaluate(a):
    al = json.load(open(os.path.join(OUT, "align.json")))
    rows = {}
    for clip in sorted(al):
        gt, _ = gt_camera(clip, al[clip])
        heads = None
        if a.heads_dir:
            heads = {f"head_L{L}": os.path.join(a.heads_dir, f"{a.heads_prefix}_L{L}", "best.pt") for L in (0, 1)}
        pred = predictions(clip, len(gt), a.ckpt, a.tag, heads)
        rows[clip] = {k: score(v, gt) for k, v in pred.items()}
        print(clip, {k: (v["mpjpe12"], v["pa_mpjpe12"], v["limb_deg"], v["accel_err"]) for k, v in rows[clip].items()},
              flush=True)
    json.dump(rows, open(os.path.join(OUT, f"eval{a.tag}.json"), "w"), indent=1)
    keys = ["mpjpe12", "r_mpjpe12", "pa_mpjpe12", "mpjpe17", "limb_deg", "accel_err", "accel", "accel_gt",
            "limb_len_ratio"]
    summ = {}
    for mdl in MODELS:
        have = [r[mdl] for r in rows.values() if mdl in r]
        if have:
            summ[mdl] = {k: round(float(np.mean([h[k] for h in have])), 2) for k in keys}
            summ[mdl]["clips"] = len(have)
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(os.path.join(OUT, f"summary{a.tag}.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("align")
    sub.add_parser("check")
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default=CKPT, help="student checkpoint (needs its TensorRT engine: live_student export)")
    e.add_argument("--tag", default="", help="suffix for the cache and result files")
    e.add_argument("--heads-dir", help="temporal head runs folder (default: the D4 heads)")
    e.add_argument("--heads-prefix", default="aist_base", help="head run names: <prefix>_L0, <prefix>_L1")
    a = ap.parse_args(argv)
    {"align": align, "check": check, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
