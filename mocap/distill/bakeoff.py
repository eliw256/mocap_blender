"""S2 2D-first bake-off: arm A (student + head L0 + placement every frame) vs. arm B (RTMPose 2D + fitted skeleton,
student every Nth frame). Scored on EgoBody (val to tune, test held out) and the AIST++ D5b clips.

  .venv-trt/bin/python -m mocap.distill.bakeoff a --split val|test        arm A on EgoBody -> out/distill/bakeoff/
  .venv-trt/bin/python -m mocap.distill.bakeoff score --arm a --split test

Detection boxes for the crop tracker (re-detects) come from EgoBody's own OpenPose 2D of the interactee
(keypoints.npz), the role MediaPipe pose plays live. GT: mocap.distill.egobody (SMPL-X -> our 75 points in the PV
camera). Placement gets the recording's real intrinsics.
"""
from __future__ import annotations

import argparse
import time
import json
import os
import sys

import cv2
import numpy as np

from ..placement import Placement
from . import egobody as E
from .crop_track import CropTracker
from .live_student import crop_square

REPO = E.REPO
OUT = os.path.join(REPO, "out", "distill", "bakeoff")
CKPT = os.path.join(REPO, "out", "distill", "runs", "dec18_full", "best.pt")
HEAD = os.path.join(REPO, "out", "distill", "temporal", "runs", "dec19_base_L0", "best.pt")
LIMB12 = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
BODY = [i for i in range(33) if i not in range(17, 23)]          # 27 body points (no knuckles)
SEGS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]


def op_box(o, W, H, conf=0.3):
    """OpenPose BODY_25 (25, 3) -> (center, side) with the training rule (x1.2, square), or None."""
    if o is None:
        return None
    ok = o[:15, 2] > conf
    if ok.sum() < 4:
        return None
    q = o[:15][ok, :2]
    lo, hi = q.min(0), q.max(0)
    if max(hi - lo) < 1:
        return None
    return (lo + hi) / 2, float(max(hi - lo)) * 1.2


def run_a(rec, eng, head, fits):
    """Arm A on one recording: every frame through the self-tracking crop, student, head L0, placement."""
    from .temporal import apply_track
    from . import infer as I
    R = E.Recording(rec)
    op = R.openpose()
    W, H = R.size
    fps = 30.0
    ct = CropTracker(W, H, fps)
    rows = [f for f in R.frames if f[1] in R.f]
    s3, s2, tok, boxes, uvs, ks = [], [], [], [], [], []
    for k, ts, p, ok in rows:
        img = cv2.imread(p)[..., ::-1]
        bx = ct.box()
        if bx is None:
            bx = ct.detected(op_box(op.get(os.path.basename(p)), W, H))
            if bx is None:
                bx = boxes[-1] if boxes else (np.array([W / 2, H / 2]), float(min(W, H)))
        c, side = bx
        a3, a2, t_, _ = eng.run_crops([crop_square(np.ascontiguousarray(img), c, side)])
        uv = np.asarray(c)[None] + a2[0] * side / 2
        ct.update(uv, bx)
        s3.append(a3[0]), s2.append(a2[0]), tok.append(t_[0]), uvs.append(uv), boxes.append((np.asarray(c), float(side)))
        ks.append(k)
    s3, s2, tok, uvs = np.stack(s3), np.stack(s2), np.stack(tok), np.stack(uvs)
    box = np.array([[b[0][0] / W, b[0][1] / H, b[1] / max(W, H)] for b in boxes], np.float32)
    rel = apply_track(head[0], s3, s2, box, **I.head_inputs(head, tok, None))
    K0 = R.K(rows[0][1])
    pl = Placement(W, H, fps, K=K0)
    cam_t = np.stack([pl.step(rel[i], uvs[i])["cam_t"] for i in range(len(rel))])
    return {"k": np.array(ks), "rel": rel.astype(np.float32), "uv": uvs.astype(np.float32), "cam_t": cam_t,
            "box": box, "stats": json.dumps(ct.stats())}


def arm_a(a):
    from .live_student import EngineStudent
    from .temporal import load_head
    eng, head, fits = EngineStudent(CKPT), load_head(HEAD), None
    d = os.path.join(OUT, "a", a.split)
    os.makedirs(d, exist_ok=True)
    for rec in E.split(a.split):
        p = os.path.join(d, rec + ".npz")
        if os.path.exists(p):
            continue
        r = run_a(rec, eng, head, fits)
        np.savez(p, **r)
        print(rec, len(r["k"]), "frames", json.loads(r["stats"])["detect_frac"], flush=True)


def gt_cache(rec, fits):
    """GT for every frame with a fit, cached: k, P (n,75,3) PV camera, uv (n,75,2), K (n,3,3)."""
    p = os.path.join(OUT, "gt", rec + ".npz")
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rows = E.gt(rec, fits)
    g = {"k": np.array([r[0] for r in rows]), "P": np.stack([r[3] for r in rows]).astype(np.float32),
         "uv": np.stack([r[4] for r in rows]).astype(np.float32), "K": np.stack([r[5] for r in rows]).astype(np.float32)}
    np.savez(p, **g)
    return g


def procrustes(P, G):
    out = np.empty_like(P)
    for i in range(len(P)):
        p, g = P[i] - P[i].mean(0), G[i] - G[i].mean(0)
        U, S, Vt = np.linalg.svd(p.T @ g)
        d = np.sign(np.linalg.det(U @ Vt))
        D = np.diag([1, 1, d])
        R = U @ D @ Vt
        out[i] = (S * np.diag(D)).sum() / (p ** 2).sum() * p @ R + G[i].mean(0)
    return out


def score_rec(pred, g):
    """Per-frame errors where both prediction and GT exist (matched on frame index k)."""
    common, ip, ig = np.intersect1d(pred["k"], g["k"], return_indices=True)
    if not len(common):
        return None
    rel, cam_t, P, uvg, K = pred["rel"][ip].astype(np.float64), pred["cam_t"][ip].astype(np.float64), \
        g["P"][ig].astype(np.float64), g["uv"][ig].astype(np.float64), g["K"][ig].astype(np.float64)
    hip = lambda X: (X[:, 23] + X[:, 24]) / 2
    G = P - hip(P)[:, None]
    # overlay: the solved 3D placed by placement, projected with the frame's K, vs. GT 2D
    Q = rel + cam_t[:, None]
    z = np.maximum(Q[..., 2], 1e-3)
    uvp = np.stack([K[:, 0, 0, None] * Q[..., 0] / z + K[:, 0, 2, None], K[:, 1, 1, None] * Q[..., 1] / z + K[:, 1, 2, None]], -1)
    W = 1920.0
    inside = (uvg[..., 0] >= 0) & (uvg[..., 0] <= W) & (uvg[..., 1] >= 0) & (uvg[..., 1] <= 1080) & (P[..., 2] > 0)
    px = np.linalg.norm(uvp - uvg, axis=-1)
    body_px = np.where(inside[:, BODY], px[:, BODY], np.nan)
    r = {"frames": int(len(common)),
         "overlay_px_body": float(np.nanmean(body_px)),
         "overlay_px_limb12": float(np.nanmean(np.where(inside[:, LIMB12], px[:, LIMB12], np.nan))),
         "root_depth_err_m": float(np.median(np.abs(cam_t[:, 2] - hip(P)[:, 2]))),
         "root_depth_bias_m": float(np.median(cam_t[:, 2] - hip(P)[:, 2])),
         "mpjpe_body_mm": float(np.linalg.norm(rel[:, BODY] - G[:, BODY], axis=-1).mean() * 1000),
         "pa_mpjpe_limb12_mm": float(np.linalg.norm(procrustes(rel[:, LIMB12], G[:, LIMB12]) - G[:, LIMB12],
                                                    axis=-1).mean() * 1000),
         "mpjpe_hands_local_mm": float(np.linalg.norm((rel[:, 33:54] - rel[:, 33:34]) - (G[:, 33:54] - G[:, 33:34]),
                                                      axis=-1).mean() * 1000)}
    flips, n = 0, 0
    for a_, b_ in SEGS:
        dg = G[:, b_, 2] - G[:, a_, 2]
        dp = rel[:, b_, 2] - rel[:, a_, 2]
        m = np.abs(dg) > 0.05
        flips += int((np.sign(dg[m]) != np.sign(dp[m])).sum())
        n += int(m.sum())
    r["depth_flip_frac"] = flips / max(n, 1)
    acc_p, acc_g = np.diff(rel[:, LIMB12], 2, axis=0), np.diff(G[:, LIMB12], 2, axis=0)
    r["accel_err_mm"] = float(np.linalg.norm(acc_p - acc_g, axis=-1).mean() * 1000) if len(acc_p) else float("nan")
    return r


def score(a):
    fits = E.Fits()
    d = os.path.join(OUT, a.arm, a.split)
    rows = {}
    for rec in E.split(a.split):
        p = os.path.join(d, rec + ".npz")
        if not os.path.exists(p):
            continue
        r = score_rec(dict(np.load(p)), gt_cache(rec, fits))
        if r:
            rows[rec] = r
            print(rec, {k: round(v, 3) for k, v in r.items()}, flush=True)
    fr = np.array([r["frames"] for r in rows.values()], float)
    summ = {k: round(float(np.average([r[k] for r in rows.values()], weights=fr)), 4)
            for k in next(iter(rows.values())) if k != "frames"}
    summ["frames"], summ["recordings"] = int(fr.sum()), len(rows)
    print(json.dumps(summ))
    json.dump({"summary": summ, "per_rec": rows}, open(os.path.join(OUT, f"score_{a.arm}_{a.split}.json"), "w"), indent=1)


def ego_frames(R):
    for k, ts, p, ok in R.frames:
        if ts in R.f:
            yield k, cv2.imread(p)[..., ::-1].copy()


def preb(a):
    from .live_student import EngineStudent
    from .rtmw_trt import RTMW
    eng, rtmw = EngineStudent(CKPT), RTMW(a.rtmw)
    d = os.path.join(OUT, "pre_" + a.rtmw, a.split)
    os.makedirs(d, exist_ok=True)
    for rec in E.split(a.split):
        p = os.path.join(d, rec + ".npz")
        if os.path.exists(p):
            continue
        R = E.Recording(rec)
        op = R.openpose()
        names = {k: os.path.basename(pth) for k, ts, pth, ok in R.frames}
        W, H = R.size
        r = pre_b(ego_frames(R), W, H, 30.0, lambda k: op_box(op.get(names[k]), W, H), eng, rtmw)
        np.savez(p, **r)
        print(rec, len(r["key"]), json.loads(r["stats"])["detect_frac"], flush=True)


def arm_b(a):
    from .temporal import load_head
    head = load_head(HEAD) if a.head else None
    fits = E.Fits() if a.bones == "gt" else None
    name = f"b_{a.rtmw}_N{a.N}_{a.bones}{'_head' if a.head else ''}{a.tag}"
    sig = tuple(float(x) for x in a.sig.split(",")) if a.sig else None
    wdef = None
    if a.def_w < 1.0:                       # down-weight points whose 2D definition differs from ours
        wdef = np.ones(75)
        wdef[[11, 12, 23, 24]] = a.def_w
        wdef[:11] = a.def_w
    if a.upper_only:                        # RTMW 2D for face, arms, hands; hips and legs from the student prior
        wdef = np.ones(75) if wdef is None else wdef
        wdef[[23, 24, 25, 26, 27, 28, 29, 30, 31, 32]] = 0.0
    d = os.path.join(OUT, name, a.split)
    os.makedirs(d, exist_ok=True)
    fit_ms = []
    for rec in E.split(a.split):
        pp = os.path.join(OUT, "pre_" + a.rtmw, a.split, rec + ".npz")
        if not os.path.exists(pp):
            continue
        pre = dict(np.load(pp))
        R = E.Recording(rec)
        K = R.K(R.frames[0][1]) if R.frames[0][1] in R.f else R.K(next(iter(R.f)))
        L_gt = None
        if a.bones == "gt":
            g = gt_cache(rec, fits)
            L_gt = bone_lengths(g["P"].astype(np.float64))
        out = run_b(pre, R.size[0], R.size[1], 30.0, K, a.N, L_gt=L_gt, head=head, sig=sig, wdef=wdef)
        rel = out["rel_head"] if a.head else out["rel_raw"]
        cam = out["cam_raw"]
        if a.head or a.place:                            # root by placement on the final pose (S1's root solve)
            W_, H_ = R.size
            pl = Placement(W_, H_, 30.0, K=K)
            f_, c_ = float(K[0][0]), (float(K[0][2]), float(K[1][2]))
            Xr = out["rel_raw"].astype(np.float64) + out["cam_raw"][:, None]
            z_ = np.maximum(Xr[..., 2], 0.1)
            proj = np.stack([f_ * Xr[..., 0] / z_ + c_[0], f_ * Xr[..., 1] / z_ + c_[1]], -1)
            uv_ = pre["uv"].astype(np.float64)
            ins = (uv_[..., 0] >= 0) & (uv_[..., 0] <= W_) & (uv_[..., 1] >= 0) & (uv_[..., 1] <= H_) & (pre["sc"] > 0.3)
            uvp = np.where(ins[..., None], uv_, proj)
            cam = np.stack([pl.step(rel[i], uvp[i])["cam_t"] for i in range(len(rel))])
        np.savez(os.path.join(d, rec + ".npz"), k=pre["key"], rel=rel, cam_t=cam)
        fit_ms.append(out["fit_ms"])
        print(rec, len(rel), "fit ms", round(out["fit_ms"], 2), flush=True)
    json.dump({"fit_ms_median": float(np.median(fit_ms))}, open(os.path.join(OUT, name, f"timing_{a.split}.json"), "w"))


# ---------------------------------------------------------------------- AIST++ (true depth, 25 D5b clips)
def _aist_setup(clip):
    from . import aistpp as A
    from . import infer as I
    from ..video import probe
    al = __import__("json").load(open(os.path.join(A.OUT, "align.json")))[clip]
    gt3, cam = A.gt_camera(clip, al)                      # (n, 17, 3) metres, camera frame (COCO-17)
    info = probe(os.path.join(I.STOCK, clip + ".mp4"))
    W, H = info.scaled_size(1280)
    K = cam["K"].copy()
    K[:2] *= W / cam["size"][0]
    return gt3, K, W, H, info


def preb_aist(a):
    from .live_student import EngineStudent, box_for
    from .rtmw_trt import RTMW
    from . import aistpp as A
    from ..video import read_frames
    eng, rtmw = EngineStudent(CKPT), RTMW(a.rtmw)
    d = os.path.join(OUT, "pre_" + a.rtmw, "aist")
    os.makedirs(d, exist_ok=True)
    al = json.load(open(os.path.join(A.OUT, "align.json")))
    for clip in sorted(al):
        p = os.path.join(d, clip + ".npz")
        if os.path.exists(p):
            continue
        gt3, K, W, H, info = _aist_setup(clip)
        trk = np.load(os.path.join(REPO, "takes", clip + ".track.npz"))
        px = trk["pose_px"].astype(np.float64)
        sz = [float(v) for v in trk["size"]]
        px[..., 0] *= W / sz[0]
        px[..., 1] *= H / sz[1]
        frames = ((fi, np.ascontiguousarray(fr)) for fi, fr in read_frames(info, 1280, 0, len(px)))
        r = pre_b(frames, W, H, float(trk["fps"]), lambda k: box_for(px[k], W, H, None), eng, rtmw)
        np.savez(p, **r)
        print(clip, len(r["key"]), json.loads(r["stats"])["detect_frac"], flush=True)


COCO2MP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28}


def score_aist_arrays(rel, cam_t, gt3, K):
    """rel (n,75,3) hip-relative camera axes, cam_t (n,3) hips in camera space vs. AIST++ COCO-17 GT (n,17,3)."""
    n = min(len(rel), len(gt3))
    rel, cam_t, gt3 = rel[:n].astype(np.float64), cam_t[:n].astype(np.float64), gt3[:n]
    ok = np.isfinite(gt3).all((1, 2))
    idx = [COCO2MP[i] for i in range(17)]
    P = (rel + cam_t[:, None])[:, idx][ok]
    G = gt3[ok]
    hipP, hipG = (P[:, 11] + P[:, 12]) / 2, (G[:, 11] + G[:, 12]) / 2
    L = list(range(5, 17))
    f, c = K[0, 0], (K[0, 2], K[1, 2])
    pj = lambda X: np.stack([f * X[..., 0] / X[..., 2] + c[0], f * X[..., 1] / X[..., 2] + c[1]], -1)
    Pc, Gc = P - hipP[:, None], G - hipG[:, None]
    segs = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
    fl, nn = 0, 0
    for a_, b_ in segs:
        dg, dp = Gc[:, b_, 2] - Gc[:, a_, 2], Pc[:, b_, 2] - Pc[:, a_, 2]
        m = np.abs(dg) > 0.05
        fl += int((np.sign(dg[m]) != np.sign(dp[m])).sum())
        nn += int(m.sum())
    acc = np.linalg.norm(np.diff(Pc[:, L], 2, axis=0) - np.diff(Gc[:, L], 2, axis=0), axis=-1).mean() * 1000
    return {"frames": int(ok.sum()), "overlay_px_limb12": float(np.linalg.norm(pj(P[:, L]) - pj(G[:, L]), axis=-1).mean()),
            "root_depth_err_m": float(np.median(np.abs(hipP[:, 2] - hipG[:, 2]))),
            "root_depth_bias_m": float(np.median(hipP[:, 2] - hipG[:, 2])),
            "mpjpe_limb12_mm": float(np.linalg.norm(Pc[:, L] - Gc[:, L], axis=-1).mean() * 1000),
            "pa_mpjpe_limb12_mm": float(np.linalg.norm(procrustes(Pc[:, L], Gc[:, L]) - Gc[:, L], axis=-1).mean() * 1000),
            "depth_flip_frac": fl / max(nn, 1), "accel_err_mm": float(acc)}


def aist(a):
    """Both arms on the 25 AIST++ clips with the true K: A from S1's self-tracked outputs, B from pre_<rtmw>/aist."""
    from . import aistpp as A
    from .temporal import load_head
    al = json.load(open(os.path.join(A.OUT, "align.json")))
    head = load_head(HEAD) if a.head else None
    sig = tuple(float(x) for x in a.sig.split(",")) if a.sig else None
    rows = {}
    for clip in sorted(al):
        gt3, K, W, H, info = _aist_setup(clip)
        fps = 29.97
        if a.arm == "a":
            z = np.load(os.path.join(REPO, "out", "distill", "selftrack", "v05s", clip + ".npz"))
            rel, uv = z["rel"], z["uv"]
        else:
            pre = dict(np.load(os.path.join(OUT, "pre_" + a.rtmw, "aist", clip + ".npz")))
            out = run_b(pre, W, H, fps, K, a.N, head=head, sig=sig)
            rel = out["rel_head"] if a.head else out["rel_raw"]
            f_, c_ = float(K[0][0]), (float(K[0][2]), float(K[1][2]))
            Xr = out["rel_raw"].astype(np.float64) + out["cam_raw"][:, None]
            z_ = np.maximum(Xr[..., 2], 0.1)
            proj = np.stack([f_ * Xr[..., 0] / z_ + c_[0], f_ * Xr[..., 1] / z_ + c_[1]], -1)
            u_ = pre["uv"].astype(np.float64)
            ins = (u_[..., 0] >= 0) & (u_[..., 0] <= W) & (u_[..., 1] >= 0) & (u_[..., 1] <= H) & (pre["sc"] > 0.3)
            uv = np.where(ins[..., None], u_, proj)
        pl = Placement(W, H, fps, K=K)
        cam = np.stack([pl.step(rel[i], uv[i])["cam_t"] for i in range(len(rel))])
        rows[clip] = score_aist_arrays(rel, cam, gt3, K)
    fr = np.array([r["frames"] for r in rows.values()], float)
    summ = {k: round(float(np.average([r[k] for r in rows.values()], weights=fr)), 4) for k in next(iter(rows.values()))
            if k != "frames"}
    summ["frames"], summ["clips"] = int(fr.sum()), len(rows)
    name = "a" if a.arm == "a" else f"b_{a.rtmw}_N{a.N}{'_head' if a.head else ''}{a.tag}"
    print(name, json.dumps(summ))
    json.dump({"summary": summ, "per_clip": rows}, open(os.path.join(OUT, f"aist_{name}.json"), "w"), indent=1)


def pops(a):
    """Judge pops on the 25 AIST clips (Blender): arm A (S1's self-tracked outputs) or arm B from pre_<rtmw>/aist."""
    from .. import judge, stream
    from . import aistpp as A
    from . import infer as I
    al = json.load(open(os.path.join(A.OUT, "align.json")))
    sig = tuple(float(x) for x in a.sig.split(",")) if a.sig else None
    name = "a" if a.arm == "a" else f"b_{a.rtmw}_N{a.N}{a.tag}"
    work = os.path.join(REPO, "out", "distill", "stream_eval")
    vals = {}
    for clip in sorted(al):
        if a.arm == "a":
            rel = np.load(os.path.join(REPO, "out", "distill", "selftrack", "v05s", clip + ".npz"))["rel"]
        else:
            gt3, K, W, H, info = _aist_setup(clip)
            pre = dict(np.load(os.path.join(OUT, "pre_" + a.rtmw, "aist", clip + ".npz")))
            rel = run_b(pre, W, H, 29.97, K, a.N, sig=sig)["rel_raw"]
        tp = os.path.join(work, f"{clip}_bakeoff_{name}.take.npz")
        I.to_take(rel, os.path.join(REPO, "takes", clip + ".take.npz"), tp)
        st = dict(np.load(tp, allow_pickle=True))
        vals[clip] = judge.appeal_metrics(stream.blender_motion(st, work, f"{clip}_bakeoff_{name}"), float(st["fps"]), st)[0]["pops"]
    summ = {"pops_mean": round(float(np.mean(list(vals.values()))), 3), "clips": len(vals)}
    print(name, json.dumps(summ))
    json.dump({"summary": summ, "per_clip": vals}, open(os.path.join(OUT, f"pops_{name}.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["a", "score", "preb", "b", "preb_aist", "aist", "pops"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--arm", default="a")
    ap.add_argument("--rtmw", default="l", choices=["l", "x"])
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--bones", default="student", choices=["student", "gt"])
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--sig", help="fit sigmas: px,bone,prior_xy,prior_z,prev (default 8,0.005,0.15,0.06,0.08)")
    ap.add_argument("--def-w", type=float, default=1.0, help="reprojection weight for hips/shoulders/face points")
    ap.add_argument("--tag", default="")
    ap.add_argument("--place", action="store_true", help="root by placement on the fitted pose")
    ap.add_argument("--upper-only", action="store_true", help="RTMW 2D only for face, arms and hands")
    a = ap.parse_args(argv)
    {"a": arm_a, "score": score, "preb": preb, "b": arm_b, "preb_aist": preb_aist, "aist": aist, "pops": pops}[a.cmd](a)



# ====================================================================== arm B
# skeleton edges over our 75 points: body, face to the nose, hands (MediaPipe topology); duplicates tied at 0 m
_HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26),
         (26, 28), (27, 29), (27, 31), (29, 31), (28, 30), (28, 32), (30, 32), (0, 1), (0, 4), (1, 2), (2, 3), (4, 5),
         (5, 6), (3, 7), (6, 8), (0, 9), (0, 10), (9, 10), (0, 11), (0, 12), (7, 11), (8, 12)]
EDGES += [(33 + a, 33 + b) for a, b in _HAND] + [(54 + a, 54 + b) for a, b in _HAND]
TIES = [(15, 33), (16, 54), (17, 33 + 17), (18, 54 + 17), (19, 33 + 5), (20, 54 + 5), (21, 33 + 2), (22, 54 + 2)]


def bone_lengths(S):
    """S (n, 75, 3) -> median length per edge."""
    a, b = np.array(EDGES).T
    return np.median(np.linalg.norm(S[:, a] - S[:, b], axis=-1), axis=0)


_CONST = {}


def _const_jac(n=75):
    """The Jacobian blocks that don't depend on X: ties, the hip-relative student prior (unit sigma), the prev prior."""
    if n not in _CONST:
        a_t, b_t = np.array(TIES).T
        Jt = np.zeros((3 * len(TIES), 3 * n))
        for k, (a_, b_) in enumerate(TIES):
            Jt[3 * k:3 * k + 3, 3 * a_:3 * a_ + 3] = np.eye(3)
            Jt[3 * k:3 * k + 3, 3 * b_:3 * b_ + 3] = -np.eye(3)
        Js = np.eye(3 * n)
        for j in range(n):
            for ax in range(3):
                Js[3 * j + ax, 3 * 23 + ax] -= 0.5
                Js[3 * j + ax, 3 * 24 + ax] -= 0.5
        _CONST[n] = (Jt, Js)
    return _CONST[n]


def fit_frame(uv, w, f, c, L, S, Xprev, sig=(8.0, 0.005, 0.15, 0.06, 0.08), iters=3):
    """One frame of the fixed-bone-length skeleton fit (Gauss-Newton, analytic Jacobian, vectorised).
    uv (75, 2) px, w (75,) weights (RTMW confidence x in-frame, 0 = unused); f, c intrinsics; L edge lengths;
    S (75, 3) student prior, hip-relative; Xprev (75, 3) or None. sig = (px, bone m, prior xy m, prior z m, prev m).
    -> X (75, 3) camera space."""
    from ..placement import solve_translation
    s_px, s_b, s_xy, s_z, s_p = sig
    n = 75
    if Xprev is None:
        good = w[:33] > 0
        t = solve_translation(S[:33][good] if good.sum() >= 4 else S[:33],
                              uv[:33][good] if good.sum() >= 4 else uv[:33], f, c)
        X = S + t
    else:
        X = Xprev.copy()
    a_e, b_e = np.array(EDGES).T
    a_t, b_t = np.array(TIES).T
    Jt0, Js0 = _const_jac(n)
    isig = np.tile(np.array([1 / s_xy, 1 / s_xy, 1 / s_z]), n)
    Js = Js0 * isig[:, None]
    Jt = Jt0 / s_b
    ix_r = np.flatnonzero(w > 0)
    m = len(ix_r)
    ne = len(EDGES)
    key = (tuple(sig), Xprev is not None)
    if key not in _CONST:
        _CONST[key] = Jt.T @ Jt + Js.T @ Js + (np.eye(3 * n) / s_p ** 2 if Xprev is not None else 0) + 1e-6 * np.eye(3 * n)
    JtJ_c = _CONST[key]
    for _ in range(iters):
        z = np.maximum(X[ix_r, 2], 0.1)
        ww = w[ix_r] / s_px
        rr = np.stack([(f * X[ix_r, 0] / z + c[0] - uv[ix_r, 0]) * ww, (f * X[ix_r, 1] / z + c[1] - uv[ix_r, 1]) * ww], 1).ravel()
        Jr = np.zeros((2 * m, 3 * n))
        rows = np.arange(m)
        Jr[2 * rows, 3 * ix_r] = f / z * ww
        Jr[2 * rows, 3 * ix_r + 2] = -f * X[ix_r, 0] / z ** 2 * ww
        Jr[2 * rows + 1, 3 * ix_r + 1] = f / z * ww
        Jr[2 * rows + 1, 3 * ix_r + 2] = -f * X[ix_r, 1] / z ** 2 * ww
        d = X[a_e] - X[b_e]
        ln = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        rb = (ln - L) / s_b
        u = d / ln[:, None] / s_b
        Jb = np.zeros((ne, 3 * n))
        e = np.arange(ne)
        for ax in range(3):
            Jb[e, 3 * a_e + ax] = u[:, ax]
            Jb[e, 3 * b_e + ax] = -u[:, ax]
        dt = (X[a_t] - X[b_t]).ravel() / s_b
        h = (X[23] + X[24]) / 2
        rs = (((X - h) - S).ravel()) * isig
        # normal equations: the tie / prior / prev blocks are constant per frame, only reprojection and bones change
        A = JtJ_c + Jr.T @ Jr + Jb.T @ Jb
        g = Jr.T @ rr + Jb.T @ rb + Jt.T @ dt + Js.T @ rs
        if Xprev is not None:
            g = g + ((X - Xprev) / s_p ** 2).ravel()
        step = np.linalg.solve(A, -g)
        X = X + step.reshape(n, 3)
        if np.abs(step).max() < 1e-4:
            break
    return X


def pre_b(frames, W, H, fps, det, eng, rtmw):
    """Precompute for arm B on one sequence: self-tracked boxes from RTMW's own 2D, RTMW 2D + scores, and the
    student's output on the same boxes (every frame; arms with student-every-N use a subset).
    frames: iterable of (key, rgb); det(key) -> box or None (the detector's role)."""
    ct = CropTracker(W, H, fps)
    out = {k: [] for k in ("key", "box", "uv", "sc", "s3", "s2", "tok")}
    last = None
    for key, img in frames:
        bx = ct.box()
        if bx is None:
            bx = ct.detected(det(key))
            if bx is None:
                bx = last or (np.array([W / 2, H / 2]), float(min(W, H)))
        c, side = bx
        uv, sc, _ = rtmw(img, c, side)
        ct.update(uv, bx)
        a3, a2, t_, _ = eng.run_crops([crop_square(np.ascontiguousarray(img), c, side)])
        for k_, v in (("key", key), ("box", np.r_[c, side]), ("uv", uv), ("sc", sc), ("s3", a3[0]), ("s2", a2[0]),
                      ("tok", t_[0])):
            out[k_].append(v)
        last = bx
    r = {k: np.stack(v) if k != "key" else np.array(v) for k, v in out.items()}
    r["stats"] = json.dumps(ct.stats())
    return r


# per-point reprojection weight: RTMW's COCO-style hips / shoulders / face points sit elsewhere than our SMPL-X joints
REPROJ_W = np.ones(75)


def run_b(pre, W, H, fps, K, N, L_gt=None, head=None, sig=None, conf=0.3, wdef=None):
    """Arm B from a precompute: student every Nth frame (its 3D the prior, its first ~2 s of frames the bone lengths,
    then locked; or L_gt), RTMW 2D every frame, the skeleton fit, then (optional) the temporal head and placement."""
    from .temporal import apply_track
    from . import infer as I
    n = len(pre["key"])
    f, c = float(K[0][0]), (float(K[0][2]), float(K[1][2]))
    S_last, tok_last, X, L = None, None, None, L_gt
    early = []
    rel, tok_seq, cams, ms = [], [], [], []
    for i in range(n):
        if i % N == 0 or S_last is None:
            S_last = pre["s3"][i].astype(np.float64)
            tok_last = pre["tok"][i]
            if L_gt is None and len(early) < max(1, int(2 * fps / N)):
                early.append(S_last)
                L = bone_lengths(np.stack(early))
        uv, sc = pre["uv"][i].astype(np.float64), pre["sc"][i]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] <= W) & (uv[:, 1] >= 0) & (uv[:, 1] <= H)
        w = np.where(inside & (sc > conf), np.clip(sc, 0, 1), 0.0) * (REPROJ_W if wdef is None else wdef)
        t0 = time.perf_counter()
        X = fit_frame(uv, w, f, c, L, S_last, X, **({"sig": sig} if sig else {}))
        ms.append((time.perf_counter() - t0) * 1e3)
        h = (X[23] + X[24]) / 2
        rel.append(X - h)
        cams.append(h)
        tok_seq.append(tok_last)
    rel = np.stack(rel).astype(np.float32)
    out = {"rel_raw": rel, "cam_raw": np.stack(cams).astype(np.float32), "fit_ms": float(np.median(ms))}
    if head is not None:
        box = np.stack([[b[0] / W, b[1] / H, b[2] / max(W, H)] for b in pre["box"]]).astype(np.float32)
        s2 = ((pre["uv"] - pre["box"][:, None, :2]) / (pre["box"][:, None, 2:3] / 2)).astype(np.float32)
        out["rel_head"] = apply_track(head[0], rel, s2, box, **I.head_inputs(head, np.stack(tok_seq), None)).astype(np.float32)
    return out


if __name__ == "__main__":
    sys.exit(main())
