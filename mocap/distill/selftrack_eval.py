"""S1 offline checks: the self-tracking crop + head L0 + placement, replayed frame by frame (no timing).

  .venv-trt/bin/python -m mocap.distill.selftrack_eval run          every real clip -> out/distill/selftrack/<clip>.npz
  .venv-trt/bin/python -m mocap.distill.selftrack_eval aist         AIST++ PA-MPJPE etc. (D5b scorer)
  .venv-trt/bin/python -m mocap.distill.selftrack_eval pops         judge pops on the 30 clips (Blender)
  .venv-trt/bin/python -m mocap.distill.selftrack_eval sam          placement vs. SAM 3D Body's position
  .venv-trt/bin/python -m mocap.distill.selftrack_eval loss         track-loss recovery (blanked stretches)

Detections ("run MediaPipe pose on this frame") use the clip's cached MediaPipe track (takes/<clip>.track.npz),
which is exactly what live would compute on that frame, through live_student.box_for. The student is the
TensorRT engine, as live. The head is the D4 L0 head (dec19_base_L0) on the tracked boxes.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

from .. import solve as SV
from ..placement import Placement
from ..video import probe, read_frames
from . import infer as I
from .crop_track import CropTracker, ScaleGuard
from .live_student import box_for, crop_square

REPO = "/home/eli/Documents/mocap_blender"
OUT = os.path.join(REPO, "out", "distill", "selftrack", os.environ.get("SELFTRACK_VARIANT", ""))
CKPT = os.path.join(REPO, "out", "distill", "runs", "dec18_full", "best.pt")
HEAD = os.path.join(REPO, "out", "distill", "temporal", "runs", "dec19_base_L0", "best.pt")


def clips():
    return sorted(os.path.basename(p).split(".")[0] for p in glob.glob(os.path.join(REPO, "takes", "*.track.npz"))
                  if os.path.exists(os.path.join(I.STOCK, os.path.basename(p).split(".")[0] + ".mp4"))
                  and os.path.exists(os.path.join(REPO, "takes", os.path.basename(p).split(".")[0] + ".take.npz")))


def track_clip(clip, eng, head, blank=(), every=30, vel_gain=0.5, smooth=(3.0, 0.02)):
    """-> dict: rel (n,75,3) head output, uv (n,75,2) image px, box (n,3) normalised, stats, cam_t, root..."""
    trk = np.load(os.path.join(REPO, "takes", clip + ".track.npz"))
    info = probe(os.path.join(I.STOCK, clip + ".mp4"))
    W, H = info.scaled_size(1280)
    px_all = trk["pose_px"].astype(np.float64).copy()
    sz = [float(v) for v in trk["size"]]
    px_all[..., 0] *= W / sz[0]
    px_all[..., 1] *= H / sz[1]
    fps = float(trk["fps"])
    blanked = np.zeros(len(px_all), bool)
    for a, b in blank:
        blanked[a:b] = True
    ct = CropTracker(W, H, fps, every=every, vel_gain=vel_gain, smooth=smooth)
    guard = ScaleGuard(W, H, fps) if os.environ.get("SCALE_GUARD", "1") == "1" else None

    s3, s2, tok, boxes, uvs, used_det = [], [], [], [], [], []
    pbox = None
    for fi, frame in read_frames(info, 1280, 0, len(px_all)):
        if blanked[fi]:
            frame = np.zeros_like(frame)
        bx = ct.box()
        det = bx is None
        if det:
            px = px_all[fi]
            ok = (not blanked[fi]) and np.isfinite(px[:33, 0]).sum() >= 4
            bx = ct.detected(box_for(px, W, H, None) if ok else None)
            if bx is None:                                # nobody: keep the last box (as live: hold)
                bx = boxes[-1] if boxes else (np.array([W / 2, H / 2]), float(min(W, H)))
        if pbox is not None and blanked[fi]:
            pbox = None
        crops = [bx] + ([pbox] if pbox is not None else [])
        a3, a2, t_, _ = eng.run_crops([crop_square(np.ascontiguousarray(frame), cc, ss) for cc, ss in crops])
        j = 1 if pbox is not None and guard.accept(a3[0], a3[1]) else 0   # keep the probe only if it is better
        bx = crops[j]
        a3, a2, t_ = a3[j:j + 1], a2[j:j + 1], t_[j:j + 1]
        c, side = bx
        uv = np.asarray(c)[None] + a2[0] * side / 2
        if not blanked[fi] or not det:
            ct.update(uv, bx)
        pbox = None
        if guard is not None and not blanked[fi]:
            pbox = guard.next_box(a3[0], bx)           # the student's own scale says the crop was wrong: probe
        s3.append(a3[0]), s2.append(a2[0]), tok.append(t_[0]), uvs.append(uv)
        boxes.append((np.asarray(c, np.float64), float(side)))
        used_det.append(det)
    n = len(s3)
    s3, s2, tok, uvs = np.stack(s3), np.stack(s2), np.stack(tok), np.stack(uvs)
    box = np.array([[b[0][0] / W, b[0][1] / H, b[1] / max(W, H)] for b in boxes], np.float32)
    from .temporal import apply_track
    rel = apply_track(head[0], s3, s2, box, **I.head_inputs(head, tok, None))
    pl = Placement(W, H, fps)
    pls = [pl.step(rel[i], uvs[i]) for i in range(n)]
    return {"rel": rel.astype(np.float32), "s3": s3.astype(np.float32), "uv": uvs.astype(np.float32), "box": box,
            "detect": np.array(used_det), "stats": json.dumps({**ct.stats(), "guard_probes": guard.flagged if guard else 0, "guard_kept": guard.accepted if guard else 0}),
            "W": W, "H": H, "fps": fps,
            "cam_t": np.stack([p["cam_t"] for p in pls]), "root": np.stack([p["root"] for p in pls]),
            "contacts": np.stack([p["contacts"] for p in pls]), "pitch_deg": np.array([p["pitch_deg"] for p in pls])}


def _models():
    from .live_student import EngineStudent
    from .temporal import load_head
    return EngineStudent(CKPT), load_head(HEAD)


def run(a):
    os.makedirs(OUT, exist_ok=True)
    eng, head = _models()
    tot = {}
    for clip in clips():
        p = os.path.join(OUT, clip + ".npz")
        if os.path.exists(p) and not a.force:
            continue
        r = track_clip(clip, eng, head, every=a.every, vel_gain=a.vel_gain,
                       smooth=None if a.smooth is None else tuple(float(x) for x in a.smooth.split(",")))
        np.savez(p, **r)
        st = json.loads(r["stats"])
        tot[clip] = st
        print(clip, st, flush=True)
    if tot:
        json.dump(tot, open(os.path.join(OUT, "stats.json"), "w"), indent=1)


def aist(a):
    from . import aistpp as A
    al = json.load(open(os.path.join(A.OUT, "align.json")))
    idx = [A.COCO2MP[i] for i in range(17)]
    rows = {}
    for clip in sorted(al):
        z = np.load(os.path.join(OUT, clip + ".npz"))
        gt, _ = A.gt_camera(clip, al[clip])
        n = min(len(gt), len(z["rel"]))
        rows[clip] = A.score(z["rel"][:n, idx].astype(np.float64), gt[:n])
    keys = ["pa_mpjpe12", "r_mpjpe12", "limb_deg", "accel_err", "accel", "limb_len_ratio"]
    summ = {k: round(float(np.mean([r[k] for r in rows.values()])), 2) for k in keys}
    base = json.load(open(os.path.join(A.OUT, "summary.json")))["head_L0"]
    print("self-tracked crop, head L0:", summ)
    print("D5b (MediaPipe box every frame), head L0:", {k: base[k] for k in keys})
    json.dump({"selftrack": summ, "baseline_mediapipe_box": {k: base[k] for k in keys}, "per_clip": rows},
              open(os.path.join(OUT, "aist.json"), "w"), indent=1)


def pops(a):
    from .. import judge, stream
    work = os.path.join(REPO, "out", "distill", "stream_eval")
    rows = {}
    for clip in clips():
        z = np.load(os.path.join(OUT, clip + ".npz"))
        base = os.path.join(REPO, "takes", clip + ".take.npz")
        tag = "selftrack_L0" + ("_" + os.environ["SELFTRACK_VARIANT"] if os.environ.get("SELFTRACK_VARIANT") else "")
        tp = os.path.join(work, f"{clip}_{tag}.take.npz")
        I.to_take(z["rel"], base, tp)
        st = dict(np.load(tp, allow_pickle=True))
        m = judge.appeal_metrics(stream.blender_motion(st, work, f"{clip}_{tag}"), float(st["fps"]), st)[0]
        old = os.path.join(work, f"{clip}_head_dec19_base_L0_trt.motion.npz")
        mo = judge.appeal_metrics(dict(np.load(old)), float(st["fps"]), st)[0] if os.path.exists(old) else None
        rows[clip] = {"pops": round(m["pops"], 3), "jitter": round(m["jitter"], 4),
                      "pops_mediapipe_box": round(mo["pops"], 3) if mo else None}
        print(clip, rows[clip], flush=True)
    summ = {"pops": round(float(np.mean([r["pops"] for r in rows.values()])), 3),
            "pops_mediapipe_box": round(float(np.mean([r["pops_mediapipe_box"] for r in rows.values()
                                                       if r["pops_mediapipe_box"] is not None])), 3),
            "jitter": round(float(np.mean([r["jitter"] for r in rows.values()])), 4), "clips": len(rows)}
    print(summ)
    json.dump({"summary": summ, "per_clip": rows}, open(os.path.join(OUT, "pops.json"), "w"), indent=1)


def sam(a):
    """Placement vs. SAM 3D Body, both with SAM's focal length: the hips' camera-space position (absolute) and
    the root's travel from the first frame (the take's convention), against the incremental solver's root."""
    rows = {}
    eng = head = None
    for clip in clips():
        sp = os.path.join(REPO, "takes", clip + ".sam3d.npz")
        lp = os.path.join(REPO, "out", "distill", "stream_eval", f"{clip}_livepipe.take.npz")
        if not os.path.exists(sp):
            continue
        z = np.load(os.path.join(OUT, clip + ".npz"))
        s = np.load(sp)
        W, H, fps = float(z["W"]), float(z["H"]), float(z["fps"])
        n = min(len(z["rel"]), len(s["kp3d"]))
        v = s["valid"][:n].astype(bool)
        f_sam = float(np.median(s["focal"][:n][v])) * W / float(s["size"][0])
        pl = Placement(W, H, fps, f=f_sam)
        pls = [pl.step(z["rel"][i], z["uv"][i]) for i in range(n)]
        cam = np.stack([p["cam_t"] for p in pls]).astype(np.float64)
        root_pl = np.stack([p["root"] for p in pls]).astype(np.float64)
        hip_sam = (s["kp3d"][:n, 9] + s["kp3d"][:n, 10]) / 2 + s["cam_t"][:n]
        ok = v & np.isfinite(hip_sam[:, 0])
        d_abs = cam[ok] - hip_sam[ok]
        # travel in the take's axes (x right, y depth, z up), relative to the first valid frame, levelled with the
        # placement's own pitch (applied to both, so the comparison is about position, not levelling)
        th = np.radians(pls[-1]["pitch_deg"])
        c_, s_ = np.cos(-th), np.sin(-th)
        R = np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]])
        lev = lambda X: SV.mp_to_blender(np.einsum("ij,nj->ni", R, X))
        f0 = int(np.flatnonzero(ok)[0])
        trav_sam = lev(hip_sam) - lev(hip_sam[f0:f0 + 1])
        trav_pl = root_pl - root_pl[f0]
        row = {"frames": int(ok.sum()), "f_px": round(f_sam, 1),
               "abs_depth_err_m": round(float(np.median(np.abs(d_abs[:, 2]))), 3),
               "abs_depth_bias_m": round(float(np.median(d_abs[:, 2])), 3),
               "abs_lateral_err_m": round(float(np.median(np.linalg.norm(d_abs[:, :2], axis=1))), 3),
               "travel_rmse_placement_m": round(float(np.sqrt(np.mean(np.sum((trav_pl[ok] - trav_sam[ok]) ** 2, 1)))), 3)}
        if os.path.exists(lp):
            lt = np.load(lp, allow_pickle=True)
            r_live = lt["root"].astype(np.float64)
            pad = n - len(r_live)                        # the live solver emits nothing while it warms up
            r_live = np.concatenate([np.repeat(r_live[:1], max(pad, 0), 0), r_live])[:n]
            g = ok.copy()
            g[:max(pad, 0)] = False
            if g.any():
                f1 = int(np.flatnonzero(g)[0])
                ts = trav_sam - trav_sam[f1]
                tl = r_live - r_live[f1]
                tp_ = trav_pl - trav_pl[f1]
                row["travel_rmse_solver_m"] = round(float(np.sqrt(np.mean(np.sum((tl[g] - ts[g]) ** 2, 1)))), 3)
                row["travel_rmse_placement_same_frames_m"] = round(float(np.sqrt(np.mean(np.sum((tp_[g] - ts[g]) ** 2, 1)))), 3)
        rows[clip] = row
        print(clip, row, flush=True)
    keys = ["abs_depth_err_m", "abs_depth_bias_m", "abs_lateral_err_m", "travel_rmse_placement_m",
            "travel_rmse_solver_m", "travel_rmse_placement_same_frames_m"]
    summ = {k: round(float(np.median([r[k] for r in rows.values() if k in r])), 3) for k in keys}
    summ["placement_closer_than_solver"] = int(sum(r["travel_rmse_placement_same_frames_m"] < r["travel_rmse_solver_m"]
                                                   for r in rows.values() if "travel_rmse_solver_m" in r))
    summ["clips"] = len(rows)
    print(summ)
    json.dump({"summary": summ, "per_clip": rows}, open(os.path.join(OUT, "sam.json"), "w"), indent=1)


def loss(a):
    """Blank 1 s (no person, black frames) at 10 places; how many frames after the person comes back until the
    tracker has them again (box IoU > 0.5 with MediaPipe's box)."""
    eng, head = _models()
    rng = np.random.default_rng(0)
    res = []
    cl = clips()
    for k in range(10):
        clip = cl[int(rng.integers(len(cl)))]
        trk = np.load(os.path.join(REPO, "takes", clip + ".track.npz"))
        n = len(trk["pose_px"])
        fps = float(trk["fps"])
        L = int(round(fps))
        a0 = int(rng.integers(int(fps), max(int(fps) + 1, n - 3 * L)))
        r = track_clip(clip, eng, head, blank=[(a0, a0 + L)])
        info = probe(os.path.join(I.STOCK, clip + ".mp4"))
        W, H = info.scaled_size(1280)
        px = trk["pose_px"].astype(np.float64)
        sz = [float(v) for v in trk["size"]]
        px[..., 0] *= W / sz[0]
        px[..., 1] *= H / sz[1]
        back = None
        for fi in range(a0 + L, min(n, a0 + L + 3 * L)):
            ref = box_for(px[fi], W, H, None)
            if ref is None:
                continue
            b = r["box"][fi]
            c, s = np.array([b[0] * W, b[1] * H]), b[2] * max(W, H)
            iou = _iou(c, s, np.asarray(ref[0]), ref[1])
            if iou > 0.5:
                back = fi - (a0 + L)
                break
        res.append({"clip": clip, "blank_at": a0, "frames_to_recover": back, "fps": fps,
                    "seconds": None if back is None else round(back / fps, 3), "stats": json.loads(r["stats"])})
        print(res[-1], flush=True)
    sec = [x["seconds"] for x in res if x["seconds"] is not None]
    summ = {"trials": len(res), "recovered": len(sec), "median_s": float(np.median(sec)) if sec else None,
            "max_s": float(max(sec)) if sec else None}
    print(summ)
    json.dump({"summary": summ, "trials": res}, open(os.path.join(OUT, "loss.json"), "w"), indent=1)


def _iou(c1, s1, c2, s2):
    a = np.r_[c1 - s1 / 2, c1 + s1 / 2]
    b = np.r_[c2 - s2 / 2, c2 + s2 / 2]
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / (s1 * s1 + s2 * s2 - ix)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "aist", "pops", "sam", "loss"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--vel-gain", type=float, default=0.5)
    ap.add_argument("--smooth", default="3,0.02", help="One-Euro min_cut,beta for the box")
    a = ap.parse_args(argv)
    {"run": run, "aist": aist, "pops": pops, "sam": sam, "loss": loss}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
