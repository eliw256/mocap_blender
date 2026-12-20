"""Streaming evaluation of a student checkpoint: how it behaves on continuous video, not on
shuffled single crops (what train.py's validation measures).

  .venv-trt/bin/python -m mocap.distill.stream_eval CKPT [--tag NAME] [--out FILE.jsonl]

1. Held-out BEDLAM sequences in order (the 3 validation scenes): contiguous stretches of 60-150
   frames per body, cropped with the ground-truth box. Per-frame error, acceleration error
   (|a_pred - a_gt|, a = p[t+1] - 2p[t] + p[t-1], mm/frame^2 at 30 fps: the usual video-pose
   jitter metric) and limb-direction change per frame vs. ground truth.
2. Our 30 real clips: the student's body + hands put in each clip's take (infer.to_take), run
   through Blender and the judge (pops, jitter) next to today's pipeline take, plus how far the
   student's limb directions are from the pipeline's and how much they change per frame. The
   pipeline take is the offline solve (smoothed with the whole clip), so it is a reference, not
   ground truth.
The student runs frame by frame with no smoothing; that is the point of measuring it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

from .. import judge, stream
from .. import solve as SV
from . import bedlam as B
from . import infer as I
from . import smoke as S
from . import train as T

WORK = "/home/eli/Documents/mocap_blender/out/distill/stream_eval"
SEGS = [(p, c) for p, c, _ in SV.SEGMENTS]


def load(ckpt):
    m = S.Student("dinov2_vitb14", dropout=0.1).cuda().eval()
    m.load_state_dict(torch.load(ckpt, map_location="cuda")["model"])
    return m


@torch.no_grad()
def run(m, crops, bs=16):
    if hasattr(m, "run_crops"):                    # live_student.EngineStudent (--trt)
        return m.run_crops(crops)[0]
    out = []
    for i in range(0, len(crops), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            p3, _ = m(S.to_input(np.stack(crops[i:i + bs])))
        out.append(p3.float().cpu().numpy())
    return np.concatenate(out)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def limb_dirs(P):
    return np.stack([_unit(P[:, c] - P[:, p]) for p, c in SEGS], 1)


def limb_change(P):
    """mean angle (deg) a limb turns between consecutive frames"""
    d = limb_dirs(P)
    return float(np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))).mean())


def bedlam_sequences(m, per_scene=20, seed=0, head=None):
    """head=None: the student per frame. With a temporal head: the student's outputs through it."""
    rng = np.random.default_rng(seed)
    errs, acc_err, acc_pred, acc_gt, lc_pred, lc_gt, n_frames = [], [], [], [], [], [], 0
    for name in T.VAL_SCENES:
        sc = os.path.join(T.SCENES_DIR, name)
        L = B.labels_mm(sc)
        seq, body, frame, valid = (np.asarray(L[k]) for k in ("seq", "body", "frame", "valid"))
        key = seq.astype(np.int64) * 100 + body
        order = np.lexsort((frame, key))
        starts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, len(order)]
        tracks = []
        for s0, s1 in zip(starts[:-1], starts[1:]):
            rows = order[s0:s1]
            ok = valid[rows] & (np.r_[1, np.diff(frame[rows])] == 1)
            best, cur = (0, 0), 0
            for i, o in enumerate(ok):
                cur = cur + 1 if o else 0
                if cur > best[1] - best[0]:
                    best = (i - cur + 1, i + 1)
            if best[1] - best[0] >= 60:
                tracks.append(rows[best[0]:min(best[1], best[0] + 150)])
        for rows in [tracks[i] for i in rng.choice(len(tracks), min(per_scene, len(tracks)), replace=False)]:
            fr = B.read_clip(sc, str(L["seq_names"][int(seq[rows[0]])]), bool(L["rotate"]), keep=frame[rows])
            crops = [B.crop_square(fr[int(frame[r])], L["center"][r], float(L["scale"][r]) * 200, S.RES) for r in rows]
            if head is None:
                pred = run(m, crops)
            else:
                from .infer import head_inputs, run_student
                from .temporal import apply_track
                s3, s2, tok, cls = run_student(m, crops)
                Hh, Ww = fr[int(frame[rows[0]])].shape[:2]
                box = np.array([[L["center"][r][0] / Ww, L["center"][r][1] / Hh, float(L["scale"][r]) * 200 / max(Ww, Hh)]
                                for r in rows], np.float32)
                pred = apply_track(head[0], s3, s2, box, **head_inputs(head, tok, cls))
            gt = np.asarray(L["kp3d"][rows]).astype(np.float32)
            gt = gt - (gt[:, 23] + gt[:, 24])[:, None] / 2
            errs.append(np.linalg.norm(pred - gt, axis=-1)[:, :33].mean(1) * 1000)
            a_p, a_g = np.diff(pred[:, :33], 2, axis=0), np.diff(gt[:, :33], 2, axis=0)
            acc_err.append(np.linalg.norm(a_p - a_g, axis=-1).mean(1) * 1000)
            acc_pred.append(np.linalg.norm(a_p, axis=-1).mean(1) * 1000)
            acc_gt.append(np.linalg.norm(a_g, axis=-1).mean(1) * 1000)
            lc_pred.append(limb_change(pred))
            lc_gt.append(limb_change(gt))
            n_frames += len(rows)
    c = np.concatenate
    return {"sequences": len(lc_pred), "frames": n_frames, "mpjpe_body_mm": round(float(c(errs).mean()), 1),
            "accel_err_mm_f2": round(float(c(acc_err).mean()), 2), "accel_pred_mm_f2": round(float(c(acc_pred).mean()), 2),
            "accel_gt_mm_f2": round(float(c(acc_gt).mean()), 2), "limb_change_pred_deg": round(float(np.mean(lc_pred)), 2),
            "limb_change_gt_deg": round(float(np.mean(lc_gt)), 2)}


def real_clips(m, clips=None, head=None, tag="student"):
    os.makedirs(WORK, exist_ok=True)
    clips = clips or sorted(os.path.basename(p).split(".")[0] for p in glob.glob(os.path.join(I.ROOT, "takes", "*.track.npz"))
                            if os.path.exists(os.path.join(I.STOCK, os.path.basename(p).split(".")[0] + ".mp4")))
    rows = {}
    for clip in clips:
        base = os.path.join(I.ROOT, "takes", clip + ".take.npz")
        if not os.path.exists(base):
            continue
        rel = I.predict(None, clip, model=m, head=head)
        tp = os.path.join(WORK, f"{clip}_{tag}.take.npz")
        I.to_take(rel, base, tp)
        st, pipe = dict(np.load(tp, allow_pickle=True)), dict(np.load(base, allow_pickle=True))
        fps = float(pipe["fps"])
        pm_path = os.path.join(WORK, f"{clip}_pipeline.metrics.json")
        if os.path.exists(pm_path):
            pm = json.load(open(pm_path))
        else:
            pm = dict(judge.appeal_metrics(stream.blender_motion(pipe, WORK, f"{clip}_pipeline"), fps, pipe)[0])
            pm["limb_change_deg"] = limb_change(pipe["joints"])
            json.dump(pm, open(pm_path, "w"))
        sm = judge.appeal_metrics(stream.blender_motion(st, WORK, f"{clip}_{tag}"), fps, st)[0]
        a, b = limb_dirs(st["joints"]), limb_dirs(pipe["joints"])
        rows[clip] = {"fps": fps, "pops": [round(sm["pops"], 2), round(pm["pops"], 2)],
                      "jitter": [round(sm["jitter"], 4), round(pm["jitter"], 4)],
                      "limb_change_deg": [round(limb_change(st["joints"]), 2), round(pm["limb_change_deg"], 2)],
                      "limb_vs_pipeline_deg": round(float(np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1))).mean()), 1)}
        print(clip, rows[clip], flush=True)
    mean = lambda k, i: round(float(np.mean([r[k][i] for r in rows.values()])), 3)
    return {"clips": len(rows), "pops_student": mean("pops", 0), "pops_pipeline": mean("pops", 1),
            "jitter_student": mean("jitter", 0), "jitter_pipeline": mean("jitter", 1),
            "limb_change_student_deg": mean("limb_change_deg", 0), "limb_change_pipeline_deg": mean("limb_change_deg", 1),
            "limb_vs_pipeline_deg": round(float(np.mean([r["limb_vs_pipeline_deg"] for r in rows.values()])), 1),
            "per_clip": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--tag")
    ap.add_argument("--out")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--trt", action="store_true", help="run the student through its TensorRT engine (as live does)")
    ap.add_argument("--head", help="a temporal head checkpoint (mocap.distill.temporal): evaluate student + head")
    a = ap.parse_args(argv)
    t0 = time.time()
    ck = torch.load(a.ckpt, map_location="cpu")
    if a.trt:
        from .live_student import EngineStudent
        m = EngineStudent(a.ckpt)
    else:
        m = load(a.ckpt)
    head = None
    if a.head:
        from .temporal import load_head
        head = load_head(a.head)
    rec = {"tag": a.tag or a.ckpt, "ckpt": a.ckpt, "head": a.head, "train_step": int(ck.get("step", -1)),
           "when": time.strftime("%Y-%m-%d %H:%M"), "bedlam_sequences": bedlam_sequences(m, head=head)}
    print(json.dumps(rec["bedlam_sequences"]), flush=True)
    if not a.skip_real:
        tag = "student" if head is None else "head_" + os.path.basename(os.path.dirname(os.path.abspath(a.head)))
        tag += "_trt" if a.trt else ""
        run = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
        tag += "" if run == "dec18_full" else "_" + run                 # another student: its own work files
        rec["real_clips"] = real_clips(m, head=head, tag=tag)          # per-head file names in WORK
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "real_clips"}), flush=True)
    if "real_clips" in rec:
        print(json.dumps({k: v for k, v in rec["real_clips"].items() if k != "per_clip"}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
