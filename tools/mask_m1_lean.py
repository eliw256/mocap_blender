"""M1 inputs from the lean live path: per clip the student's 3D/2D, the crop box, placement, and a take for Blender.

The lean path (self-tracking crop, student + L0 head, placement) is on PR #19 / #22, not on main, so this runs with
that branch first on the path:

  PYTHONPATH=<checkout of claude/closeup-depth-fix> .venv-trt/bin/python tools/mask_m1_lean.py [clip ...]

Writes out/mask/m1/lean/<clip>.npz (rel, uv, box, cam_t, vis) and <clip>.take.npz + <clip>.cam.json for
tools/mask_m1_render.py. As live: pose and root are held while MediaPipe sees nobody."""
import json
import os
import sys

import numpy as np

from mocap import solve as S
from mocap.distill import infer as I, selftrack_eval as SE
from mocap.distill.live_student import EngineStudent
from mocap.distill.temporal import load_head
from mocap.placement import Placement, mp_to_blender

REPO = "/home/eli/Documents/mocap_blender"
OUT = os.environ.get("LEAN_DIR", os.path.join(REPO, "out", "mask", "m1", "lean"))


def one(clip, eng, head):
    trk = np.load(os.path.join(REPO, "takes", clip + ".track.npz"))
    vis = np.array([np.isfinite(p[:33, 0]).sum() >= 4 for p in trk["pose_px"]])
    r = SE.track_clip(clip, eng, head)
    rel, uv = r["rel"].astype(float), r["uv"].astype(float)
    n = min(len(rel), len(vis))
    vis = vis[:n]
    W, H, fps = float(r["W"]), float(r["H"]), float(r["fps"])
    first = int(np.flatnonzero(vis)[0])
    pl = Placement(W, H, fps)
    outs, last = [], None
    for f in range(n):
        if vis[f]:
            last = pl.step(rel[f], uv[f])
        outs.append(last)
    outs = [o if o is not None else outs[first] for o in outs]
    cam_t = np.stack([np.asarray(o["cam_t"], float) for o in outs])
    np.savez(os.path.join(OUT, clip + ".npz"), rel=rel[:n].astype(np.float32), uv=uv[:n].astype(np.float32),
             box=r["box"][:n], cam_t=cam_t.astype(np.float32), vis=vis, W=W, H=H, fps=fps, f_px=pl.f)
    # the take: the student's joints/hands, placement's root, the solver take for the static fields
    tk = os.path.join(OUT, clip + ".take.npz")
    I.to_take(rel[:n], os.path.join(REPO, "takes", clip + ".take.npz"), tk)
    t = dict(np.load(tk, allow_pickle=True))
    m = min(n, int(t["n"]))
    for k in ("joints", "hand_quat", "hand_shape"):
        for f in range(m):
            if f < first:
                t[k][f] = t[k][first]
            elif not vis[f]:
                t[k][f] = t[k][f - 1]
    for k in ("root", "contacts", "airborne", "vert", "leg_conf"):
        a = np.stack([np.asarray(o[k]) for o in outs[:m]]).astype(np.float32)
        t[k] = np.concatenate([a, np.repeat(a[-1:], int(t["n"]) - m, 0)]) if m < int(t["n"]) else a
    hq, hc = S.solve_head({"face_mat": np.full((len(t["joints"]), 4, 4), np.nan)}, t["joints"].astype(float), fps,
                          lambda *a, **k: None)
    t["head_quat"], t["head_conf"] = hq.astype(np.float32), hc.astype(np.float32)
    for k in ("face", "gaze", "visemes", "contact_w"):
        if k in t:
            t[k] = np.zeros_like(t[k])
    t["face_conf"] = np.zeros_like(t["face_conf"])
    pitch = float(outs[-1]["pitch_deg"])
    t["camera_pitch_deg"] = np.float64(pitch)
    leg = float(np.median([np.linalg.norm(rel[f, 23] - rel[f, 25]) + np.linalg.norm(rel[f, 25] - rel[f, 27])
                           for f in range(n) if vis[f]]))
    t["human_leg_len"] = np.float64(leg)
    np.savez(tk, **t)
    th = np.radians(pitch)
    c_, s_ = np.cos(-th), np.sin(-th)
    R = np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]])
    P0 = mp_to_blender(R @ cam_t[first])
    json.dump({"f_px": pl.f, "W": int(W), "H": int(H), "pitch_deg": pitch, "first": first, "P0": P0.tolist(),
               "human_leg_len": leg, "frames": n}, open(os.path.join(OUT, clip + ".cam.json"), "w"), indent=1)
    print(clip, n, "frames, first", first, "pitch", round(pitch, 1), "leg", round(leg, 3), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    clips = sys.argv[1:] or SE.clips()
    eng, head = EngineStudent(SE.CKPT), load_head(SE.HEAD)
    for c in clips:
        if not os.path.exists(os.path.join(OUT, c + ".cam.json")):
            one(c, eng, head)
