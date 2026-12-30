"""M1b: overlay placement for the chibi on each clip's own camera (reviews/mask/m1b_accuracy_plan.md).

  .venv-trt/bin/python tools/overlay_m1b.py place [clip ...]

Reads out/mask/m1/lean/<clip>.npz (+ .take.npz, .cam.json) and writes out/mask/m1b/place/<clip>.overlay.json
(per frame: show, hips / head / ankles in Blender world levelled by one constant pitch) and <clip>.take.npz
(the student's joints levelled by that same pitch). tools/mask_m1_render.py reads both."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mocap.mask.overlay import OverlayPlacer, body_chain, level, to_blender  # noqa: E402

REPO = "/home/eli/Documents/mocap_blender"
LEAN = os.environ.get("LEAN_DIR", os.path.join(REPO, "out", "mask", "m1", "lean"))
OUT = os.path.join(os.environ.get("M1B_DIR", os.path.join(REPO, "out", "mask", "m1b")), "place")


def place(clip):
    from mocap.distill.live_student import student_pose
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    cj = json.load(open(os.path.join(LEAN, clip + ".cam.json")))
    rel, cam, vis = L["rel"].astype(float), L["cam_t"].astype(float), L["vis"]
    n, fps, pitch = len(rel), float(L["fps"]), float(cj["pitch_deg"])
    R = level(pitch)
    op = OverlayPlacer(fps)
    show, hips, head, ank, feet_in, held = [], [], [], [], [], []
    for i in range(n):
        uv = L["uv"][i]
        s, t = op.step(rel[i], cam[i], bool(vis[i]), hip2d=(uv[23] + uv[24]) / 2, size=max(cj["W"], cj["H"]))
        feet_in.append(bool(all(0 <= uv[j, 0] < cj["W"] and 0 <= uv[j, 1] < cj["H"] for j in (27, 28))))
        if s == "hold" and i > 0:
            held.append(i)
            show.append(show[-1]); hips.append(hips[-1]); head.append(head[-1]); ank.append(ank[-1])
            feet_in[-1] = feet_in[-2]
            continue
        show.append(bool(s))
        if t is None:
            t = cam[i]
        P = rel[i] + t
        hips.append(to_blender(R @ t).tolist())
        head.append(to_blender(R @ ((P[7] + P[8]) / 2)).tolist())
        ank.append(to_blender(R @ ((P[27] + P[28]) / 2)).tolist())
    shown = np.array(show)
    chain = float(np.median([body_chain(rel[i]) for i in range(n) if shown[i]]))
    t = dict(np.load(os.path.join(LEAN, clip + ".take.npz"), allow_pickle=True))
    m = min(n, int(t["n"]))
    relh = rel.copy()
    for i in held:                                           # held frames keep the previous pose too
        relh[i] = relh[i - 1]
    J, hq, hs = student_pose(relh[:m], pitch)
    t["joints"][:m], t["hand_quat"][:m], t["hand_shape"][:m] = J, hq, hs
    t["camera_pitch_deg"] = np.float64(pitch)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, clip + ".take.npz"), **t)
    json.dump({"f_px": cj["f_px"], "W": cj["W"], "H": cj["H"], "pitch_deg": pitch, "frames": n,
               "human_leg_len": cj["human_leg_len"], "body_chain": chain, "show": show, "hips": hips,
               "head": head, "ankles": ank, "feet_in": feet_in, "held": held}, open(os.path.join(OUT, clip + ".overlay.json"), "w"))
    gaps = int((~shown & vis).sum())
    print(f"{clip}: shown {shown.sum()}/{n} frames (tracked but hidden for a collapsed body: {gaps}); "
          f"held after a 2D leap: {len(held)}; body chain {chain:.3f} m, pitch {pitch:.1f}", flush=True)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    clips = rest or sorted(f[:-9] for f in os.listdir(LEAN) if f.endswith(".cam.json"))
    for c in clips:
        if cmd == "place":
            place(c)
