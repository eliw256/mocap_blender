"""T2 page videos: two avatars over a two-person clip, before (today's tracker: two copies, MediaPipe single-pose
re-detect; erase of the first track's person only; fixed draw order) vs after (T2: BoT-SORT; one shared mask; far to
near; hidden-person carry). Private page only; nothing here is committed.

  T1_DATA=pasted|bedlam .venv-trt/bin/python tools/t2_avatars.py NAME"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.two_person_t1 as T  # noqa: E402

REPO = T.REPO
BLEND = os.path.join(REPO, "skip4D_Chibi_Live.blend")
BASE_TAKE = os.path.join(REPO, "takes", "eli_phone_test.take.npz")      # static fields only (758 frames)
TINT = np.array([90, 160, 255], np.float32)                               # second avatar: a blue-tinted copy (RGB)


def place_track(name, arm, b, info, out_dir, pitch, carry):
    """Overlay json + take for one track (same format as tools/overlay_m1b.py)."""
    from mocap.distill.infer import to_take
    from mocap.distill.live_student import student_pose
    from mocap.mask.overlay import OverlayPlacer, body_chain, level, to_blender
    from mocap.multi import HiddenCarry
    z = np.load(os.path.join(T.OUT, "arms", arm, name + ".npz"))
    rel, uv, cam = z[f"rel_{b}"].astype(float), z[f"uv_{b}"].astype(float), z[f"cam_{b}"].astype(float)
    n = len(rel)
    has = np.isfinite(rel[:, 0, 0]) & np.isfinite(cam[:, 0])
    R = level(pitch)
    op, hc = OverlayPlacer(T.FPS), HiddenCarry(T.FPS, carry_s=1.0 if carry else 0.0)
    show, alpha, hips, head, ank, feet_in = [], [], [], [], [], []
    last_rel, last_box = None, None
    box = z[f"box_{b}"]
    for i in range(n):
        s, t = (op.step(rel[i], cam[i], True, (uv[i, 23] + uv[i, 24]) / 2, max(T.W, T.H)) if has[i] else (False, None))
        if s == "hold":
            s, t = True, None
        if np.isfinite(box[i, 0]):
            last_box = box[i]
        behind = False
        if not has[i] and last_box is not None:
            cx, cy, sd = last_box[0] * T.W, last_box[1] * T.H, last_box[2] * max(T.W, T.H)
            behind = cx - sd / 2 > 0 and cx + sd / 2 < T.W and cy - sd / 2 > 0 and cy + sd / 2 < T.H
        a, tc = hc.step(t if (s and t is not None) else None, behind)
        if has[i]:
            last_rel = rel[i]
        r_ = last_rel if last_rel is not None else np.zeros((75, 3))
        tt = tc if tc is not None else (t if t is not None else np.array([0, 0, 5.0]))
        P = r_ + tt
        show.append(bool(a > 0))
        alpha.append(float(a))
        hips.append(to_blender(R @ tt).tolist())
        head.append(to_blender(R @ ((P[7] + P[8]) / 2)).tolist())
        ank.append(to_blender(R @ ((P[27] + P[28]) / 2)).tolist())
        feet_in.append(bool(has[i] and all(0 <= uv[i, j, 0] < T.W and 0 <= uv[i, j, 1] < T.H for j in (27, 28))))
    relh = rel.copy()
    for i in range(n):
        if not has[i]:
            relh[i] = relh[i - 1] if i > 0 else np.nan_to_num(relh[np.flatnonzero(has)[0]])
    relh = np.nan_to_num(relh)
    os.makedirs(out_dir, exist_ok=True)
    tk = os.path.join(out_dir, f"{b}.take.npz")
    to_take(relh, BASE_TAKE, tk)
    t = dict(np.load(tk, allow_pickle=True))
    m = min(n, int(t["n"]))
    J, hq, hs = student_pose(relh[:m], pitch)
    t["joints"][:m], t["hand_quat"][:m], t["hand_shape"][:m] = J, hq, hs
    t["camera_pitch_deg"] = np.float64(pitch)
    np.savez(tk, **t)
    chain = float(np.median([body_chain(rel[i]) for i in np.flatnonzero(has)]))
    leg = float(np.median([np.linalg.norm(rel[i, 23] - rel[i, 25]) + np.linalg.norm(rel[i, 25] - rel[i, 27]) for i in np.flatnonzero(has)]))
    oj = {"f_px": float(info["K"][0][0]), "W": T.W, "H": T.H, "pitch_deg": pitch, "frames": n, "human_leg_len": leg,
          "body_chain": chain, "show": show, "alpha": alpha, "hips": hips, "head": head, "ankles": ank, "feet_in": feet_in}
    json.dump(oj, open(os.path.join(out_dir, f"{b}.overlay.json"), "w"))
    return tk, os.path.join(out_dir, f"{b}.overlay.json"), np.array(alpha), cam[:, 2]


def pitch_of(name, arm, bodies, shared):
    from mocap.placement import Placement
    from mocap.multi import share_tilt
    z = np.load(os.path.join(T.OUT, "arms", arm, name + ".npz"))
    pls = {b: Placement(T.W, T.H, T.FPS) for b in bodies}
    if shared:
        share_tilt(list(pls.values()))
    last = {b: 0.0 for b in bodies}
    n = len(z[f"rel_{bodies[0]}"])
    for f in range(n):
        for b in bodies:
            r, u = z[f"rel_{b}"][f], z[f"uv_{b}"][f]
            if np.isfinite(r[0, 0]):
                last[b] = pls[b].step(r, u)["pitch_deg"]
    return last


def video(name):
    from mocap.mask import seg as SG
    from mocap.mask.plate import Eraser
    from mocap.multi import shared_mask, draw_order
    from ultralytics import YOLO
    S = {v["name"]: v for v in T.all_seqs().values()}
    info = S[name]
    yolo = YOLO(os.path.join(REPO, "out", "mask", "models", "yolo11s-seg.pt"))
    od = os.path.join(REPO, "out", "two_person", "avatars", T.DATA, name + os.environ.get("AV_TAG", ""))
    renders = {}
    ARMS = (os.environ.get("AV_BEFORE", "A"), os.environ.get("AV_AFTER", "T2"))
    for arm, after in ((ARMS[0], ARMS[0] != "A"), (ARMS[1], True)):
        z = np.load(os.path.join(T.OUT, "arms", arm, name + ".npz"))
        bodies = [int(b) for b in z["bodies"] if np.isfinite(z[f"rel_{int(b)}"][:, 0, 0]).sum() > 10][:2]
        pitches = pitch_of(name, arm, bodies, after)
        shared_p = float(np.mean(list(pitches.values())))
        renders[arm] = {}
        for b in bodies:
            d = os.path.join(od, arm)
            tk, ojp, alpha, depth = place_track(name, arm, b, info, d, shared_p if after else pitches[b], carry=after)
            rd = os.path.join(d, f"r{b}")
            os.makedirs(rd, exist_ok=True)
            subprocess.run(["blender", "-b", BLEND, "--python", os.path.join(os.path.dirname(os.path.abspath(__file__)), "overlay_render.py"),
                            "--", tk, ojp, rd, os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "1", "chain", "mid"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            renders[arm][b] = (rd, alpha, depth)
    vd = os.path.join(od, "frames")
    os.makedirs(vd, exist_ok=True)
    from mocap.mask.plate import MiGAN
    mig = MiGAN()                                              # never-seen background (someone who stands still)
    ers = {ARMS[0]: Eraser(T.H, T.W), ARMS[1]: Eraser(T.H, T.W)}
    zA = np.load(os.path.join(T.OUT, "arms", ARMS[0], name + ".npz"))
    for f, fr in enumerate(T.frames(name)):
        r = yolo(np.ascontiguousarray(fr[..., ::-1]), conf=0.25, verbose=False, retina_masks=True)[0]
        res = {"cls": r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int),
               "masks": (r.masks.data.cpu().numpy() > 0.5) if r.masks is not None else None}
        panes = []
        for arm in ARMS:
            bodies = list(renders[arm])
            if arm == "A":                      # today: erase the first track's person only (one-person system)
                u = zA[f"uv_{bodies[0]}"][f]
                pm = np.zeros((T.H, T.W), bool)
                if np.isfinite(u[0, 0]):
                    person, held = SG.YoloPerson.__call__(_yp(), fr, u)
                    pm = np.maximum(person, held) > 127
                order = bodies
            else:
                hands = []
                for b in bodies:
                    u = np.load(os.path.join(T.OUT, "arms", arm, name + ".npz"))[f"uv_{b}"][f]
                    if np.isfinite(u[0, 0]):
                        hands.append(u[15:23])
                pm = shared_mask(res, hands, (T.H, T.W))
                order = [bodies[i] for i in draw_order([renders[arm][b][2][f] for b in bodies])]
            out, _, _ = ers[arm].step(fr, SG.dilate(pm.astype(np.uint8) * 255, 10) > 0, None, inpaint=mig)
            img = out.astype(np.float32)
            for k, b in enumerate(order):
                rd, alpha, _ = renders[arm][b]
                png = os.path.join(rd, f"f_{f + 1:04d}.png")
                if not os.path.exists(png) or alpha[f] <= 0:
                    continue
                rgba = cv2.imread(png, cv2.IMREAD_UNCHANGED)
                col = rgba[..., 2::-1].astype(np.float32)
                if b == bodies[-1] and len(bodies) > 1:
                    col = col * 0.55 + TINT * 0.45
                a = rgba[..., 3:4].astype(np.float32) / 255.0 * alpha[f]
                img = img * (1 - a) + col * a
            panes.append(img.astype(np.uint8))
        frame = np.hstack(panes)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (21, 24, 29), -1)
        cv2.putText(frame, "before: " + {"A": "today's tracker", "T2": "T2 (BoT-SORT ids)"}.get(ARMS[0], ARMS[0]), (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (238, 238, 238), 2, cv2.LINE_AA)
        cv2.putText(frame, "after: " + {"T2": "T2 (BoT-SORT, one shared mask)", "T3": "T3 (matcher: position + colour)"}.get(ARMS[1], ARMS[1]), (T.W + 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (238, 238, 238), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(vd, f"{f:05d}.jpg"), frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    mp4 = od + ".mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-pattern_type", "glob", "-i", vd + "/*.jpg",
                    "-vf", "scale=1280:-2,format=yuv420p", "-c:v", "libx264", "-crf", "25", "-movflags", "+faststart", mp4], check=True)
    print(mp4)


_YP = None


def _yp():
    global _YP
    if _YP is None:
        from mocap.mask import seg as SG
        _YP = SG.YoloPerson()
    return _YP


if __name__ == "__main__":
    video(sys.argv[1])
