"""T2 one-person guard: the multi-person path (BoT-SORT track -> student crop -> L0 head -> placement) on the
one-person clips, written in the same format as tools/mask_m1_lean.py so the M1b overlay / erase tools score it.

  LEAN_DIR=out/mask/t2/t2/lean .venv-trt/bin/python tools/t2_oneperson.py [clip ...]

The avatar is assigned on the first frame with a person track: the largest person (stands in for the hand
assignment the plan assumes). vis = the track has output this frame."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "/home/eli/Documents/mocap_blender"
OUT = os.environ["LEAN_DIR"]
BASE = os.path.join(REPO, "out", "mask", "m1", "lean")       # clip list, sizes and the solver take for static fields


def one(clip, eng, head):
    from mocap import solve as S
    from mocap.distill import infer as I
    from mocap.distill.live_student import crop_square
    from mocap.distill.temporal import apply_track
    from mocap.multi import PersonTracks
    from mocap.placement import Placement, mp_to_blender
    from mocap.video import probe, read_frames
    B = np.load(os.path.join(BASE, clip + ".npz"))
    W, H, fps, n = int(B["W"]), int(B["H"]), float(B["fps"]), len(B["rel"])
    info = probe(os.path.join(REPO, "stock_videos", clip + ".mp4"))
    pt = PersonTracks(masks=False)
    tid, last_c = None, None
    s3 = np.full((n, 75, 3), np.nan, np.float32)
    s2 = np.full((n, 75, 2), np.nan, np.float32)
    uv = np.full((n, 75, 2), np.nan, np.float32)
    box = np.full((n, 3), np.nan, np.float32)
    toks = [None] * n
    use_matcher = os.environ.get("USE_MATCHER") == "1"          # T3: mocap.multi.Matcher instead of track ids
    use_gk = os.environ.get("USE_GATEKEEPER") == "1"            # T4: mocap.multi.Gatekeeper (frozen settings)
    if use_gk:
        from mocap.multi import Gatekeeper, Matcher as _M
        from tools.two_person_t1 import T4_PARAMS
        gk = Gatekeeper(fps, **T4_PARAMS)
    if use_matcher:
        from mocap.multi import Matcher
        mt = Matcher(fps)
    for fi, fr in read_frames(info, 1280, 0, n):
        r = pt.step(fr)
        person = np.flatnonzero((r["cls"] == 0) & (r["ids"] >= 0))
        if use_gk:
            pb, pid = r["xyxy"][person], r["ids"][person]
            if not gk.av and len(person):                      # the largest person on the first frame
                k = int(np.argmax((pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])))
                gk.add(0, int(pid[k]))
            hs = np.stack([(lambda h: h if h is not None else np.full(128, np.nan))(_M.torso_hist(fr, bb)) for bb in pb]) if len(person) else np.zeros((0, 128))
            got = gk.step(pb, pid, hs)
            if 0 not in got:
                continue
            bb = pb[got[0]]
            c, side = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]), float(max(bb[2] - bb[0], bb[3] - bb[1])) * 1.2
            a3, a2, t_, _ = eng.run_crops([crop_square(np.ascontiguousarray(fr), c, side)])
            s3[fi], s2[fi], toks[fi] = a3[0], a2[0], t_[0]
            uv[fi] = c[None] + a2[0] * side / 2
            box[fi] = (c[0] / W, c[1] / H, side / max(W, H))
            continue
        if use_matcher:
            pb, pid = r["xyxy"][person], r["ids"][person]
            if not mt.av and len(person):                      # the largest person on the first frame
                k = int(np.argmax((pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])))
                mt.add(0, pb[k], int(pid[k]), fr)
            got = mt.step(fr, pb, pid) if len(person) else mt.step(fr, np.zeros((0, 4)), np.zeros(0, int))
            if 0 not in got:
                continue
            bb = pb[got[0]]
            c, side = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]), float(max(bb[2] - bb[0], bb[3] - bb[1])) * 1.2
            a3, a2, t_, _ = eng.run_crops([crop_square(np.ascontiguousarray(fr), c, side)])
            s3[fi], s2[fi], toks[fi] = a3[0], a2[0], t_[0]
            uv[fi] = c[None] + a2[0] * side / 2
            box[fi] = (c[0] / W, c[1] / H, side / max(W, H))
            continue
        if tid is None and len(person):
            areas = [(r["xyxy"][i, 2] - r["xyxy"][i, 0]) * (r["xyxy"][i, 3] - r["xyxy"][i, 1]) for i in person]
            tid = int(r["ids"][person[int(np.argmax(areas))]])
        hit = [i for i in person if r["ids"][i] == tid]
        if not hit and tid is not None and len(person):        # re-attach after a long absence (mocap.multi.reattach)
            from mocap.multi import reattach
            free = {int(r["ids"][i]): r["xyxy"][i] for i in person}
            new = reattach([0], free, {0: last_c} if last_c is not None else {}, None)
            tid = new.get(0, tid)
            hit = [i for i in person if r["ids"][i] == tid]
        if not hit:
            continue
        bb = r["xyxy"][hit[0]]
        c, side = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]), float(max(bb[2] - bb[0], bb[3] - bb[1])) * 1.2
        last_c = c
        a3, a2, t_, _ = eng.run_crops([crop_square(np.ascontiguousarray(fr), c, side)])
        s3[fi], s2[fi], toks[fi] = a3[0], a2[0], t_[0]
        uv[fi] = c[None] + a2[0] * side / 2
        box[fi] = (c[0] / W, c[1] / H, side / max(W, H))
    vis = np.isfinite(s3[:, 0, 0])
    idx = np.flatnonzero(vis)
    rel = np.full((n, 75, 3), np.nan, np.float32)
    rel[idx] = apply_track(head[0], s3[idx], s2[idx], box[idx], **I.head_inputs(head, np.stack([toks[i] for i in idx]), None))
    pl = Placement(W, H, fps)
    first = int(idx[0])
    outs, last = [], None
    for f in range(n):
        if vis[f]:
            last = pl.step(rel[f], uv[f])
        outs.append(last)
    outs = [o if o is not None else outs[first] for o in outs]
    cam_t = np.stack([np.asarray(o["cam_t"], float) for o in outs])
    relf = rel.copy()
    for f in range(n):                                       # held while untracked, as the lean path does
        if not vis[f]:
            relf[f] = relf[f - 1] if f > first else relf[first]
    np.savez(os.path.join(OUT, clip + ".npz"), rel=relf, uv=uv, box=box, cam_t=cam_t.astype(np.float32), vis=vis,
             W=W, H=H, fps=fps, f_px=pl.f)
    tk = os.path.join(OUT, clip + ".take.npz")
    I.to_take(relf, os.path.join(REPO, "takes", clip + ".take.npz"), tk)
    t = dict(np.load(tk, allow_pickle=True))
    m = min(n, int(t["n"]))
    for k in ("root", "contacts", "airborne", "vert", "leg_conf"):
        a = np.stack([np.asarray(o[k]) for o in outs[:m]]).astype(np.float32)
        t[k] = np.concatenate([a, np.repeat(a[-1:], int(t["n"]) - m, 0)]) if m < int(t["n"]) else a
    hq, hc = S.solve_head({"face_mat": np.full((len(t["joints"]), 4, 4), np.nan)}, t["joints"].astype(float), fps,
                          lambda *a, **k: None)
    t["head_quat"], t["head_conf"] = hq.astype(np.float32), hc.astype(np.float32)
    pitch = float(outs[-1]["pitch_deg"])
    t["camera_pitch_deg"] = np.float64(pitch)
    leg = float(np.median([np.linalg.norm(relf[f, 23] - relf[f, 25]) + np.linalg.norm(relf[f, 25] - relf[f, 27]) for f in idx]))
    t["human_leg_len"] = np.float64(leg)
    np.savez(tk, **t)
    th = np.radians(pitch)
    R = np.array([[1, 0, 0], [0, np.cos(-th), -np.sin(-th)], [0, np.sin(-th), np.cos(-th)]])
    json.dump({"f_px": pl.f, "W": W, "H": H, "pitch_deg": pitch, "first": first,
               "P0": mp_to_blender(R @ cam_t[first]).tolist(), "human_leg_len": leg, "frames": n},
              open(os.path.join(OUT, clip + ".cam.json"), "w"), indent=1)
    print(clip, n, "frames, tracked", int(vis.sum()), flush=True)


if __name__ == "__main__":
    from mocap.distill import selftrack_eval as SE
    from mocap.distill.live_student import EngineStudent
    from mocap.distill.temporal import load_head
    os.makedirs(OUT, exist_ok=True)
    clips = sys.argv[1:] or sorted(f[:-9] for f in os.listdir(BASE) if f.endswith(".cam.json"))
    eng, head = EngineStudent(SE.CKPT), load_head(SE.HEAD)
    for c in clips:
        if not os.path.exists(os.path.join(OUT, c + ".cam.json")):
            one(c, eng, head)
