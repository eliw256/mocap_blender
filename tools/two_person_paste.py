"""T1 pasted crossings (reviews/mask/t1_plan.md): dancer B cut out of one AIST front-camera clip and moved across
dancer A in another, 4 s centre to centre, in front (x1.15) or behind (x0.85). Truth by construction: both masks,
the order, identity, the background behind B where A is absent. Pose truth = the student on each clean clip.

  .venv-trt/bin/python tools/two_person_paste.py build     -> out/two_person/pasted/{frames,labels,truth}/
  T1_DATA=pasted .venv-trt/bin/python tools/two_person_t1.py events|mp|run ARM|score   (same harness)
  .venv-trt/bin/python tools/two_person_paste.py masks ARM -> mask on the wrong person, erase one vs both
AIST video licence: no redistribution. Nothing here is committed."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "/home/eli/Documents/mocap_blender"
LEAN = os.path.join(REPO, "out", "mask", "m1", "lean")
MASKS = os.path.join(REPO, "out", "mask", "m1", "masks")
OUT = os.path.join(REPO, "out", "two_person", "pasted")
CLIPS = ["aist2_BR_sBM_c01", "aist2_BR_sFM_c01", "aist2_HO_sFM_c01", "aist2_JS_sBM_c01",
         "aist2_KR_sFM_c01", "aist2_LH_sBM_c01", "aist2_LO_sBM_c01", "aist2_WA_sBM_c01"]
PAIRS = [(i, (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(4)]       # 12 pairs
N, F0, W, H = 120, 20, 1280, 720


def clip_frames(clip, start, n):
    from mocap.video import probe, read_frames
    info = probe(os.path.join(REPO, "stock_videos", clip + ".mp4"))
    return [f for _, f in read_frames(info, 1280, start, n)]


def build():
    from mocap.mask.store import MaskReader, MaskWriter
    for d in ("frames", "labels", "truth"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    for ia, ib in PAIRS:
        A, B = CLIPS[ia], CLIPS[ib]
        LA, LB = np.load(os.path.join(LEAN, A + ".npz")), np.load(os.path.join(LEAN, B + ".npz"))
        fa, fb = clip_frames(A, F0, N), clip_frames(B, F0, N)
        ma, mb = MaskReader(os.path.join(MASKS, A, "yrvm.npz")), MaskReader(os.path.join(MASKS, B, "yrvm.npz"))
        f_px = float(LA["f_px"])
        hipA = (LA["uv"][F0:F0 + N, 23] + LA["uv"][F0:F0 + N, 24]) / 2
        feetA_y = float(np.median((LA["uv"][F0:F0 + N, 27, 1] + LA["uv"][F0:F0 + N, 28, 1]) / 2))
        zA = float(np.median(LA["cam_t"][F0:F0 + N, 2]))
        for order, s, dy in (("Bfront", 1.15, 30.0), ("Bbehind", 0.85, -30.0)):
            name = f"{A[6:-4]}_x_{B[6:-4]}_{order}"
            fd = os.path.join(OUT, "frames", name)
            os.makedirs(fd, exist_ok=True)
            wA, wB = MaskWriter(os.path.join(OUT, "truth", name + "_A.npz")), MaskWriter(os.path.join(OUT, "truth", name + "_B.npz"))
            k2a = np.full((N, 75, 2), np.nan, np.float32)
            k2b = np.full((N, 75, 2), np.nan, np.float32)
            k3a = np.full((N, 75, 3), np.nan, np.float32)
            k3b = np.full((N, 75, 3), np.nan, np.float32)
            x_from, x_to = float(np.median(hipA[:, 0])) - 450, float(np.median(hipA[:, 0])) + 450
            for t in range(N):
                ga, gb = F0 + t, F0 + t
                feetB = (LB["uv"][gb, 27] + LB["uv"][gb, 28]) / 2
                hipB = (LB["uv"][gb, 23] + LB["uv"][gb, 24]) / 2
                tx = x_from + (x_to - x_from) * t / (N - 1)
                M = np.array([[s, 0, tx - s * hipB[0]], [0, s, feetA_y + dy - s * feetB[1]]])
                imB = cv2.warpAffine(fb[t], M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
                mkB = cv2.warpAffine(mb.get(gb), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 127
                mkA = ma.get(ga) > 127
                if order == "Bfront":
                    tB, tA = mkB, mkA & ~mkB
                else:
                    tB, tA = mkB & ~mkA, mkA
                out = fa[t].copy()
                out[tB] = imB[tB]
                cv2.imwrite(os.path.join(fd, f"{t:05d}.jpg"), out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                wA.add(t, tA.astype(np.uint8) * 255)
                wB.add(t, tB.astype(np.uint8) * 255)
                k2a[t] = LA["uv"][ga]
                k2b[t] = LB["uv"][gb] @ M[:, :2].T + M[:, 2]
                k3a[t] = LA["rel"][ga] + LA["cam_t"][ga]
                zB = zA / s
                hb = k2b[t, 23:25].mean(0)
                k3b[t] = LB["rel"][gb] + np.array([(hb[0] - W / 2) * zB / f_px, (hb[1] - H / 2) * zB / f_px, zB])
            wA.close()
            wB.close()
            np.savez(os.path.join(OUT, "labels", name + ".npz"), names=np.array([f"{t:05d}" for t in range(N)]),
                     K=np.array([[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1]]), kp2d_0=k2a, kp2d_1=k2b,
                     kp3d_0=k3a, kp3d_1=k3b, bg_clip=A, bg_start=F0)
            print(name, flush=True)


def masks(arm):
    """Per track: today's mask (the YOLO person instance holding most of the track's keypoints) -> share of it on
    the other person's true mask (fails above 10%); erase v2 with one person masked vs both."""
    from mocap.mask import seg as SG
    from mocap.mask.plate import Eraser
    from mocap.mask.store import MaskReader
    yolo = SG.YoloPerson()
    res = {"mask_fail_frames": 0, "mask_frames": 0, "events_with_mask_fail": 0, "events": 0,
           "erase": {"only_A": [], "only_B": [], "both": []}, "fill_err": {"only_A": [], "only_B": [], "both": []}}
    first_mask = []
    for f in sorted(os.listdir(os.path.join(OUT, "labels"))):
        name = f[:-4]
        p = os.path.join(OUT, "arms", arm, name + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        L = np.load(os.path.join(OUT, "labels", f))
        tA, tB = MaskReader(os.path.join(OUT, "truth", name + "_A.npz")), MaskReader(os.path.join(OUT, "truth", name + "_B.npz"))
        bg = clip_frames(str(L["bg_clip"]), int(L["bg_start"]), N)
        mo = MaskReader(os.path.join(MASKS, str(L["bg_clip"]), "yrvm.npz"))
        A_orig = [SG.dilate(mo.get(int(L["bg_start"]) + t), 15) > 0 for t in range(N)]
        ers = {k: Eraser(H, W) for k in ("only_A", "only_B", "both")}
        fail_any, first = False, None
        for t in range(N):
            fr = cv2.imread(os.path.join(OUT, "frames", name, f"{t:05d}.jpg"))[..., ::-1].copy()
            TA, TB = tA.get(t) > 127, tB.get(t) > 127
            mk = {}
            for b, other in ((0, TB), (1, TA)):
                u = z[f"uv_{b}"][t]
                if not np.isfinite(u[0, 0]):
                    mk[b] = np.zeros((H, W), bool)
                    continue
                person, held = yolo(fr, u)
                m = (np.maximum(person, held) > 127)
                mk[b] = m
                if m.sum() > 200:
                    res["mask_frames"] += 1
                    if (m & other).sum() > 0.10 * m.sum():
                        res["mask_fail_frames"] += 1
                        fail_any = True
                        first = t if first is None else first
            for k, pm in (("only_A", mk[0]), ("only_B", mk[1]), ("both", mk[0] | mk[1])):
                out, erase, st = ers[k].step(fr, SG.dilate(pm.astype(np.uint8) * 255, 10) > 0, None, inpaint=None)
                if t >= 30:                                       # after the plate has had a second to learn
                    la = (TA & ~erase).sum() / max(TA.sum(), 1)
                    lb = (TB & ~erase).sum() / max(TB.sum(), 1)
                    res["erase"][k].append((float(la), float(lb)))
                    known = ers[k].p.known | ers[k].p.filled
                    reg = TB & erase & known & ~A_orig[t]          # true background there: clip A's own frame
                    if reg.sum() > 500:
                        res["fill_err"][k].append(float(np.mean(np.abs(out[reg].astype(float) - bg[t][reg].astype(float)))))
        res["events"] += 1
        res["events_with_mask_fail"] += int(fail_any)
        if first is not None:
            first_mask.append(first)
        print(name, "mask fail" if fail_any else "ok", flush=True)
    summ = {"arm": arm, "events": res["events"], "events_with_mask_fail": res["events_with_mask_fail"],
            "mask_fail_frame_share": round(res["mask_fail_frames"] / max(res["mask_frames"], 1), 3),
            "first_mask_fail_frame_median": float(np.median(first_mask)) if first_mask else None}
    for k, v in res["erase"].items():
        a = np.array(v)
        if len(a):
            summ[f"erase_{k}"] = {"A_leak_under_1pct": round(float(np.mean(a[:, 0] < 0.01)), 3),
                                  "B_leak_under_1pct": round(float(np.mean(a[:, 1] < 0.01)), 3),
                                  "A_leak_median_pct": round(100 * float(np.median(a[:, 0])), 2),
                                  "B_leak_median_pct": round(100 * float(np.median(a[:, 1])), 2),
                                  "fill_err_on_B_median": round(float(np.median(res["fill_err"][k])), 2) if res["fill_err"][k] else None}
    json.dump(summ, open(os.path.join(OUT, f"masks_{arm}.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


def shared(arm, lag=2):
    """T2 erase bar: one shared mask of everyone in view (mocap.multi.shared_mask, held objects from the arm's tracked
    hands), taken `lag` frames old, fed to erase v2. Leak of both people together (visible share of their combined
    true area), all frames and overlap frames; fill error against the true background on B where A is absent."""
    from mocap.mask import seg as SG
    from mocap.mask.plate import Eraser
    from mocap.mask.store import MaskReader
    from mocap.multi import shared_mask
    from ultralytics import YOLO
    yolo = YOLO(os.path.join(REPO, "out", "mask", "models", "yolo11s-seg.pt"))
    ev = json.load(open(os.path.join(OUT, "events.json")))
    leak_all, leak_ov, fill = [], [], []
    for f in sorted(os.listdir(os.path.join(OUT, "labels"))):
        name = f[:-4]
        p = os.path.join(OUT, "arms", arm, name + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        L = np.load(os.path.join(OUT, "labels", f))
        tA, tB = MaskReader(os.path.join(OUT, "truth", name + "_A.npz")), MaskReader(os.path.join(OUT, "truth", name + "_B.npz"))
        bg = clip_frames(str(L["bg_clip"]), int(L["bg_start"]), N)
        mo = MaskReader(os.path.join(MASKS, str(L["bg_clip"]), "yrvm.npz"))
        ov = np.zeros(N, bool)
        for e in ev:
            if e["name"] == name:
                ov[e["start"]:e["end"] + 1] = True
        er, masks = Eraser(H, W), []
        for t in range(N):
            fr = cv2.imread(os.path.join(OUT, "frames", name, f"{t:05d}.jpg"))[..., ::-1].copy()
            r = yolo(np.ascontiguousarray(fr[..., ::-1]), conf=0.25, verbose=False, retina_masks=True)[0]
            res = {"cls": r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int),
                   "masks": (r.masks.data.cpu().numpy() > 0.5) if r.masks is not None else None}
            hands = [z[f"uv_{b}"][t][[15, 16, 17, 18, 19, 20, 21, 22]] for b in (0, 1) if np.isfinite(z[f"uv_{b}"][t, 0, 0])]
            masks.append(shared_mask(res, hands, (H, W)))
            pm = masks[max(0, t - lag)]
            out, erase, st = er.step(fr, SG.dilate(pm.astype(np.uint8) * 255, 10) > 0, None, inpaint=None)
            if t < 30:
                continue                                       # the plate learns for a second first
            T_ = (tA.get(t) > 127) | (tB.get(t) > 127)
            lk = float((T_ & ~erase).sum() / max(T_.sum(), 1))
            leak_all.append(lk)
            if ov[t]:
                leak_ov.append(lk)
            reg = (tB.get(t) > 127) & erase & (er.p.known | er.p.filled) & ~(SG.dilate(mo.get(int(L["bg_start"]) + t), 15) > 0)
            if reg.sum() > 500:
                fill.append(float(np.mean(np.abs(out[reg].astype(float) - bg[t][reg].astype(float)))))
        print(name, flush=True)
    a, o = np.array(leak_all), np.array(leak_ov)
    summ = {"arm": arm, "lag": lag, "frames": int(len(a)), "overlap_frames": int(len(o)),
            "leak_both_under_1pct_all": round(float(np.mean(a < 0.01)), 3),
            "leak_both_under_1pct_overlap": round(float(np.mean(o < 0.01)), 3) if len(o) else None,
            "leak_both_median_pct": round(100 * float(np.median(a)), 2),
            "fill_err_median": round(float(np.median(fill)), 2) if fill else None,
            "fill_err_p90": round(float(np.percentile(fill, 90)), 2) if fill else None}
    json.dump(summ, open(os.path.join(OUT, f"shared_{arm}_lag{lag}.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "masks":
        masks(sys.argv[2])
    elif sys.argv[1] == "shared":
        shared(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
