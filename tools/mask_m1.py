"""M1: erase vs costume leak test (reviews/mask/m1_plan.md). Offline, static camera, the 30 clips + Eli's phone clip.

Passes (each writes under out/mask/m1/, nothing goes in git):
  .venv/bin/python     tools/mask_m1.py mp      [clip ...]   MediaPipe Pose segmentation masks (baseline)
  .venv-trt/bin/python tools/mask_m1.py seg     [clip ...]   YOLO11s-seg person (+ held objects), RVM matte, SAM 2 ref
  .venv-trt/bin/python tools/mask_m1.py metrics [clip ...]   leak / edge / flicker tables, lag x dilation sweeps
  .venv-trt/bin/python tools/mask_m1.py fill    [clip ...]   causal plate + MI-GAN: fill share, synthetic PSNR
Inputs: tools/mask_m1_lean.py (lean path) and tools/mask_m1_render.py (chibi alpha)."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "/home/eli/Documents/mocap_blender"
M1 = os.path.join(REPO, "out", "mask", "m1")
LEAN = os.environ.get("LEAN_DIR", os.path.join(M1, "lean"))
MASKS = os.path.join(M1, "masks")
CHIBI = os.path.join(M1, "chibi")
STOCK = os.path.join(REPO, "stock_videos")
STEP = 3                                                  # scored frames: every 3rd (chibi render, reference)


def clips():
    return sorted(f[:-9] for f in os.listdir(LEAN) if f.endswith(".cam.json"))


def frames(clip, channels=3):
    from mocap.video import probe, read_frames
    info = probe(os.path.join(STOCK, clip + ".mp4"))
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    n = len(L["rel"])
    for fi, fr in read_frames(info, 1280, 0, n, channels=channels):
        yield fi, fr


def run_mp(clip):
    from mocap.mask.mp_mask import MPMask
    from mocap.mask.store import MaskWriter
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    fps = float(L["fps"])
    mm, w = MPMask("full"), MaskWriter(os.path.join(MASKS, clip, "mp.npz"))
    ms = []
    for fi, fr in frames(clip):
        t = time.perf_counter()
        w.add(fi, mm(fr, fi * 1000.0 / fps))
        ms.append((time.perf_counter() - t) * 1e3)
    w.close(ms=np.array(ms, np.float32))
    print(clip, "mp", len(ms), "frames, %.1f ms median (CPU)" % np.median(ms), flush=True)


def run_seg(clip):
    from mocap.mask import seg as SG
    from mocap.mask.store import MaskWriter
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    uvs, vis = L["uv"], L["vis"]
    d = os.path.join(MASKS, clip)
    yolo, rvm = SG.YoloPerson(), SG.RVM()
    ref = SG.SamRef()
    hyst = SG.Hysteresis()
    W = {k: MaskWriter(os.path.join(d, k + ".npz")) for k in ("yolo", "rvm", "yrvm", "ref")}
    ms = {k: [] for k in ("yolo", "rvm", "ref")}
    for fi, fr in frames(clip):
        uv = uvs[fi] if vis[fi] else None
        t = time.perf_counter()
        person, held = yolo(fr, uv)
        ms["yolo"].append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter()
        a = rvm.step(fr)
        ms["rvm"].append((time.perf_counter() - t) * 1e3)
        ym = np.maximum(person, held)
        gate = SG.dilate(person, 15)
        yr = np.maximum(hyst((a.astype(np.uint16) * gate // 255).astype(np.uint8)), held)
        W["yolo"].add(fi, ym), W["rvm"].add(fi, a), W["yrvm"].add(fi, yr)
        if fi % STEP == 0 and uv is not None:
            t = time.perf_counter()
            W["ref"].add(fi, ref(fr, uv[:33]))
            ms["ref"].append((time.perf_counter() - t) * 1e3)
    for k, w in W.items():
        w.close()
    np.savez(os.path.join(d, "seg_ms.npz"), **{k: np.array(v, np.float32) for k, v in ms.items()})
    print(clip, "seg", len(ms["yolo"]), "frames; ms median yolo %.1f rvm %.1f ref %.1f (unoptimised, offline)" % (
        np.median(ms["yolo"]), np.median(ms["rvm"]), np.median(ms["ref"]) if ms["ref"] else -1), flush=True)


MASK_NAMES = ("mp", "yolo", "yrvm", "yrvm_caps", "fast")
LAGS = (0, 1, 2, 3)
DILS = (0, 5, 10, 15)
WINDOWS = {"eli_phone_test": {"reentry_14_18s": (420, 540), "arm_at_lens_20.5_23.5s": (615, 705)}}


def run_metrics(clip):
    import cv2
    from mocap.mask import seg as SG
    from mocap.mask.store import MaskReader
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    rel, uvs, cam_t, vis = L["rel"], L["uv"], L["cam_t"], L["vis"]
    W, H, f = int(L["W"]), int(L["H"]), float(L["f_px"])
    d = os.path.join(MASKS, clip)
    rd = {k: MaskReader(os.path.join(d, k + ".npz")) for k in ("mp", "yolo", "yrvm", "rvm", "ref", "fast")}
    cache = {}

    def mask(name, t):
        """binary mask (bool) of candidate `name` computed at frame t."""
        key = (name, t)
        if key not in cache:
            if name == "yrvm_caps":
                m = mask("yrvm", t) | (SG.capsule_body(rel[t], cam_t[t], f, W, H) > 0) if vis[t] else mask("yrvm", t)
            else:
                m = rd[name].get(t) > 127
            cache[key] = m
        return cache[key]

    rows = []
    n = len(rel)
    for t in rd["ref"].frames:
        t = int(t)
        if t < max(LAGS) + 1 or t >= n:
            continue
        R = rd["ref"].get(t) > 127
        area = int(R.sum())
        png = os.path.join(CHIBI, clip, "f_%04d.png" % (t + 1))
        if area < 500 or not os.path.exists(png):
            continue
        av = {"chibi": cv2.imread(png, cv2.IMREAD_UNCHANGED)[..., 3] > 127,
              "full": SG.capsule_body(rel[t], cam_t[t], f, W, H) > 0}
        row = {"t": t, "area": area, "area_frac": area / (W * H)}
        for an, A in av.items():
            row["leakA_" + an] = float((R & ~A).sum() / area)
        leakB = np.zeros((len(MASK_NAMES), len(LAGS), len(DILS), 2, 2), np.float32)
        over = np.zeros((len(MASK_NAMES), len(LAGS), len(DILS), 2), np.float32)
        for mi, mn in enumerate(MASK_NAMES):
            for li, lag in enumerate(LAGS):
                M = mask(mn, t - lag).astype(np.uint8) * 255
                sweep = SG.bone_sweep(uvs[t - lag], uvs[t - lag - 1], lag, W, H) if lag else None
                for di, dl in enumerate(DILS):
                    E0 = SG.dilate(M, dl) > 0
                    for mo in (0, 1):
                        E = E0 | (sweep > 0) if (mo and sweep is not None) else E0
                        over[mi, li, di, mo] = (E & ~R).sum() / area
                        for ai, an in enumerate(("chibi", "full")):
                            leakB[mi, li, di, mo, ai] = (R & ~(E | av[an])).sum() / area
        row["leakB"], row["over"] = leakB, over
        # edge error in a 10 px band around the reference edge, lag 0 (soft alpha where the mask has one)
        Ru = R.astype(np.uint8)
        band = (SG.dilate(Ru, 10) > 0) & ~(cv2.erode(Ru, SG.disk(10)) > 0)
        soft = {"mp": rd["mp"].get(t) / 255.0, "yolo": mask("yolo", t).astype(float),
                "yrvm": np.where(mask("yrvm", t), np.maximum(rd["rvm"].get(t) / 255.0, 0.5), 0.0),
                "yrvm_caps": mask("yrvm_caps", t).astype(float), "fast": mask("fast", t).astype(float)}
        row["edge"] = np.array([np.abs(soft[k][band] - R[band]).mean() for k in MASK_NAMES], np.float32)
        # flicker: consecutive-mask XOR on still frames (body keypoints move < 2 px)
        still = bool(vis[t] and vis[t - 1] and np.median(np.linalg.norm(uvs[t, :33] - uvs[t - 1, :33], axis=-1)) < 2.0)
        row["still"] = still
        row["flicker"] = np.array([(mask(k, t) ^ mask(k, t - 1)).sum() / area for k in MASK_NAMES], np.float32)
        rows.append(row)
        for k in [k for k in cache if k[1] < t - max(LAGS) - 2]:
            del cache[k]
    out = {"t": np.array([r["t"] for r in rows]), "area": np.array([r["area"] for r in rows]),
           "area_frac": np.array([r["area_frac"] for r in rows]),
           "leakA_chibi": np.array([r["leakA_chibi"] for r in rows]), "leakA_full": np.array([r["leakA_full"] for r in rows]),
           "leakB": np.stack([r["leakB"] for r in rows]) if rows else np.zeros((0,)),
           "over": np.stack([r["over"] for r in rows]) if rows else np.zeros((0,)),
           "edge": np.stack([r["edge"] for r in rows]) if rows else np.zeros((0,)),
           "flicker": np.stack([r["flicker"] for r in rows]) if rows else np.zeros((0,)),
           "still": np.array([r["still"] for r in rows])}
    np.savez(os.path.join(d, "metrics.npz"), **out)
    if rows:
        lb = out["leakB"][:, MASK_NAMES.index("yrvm"), 2, 3, 0, 0]
        print(clip, "metrics", len(rows), "frames; leak A chibi median %.3f, B yrvm lag2 dil15 chibi median %.4f" % (
            np.median(out["leakA_chibi"]), np.median(lb)), flush=True)


VIDEO_CLIPS = ("eli_phone_test", "aist_WA_adv", "phone")


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-6 else 10 * np.log10(255.0 ** 2 / mse)


def run_fill(clip):
    import cv2
    from mocap.mask import seg as SG
    from mocap.mask.plate import MiGAN, Plate
    from mocap.mask.store import MaskReader
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    W, H = int(L["W"]), int(L["H"])
    d = os.path.join(MASKS, clip)
    rd = {k: MaskReader(os.path.join(d, k + ".npz")) for k in ("yrvm", "yolo", "ref")}
    plate, mig = Plate(H, W), MiGAN()
    stats, syn, ms = [], [], {"plate": [], "migan": []}
    vid = None
    if clip in VIDEO_CLIPS:
        vd = os.path.join(M1, "video", clip)
        os.makedirs(vd, exist_ok=True)
    for fi, fr in frames(clip):
        E = SG.dilate(np.maximum(rd["yrvm"].get(fi), rd["yolo"].get(fi)), 15) > 0
        t = time.perf_counter()
        plate.update(fr, E)
        ms["plate"].append((time.perf_counter() - t) * 1e3)
        png = os.path.join(CHIBI, clip, "f_%04d.png" % (fi + 1))
        if fi % STEP or fi not in rd["ref"] or not os.path.exists(png):
            continue
        rgba = cv2.imread(png, cv2.IMREAD_UNCHANGED)
        av = rgba[..., 3] > 127
        hole = (SG.dilate(rd["yrvm"].get(fi), 10) > 0) & ~av
        t = time.perf_counter()
        filled, st = plate.fill(fr, hole, inpaint=mig)
        st["ms"] = (time.perf_counter() - t) * 1e3
        st["t"] = fi
        stats.append(st)
        # synthetic: a person-shaped hole cut into real background (the reference mask, shifted sideways)
        R = rd["ref"].get(fi) > 127
        busy = SG.dilate(((R | E).astype(np.uint8)) * 255, 20) > 0
        for sh in (W // 3, -W // 3):
            S = np.roll(R, sh, axis=1) & ~busy
            if sh > 0:
                S[:, :sh] = False
            else:
                S[:, sh:] = False
            if S.sum() > 2000 and fi > 60:
                ok = S & plate.known
                rec = {"t": fi, "px": int(S.sum()), "plate_known": float(ok.sum() / S.sum())}
                if ok.sum() > 1000:
                    rec["psnr_plate"] = psnr(np.clip(plate.plate[ok], 0, 255), fr[ok])
                if len(syn) % 5 == 0:
                    t = time.perf_counter()
                    inp = mig(np.where(S[..., None], 0, fr).astype(np.uint8), S)
                    ms["migan"].append((time.perf_counter() - t) * 1e3)
                    rec["psnr_migan"] = psnr(inp[S], fr[S])
                syn.append(rec)
                break
        if clip in VIDEO_CLIPS:
            lit = os.path.join(M1, "chibi_lit", clip, "f_%04d.png" % (fi + 1))
            if os.path.exists(lit):
                rgba = cv2.imread(lit, cv2.IMREAD_UNCHANGED)
            al = rgba[..., 3:4].astype(np.float32) / 255.0
            col = rgba[..., 2::-1].astype(np.float32)                # BGRA -> RGB
            A = (fr * (1 - al) + col * al).astype(np.uint8)
            B = (filled * (1 - al) + col * al).astype(np.uint8)
            cv2.imwrite(os.path.join(vd, "%05d.jpg" % fi), np.hstack([A, B])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump({"fill": stats, "synthetic": syn, "ms": {k: [float(np.median(v)), float(np.percentile(v, 95))] if v else None
                                                        for k, v in ms.items()}},
              open(os.path.join(d, "fill.json"), "w"))
    fp = np.array([s["from_plate"] for s in stats if s["hole_px"]])
    pp = [r["psnr_plate"] for r in syn if "psnr_plate" in r]
    pm = [r["psnr_migan"] for r in syn if "psnr_migan" in r]
    print(clip, "fill", len(stats), "frames; hole from plate median %.3f; synthetic PSNR plate %.1f migan %.1f dB" % (
        np.median(fp) if len(fp) else -1, np.median(pp) if pp else -1, np.median(pm) if pm else -1), flush=True)


M1B = os.environ.get("M1B_DIR", os.path.join(REPO, "out", "mask", "m1b"))


def run_fill2(clip, lag=0, mask="yrvm", video=True):
    """Erase v2 + the M1b overlay (camera-space chibi): leak vs the reference, fill error on clean background
    (raw plate vs gain-matched), untracked frames, and A|B frames for the side-by-side."""
    import cv2
    from mocap.mask import seg as SG
    from mocap.mask.plate import Eraser, MiGAN
    from mocap.mask.store import MaskReader
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    W, H = int(L["W"]), int(L["H"])
    oj = json.load(open(os.path.join(M1B, "place", clip + ".overlay.json")))
    show = np.array(oj["show"])
    d = os.path.join(MASKS, clip)
    rd = {k: MaskReader(os.path.join(d, k + ".npz")) for k in (mask, "yall", "ref")}
    er, mig = Eraser(H, W), MiGAN()
    cdir = os.path.join(M1B, "chibi", clip)
    vd = os.path.join(M1B, "video", clip)
    if video:
        os.makedirs(vd, exist_ok=True)
    rows, ms = [], []
    for fi, fr in frames(clip):
        src = max(0, fi - lag)
        if show[src] or rd[mask].get(src).any():
            pm = rd[mask].get(src) > 127
        else:
            pm = rd["yall"].get(src) > 127                   # nobody tracked: erase every person in view
        pm = SG.dilate(pm.astype(np.uint8) * 255, 10) > 0
        png = os.path.join(cdir, "f_%04d.png" % (fi + 1))
        rgba = cv2.imread(png, cv2.IMREAD_UNCHANGED) if (os.path.exists(png) and os.environ.get("NO_AVATAR") != "1") else None
        if rgba is not None and not show[fi]:
            rgba[..., 3] = 0                                 # hidden: not tracked, or a collapsed body
        av = (rgba[..., 3] > 250) if rgba is not None else None
        t = time.perf_counter()
        out, erase, st = er.step(fr, pm, av, inpaint=mig)
        ms.append((time.perf_counter() - t) * 1e3)
        if fi in rd["ref"]:
            R = rd["ref"].get(fi) > 127
            if R.sum() >= 500:
                cov = erase | (av if av is not None else False)
                clean = er.last_clean
                rows.append({"t": fi, "leak": float((R & ~cov).sum() / R.sum()),
                             "fill_err_gain": float(np.mean(np.abs(er.last_bg[clean] - fr[clean]))) if clean.sum() > 1000 else None,
                             "fill_err_raw": float(np.mean(np.abs(er.p.plate[clean] - fr[clean]))) if clean.sum() > 1000 else None,
                             "residue": st["residue_added_px"] / max(int(R.sum()), 1)})
        if video and rgba is not None:
            al = rgba[..., 3:4].astype(np.float32) / 255.0
            col = rgba[..., 2::-1].astype(np.float32)
            A = (fr * (1 - al) + col * al).astype(np.uint8)
            B = (out * (1 - al) + col * al).astype(np.uint8)
            cv2.imwrite(os.path.join(vd, "%05d.jpg" % fi), np.hstack([A, B])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    lk = np.array([r["leak"] for r in rows])
    fe = np.array([[r["fill_err_raw"], r["fill_err_gain"]] for r in rows if r["fill_err_gain"] is not None])
    res = {"clip": clip, "lag": lag, "mask": mask, "frames": len(rows),
           "leak_share_under_1pct": round(float(np.mean(lk < 0.01)), 3), "leak_median_pct": round(100 * float(np.median(lk)), 2),
           "leak_p90_pct": round(100 * float(np.percentile(lk, 90)), 2),
           "bg_err_raw_vs_gain": [round(float(np.median(fe[:, 0])), 2), round(float(np.median(fe[:, 1])), 2)] if len(fe) else None,
           "ms_p50_p95_offline_cpu": [round(float(np.median(ms)), 1), round(float(np.percentile(ms, 95)), 1)]}
    os.makedirs(os.path.join(M1B, "erase"), exist_ok=True)
    json.dump({"summary": res, "rows": rows}, open(os.path.join(M1B, "erase", f"{clip}_lag{lag}_{mask}{'_noav' if os.environ.get('NO_AVATAR') == '1' else ''}.json"), "w"))
    print(json.dumps(res), flush=True)


def run_yall(clip):
    """Every person YOLO sees (no matching): what to erase while nobody is tracked (M1b)."""
    from ultralytics import YOLO
    from mocap.mask import seg as SG
    from mocap.mask.store import MaskWriter
    y = YOLO(os.path.join(SG.MODELS, "yolo11s-seg.pt"))
    w = MaskWriter(os.path.join(MASKS, clip, "yall.npz"))
    for fi, fr in frames(clip):
        r = y(np.ascontiguousarray(fr[..., ::-1]), classes=[0], conf=0.3, retina_masks=True, half=True, verbose=False)[0]
        m = (r.masks.data.cpu().numpy() > 0.5).any(0) if r.masks is not None else np.zeros(fr.shape[:2], bool)
        w.add(fi, m.astype(np.uint8) * 255)
    w.close()
    print(clip, "yall done", flush=True)


def run_refix(clip):
    """Validate the reference on every scored frame (>= 60% of in-frame body keypoints inside); re-prompt SAM with
    keypoints where it fails; a frame that still fails gets an empty reference (dropped from the metrics)."""
    from mocap.mask import seg as SG
    from mocap.mask.store import MaskReader, MaskWriter
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    uvs = L["uv"]
    p = os.path.join(MASKS, clip, "ref.npz")
    rd = MaskReader(p)
    sam, w = None, MaskWriter(p + ".tmp.npz")
    n_bad = n_fixed = n_drop = 0
    for fi, fr in frames(clip):
        if fi not in rd:
            continue
        m = rd.get(fi)
        if not SG.ref_valid(m, uvs[fi]):
            n_bad += 1
            sam = sam or SG.SamRef()
            m = sam(fr, uvs[fi][:33], points=True)
            if SG.ref_valid(m, uvs[fi]):
                n_fixed += 1
            else:
                n_drop += 1
                m = np.zeros_like(m)
        w.add(fi, m)
    w.close(refix=np.array([n_bad, n_fixed, n_drop]))
    os.replace(p + ".tmp.npz", p)
    print(clip, "refix: %d invalid, %d re-prompted ok, %d dropped of %d" % (n_bad, n_fixed, n_drop, len(rd.frames)), flush=True)


def run_fastseg(clip):
    """The live GPU form's mask (seg.FastMask, undilated) on every frame, for the same leak sweeps."""
    from mocap.mask import seg as SG
    from mocap.mask.store import MaskWriter
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    uvs, vis = L["uv"], L["vis"]
    fm = SG.FastMask(dil=0)
    w = MaskWriter(os.path.join(MASKS, clip, "fast.npz"))
    for fi, fr in frames(clip):
        e = fm.step(fr, uvs[fi] if vis[fi] else None)
        w.add(fi, e.byte().mul(255).cpu().numpy())
    w.close()
    print(clip, "fastseg done", flush=True)


def run_time(clip="eli_phone_test", secs=60.0, name="alone"):
    """Per-part GPU time of the mask + fill path on the 2070, frame by frame on a clip (looped for `secs`):
    YOLO11s-seg TensorRT FP16 (+ person match), RVM FP16, combine (hysteresis, held objects), GPU plate + fill +
    composite. Run once alone and once beside a lean-path replay (tools/speed_replay.py on a spare port)."""
    import torch
    from mocap.mask import seg as SG
    from mocap.mask.plate import TorchPlate
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    uvs, vis = L["uv"], L["vis"]
    W, H = int(L["W"]), int(L["H"])
    fr_all = [fr for _, fr in frames(clip)]
    yolo = SG.YoloPerson(weights=os.path.join(SG.MODELS, "yolo11s-seg.engine"))
    yolo.m.overrides["imgsz"] = (384, 640)
    rvm, hyst, plate = SG.RVM(), SG.Hysteresis(), TorchPlate(H, W)
    avatar = torch.zeros((H, W, 4), dtype=torch.uint8, device="cuda")
    ms = {k: [] for k in ("yolo", "rvm", "combine", "plate", "total")}
    t_end, i = time.time() + secs, 0
    sync = torch.cuda.synchronize
    while time.time() < t_end:
        fi = i % len(fr_all)
        fr, uv = fr_all[fi], (uvs[fi] if vis[fi] else None)
        sync(); t0 = time.perf_counter()
        person, held = yolo(fr, uv)
        sync(); t1 = time.perf_counter()
        a = rvm.step(fr)
        sync(); t2 = time.perf_counter()
        yr = np.maximum(hyst((a.astype(np.uint16) * SG.dilate(person, 15) // 255).astype(np.uint8)), held)
        E = SG.dilate(yr, 10)
        t3 = time.perf_counter()
        g = torch.from_numpy(fr).cuda()
        e = torch.from_numpy(E > 0).cuda()
        out = plate.step(g, e, e, avatar)
        out.cpu()
        sync(); t4 = time.perf_counter()
        for k, v in zip(("yolo", "rvm", "combine", "plate", "total"), (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
            ms[k].append(v * 1e3)
        i += 1
    res = {k: {"p50": round(float(np.median(v[30:])), 2), "p95": round(float(np.percentile(v[30:], 95)), 2)}
           for k, v in ms.items()}
    res["frames"] = i
    os.makedirs(os.path.join(M1, "timing"), exist_ok=True)
    json.dump(res, open(os.path.join(M1, "timing", name + ".json"), "w"), indent=1)
    print(name, json.dumps(res), flush=True)


def run_time_fast(clip="eli_phone_test", secs=60.0, name="fast_alone", rvm_ratio=0.4, rvm_every=1):
    """The GPU-side form (seg.FastMask + TorchPlate): mask + fill + composite per frame, p50/p95."""
    import torch
    from mocap.mask import seg as SG
    from mocap.mask.plate import TorchPlate
    L = np.load(os.path.join(LEAN, clip + ".npz"))
    uvs, vis = L["uv"], L["vis"]
    W, H = int(L["W"]), int(L["H"])
    fr_all = [fr for _, fr in frames(clip)]
    fm, plate = SG.FastMask(rvm_ratio=rvm_ratio, rvm_every=rvm_every), TorchPlate(H, W)
    avatar = torch.zeros((H, W, 4), dtype=torch.uint8, device="cuda")
    ms = {"mask": [], "plate": [], "total": []}
    t_end, i = time.time() + secs, 0
    while time.time() < t_end:
        fi = i % len(fr_all)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        e = fm.step(fr_all[fi], uvs[fi] if vis[fi] else None)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        out = plate.step(torch.from_numpy(fr_all[fi]).cuda(), e, e, avatar)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        for k, v in zip(("mask", "plate", "total"), (t1 - t0, t2 - t1, t2 - t0)):
            ms[k].append(v * 1e3)
        i += 1
    res = {k: {"p50": round(float(np.median(v[30:])), 2), "p95": round(float(np.percentile(v[30:], 95)), 2)}
           for k, v in ms.items()}
    res.update(frames=i, rvm_ratio=rvm_ratio, rvm_every=rvm_every)
    os.makedirs(os.path.join(M1, "timing"), exist_ok=True)
    json.dump(res, open(os.path.join(M1, "timing", name + ".json"), "w"), indent=1)
    print(name, json.dumps(res), flush=True)


def run_report():
    """Aggregate per-frame metrics -> out/mask/m1/report.json (the numbers in reviews/mask/m1_erase_vs_costume.md)."""
    rows = {}
    for c in clips():
        p = os.path.join(MASKS, c, "metrics.npz")
        if os.path.exists(p):
            z = dict(np.load(p))
            if len(z["t"]):
                rows[c] = z
    groups = {"30 clips": [c for c in rows if c != "eli_phone_test"], "Eli's phone clip": ["eli_phone_test"]}

    def cat(cs, k, sel=None):
        out = []
        for c in cs:
            v = rows[c][k]
            if sel is not None:
                v = v[sel(c)]
            out.append(v)
        return np.concatenate(out) if out else np.zeros(0)

    def summ(x):
        x = np.asarray(x, float)
        return {"median_pct": round(100 * float(np.median(x)), 2), "p90_pct": round(100 * float(np.percentile(x, 90)), 2),
                "share_under_1pct": round(float(np.mean(x < 0.01)), 3), "frames": int(len(x))}

    rep = {}
    sels = {"all": None}
    win = WINDOWS["eli_phone_test"]
    for wn, (a0, a1) in win.items():
        sels[wn] = (lambda a0, a1: (lambda c: (rows[c]["t"] >= a0) & (rows[c]["t"] < a1)))(a0, a1)
    for g, cs in groups.items():
        cs = [c for c in cs if c in rows]
        if not cs:
            continue
        for sn, sel in sels.items():
            if sn != "all" and g != "Eli's phone clip":
                continue
            key = g if sn == "all" else f"{g}: {sn}"
            leakB = cat(cs, "leakB", sel)
            if not len(leakB):
                continue
            r = {"costume_A": {an: summ(cat(cs, "leakA_" + an, sel)) for an in ("chibi", "full")}, "erase_B": {}}
            for mi, mn in enumerate(MASK_NAMES):
                for li, lag in enumerate(LAGS):
                    for di, dl in enumerate(DILS):
                        for mo in (0, 1):
                            if mo and lag == 0:
                                continue
                            for ai, an in enumerate(("chibi", "full")):
                                r["erase_B"][f"{mn}|lag{lag}|dil{dl}|{'motion' if mo else 'plain'}|{an}"] = summ(leakB[:, mi, li, di, mo, ai])
            over = cat(cs, "over", sel)
            r["over_erase_median_pct"] = {f"{mn}|lag{lag}|dil{dl}|{'motion' if mo else 'plain'}":
                                          round(100 * float(np.median(over[:, mi, li, di, mo])), 1)
                                          for mi, mn in enumerate(MASK_NAMES) for li, lag in enumerate(LAGS)
                                          for di, dl in enumerate(DILS) for mo in (0, 1) if not (mo and lag == 0)}
            edge = cat(cs, "edge", sel)
            r["edge_err"] = {mn: round(float(np.nanmean(edge[:, mi])), 3) for mi, mn in enumerate(MASK_NAMES)}
            still = cat(cs, "still", sel).astype(bool)
            fl = cat(cs, "flicker", sel)
            r["flicker_still_median_pct"] = {mn: round(100 * float(np.median(fl[still, mi])), 2) if still.any() else None
                                             for mi, mn in enumerate(MASK_NAMES)}
            r["still_frames"] = int(still.sum())
            rep[key] = r
    # pass bar: leak < 1% on >= 90% of frames at lag 2 (67 ms), dilation <= 15 px; best config per mask
    for key, r in rep.items():
        best = {}
        for mn in MASK_NAMES:
            for an in ("chibi", "full"):
                cands = [(v["share_under_1pct"], k) for k, v in r["erase_B"].items()
                         if k.startswith(mn + "|lag2|") and k.endswith("|" + an)]
                sh, k = max(cands)
                best[f"{mn}|{an}"] = {"config": k, "share_under_1pct": sh, "passes": sh >= 0.9}
        r["pass_bar_lag2"] = best
    fill = {}
    for c in clips():
        p = os.path.join(MASKS, c, "fill.json")
        if os.path.exists(p):
            fill[c] = json.load(open(p))
    fp = [s["from_plate"] for c, d in fill.items() for s in d["fill"] if s["hole_px"]]
    pp = [r["psnr_plate"] for c, d in fill.items() for r in d["synthetic"] if "psnr_plate" in r]
    pm = [r["psnr_migan"] for c, d in fill.items() for r in d["synthetic"] if "psnr_migan" in r]
    mg = [d["ms"]["migan"][0] for d in fill.values() if d["ms"].get("migan")]
    rep["fill"] = {"hole_from_plate_median": round(float(np.median(fp)), 3) if fp else None,
                   "hole_from_plate_mean": round(float(np.mean(fp)), 3) if fp else None,
                   "synthetic_psnr_plate_median": round(float(np.median(pp)), 1) if pp else None,
                   "synthetic_psnr_migan_median": round(float(np.median(pm)), 1) if pm else None,
                   "migan_ms_median": round(float(np.median(mg)), 1) if mg else None, "clips": len(fill)}
    if "eli_phone_test" in fill:
        e = [s["from_plate"] for s in fill["eli_phone_test"]["fill"] if s["hole_px"]]
        rep["fill"]["eli_hole_from_plate_median"] = round(float(np.median(e)), 3) if e else None
    json.dump(rep, open(os.path.join(M1, "report.json"), "w"), indent=1)
    for key, r in rep.items():
        if key == "fill":
            continue
        print("==", key, "frames", r["costume_A"]["chibi"]["frames"])
        print("  costume A leak:", {an: (v["median_pct"], v["share_under_1pct"]) for an, v in r["costume_A"].items()})
        for k, v in r["pass_bar_lag2"].items():
            print("  erase best @lag2", k, v["config"], v["share_under_1pct"], "PASS" if v["passes"] else "fail")
    print("fill", rep["fill"])


if __name__ == "__main__":
    if sys.argv[1] == "report":
        run_report()
        raise SystemExit
    if sys.argv[1] == "time_fast":
        a = sys.argv[2:]
        run_time_fast(a[0] if a else "eli_phone_test", float(a[1]) if len(a) > 1 else 60.0, a[2] if len(a) > 2 else "fast_alone",
                      float(a[3]) if len(a) > 3 else 0.4, int(a[4]) if len(a) > 4 else 1)
        raise SystemExit
    if sys.argv[1] == "time":
        run_time(*(sys.argv[2:3] or ["eli_phone_test"]), secs=float(sys.argv[3]) if len(sys.argv) > 3 else 60.0,
                 name=sys.argv[4] if len(sys.argv) > 4 else "alone")
        raise SystemExit
    cmd, rest = sys.argv[1], sys.argv[2:]
    todo = rest or clips()
    for c in todo:
        os.makedirs(os.path.join(MASKS, c), exist_ok=True)
        if cmd == "mp":
            if not os.path.exists(os.path.join(MASKS, c, "mp.npz")):
                run_mp(c)
        elif cmd == "seg":
            if not os.path.exists(os.path.join(MASKS, c, "seg_ms.npz")):
                run_seg(c)
        elif cmd == "metrics":
            run_metrics(c)
        elif cmd == "fill2":
            run_fill2(c, lag=int(os.environ.get("LAG", "0")), mask=os.environ.get("MASK", "yrvm"),
                      video=os.environ.get("VIDEO", "1") == "1")
        elif cmd == "yall":
            if not os.path.exists(os.path.join(MASKS, c, "yall.npz")):
                run_yall(c)
        elif cmd == "refix":
            run_refix(c)
        elif cmd == "fastseg":
            if not os.path.exists(os.path.join(MASKS, c, "fast.npz")):
                run_fastseg(c)
        elif cmd == "fill":
            run_fill(c)
        else:
            raise SystemExit("unknown pass " + cmd)
