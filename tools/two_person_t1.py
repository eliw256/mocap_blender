"""T1: what breaks with two people (reviews/mask/t1_plan.md). Measures only; fixes nothing.

  .venv/bin/python     tools/two_person_t1.py events        BEDLAM overlap events (definition fixed in the plan)
  .venv/bin/python     tools/two_person_t1.py mp            today's detector on every frame (MediaPipe, num_poses=1)
  .venv-trt/bin/python tools/two_person_t1.py run ARM       ARM: A | A_trueid | A_truepose | A_grey | B
  .venv-trt/bin/python tools/two_person_t1.py score         failure counts, first-break clock, depth order
Everything is written under out/two_person/ (never committed: BEDLAM is research-only, no redistribution)."""
import collections
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "/home/eli/Documents/mocap_blender"
SCENE = os.path.join(REPO, "out", "bedlam", "scenes", "20221022_3_250_batch01handhair_static_bigOffice")
DATA = os.environ.get("T1_DATA", "bedlam")              # bedlam | h4d (Harmony4D ballroom, research only)
OUT = os.path.join(REPO, "out", "two_person", DATA)
H4D = os.path.join(REPO, "out", "datasets", "harmony4d", "08_ballroom2")
H4D_SEQS, H4D_CAMS = ("007", "008", "009", "010"), ("cam01", "cam06", "cam11", "cam16")
# Harmony4D 2D labels: SMPL 45-joint layout -> the student's 33 body joints (MediaPipe order)
SMPL45_TO_MP = [24, 26, 26, 26, 25, 25, 25, 28, 27, 24, 24, 16, 17, 18, 19, 20, 21, 39, 44, 36, 41, 35, 40,
                1, 2, 4, 5, 7, 8, 31, 34, 29, 32]
# Harmony4D 3D labels: COCO-17 -> MediaPipe 33 (joints COCO lacks take the nearest one: mouth <- nose, fingers <-
# wrist, heel / toes <- ankle)
COCO_TO_MP = [0, 1, 1, 1, 2, 2, 2, 3, 4, 0, 0, 5, 6, 7, 8, 9, 10, 9, 10, 9, 10, 9, 10, 11, 12, 13, 14, 15, 16,
              15, 16, 15, 16]
W, H, FPS = 1280, 720, 30.0
MIN_JOINTS, OV_FRAC, OV_RUN, WIN = 6, 0.10, 5, 15


def h4d_prep():
    """Harmony4D ballroom -> one label file per (sequence, camera): true 2D (33 body joints, at 1280 px), camera-space
    3D (camera pose solved by PnP from the labels' own 3D/2D, fisheye model from COLMAP), a pinhole K for placement."""
    import cv2
    d_out = os.path.join(OUT, "labels")
    os.makedirs(d_out, exist_ok=True)
    pairs = [(0, 24), (1, 26), (2, 25), (3, 28), (4, 27), (5, 16), (6, 17), (7, 18), (8, 19), (9, 20), (10, 21),
             (13, 4), (14, 5), (15, 7), (16, 8)]
    for sq in H4D_SEQS:
        D = os.path.join(H4D, f"{sq}_ballroom2")
        cams = {}
        for l in open(os.path.join(D, "colmap", "workplace", "cameras.txt")):
            if not l.startswith("#"):
                t = l.split()
                cams[int(t[0])] = (int(t[2]), np.array(t[4:], float))
        cid = {}
        for l in open(os.path.join(D, "colmap", "workplace", "images.txt")):
            t = l.split()
            if len(t) == 10 and "/" in t[9]:
                cid.setdefault(t[9].split("/")[0], int(t[8]))
        for cam in H4D_CAMS:
            Wc, p = cams[cid[cam]]
            K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
            Dd = p[4:8]
            names = sorted(os.listdir(os.path.join(D, "processed_data", "poses2d", cam)))
            imgs = set(os.listdir(os.path.join(D, "exo", cam, "images")))
            names = [k for k in names if k.replace(".npy", ".jpg") in imgs
                     and os.path.exists(os.path.join(D, "processed_data", "poses3d", k))]
            P2 = {w: [] for w in ("aria01", "aria02")}
            P3 = {w: [] for w in ("aria01", "aria02")}
            X, U = [], []
            for i, k in enumerate(names):
                a2 = np.load(os.path.join(D, "processed_data", "poses2d", cam, k), allow_pickle=True).item()
                a3 = np.load(os.path.join(D, "processed_data", "poses3d", k), allow_pickle=True).item()
                for w in P2:
                    P2[w].append(a2[w] if w in a2 else np.full((45, 2), np.nan))
                    P3[w].append(a3[w][:, :3] if w in a3 else np.full((17, 3), np.nan))
                    if i % 10 == 0 and w in a2 and w in a3:
                        for a_, b_ in pairs:
                            X.append(a3[w][a_, :3]); U.append(a2[w][b_])
            X, U = np.array(X), np.array(U)
            un = cv2.fisheye.undistortPoints(U[None].astype(np.float64), K, Dd)[0]
            _, rv, tv, inl = cv2.solvePnPRansac(X, un, np.eye(3), None, reprojectionError=0.01, iterationsCount=2000)
            R = cv2.Rodrigues(rv)[0]
            sc = 1280.0 / Wc
            out = {"names": np.array(names), "K": np.array([[K[0, 0] * sc, 0, 640], [0, K[1, 1] * sc, 360], [0, 0, 1]])}
            for bi, w in enumerate(("aria01", "aria02")):
                k2 = np.full((len(names), 75, 2), np.nan, np.float32)
                k2[:, :33] = np.array(P2[w])[:, SMPL45_TO_MP] * sc
                k3w = np.array(P3[w])
                k3c = np.einsum("ij,nkj->nki", R, k3w) + tv.ravel()
                k3 = np.full((len(names), 75, 3), np.nan, np.float32)
                k3[:, :33] = k3c[:, COCO_TO_MP]
                k3[:, 33:54] = k3[:, 15:16]                    # hands <- wrists (truth arm only needs 33)
                k3[:, 54:75] = k3[:, 16:17]
                k3[:, :, 1] *= 1.0                              # camera axes: x right, y down, z away (OpenCV)
                out[f"kp2d_{bi}"], out[f"kp3d_{bi}"] = k2, k3
            name = f"s{sq}_{cam}"
            np.savez(os.path.join(d_out, name + ".npz"), **out)
            print(name, len(names), "frames, PnP inliers", len(inl), "/", len(X), flush=True)


# T4 settings frozen from the BEDLAM tuning half (out/two_person/bedlam/t4_tune.json); never changed after
T4_PARAMS = {"K": 10, "margin": 0.05, "ret": 0.25, "too_close": 0.1, "learn_after": 15}


def split_filter(names):
    """T4_SPLIT=tune|test: keep only that half of BEDLAM (reviews/mask/t4_split.json)."""
    half = os.environ.get("T4_SPLIT")
    if DATA != "bedlam" or not half:
        return names
    sp = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reviews", "mask", "t4_split.json")))
    keep = set(sp[half])
    return [n for n in names if (n if isinstance(n, str) else n[1] if isinstance(n, tuple) else n) in keep]


def labels():
    z = np.load(os.path.join(SCENE, "labels.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


def gt_box(p):
    """Body box (x0, y0, x1, y1) from in-image true body joints, or None (fewer than MIN_JOINTS)."""
    p = np.asarray(p)[:33]
    ok = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
    if ok.sum() < MIN_JOINTS:
        return None
    q = p[ok]
    return np.r_[q.min(0), q.max(0)]


def per_seq_h4d():
    out = {}
    d = os.path.join(OUT, "labels")
    for i, f in enumerate(sorted(os.listdir(d))):
        z = np.load(os.path.join(d, f))
        out[i] = {"name": f[:-4], "frames": len(z["names"]), "kp2d": {0: z["kp2d_0"], 1: z["kp2d_1"]},
                  "kp3d": {0: z["kp3d_0"], 1: z["kp3d_1"]}, "K": z["K"], "files": z["names"]}
    return out


def all_seqs():
    return per_seq_h4d() if DATA in ("h4d", "pasted") else per_seq(labels())


def per_seq(z):
    """{seq: {"names": name, "frames": n, "kp2d": {body: (n,75,2) nan-filled}, "kp3d": ..., "K": (3,3)}}"""
    out = {}
    for s in np.unique(z["seq"]):
        m = z["seq"] == s
        n = int(z["frame"][m].max()) + 1
        d = {"name": str(z["seq_names"][s]), "frames": n, "kp2d": {}, "kp3d": {}, "K": z["K"][m][0]}
        for b in np.unique(z["body"][m]):
            mb = m & (z["body"] == b)
            k2 = np.full((n, 75, 2), np.nan, np.float32)
            k3 = np.full((n, 75, 3), np.nan, np.float32)
            k2[z["frame"][mb]] = z["kp2d"][mb]
            k3[z["frame"][mb]] = z["kp3d"][mb]
            d["kp2d"][int(b)], d["kp3d"][int(b)] = k2, k3
        out[int(s)] = d
    return out


def overlap(A, B):
    if A is None or B is None:
        return False
    iw = max(0, min(A[2], B[2]) - max(A[0], B[0]))
    ih = max(0, min(A[3], B[3]) - max(A[1], B[1]))
    sm = min((A[2] - A[0]) * (A[3] - A[1]), (B[2] - B[0]) * (B[3] - B[1]))
    return sm > 0 and iw * ih >= OV_FRAC * sm


def events():
    S = all_seqs()
    ev = []
    for s, d in S.items():
        bodies = sorted(d["kp2d"])
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                a, b = bodies[i], bodies[j]
                ov = np.array([overlap(gt_box(d["kp2d"][a][f]), gt_box(d["kp2d"][b][f])) for f in range(d["frames"])])
                f = 0
                while f < len(ov):
                    if ov[f]:
                        e = f
                        while e + 1 < len(ov) and ov[e + 1]:
                            e += 1
                        if e - f + 1 >= OV_RUN:
                            ev.append({"seq": s, "name": d["name"], "a": a, "b": b, "start": f, "end": e, "frames": d["frames"]})
                        f = e + 1
                    else:
                        f += 1
    os.makedirs(OUT, exist_ok=True)
    json.dump(ev, open(os.path.join(OUT, "events.json"), "w"), indent=0)
    print(f"{len(ev)} overlap events in {len(set(e['seq'] for e in ev))} sequences", flush=True)


def frames(name):
    import cv2
    if DATA == "pasted":
        d = os.path.join(OUT, "frames", name)
        for k in sorted(os.listdir(d)):
            yield cv2.imread(os.path.join(d, k))[..., ::-1].copy()
        return
    if DATA == "h4d":
        sq, cam = name[1:4], name[5:]
        z = np.load(os.path.join(OUT, "labels", name + ".npz"))
        for k in z["names"]:
            f = cv2.imread(os.path.join(H4D, f"{sq}_ballroom2", "exo", cam, "images", str(k).replace(".npy", ".jpg")))
            yield cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
        return
    cap = cv2.VideoCapture(os.path.join(SCENE, "mp4", name + ".mp4"))
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f[..., ::-1].copy()


def run_mp():
    """Today's detector, frame by frame (MediaPipe pose, full, num_poses=1, video mode) -> pose_px (n, 33, 5)."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    ev = json.load(open(os.path.join(OUT, "events.json")))
    seqs = sorted({(e["seq"], e["name"]) for e in ev})
    d = os.path.join(OUT, "mp")
    os.makedirs(d, exist_ok=True)
    for s, name in seqs:
        p = os.path.join(d, name + ".npy")
        if os.path.exists(p):
            continue
        pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(REPO, "mocap", "models", "pose_landmarker_full.task")),
            running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))
        out = []
        for i, fr in enumerate(frames(name)):
            r = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=fr), int(i * 1000 / FPS))
            a = np.full((33, 5), np.nan, np.float32)
            if r.pose_landmarks:
                for j, lm in enumerate(r.pose_landmarks[0]):
                    a[j] = (lm.x * W, lm.y * H, lm.z * W, lm.visibility, lm.presence)
            out.append(a)
        pose.close()
        np.save(p, np.stack(out))
    print("mp done", len(seqs), flush=True)


def box_from_gt(p):
    b = gt_box(p)
    if b is None:
        return None
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), float(max(b[2] - b[0], b[3] - b[1])) * 1.2


def _no_lap():
    """BoT-SORT's matcher imports `lap` and auto-installs it when missing. No installs on this card: give it a stub
    so the import passes, and make the matcher use SciPy's linear_sum_assignment (its built-in fallback)."""
    import types
    if "lap" not in sys.modules:
        stub = types.ModuleType("lap")
        stub.__version__ = "0.5.12"
        stub.lapjv = None
        sys.modules["lap"] = stub
    from ultralytics.trackers.utils import matching
    orig = matching.linear_assignment
    matching.linear_assignment = lambda cost, thresh, use_lap=True: orig(cost, thresh, use_lap=False)


def run_arm(arm):
    """One arm over every overlap sequence. Per track (one per person, assigned by hand on its first visible frame):
    per frame 2D (75, 2), 3D, crop box; then the L0 head and one Placement per track (today's lean path)."""
    import cv2
    from mocap.distill import infer as I, selftrack_eval as SE
    from mocap.distill.crop_track import CropTracker
    from mocap.distill.live_student import EngineStudent, box_for, crop_square
    from mocap.distill.temporal import apply_track, load_head
    from mocap.placement import Placement
    ev = json.load(open(os.path.join(OUT, "events.json")))
    S = all_seqs()
    keep = set(split_filter([e["name"] for e in ev]))
    seqs = sorted({e["seq"] for e in ev if e["name"] in keep})
    eng, head = EngineStudent(SE.CKPT), load_head(SE.HEAD)
    yolo = None
    if ("grey" in arm or arm in ("B", "T2", "T2r", "T3", "T4")):
        _no_lap()
        from ultralytics import YOLO
        yolo = YOLO(os.path.join(REPO, "out", "mask", "models", "yolo11s-seg.pt"))
    d = os.path.join(OUT, "arms", arm)
    os.makedirs(d, exist_ok=True)
    ms = collections.defaultdict(list)
    for s in seqs:
        info = S[s]
        name = info["name"]
        p_out = os.path.join(d, name + ".npz")
        if os.path.exists(p_out):
            continue
        n = info["frames"]
        if yolo is not None and getattr(yolo, "predictor", None) is not None:
            for trk in getattr(yolo.predictor, "trackers", []) or []:
                trk.reset()                                   # no BoT-SORT state from the previous clip (T3 fix)
        matcher = None
        mp_px = np.load(os.path.join(OUT, "mp", name + ".npy")) if arm.startswith("A") else None
        bodies = sorted(info["kp2d"])
        T = {b: {"ct": CropTracker(W, H, FPS), "started": False, "uv": np.full((n, 75, 2), np.nan, np.float32),
                 "s3": np.full((n, 75, 3), np.nan, np.float32), "s2": np.full((n, 75, 2), np.nan, np.float32),
                 "tok": None, "box": np.full((n, 3), np.nan, np.float32), "last": None, "tid": None,
                 "tids": np.full(n, -1, np.int64), "xyxy": np.full((n, 4), np.nan, np.float32)} for b in bodies}
        toks = {b: [None] * n for b in bodies}
        for f, fr in enumerate(frames(name)):
            if f >= n:
                break
            t0 = time.perf_counter()
            yres = None
            if yolo is not None:
                if arm in ("B", "T2", "T2r", "T3", "T4"):
                    yres = yolo.track(np.ascontiguousarray(fr[..., ::-1]), persist=True, tracker=(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mocap", "botsort_reid.yaml") if arm == "T2r" else "botsort.yaml"),
                                      classes=[0], conf=0.25, verbose=False, retina_masks=False)[0]
                else:
                    yres = yolo(np.ascontiguousarray(fr[..., ::-1]), classes=[0], conf=0.25, verbose=False,
                                retina_masks=True)[0]
            crops, who = [], []
            assign = {}
            if arm == "T3" and yres is not None and yres.boxes is not None and len(yres.boxes):
                from mocap.multi import Matcher
                if f == 0 or matcher is None:
                    matcher = Matcher(FPS)
                ids_ = yres.boxes.id.cpu().numpy().astype(int) if yres.boxes.id is not None else np.full(len(yres.boxes), -1)
                xyxy_ = yres.boxes.xyxy.cpu().numpy()
                used = set()
                for b in bodies:                              # hand assignment on each person's first visible frame
                    if b in matcher.av:
                        continue
                    g = gt_box(info["kp2d"][b][f])
                    if g is None:
                        continue
                    best, iou = None, 0.3
                    for j, bb in enumerate(xyxy_):
                        if j in used:
                            continue
                        ix = max(0, min(bb[2], g[2]) - max(bb[0], g[0])) * max(0, min(bb[3], g[3]) - max(bb[1], g[1]))
                        u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
                        if u > 0 and ix / u > iou:
                            best, iou = j, ix / u
                    if best is not None:
                        used.add(best)
                        matcher.add(b, xyxy_[best], int(ids_[best]), fr)
                assign = matcher.step(fr, xyxy_, ids_)
            elif arm == "T3" and matcher is not None:
                matcher.step(fr, np.zeros((0, 4)), np.zeros(0, int))
            if arm == "T4":
                from mocap.multi import Gatekeeper, Matcher
                if matcher is None:
                    matcher = Gatekeeper(FPS, **T4_PARAMS)
                nb = 0 if (yres is None or yres.boxes is None) else len(yres.boxes)
                ids_ = yres.boxes.id.cpu().numpy().astype(int) if nb and yres.boxes.id is not None else np.full(nb, -1)
                xyxy_ = yres.boxes.xyxy.cpu().numpy() if nb else np.zeros((0, 4))
                hs_ = np.stack([(lambda h: h if h is not None else np.full(128, np.nan))(Matcher.torso_hist(fr, bb)) for bb in xyxy_]) if nb else np.zeros((0, 128))
                used = set()
                for b in bodies:                              # hand assignment on each person's first visible frame
                    if b in matcher.av:
                        continue
                    g = gt_box(info["kp2d"][b][f])
                    if g is None:
                        continue
                    best, iou = None, 0.3
                    for j, bb in enumerate(xyxy_):
                        if j in used or ids_[j] < 0:
                            continue
                        ix = max(0, min(bb[2], g[2]) - max(bb[0], g[0])) * max(0, min(bb[3], g[3]) - max(bb[1], g[1]))
                        u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
                        if u > 0 and ix / u > iou:
                            best, iou = j, ix / u
                    if best is not None:
                        used.add(best)
                        matcher.add(b, int(ids_[best]))
                assign = matcher.step(xyxy_, ids_, hs_)
            for b in bodies:
                t = T[b]
                gtb = box_from_gt(info["kp2d"][b][f])
                if arm in ("T3", "T4"):
                    if b not in assign:
                        continue
                    j = assign[b]
                    bb = xyxy_[j]
                    t["tid"] = int(ids_[j])
                    t["tids"][f], t["xyxy"][f] = t["tid"], bb
                    bx = (np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]), float(max(bb[2] - bb[0], bb[3] - bb[1])) * 1.2)
                    t["last"] = bx
                    crops.append(crop_square(np.ascontiguousarray(fr), bx[0], bx[1]))
                    who.append((b, bx))
                    continue
                if arm in ("B", "T2", "T2r", "T3", "T4"):
                    if yres is None or yres.boxes.id is None:
                        continue
                    ids = yres.boxes.id.cpu().numpy().astype(int)
                    xyxy = yres.boxes.xyxy.cpu().numpy()
                    if t["tid"] is None:                     # hand assignment: the track on this person's true box
                        g = gt_box(info["kp2d"][b][f])
                        if g is None:
                            continue
                        taken = {T[o]["tid"] for o in bodies if T[o]["tid"] is not None}
                        best, iou = None, 0.3
                        for k, bb in zip(ids, xyxy):
                            if k in taken:
                                continue
                            ix = max(0, min(bb[2], g[2]) - max(bb[0], g[0])) * max(0, min(bb[3], g[3]) - max(bb[1], g[1]))
                            u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
                            if u > 0 and ix / u > iou:
                                best, iou = k, ix / u
                        t["tid"] = best
                        if best is None:
                            continue
                    hit = np.flatnonzero(ids == t["tid"])
                    if not len(hit) and arm == "T2":          # re-attach after a long absence (mocap.multi.reattach)
                        from mocap.multi import reattach
                        claimed = {T[o]["tid"] for o in bodies if T[o]["tid"] is not None}
                        lost = [o for o in bodies if T[o]["tid"] is not None and T[o]["tid"] not in set(ids.tolist())]
                        free = {int(k): bb for k, bb in zip(ids, xyxy) if k not in claimed}
                        lb = {o: T[o]["last"][0] for o in lost if T[o]["last"] is not None}
                        cur = [xyxy[np.flatnonzero(ids == T[o]["tid"])[0]] for o in bodies
                               if o != b and T[o]["tid"] is not None and (ids == T[o]["tid"]).any()]
                        new = reattach(lost, free, lb, cur)
                        if b in new:
                            t["tid"] = new[b]
                            hit = np.flatnonzero(ids == t["tid"])
                    if not len(hit):
                        continue                              # track lost this frame
                    bb = xyxy[hit[0]]
                    t["tids"][f], t["xyxy"][f] = t["tid"], bb
                    bx = (np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]), float(max(bb[2] - bb[0], bb[3] - bb[1])) * 1.2)
                else:
                    if not t["started"]:
                        if gtb is None:
                            continue
                        t["ct"].box()
                        t["ct"].detected(gtb)                 # hand assignment on the first visible frame
                        t["started"] = True
                    bx = t["ct"].box()
                    if bx is None:                            # today's re-detect: whoever MediaPipe finds
                        det = gtb if "trueid" in arm else box_for(mp_px[f], W, H, None)
                        bx = t["ct"].detected(det)
                        if bx is None:
                            bx = t["last"]
                    if bx is None:
                        continue
                img = fr
                if "grey" in arm and yres is not None and yres.masks is not None:
                    mk = yres.masks.data.cpu().numpy() > 0.5
                    if len(mk) > 1:
                        prev = t["uv"][f - 1] if f > 0 and np.isfinite(t["uv"][f - 1, 0, 0]) else None
                        if prev is not None:
                            q = np.round(prev[:33]).astype(int)
                            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
                            cnt = [int(m_[q[ok, 1], q[ok, 0]].sum()) for m_ in mk]
                            mine = int(np.argmax(cnt))
                            other = np.zeros((H, W), bool)
                            for k in range(len(mk)):
                                if k != mine:
                                    other |= mk[k]
                            other &= ~mk[mine]
                            img = fr.copy()
                            img[other] = 128
                t["last"] = bx
                crops.append(crop_square(np.ascontiguousarray(img), bx[0], bx[1]))
                who.append((b, bx))
            if crops:
                a3, a2, tok, _ = eng.run_crops(crops)
                for k, (b, bx) in enumerate(who):
                    t = T[b]
                    c, side = bx
                    if arm == "A_truepose" and np.isfinite(info["kp2d"][b][f, 0, 0]):
                        uv = info["kp2d"][b][f].astype(np.float64)
                        k3 = info["kp3d"][b][f]
                        s3 = k3 - (k3[23] + k3[24]) / 2
                        s2 = (uv - np.asarray(c)) / (side / 2)
                    else:
                        uv = np.asarray(c)[None] + a2[k] * side / 2
                        s3, s2 = a3[k], a2[k]
                    if b in T and arm not in ("B", "T2"):
                        t["ct"].update(uv, bx)
                    t["uv"][f], t["s3"][f], t["s2"][f] = uv, s3, s2
                    t["box"][f] = (c[0] / W, c[1] / H, side / max(W, H))
                    toks[b][f] = tok[k]
            ms["frame"].append((time.perf_counter() - t0) * 1e3)
        res = {}
        rels = {}
        for b in bodies:
            t = T[b]
            ok = np.isfinite(t["s3"][:, 0, 0])
            rel = np.full((n, 75, 3), np.nan, np.float32)
            if ok.sum() >= 2:
                idx = np.flatnonzero(ok)
                if arm == "A_truepose":
                    rel[idx] = t["s3"][idx]
                else:
                    tk = np.stack([toks[b][i] for i in idx])
                    rel[idx] = apply_track(head[0], t["s3"][idx], t["s2"][idx], t["box"][idx], **I.head_inputs(head, tk, None))
            rels[b] = rel
        if arm in ("T2", "T2r", "T3", "T4"):
            from mocap.multi import share_tilt
            pls = {b: Placement(W, H, FPS, K=info["K"]) for b in bodies}
            share_tilt(list(pls.values()))
            cams = {b: np.full((n, 3), np.nan, np.float32) for b in bodies}
            for f in range(n):
                for b in bodies:
                    if np.isfinite(rels[b][f, 0, 0]):
                        cams[b][f] = pls[b].step(rels[b][f], T[b]["uv"][f])["cam_t"]
            for b in bodies:
                res[f"uv_{b}"], res[f"rel_{b}"], res[f"cam_{b}"], res[f"box_{b}"] = T[b]["uv"], rels[b], cams[b], T[b]["box"]
                res[f"tid_{b}"], res[f"xyxy_{b}"] = T[b]["tids"], T[b]["xyxy"]
            np.savez_compressed(p_out, bodies=np.array(bodies), **res)
            print(arm, name, n, "frames", flush=True)
            continue
        for b in bodies:
            t = T[b]
            ok = np.isfinite(t["s3"][:, 0, 0])
            rel = np.full((n, 75, 3), np.nan, np.float32)
            cam = np.full((n, 3), np.nan, np.float32)
            if ok.sum() >= 2:
                idx = np.flatnonzero(ok)
                if arm == "A_truepose":
                    r = t["s3"][idx]
                else:
                    tk = np.stack([toks[b][i] for i in idx])
                    r = apply_track(head[0], t["s3"][idx], t["s2"][idx], t["box"][idx], **I.head_inputs(head, tk, None))
                rel[idx] = r
                pl = Placement(W, H, FPS, K=info["K"])
                for j, i in enumerate(idx):
                    cam[i] = pl.step(r[j], t["uv"][i])["cam_t"]
            res[f"uv_{b}"], res[f"rel_{b}"], res[f"cam_{b}"], res[f"box_{b}"] = t["uv"], rel, cam, t["box"]
            res[f"tid_{b}"], res[f"xyxy_{b}"] = t["tids"], t["xyxy"]
        np.savez_compressed(p_out, bodies=np.array(bodies), **res)
        print(arm, name, n, "frames", flush=True)
    json.dump({"frame_ms_p50": float(np.median(ms["frame"])) if ms["frame"] else None,
               "frame_ms_p95": float(np.percentile(ms["frame"], 95)) if ms["frame"] else None},
              open(os.path.join(d, "_timing.json"), "w"))


def _inimg(p):
    return np.isfinite(p[..., 0]) & (p[..., 0] >= 0) & (p[..., 0] < W) & (p[..., 1] >= 0) & (p[..., 1] < H)


def _extra_measures(arm, d, rows, by_name):
    """T2 bars: right person on non-overlap frames; pose on the wrong body as a share of frames (own person at least
    half in view); avatar shown while its person is out of frame (T2: with the hidden-person carry)."""
    from mocap.multi import HiddenCarry
    nov_ok = nov_n = wb_bad = wb_n = shown_out = 0
    for name in sorted({r["name"] for r in rows}):
        z = dict(np.load(os.path.join(d, name + ".npz")))
        info = by_name[name]
        bodies, n, gt2 = sorted(info["kp2d"]), info["frames"], info["kp2d"]
        boxes = {b: [gt_box(gt2[b][f]) for f in range(n)] for b in bodies}
        for b in bodies:
            u = z.get(f"uv_{b}")
            cam = z.get(f"cam_{b}")
            if u is None:
                continue
            carry = HiddenCarry(FPS) if arm in ("T2", "T2r", "T3", "T4") else None
            last_box = None
            for f in range(n):
                has = np.isfinite(u[f, 0, 0])
                own = boxes[b][f]
                in_view = own is not None
                ovl = any(overlap(own, boxes[o][f]) for o in bodies if o != b) if in_view else False
                if has:
                    dist = {}
                    for o in bodies:
                        g = gt2[o][f, :33]
                        m = _inimg(g) & np.isfinite(u[f, :33, 0])
                        if m.sum() >= MIN_JOINTS:
                            dist[o] = float(np.mean(np.linalg.norm(u[f, :33][m] - g[m], axis=1)))
                    if in_view and not ovl and dist:
                        nov_n += 1
                        nov_ok += int(min(dist, key=dist.get) == b and b in dist)
                    if _inimg(gt2[b][f, :33]).sum() >= 17 and b in dist:
                        wb_n += 1
                        wb_bad += int(any(dist[o] < dist[b] for o in dist if o != b))
                # shown while out of frame
                if carry is not None:
                    tb = z[f"box_{b}"][f]
                    if np.isfinite(tb[0]):
                        last_box = tb
                    behind = False
                    if not has and last_box is not None:
                        cx, cy, sd = last_box[0] * W, last_box[1] * H, last_box[2] * max(W, H)
                        inside = cx - sd / 2 > 0 and cx + sd / 2 < W and cy - sd / 2 > 0 and cy + sd / 2 < H
                        others = [z[f"box_{o}"][f - 1] for o in bodies if o != b and f > 0 and np.isfinite(z[f"box_{o}"][f - 1][0])]
                        near = any(abs(ob[0] * W - cx) < sd / 2 and abs(ob[1] * H - cy) < sd / 2 for ob in others)
                        behind = inside and near
                    alpha, _ = carry.step(cam[f] if has and np.isfinite(cam[f, 0]) else None, behind)
                    shown = alpha > 0
                else:
                    shown = has
                if shown and not in_view:
                    shown_out += 1
    return {"right_person_nonoverlap_frames": round(nov_ok / max(nov_n, 1), 4), "nonoverlap_frames": nov_n,
            "wrong_body_frame_share": round(wb_bad / max(wb_n, 1), 4), "wrong_body_frames_scored": wb_n,
            "avatar_shown_out_of_frame": shown_out}


def _box_person(bb, info, f, bodies):
    """Who a tracker box is on: the true body box with the highest IoU (>= 0.2), else None."""
    if bb is None or not np.isfinite(bb[0]):
        return None
    best, bi = None, 0.2
    for o in bodies:
        g = gt_box(info["kp2d"][o][f])
        if g is None:
            continue
        ix = max(0, min(bb[2], g[2]) - max(bb[0], g[0])) * max(0, min(bb[3], g[3]) - max(bb[1], g[1]))
        u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
        if u > 0 and ix / u > bi:
            best, bi = o, ix / u
    return best


def split(arm):
    """T3: each identity failure / unrecovered break, per wrong track, into: switched, lost, reattached_wrong,
    pose_wrong_body, other (reviews/mask/t3_plan.md)."""
    rows = json.load(open(os.path.join(OUT, f"score_rows_{arm}.json")))
    by_name = {v["name"]: v for v in all_seqs().values()}
    cats = {"identity": collections.Counter(), "unrecovered": collections.Counter()}
    for r in rows:
        kinds = []
        if r["id_fail"]:
            kinds.append("identity")
        if r["id_frame_fail"] and (r["recovery"] is None or r["recovery"] > 15):
            kinds.append("unrecovered")
        if not kinds:
            continue
        z = np.load(os.path.join(OUT, "arms", arm, r["name"] + ".npz"))
        info = by_name[r["name"]]
        bodies = sorted(info["kp2d"])
        fc = min(info["frames"] - 1, r["end"] + WIN)
        for me, other in ((r["a"], r["b"]), (r["b"], r["a"])):
            u = z[f"uv_{me}"][fc]
            if np.isfinite(u[0, 0]):
                d = {}
                for o in bodies:
                    g = info["kp2d"][o][fc, :33]
                    m = _inimg(g) & np.isfinite(u[:33, 0])
                    if m.sum() >= MIN_JOINTS:
                        d[o] = float(np.mean(np.linalg.norm(u[:33][m] - g[m], axis=1)))
                pose_on = min(d, key=d.get) if d else None
            else:
                pose_on = None
            if pose_on == me:
                continue                                         # this track is fine
            has_ids = f"tid_{me}" in z.files
            bb = z[f"xyxy_{me}"][fc] if has_ids else None
            if has_ids and not np.isfinite(bb[0]):
                cat = "lost"
            elif not has_ids:
                cat = "other"                                     # arms without tracker ids (A family)
            else:
                bp = _box_person(bb, info, fc, bodies)
                tid_now, tid_start = int(z[f"tid_{me}"][fc]), int(z[f"tid_{me}"][max(0, r["start"] - WIN)])
                if bp == me:
                    cat = "pose_wrong_body"
                elif bp is not None and tid_now == tid_start:
                    cat = "switched"
                elif bp is not None:
                    cat = "reattached_wrong"
                else:
                    cat = "other"
            for k in kinds:
                cats[k][cat] += 1
    out = {k: dict(v) for k, v in cats.items()}
    tr = sum(cats["identity"][c] for c in ("switched", "lost", "reattached_wrong"))
    tot = sum(cats["identity"].values())
    out["tracker_caused_share"] = round(tr / tot, 3) if tot else None
    print(DATA, arm, json.dumps(out))
    return out


def score(arms):
    """Per arm: failure counts per overlap event (definitions fixed in reviews/mask/t1_plan.md)."""
    ev = json.load(open(os.path.join(OUT, "events.json")))
    keep = set(split_filter([e["name"] for e in ev]))
    ev = [e for e in ev if e["name"] in keep]
    S = all_seqs()
    by_name = {v["name"]: v for v in S.values()}
    res = {}
    for arm in arms:
        d = os.path.join(OUT, "arms", arm)
        if not os.path.isdir(d):
            continue
        rows, cache, ratio, qual = [], {}, [], []
        for e in ev:
            path = os.path.join(d, e["name"] + ".npz")
            if not os.path.exists(path):
                continue
            if e["name"] not in cache:
                cache = {e["name"]: dict(np.load(path))}
            z = cache[e["name"]]
            info = by_name[e["name"]]
            n = info["frames"]
            bodies = sorted(info["kp2d"])
            gt2 = info["kp2d"]
            uv = {b: z.get(f"uv_{b}") for b in bodies}
            cam = {b: z.get(f"cam_{b}") for b in bodies}

            def on(b, f):
                """which person track b's 2D sits on at frame f (None: nobody / no output)"""
                u = uv[b]
                if u is None or not np.isfinite(u[f, 0, 0]):
                    return None
                best, bd = None, 1e9
                for o in bodies:
                    g = gt2[o][f]
                    m = _inimg(g[:33]) & np.isfinite(u[f, :33, 0])
                    if m.sum() < MIN_JOINTS:
                        continue
                    dd = float(np.mean(np.linalg.norm(u[f, :33][m] - g[:33][m], axis=1)))
                    bx = gt_box(g)
                    if bx is not None and dd < bd and dd <= 0.25 * np.hypot(bx[2] - bx[0], bx[3] - bx[1]):
                        best, bd = o, dd
                return best

            a, b = e["a"], e["b"]
            f0, f1 = max(0, e["start"] - WIN), min(n - 1, e["end"] + WIN)
            first = {"pose": None, "identity": None}
            pose_fail = id_frame_fail = False
            for f in range(f0, f1 + 1):
                for me, other in ((a, b), (b, a)):
                    u = uv[me]
                    if u is None or not np.isfinite(u[f, 0, 0]):
                        continue
                    ga, gb = gt2[me][f, :33], gt2[other][f, :33]
                    if _inimg(ga).sum() < 17:
                        continue
                    m = _inimg(ga) & _inimg(gb) & np.isfinite(u[f, :33, 0])
                    if m.sum() < 3:
                        continue
                    do = np.mean(np.linalg.norm(u[f, :33][m] - ga[m], axis=1))
                    dx = np.mean(np.linalg.norm(u[f, :33][m] - gb[m], axis=1))
                    if dx < do:
                        pose_fail = True
                        if first["pose"] is None:
                            first["pose"] = f - e["start"]
                oa, ob = on(a, f), on(b, f)
                if (oa == b) or (ob == a) or (oa is not None and oa == ob):
                    id_frame_fail = True
                    if first["identity"] is None:
                        first["identity"] = f - e["start"]
            fc = min(n - 1, e["end"] + WIN)
            oa, ob = on(a, fc), on(b, fc)
            swapped = (oa == b) or (ob == a)
            merged = oa is not None and oa == ob
            id_fail = swapped or merged
            rec = 0 if not id_frame_fail else None          # recovery only means something after a break
            for f in (range(e["end"], n) if id_frame_fail else []):
                if on(a, f) == a and on(b, f) == b:
                    rec = f - e["end"]
                    break
            # depth order on overlap frames with a true gap >= 0.3 m
            ok_o, n_o, flips, prev = 0, 0, 0, None
            for f in range(e["start"], e["end"] + 1):
                za = np.nanmean(info["kp3d"][a][f, [23, 24], 2])
                zb = np.nanmean(info["kp3d"][b][f, [23, 24], 2])
                ca, cb = cam[a], cam[b]
                if not (np.isfinite(za) and np.isfinite(zb)) or abs(za - zb) < 0.3 or ca is None or cb is None:
                    continue
                if not (np.isfinite(ca[f, 2]) and np.isfinite(cb[f, 2])):
                    continue
                pr = np.sign(ca[f, 2] - cb[f, 2])
                n_o += 1
                ok_o += int(pr == np.sign(za - zb))
                if prev is not None and pr != prev:
                    flips += 1
                prev = pr
            rows.append({"name": e["name"], "a": a, "b": b, "start": e["start"], "end": e["end"],
                         "pose_fail": pose_fail, "id_fail": id_fail, "swapped": swapped, "merged": merged,
                         "id_frame_fail": id_frame_fail, "first_pose": first["pose"], "first_id": first["identity"],
                         "recovery": rec, "order_ok": ok_o, "order_n": n_o, "flips": flips})
        # pose quality: error while overlapped vs the same track alone
        for name in {r["name"] for r in rows}:
            z = dict(np.load(os.path.join(d, name + ".npz")))
            info = by_name[name]
            bodies = sorted(info["kp2d"])
            ovf = {b: np.zeros(info["frames"], bool) for b in bodies}
            for r in rows:
                if r["name"] == name:
                    ovf[r["a"]][r["start"]:r["end"] + 1] = True
                    ovf[r["b"]][r["start"]:r["end"] + 1] = True
            for b in bodies:
                u, g = z.get(f"uv_{b}"), info["kp2d"][b]
                if u is None:
                    continue
                err = np.full(info["frames"], np.nan)
                for f in range(info["frames"]):
                    m = _inimg(g[f, :33]) & np.isfinite(u[f, :33, 0])
                    if m.sum() >= MIN_JOINTS:
                        err[f] = np.median(np.linalg.norm(u[f, :33][m] - g[f, :33][m], axis=1))
                if np.isfinite(err[ovf[b]]).sum() > 5 and np.isfinite(err[~ovf[b]]).sum() > 5:
                    ratio.append(np.nanmedian(err[ovf[b]]) / max(np.nanmedian(err[~ovf[b]]), 1e-3))
                    qual.append((np.nanmedian(err[~ovf[b]]), np.nanmedian(err[ovf[b]])))
        extra = _extra_measures(arm, d, rows, by_name)
        R = rows
        nE = len(R)
        if not nE:
            continue
        fp = [r["first_pose"] for r in R if r["first_pose"] is not None]
        fi = [r["first_id"] for r in R if r["first_id"] is not None]
        on_ = sum(r["order_n"] for r in R)
        res[arm] = {"events": nE,
                    "pose_wrong_body_events": sum(r["pose_fail"] for r in R),
                    "identity_fail_events": sum(r["id_fail"] for r in R),
                    "identity_swapped": sum(r["swapped"] for r in R), "identity_both_on_one": sum(r["merged"] for r in R),
                    "identity_wrong_any_frame": sum(r["id_frame_fail"] for r in R),
                    "first_break_median_frames": {"pose": float(np.median(fp)) if fp else None,
                                                  "identity": float(np.median(fi)) if fi else None},
                    "pose_breaks_first": sum(1 for r in R if r["first_pose"] is not None and (r["first_id"] is None or r["first_pose"] < r["first_id"])),
                    "identity_breaks_first": sum(1 for r in R if r["first_id"] is not None and (r["first_pose"] is None or r["first_id"] < r["first_pose"])),
                    "same_frame": sum(1 for r in R if r["first_id"] is not None and r["first_pose"] is not None and r["first_id"] == r["first_pose"]),
                    "broken_then_recovered_within_0.5s": sum(1 for r in R if r["id_frame_fail"] and r["recovery"] is not None and r["recovery"] <= 15),
                    "broken_never_recovered": sum(1 for r in R if r["id_frame_fail"] and r["recovery"] is None),
                    "pose_err_overlap_over_alone_median": float(np.median(ratio)) if ratio else None,
                    "pose_err_px_alone_vs_overlap_median": [float(np.median([q[0] for q in qual])), float(np.median([q[1] for q in qual]))] if qual else None,
                    "depth_order_correct": round(sum(r["order_ok"] for r in R) / on_, 3) if on_ else None,
                    "depth_order_frames": on_, "order_flips_per_event": round(float(np.mean([r["flips"] for r in R if r["order_n"]])), 2) if on_ else None,
                    "events_order_changes_le1": round(float(np.mean([r["flips"] <= 1 for r in R if r["order_n"]])), 3) if on_ else None,
                    "tracks_overlap_err_over_2x": round(float(np.mean(np.array(ratio) > 2.0)), 3) if ratio else None,
                    **extra}
        json.dump(R, open(os.path.join(OUT, f"score_rows_{arm}.json"), "w"))
    json.dump(res, open(os.path.join(OUT, "score.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "events":
        events()
    elif cmd == "h4d_prep":
        h4d_prep()
    elif cmd == "mp":
        run_mp()
    elif cmd == "run":
        if sys.argv[2] in ("B", "T2", "T2r", "T3", "T4"):
            _no_lap()
        run_arm(sys.argv[2])
    elif cmd == "split":
        split(sys.argv[2])
    elif cmd == "score":
        score(sys.argv[2:] or ["A", "A_trueid", "A_truepose", "A_grey", "A_trueid_grey", "B", "T2", "T2r", "T3"])
