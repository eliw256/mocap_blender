"""Read what the person is wearing from the video: a garment spec for the avatar.

    python -m mocap.garment takes/clip.track.npz            -> takes/clip.garment.json
    python -m mocap.garment takes/clip.track.npz --debug    also writes a contact sheet

The tracker already knows where every limb is (pose_px). MediaPipe's multiclass selfie
segmenter labels each pixel background / hair / body skin / face skin / clothes /
other. Walking each limb of the skeleton through that label map answers the questions
a garment needs, in body terms rather than pixels:

  * sleeve: how far down the arm the clothes go before skin starts
            (0 = sleeveless, 0.5 = to the elbow, 1 = to the wrist)
  * leg:    the same down each leg (0 = at the hip, 0.5 = knee, 1 = ankle)
  * skirt:  is the gap between the thighs clothes (skirt/dress) or background (pants)?
  * hem:    where the top ends, along the hip -> shoulder midline
  * colour: the median colour of clothes pixels on the torso and on the thighs

Every answer is a per-frame vote and the spec takes the median over frames where those
joints were visible, so a frame with a hand over the shirt doesn't decide the sleeve.
The spec describes the *human's* clothes, not any avatar, like a take does.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "selfie_multiclass_256x256.tflite")
BG, HAIR, SKIN, FACE, CLOTHES, OTHER = range(6)

# MediaPipe pose indices
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
ARMS = {"l": (L_SH, L_EL, L_WR), "r": (R_SH, R_EL, R_WR)}
LEGS = {"l": (L_HIP, L_KN, L_AN), "r": (R_HIP, R_KN, R_AN)}


class Segmenter:
    """Person-cropped multiclass segmentation (the model is 256x256: a full 1280 px
    frame would leave the person ~60 px tall, so crop to the skeleton first)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        self.mp = mp
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=MODEL),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True, output_confidence_masks=False))

    def __call__(self, rgb: np.ndarray, pose_px: np.ndarray):
        """Label map (H, W) uint8 for the whole frame (255 outside the person crop)."""
        import cv2
        H, W = rgb.shape[:2]
        ok = np.isfinite(pose_px[:, 0])
        xy = pose_px[ok, :2]
        lo, hi = xy.min(0), xy.max(0)
        c, side = (lo + hi) / 2, (hi - lo).max() * 1.35 + 20
        x0, y0 = int(max(0, c[0] - side / 2)), int(max(0, c[1] - side / 2))
        x1, y1 = int(min(W, c[0] + side / 2)), int(min(H, c[1] + side / 2))
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=crop)
        lab = self.seg.segment(img).category_mask.numpy_view()
        lab = cv2.resize(lab, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        out = np.full((H, W), 255, np.uint8)
        out[y0:y1, x0:x1] = lab
        return out

    def close(self):
        self.seg.close()


def _vote(lab, p, r):
    """Label in a (2r+1)^2 box around p: CLOTHES, SKIN or None (anything else / unsure)."""
    H, W = lab.shape
    x, y = int(round(p[0])), int(round(p[1]))
    if not (0 <= x < W and 0 <= y < H):
        return None
    win = lab[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].ravel()
    cl, sk = int((win == CLOTHES).sum()), int(((win == SKIN) | (win == FACE)).sum())
    if cl + sk < 0.4 * win.size:
        return None
    return CLOTHES if cl >= sk else SKIN


def _coverage(lab, pts, r, n=24):
    """Walk a two-segment chain (root, mid, end) and return how far (0..1, 0.5 = the
    mid joint) the clothes reach from the root before skin takes over. None if the
    chain couldn't be read."""
    a, b, c = pts
    ts = np.linspace(0, 1, n + 1)
    votes = []
    for t in ts:
        p = a + (b - a) * (2 * t) if t <= 0.5 else b + (c - b) * (2 * t - 1)
        votes.append(_vote(lab, p, r))
    known = [(t, v) for t, v in zip(ts, votes) if v is not None]
    if len(known) < n * 0.5:
        return None
    # the first point where skin wins for good (two in a row), after any clothes
    last_cl = 0.0
    for i, (t, v) in enumerate(known):
        if v == CLOTHES:
            last_cl = t
        elif i + 1 < len(known) and known[i + 1][1] == SKIN:
            return last_cl if any(vv == CLOTHES for _, vv in known[:i]) else 0.0
    return 1.0 if known[-1][1] == CLOTHES else last_cl


def _visible(pose_px, ids, vis=0.5):
    return all(np.isfinite(pose_px[i, 0]) and pose_px[i, 3] > vis for i in ids)


def _median_rgb(rgb, lab, poly_pts, H, W):
    import cv2
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, poly_pts.astype(np.int32), 1)
    sel = (m == 1) & (lab == CLOTHES)
    if sel.sum() < 50:
        return None
    return np.median(rgb[..., :3][sel], axis=0)


def read_frame(rgb, lab, pose_px):
    """Per-frame measurements (each may be missing)."""
    H, W = lab.shape
    P = pose_px[:, :2]
    out = {}
    sh_w = np.linalg.norm(P[L_SH] - P[R_SH]) if _visible(pose_px, (L_SH, R_SH)) else None
    if not sh_w or sh_w < 20:
        return out
    r = max(2, int(sh_w * 0.04))
    for s, ids in ARMS.items():
        if _visible(pose_px, ids):
            out[f"sleeve_{s}"] = _coverage(lab, P[list(ids)], r)
    for s, ids in LEGS.items():
        if _visible(pose_px, ids, 0.4):
            out[f"leg_{s}"] = _coverage(lab, P[list(ids)], r)
    if _visible(pose_px, (L_HIP, R_HIP, L_KN, R_KN), 0.4):
        # Between the thighs, well below the crotch (MediaPipe's hip joints sit high, so
        # the top half of hip->knee is still the seat of the pants): fabric across the
        # middle of the gap means a skirt or dress; background means two legs.
        votes = []
        hip_w, knee_w = np.linalg.norm(P[L_HIP] - P[R_HIP]), np.linalg.norm(P[L_KN] - P[R_KN])
        spread = hip_w > 0.5 * sh_w and knee_w > 1.3 * hip_w    # facing us, legs apart
        for t in ((0.55, 0.7, 0.85) if spread else ()):
            a = P[L_HIP] + (P[L_KN] - P[L_HIP]) * t
            b = P[R_HIP] + (P[R_KN] - P[R_HIP]) * t
            if np.linalg.norm(a - b) < 0.5 * sh_w:  # gap too narrow to tell
                continue
            labs = []
            for s in np.linspace(0.35, 0.65, 7):   # middle of the gap, off both legs
                x, y = (a + (b - a) * s).round().astype(int)
                if 0 <= x < W and 0 <= y < H and lab[y, x] != 255:
                    labs.append(lab[y, x])
            if len(labs) >= 4:
                votes.append(float(np.mean(np.array(labs) == CLOTHES)))
        if votes:
            out["between_legs"] = float(np.mean(votes))
    if _visible(pose_px, (L_SH, R_SH, L_HIP, R_HIP)):
        hip_c, sh_c = (P[L_HIP] + P[R_HIP]) / 2, (P[L_SH] + P[R_SH]) / 2
        # midriff: from the hips up to the shoulders; skin there = a crop top
        cov = [_vote(lab, hip_c + (sh_c - hip_c) * t, r) for t in np.linspace(0.0, 0.6, 7)]
        cov = [c for c in cov if c is not None]
        if cov:
            out["midriff_clothes"] = float(np.mean([c == CLOTHES for c in cov]))
        torso = np.array([P[L_SH], P[R_SH], P[R_HIP], P[L_HIP]])
        torso = torso.mean(0) + (torso - torso.mean(0)) * 0.7     # stay off the arms
        col = _median_rgb(rgb, lab, torso, H, W)
        if col is not None:
            out["top_rgb"] = col.tolist()
    if _visible(pose_px, (L_HIP, R_HIP, L_KN, R_KN), 0.4):
        for s, (h, k) in {"l": (L_HIP, L_KN), "r": (R_HIP, R_KN)}.items():
            d = P[k] - P[h]
            nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6) * r * 1.5
            quad = np.array([P[h] + d * 0.15 + nrm, P[h] + d * 0.15 - nrm, P[h] + d * 0.6 - nrm, P[h] + d * 0.6 + nrm])
            col = _median_rgb(rgb, lab, quad, H, W)
            if col is not None:
                out.setdefault("bottom_rgbs", []).append(col.tolist())
    return out


def _med(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return (float(np.median(v)), len(v)) if v else (None, 0)


def summarise(rows):
    """Frame votes -> garment spec."""
    sl = [r[k] for r in rows for k in ("sleeve_l", "sleeve_r") if r.get(k) is not None]
    lg = [r[k] for r in rows for k in ("leg_l", "leg_r") if r.get(k) is not None]
    sleeve = float(np.median(sl)) if sl else None
    leg = float(np.median(lg)) if lg else None
    between, nb = _med(rows, "between_legs")
    midriff, _ = _med(rows, "midriff_clothes")
    tops = [r["top_rgb"] for r in rows if "top_rgb" in r]
    bots = [c for r in rows for c in r.get("bottom_rgbs", [])]
    top_rgb = np.median(tops, 0) if tops else None
    bot_rgb = np.median(bots, 0) if bots else None

    def kind_top():
        if sleeve is None:
            return "tshirt"
        if sleeve < 0.08:
            return "tank"
        return "tshirt" if sleeve < 0.6 else "longsleeve"

    # A skirt never shows background between the thighs; pants do whenever the legs
    # part. So one clear gap in a few frames outweighs many fabric-looking frames
    # (crossed legs, side views and wide trousers all look like fabric there).
    bl = [r["between_legs"] for r in rows if r.get("between_legs") is not None]
    gaps = sum(b < 0.3 for b in bl)
    skirt = nb >= 6 and gaps <= max(1, 0.1 * nb) and between > 0.7
    if leg is None:
        bottom = "pants"
    elif skirt:
        bottom = "skirt"
    else:
        bottom = "shorts" if leg < 0.55 else "pants"
    same = (top_rgb is not None and bot_rgb is not None
            and np.linalg.norm(np.asarray(top_rgb) - np.asarray(bot_rgb)) < 30)
    spec = {
        "top": {"kind": kind_top(), "sleeve": round(sleeve if sleeve is not None else 0.4, 3),
                "hem": 1.0 if (midriff is None or midriff > 0.5) else 0.45,
                "rgb": [round(float(c)) for c in top_rgb] if top_rgb is not None else [200, 200, 200]},
        "bottom": {"kind": bottom, "length": round(leg if leg is not None else 1.0, 3),
                   "rgb": [round(float(c)) for c in bot_rgb] if bot_rgb is not None else [60, 60, 70]},
        "dress": bool(skirt and same),
        "evidence": {"frames": len(rows), "sleeve_votes": len(sl), "leg_votes": len(lg),
                     "between_legs": None if between is None else round(between, 3),
                     "between_votes": nb, "gap_frames": int(gaps), "midriff_clothes": None if midriff is None else round(midriff, 3)},
    }
    return spec


def read_video(track_path: str, n_samples: int = 40, debug: str | None = None, log=print):
    from .video import probe, read_frames
    tr = np.load(track_path, allow_pickle=False)
    pose = tr["pose_px"]
    W, H = (int(v) for v in tr["size"])
    good = np.flatnonzero(np.isfinite(pose[:, 0, 0]) & (np.nan_to_num(pose[:, [11, 12, 23, 24], 3]).min(1) > 0.5))
    if len(good) == 0:
        raise SystemExit("no frames with a visible torso")
    want = set(good[np.linspace(0, len(good) - 1, min(n_samples, len(good))).round().astype(int)].tolist())
    video = str(tr["video"])
    if not os.path.exists(video):          # tracked on another machine: look next to us
        alt = os.path.join(os.path.dirname(HERE), "stock_videos", os.path.basename(video))
        video = alt if os.path.exists(alt) else video
    info = probe(video)
    seg = Segmenter()
    rows, sheet = [], []
    try:
        for i, rgb in read_frames(info, max(W, H), 0, max(want) + 1):
            if i not in want:
                continue
            if rgb.shape[:2] != (H, W):
                continue
            lab = seg(rgb, pose[i])
            row = read_frame(rgb, lab, pose[i])
            row["frame"] = int(i)
            rows.append(row)
            if debug and len(sheet) < 8:
                sheet.append(_debug_tile(rgb, lab, pose[i]))
    finally:
        seg.close()
    spec = summarise(rows)
    spec["source"] = {"track": os.path.basename(track_path), "video": os.path.basename(str(tr["video"]))}
    if debug and sheet:
        import cv2
        cv2.imwrite(debug, cv2.cvtColor(np.concatenate(sheet, 1), cv2.COLOR_RGB2BGR))
        log(f"[garment] contact sheet -> {debug}")
    return spec, rows


def _debug_tile(rgb, lab, pose_px, h=360):
    import cv2
    pal = np.array([[0, 0, 0], [120, 60, 20], [240, 190, 160], [255, 150, 120], [40, 120, 255], [200, 0, 200]], np.uint8)
    over = rgb[..., :3].copy()
    m = lab < 6
    over[m] = (0.45 * over[m] + 0.55 * pal[lab[m]]).astype(np.uint8)
    for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28), (11, 12), (23, 24)]:
        if np.isfinite(pose_px[[a, b], 0]).all():
            cv2.line(over, tuple(pose_px[a, :2].astype(int)), tuple(pose_px[b, :2].astype(int)), (255, 255, 0), 2)
    s = h / over.shape[0]
    return cv2.resize(over, (int(over.shape[1] * s), h))


def evaluate(labels_path, samples=40, log=print):
    """Score the reader against hand labels {clip: [top kind, bottom kind or null]}.
    'dress' in a label matches a spec with dress=True; a null bottom is not scored
    (legs never in frame)."""
    labels = json.load(open(labels_path))
    root = os.path.dirname(HERE)
    hit_t = hit_b = n_b = 0
    rows = []
    for clip, (top, bottom) in sorted(labels.items()):
        spec, _ = read_video(os.path.join(root, "takes", f"{clip}.track.npz"), samples, log=lambda *a: None)
        got_b = "dress" if spec["dress"] else spec["bottom"]["kind"]
        ok_t = spec["top"]["kind"] == top
        ok_b = bottom is None or got_b == bottom
        hit_t += ok_t
        if bottom is not None:
            n_b += 1
            hit_b += ok_b
        rows.append((clip, spec["top"]["kind"], top, got_b, bottom))
        log(f"{clip:20s} top {spec['top']['kind']:10s}{'' if ok_t else ' (want ' + top + ')':18s} "
            f"bottom {got_b:7s}{'' if ok_b else ' (want ' + bottom + ')'}")
    log(f"top {hit_t}/{len(labels)}  bottom {hit_b}/{n_b}")
    return hit_t, hit_b, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track", nargs="?")
    ap.add_argument("-o", "--out")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--debug", action="store_true", help="also write <out>.jpg: label overlay of 8 frames")
    ap.add_argument("--eval", metavar="LABELS", help="score against hand labels (reviews/garment/labels.json)")
    a = ap.parse_args(argv)
    if a.eval:
        evaluate(a.eval, a.samples)
        return
    out = a.out or a.track.replace(".track.npz", "") + ".garment.json"
    spec, _ = read_video(a.track, a.samples, debug=out.replace(".json", ".jpg") if a.debug else None)
    with open(out, "w") as f:
        json.dump(spec, f, indent=2)
    print(json.dumps({k: spec[k] for k in ("top", "bottom", "dress")}))
    print(f"[garment] -> {out}")


if __name__ == "__main__":
    main()
