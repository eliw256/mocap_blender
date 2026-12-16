"""Face + fine-motor judge: do the avatar's eyelids, mouth, brows and fingers do what the
performer's did?

The main judge (judge.py) only checks that the solved face and fingers stay near the raw
tracker's numbers (fid_face, fid_hand). The raw tracker sets that bar, so a solve that never
blinks scores fine as long as the tracker didn't either. This judge scores against signals
the solver never sees:

Face: geometry of the 478-point face mesh in the full-rate (offline, 25-30 fps) track.
  The ARKit blendshapes the solver uses come from a separate head of the model, so
  distances between landmarks are an independent reading of the same face:
    eyes   eye aspect ratio (lid gap / eye width) of both eyes
    jaw    inner-lip gap / interocular distance
    smile  mouth-corner width / interocular distance
    brow   brow-to-upper-lid height / interocular distance
  Scores:
    blink_f1   true blinks are dips of the eye aspect ratio (closing to under ~half the
               eye's open level for <= 0.5 s). A true blink is caught when the avatar's lid
               passes 0.5 between 50 ms before the blink and 300 ms after it ends (so a live
               solver may draw a blink a frame or two late). An avatar blink with no true
               blink near it is a false blink. F1 combines both.
    expr_r     Pearson correlation, at the frames the avatar shows, of jawOpen with the lip
               gap, of the smile shapes with mouth width and of the brow shapes with brow
               height; the mean over the channels that actually move in the clip. It
               doesn't care about scale (the avatar's mapping is a matter of taste), only
               about whether the shape moves when the face moves.
    face       mean of blink_f1 and expr_r: the headline face number, 0..1, higher = better.
  Only frames with a big enough face count (interocular distance >= 40 px); clips with
  fewer than 3 s of those are skipped. Small AIST faces (~24 px) are noise.

Hands: the solved hand (wrist rotation + finger shape) as the camera sees it, against the
  2D hand keypoints of the full-rate track. 2D keypoints are what a hand tracker gets most
  right; its 3D (which the solver starts from) is a guess in depth. The solved hand is put
  back into camera axes, projected, and laid over the 2D hand with the best
  shift/scale/in-plane rotation; what's left is how differently the fingers and the palm's
  facing look. Only frames where MediaPipe saw the hand and it spans >= 30 px count.
  (SAM 3D Body was tried as truth first: its fingers hardly move - curl 1.3-1.9 palm
  lengths, never a fist, the thumb constant - so it can't judge fine motor.)
  Not independent of the tracker (the live solver reads the same tracker, at 10 fps):
  it measures what the solver keeps or loses of what was seen, not tracker mistakes.
  Blind spot: a hand and its depth mirror image look the same in 2D; the solver's
  plausibility test (thumb side, finger bend) settles those.
    finger_err   mean distance after alignment, in palm lengths, lower = better (headline)
    finger_p90   its 90th percentile over frames
    tracked      share of those frames where the solve used tracked fingers (hand_conf
                 > 0.5) rather than the relaxed fallback hand
    finger_jit   mean frame-to-frame |second difference| of curl, per 1/30 s (appeal)
    wrist_pops   judge.py's pop formula on the hand's pointing direction (appeal; it ranks
                 configurations as the Blender judge's hand-bone pops do)
    spin_seen    share of frame steps where the wrist turns faster than 900 deg/s, while
    spin_hidden  the hand is clearly seen / not seen (appeal: a fast turn the picture
                 doesn't back is the solver chasing noise)

The raw tracker is scored the same way where it can be (MediaPipe's blendshapes; its own 3D
hand against its own 2D): the face ceiling and the finger floor the solver starts from.

The solver must never read the truth signals: the face landmarks' eye/mouth/brow geometry
and the 2D hand keypoints are for judging only (the solver uses blendshapes and 3D hands).

  python -m mocap.finejudge                     score saved takes (takes/*.take.npz)
"""
from __future__ import annotations

import argparse
import os

import numpy as np

MIN_IOD = 40.0          # px between the outer eye corners for a face to be scored
MIN_HAND_PX = 30.0      # px span of the 2D hand for a hand to be scored
MIN_FACE_S = 3.0
R_EYE = (33, 133, (160, 144), (158, 153))          # person's right eye: corners, lid pairs
L_EYE = (263, 362, (385, 380), (387, 373))
LIP_IN = (13, 14)
MOUTH = (61, 291)
BROW = ((105, 159), (334, 386))                    # brow middle, upper lid below it


def _d(p, a, b):
    return np.linalg.norm(p[:, a, :2] - p[:, b, :2], axis=-1)


def face_truth(trk):
    """Per-frame landmark geometry of the full-rate track (NaN where unusable)."""
    p = trk["face_px"].astype(np.float64)
    iod = _d(p, 33, 263)
    ok = np.isfinite(iod) & (iod >= MIN_IOD)
    ear = []
    for c0, c1, l1, l2 in (R_EYE, L_EYE):
        ear.append((_d(p, *l1) + _d(p, *l2)) / (2 * np.maximum(_d(p, c0, c1), 1e-6)))
    eye = np.mean(ear, 0)
    out = {"ok": ok, "eye": eye,
           "jaw": _d(p, *LIP_IN) / np.maximum(iod, 1e-6),
           "smile": _d(p, *MOUTH) / np.maximum(iod, 1e-6),
           "brow": np.mean([_d(p, a, b) for a, b in BROW], 0) / np.maximum(iod, 1e-6)}
    for k in ("eye", "jaw", "smile", "brow"):
        out[k] = np.where(ok, out[k], np.nan)
    return out


ROUGH = 0.06            # eye signal cleaner than this (median |step| / open level) is judgeable


def _roll(x, h, f):
    n = len(x)
    return np.array([f(x[max(0, i - h):i + h + 1]) if np.isfinite(x[max(0, i - h):i + h + 1]).any()
                     else np.nan for i in range(n)])


def true_blinks(eye, fps):
    """Blink events [(start, end)] in seconds from the eye aspect ratio, plus a mask of
    frames that can't be judged: long closures (eyes shut) and stretches where the eye
    signal is too rough to tell a blink from a squint or a laugh (excited.mp4, small faces).
    A blink must close to under half the eye's open level for <= 0.5 s, with the eye clearly
    open and the signal clean 0.08-0.3 s on both sides."""
    n = len(eye)
    with np.errstate(all="ignore"):
        open_lvl = _roll(eye, int(round(0.75 * fps)), lambda v: np.nanpercentile(v, 80))
        c = 1 - eye / open_lvl                       # 0 open, 1 closed
        # roughness of the OPEN eye only (steps between frames that are both open), so a
        # quick blinker's neighbouring blinks don't make the stretch look rough
        step = np.abs(np.diff(eye, prepend=np.nan)) / open_lvl
        step[(c > 0.25) | (np.r_[np.nan, c[:-1]] > 0.25)] = np.nan
        rough = _roll(step, int(round(0.25 * fps)), np.nanmedian)
    clean = np.nan_to_num(rough, nan=1.0) < ROUGH
    closed = np.nan_to_num(c, nan=0.0) > 0.4
    ev, bad = [], ~clean
    a0, a1 = int(round(0.08 * fps)), int(round(0.3 * fps)) + 1
    i = 0
    while i < n:
        if not closed[i]:
            i += 1
            continue
        j = i
        while j < n and closed[j]:
            j += 1
        if (j - i) / fps > 0.5:
            bad[i:j] = True
        elif np.nanmax(c[i:j]) > 0.5:
            fl = np.r_[np.arange(max(0, i - a1), max(0, i - a0)), np.arange(min(n, j + a0), min(n, j + a1))]
            if len(fl) and clean[fl].mean() > 0.6 and np.nanmedian(c[fl]) < 0.3:
                ev.append((i / fps, (j - 1) / fps))
                bad[i:j] = False
            else:
                bad[max(0, i - a0):min(n, j + a0)] = True
        i = j
    return ev, bad


def avatar_blinks(lid, t):
    """Avatar blink events [(start, end)] seconds: runs of lid >= 0.5."""
    on = lid >= 0.5
    ev, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            ev.append((t[i], t[j - 1]))
            i = j
        else:
            i += 1
    return ev


def _pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) < 1e-6 or np.std(b[m]) < 1e-6:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _channels(face, names):
    ix = {str(k): i for i, k in enumerate(names)}
    g = lambda *ks: np.mean([face[:, ix[k]] for k in ks], 0)
    return {"jaw": g("jawOpen"), "smile": g("mouthSmileLeft", "mouthSmileRight"),
            "brow": g("browInnerUp", "browOuterUpLeft", "browOuterUpRight") - g("browDownLeft", "browDownRight"),
            "lid": np.maximum(face[:, ix["eyeBlinkLeft"]], face[:, ix["eyeBlinkRight"]])}


# truth channels must move this much (std, in interocular units) to be scored
MOVES = {"jaw": 0.03, "smile": 0.02, "brow": 0.012}


def face_scores(face, names, idx, truth, fps_src):
    """face: (m, 51) shown at full-rate frames idx (capture times)."""
    ok = truth["ok"]
    t_src = np.arange(len(ok)) / fps_src
    if ok.sum() / fps_src < MIN_FACE_S:
        return None
    ch = _channels(np.asarray(face, np.float64), names)
    shown_ok = ok[idx]
    rs = {}
    for k, mv in MOVES.items():
        tv = truth[k][idx]
        if np.nanstd(truth[k][ok]) < mv:
            continue
        rs[k] = _pearson(np.where(shown_ok, ch[k], np.nan), tv)
    rs = {k: v for k, v in rs.items() if np.isfinite(v)}
    # blinks: truth from the full-rate eye signal; the avatar's lid at the shown frames
    ev, bad = true_blinks(truth["eye"], fps_src)
    t = t_src[idx]
    av = avatar_blinks(ch["lid"], t)
    seen_s = shown_ok.sum() * (np.median(np.diff(t)) if len(t) > 1 else 1 / fps_src)
    hit = [any(a0 <= e1 + 0.30 and a1 >= e0 - 0.05 for a0, a1 in av) for e0, e1 in ev]
    false = near_n = 0
    for a0, a1 in av:
        near = any(a0 <= e1 + 0.40 and a1 >= e0 - 0.30 for e0, e1 in ev)
        if near:
            near_n += 1
            continue
        span = np.arange(int(np.floor(a0 * fps_src)), min(len(ok), int(np.ceil(a1 * fps_src)) + 1))
        if len(span) and ok[span].all() and not bad[span].any():
            false += 1                                  # clean, open eye: a blink nobody did
    tp = sum(hit)
    rec = tp / len(ev) if ev else np.nan
    judged = near_n + false                             # avatar blinks where truth is clear
    prec = near_n / judged if judged else (np.nan if not ev else 0.0)
    f1 = (2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0) if ev and np.isfinite(prec) else np.nan
    if ev and not av:
        f1 = 0.0
    expr = float(np.mean(list(rs.values()))) if rs else np.nan
    parts = [v for v in (f1, expr) if np.isfinite(v)]
    return {"face": float(np.mean(parts)) if parts else np.nan, "blink_f1": f1, "blink_recall": rec,
            "blink_precision": prec, "blinks_true": len(ev), "blinks_avatar": len(av), "blinks_false": false,
            "expr_r": expr, "r": rs, "face_s": float(seen_s)}


def raw_face(trk):
    """The raw tracker's blendshapes as a take-like face (NaN gaps held at 0)."""
    from .track import ARKIT
    return np.nan_to_num(trk["face_bs"].astype(np.float64)), np.array(ARKIT)


# ------------------------------------------------------------------ hands
def curl(h):
    h = np.asarray(h, np.float64)
    palm = np.linalg.norm(h[..., 9, :] - h[..., 0, :], axis=-1, keepdims=True)
    return np.linalg.norm(h[..., [4, 8, 12, 16, 20], :] - h[..., :1, :], axis=-1) / np.maximum(palm, 1e-6)


def hand_truth(trk):
    """The 2D hand keypoints of the full-rate track and a mask of frames where each hand
    is clearly in view (tracked, >= MIN_HAND_PX across)."""
    px = np.asarray(trk["hand_px"], np.float64)[..., :2]                 # (n, 2, 21, 2)
    with np.errstate(all="ignore"):
        span = np.nanmax(np.linalg.norm(px - px[:, :, :1], axis=-1), axis=-1)
    ok = (np.asarray(trk["hand_score"], np.float64) > 0) & np.isfinite(px).all((2, 3)) \
        & (np.nan_to_num(span) >= MIN_HAND_PX)
    return {"px": px, "ok": ok}


def take_hand_2d(hand_quat, hand_shape, pitch_deg=0.0):
    """The solved hands as the camera sees them: (m, 2, 21, 2), image axes (x right, y
    down), arbitrary scale/offset. hand_shape is in the hand's frame (unit palm), rotated
    into the levelled Blender world by hand_quat; the solver's camera-tilt levelling is
    undone, then the points are projected orthographically (a hand is small next to its
    distance from the camera)."""
    from .filters import quat_to_mat
    w = np.einsum("...ij,...kj->...ki", quat_to_mat(np.asarray(hand_quat, np.float64)),
                  np.asarray(hand_shape, np.float64))
    mp = np.stack([w[..., 0], -w[..., 2], w[..., 1]], -1)                # Blender -> camera axes
    p = np.radians(pitch_deg)
    c, s_ = np.cos(-p), np.sin(-p)
    R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    cam = np.einsum("ji,...j->...i", R, mp)                              # undo levelling (R^T)
    return cam[..., :2]


def procrustes_err(a, b):
    """Mean distance between 2D point sets a and b (..., 21, 2) after the best similarity
    transform of a onto b (no mirroring), in units of b's palm length."""
    a = a - a.mean(-2, keepdims=True)
    b0 = b - b.mean(-2, keepdims=True)
    # complex trick: best z = sum(conj(a) b) / sum(|a|^2), a rotation+scale
    za, zb = a[..., 0] + 1j * a[..., 1], b0[..., 0] + 1j * b0[..., 1]
    z = (np.conj(za) * zb).sum(-1, keepdims=True) / np.maximum((np.abs(za) ** 2).sum(-1, keepdims=True), 1e-12)
    d = np.abs(z * za - zb).mean(-1)
    palm = np.linalg.norm(b[..., 9, :] - b[..., 0, :], axis=-1)
    return d / np.maximum(palm, 1e-6)


def hand_scores(hand_quat, hand_shape, hand_conf, pitch_deg, idx, truth, fps):
    if truth is None:
        return None
    ok = truth["ok"][idx]
    if ok.sum() < 10:
        return None
    a2 = take_hand_2d(hand_quat, hand_shape, pitch_deg)
    e = procrustes_err(a2, truth["px"][idx])[ok]
    tracked = (np.asarray(hand_conf, np.float64) > 0.5)[ok] if hand_conf is not None else np.ones(ok.sum(), bool)
    a = curl(hand_shape)
    k30 = 30.0 / fps
    jit = np.abs(np.diff(a, 2, axis=0)) / (k30 ** 2)       # per 1/30 s
    both = ok[2:] & ok[1:-1] & ok[:-2]
    # wrist spins: turns faster than 900 deg/s (90 deg in 0.1 s) - real wrists rarely do.
    # Split by whether the hand is clearly seen: where it is, the picture backs the motion;
    # where it isn't, a spinning wrist is the solver chasing noise.
    from .filters import quat_angle, quat_to_mat
    q = np.asarray(hand_quat, np.float64)
    spin = np.degrees(quat_angle(q[1:], q[:-1])) * fps > 900          # (m-1, 2)
    seen2, hid2 = ok[1:] & ok[:-1], ~ok[1:] & ~ok[:-1]
    # wrist pops: judge.py's pop formula on the hand's pointing direction (wrist -> middle
    # knuckle), from the take; ranks configurations as the Blender judge's hand-bone pops do
    u = quat_to_mat(q)[..., :, 1]
    ang = np.degrees(np.arccos(np.clip((u[1:] * u[:-1]).sum(-1), -1, 1))) / k30
    wpop = np.maximum(np.abs(np.diff(ang, axis=0)) - 6, 0).mean() / k30
    return {"finger_err": float(np.nanmean(e)), "finger_p90": float(np.nanpercentile(e, 90)),
            "tracked": float(np.mean(tracked)),
            "finger_jit": float(np.nanmean(jit[both])) if both.any() else np.nan, "hand_frames": int(ok.sum()),
            "spin_seen": float(spin[seen2].mean()) if seen2.any() else np.nan,
            "spin_hidden": float(spin[hid2].mean()) if hid2.any() else np.nan, "wrist_pops": float(wpop)}


def raw_hand_err(trk, idx, truth):
    """MediaPipe's own 3D hand against its own 2D: how far its 3D fingers disagree with
    what it saw. The solver starts from that 3D; it is a floor, not a target."""
    hw = np.asarray(trk["hand_world"], np.float64)[idx]
    ok = truth["ok"][idx] & np.isfinite(hw).all((2, 3))
    if ok.sum() < 10:
        return None
    return float(np.nanmean(procrustes_err(hw[..., :2], truth["px"][idx])[ok]))


# ------------------------------------------------------------------ one take
def score(take, trk_full, idx=None, truth=None):
    """Score a take whose frame i shows full-rate track frame idx[i] (default: same frames).
    truth: cached (face_truth, hand_truth) for trk_full."""
    fps_src = float(trk_full["fps"])
    idx = np.arange(len(trk_full["pose_px"])) if idx is None else np.asarray(idx)
    ft, ht = truth if truth is not None else (face_truth(trk_full), hand_truth(trk_full))
    fps = float(take["fps"])
    f = face_scores(take["face"], take["face_names"], idx, ft, fps_src)
    h = hand_scores(take["hand_quat"], take["hand_shape"], take.get("hand_conf"),
                    float(take.get("camera_pitch_deg", 0.0)), idx, ht, fps)
    return {"face": f, "hands": h}


def score_raw(trk_full, idx=None, truth=None):
    """The raw tracker on the same frames: the face ceiling, the finger floor."""
    fps_src = float(trk_full["fps"])
    idx = np.arange(len(trk_full["pose_px"])) if idx is None else np.asarray(idx)
    ft, ht = truth if truth is not None else (face_truth(trk_full), hand_truth(trk_full))
    face, names = raw_face(trk_full)
    return {"face": face_scores(face[idx], names, idx, ft, fps_src),
            "hands": {"finger_err": raw_hand_err(trk_full, idx, ht)}}


HEAD = {"face": ("face", "blink_f1", "blink_recall", "blink_precision", "expr_r"),
        "hands": ("finger_err", "finger_p90", "tracked", "finger_jit", "wrist_pops", "spin_seen", "spin_hidden")}


def summarize(rows):
    """Mean of each number over the clips that have it: {key: (mean, clips)}."""
    def m(sect, k):
        v = [r[sect][k] for r in rows if r.get(sect) and r[sect].get(k) is not None and np.isfinite(r[sect][k])]
        return (float(np.mean(v)), len(v)) if v else (np.nan, 0)
    out = {k: m(sect, k) for sect, ks in HEAD.items() for k in ks}
    for k in ("blinks_true", "blinks_avatar", "blinks_false"):
        out[k] = sum(r["face"][k] for r in rows if r.get("face"))
    return out


def rescore_run(name, which=("live", "offline", "ref")):
    """Re-score the takes a judged stream run saved (reviews/stream/<name>/work/*.take.npz)
    with the current finejudge, without solving again. Returns {which: summary}."""
    import glob
    import json
    from .stream import ROOT, load_clip, resample_index
    res = json.load(open(os.path.join(ROOT, "reviews", "stream", name, "results.json")))["results"]
    rows = {w: [] for w in which}
    for r in res:
        trk, _ = load_clip(r["clip"])
        tr = (face_truth(trk), hand_truth(trk))
        n_src, fps_src = len(trk["pose_px"]), float(trk["fps"])
        for w in which:
            fs = glob.glob(os.path.join(ROOT, "reviews", "stream", name, "work", f"{r['clip']}_{r['fps']:g}_{w}.take.npz"))
            if not fs:
                continue
            t = dict(np.load(fs[0]))
            m = len(t["face"])
            idx = (np.arange(n_src) if w == "ref" and m == n_src
                   else resample_index(n_src, fps_src, r["fps"])[-m:])
            if w == "ref" and m != n_src:
                t["fps"] = np.float64(r["fps"])
            rows[w].append(score(t, trk, idx=idx, truth=tr))
    return {w: summarize(v) for w, v in rows.items() if v}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.finejudge", description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="*", help="score the offline solve of these clips (default: all)")
    ap.add_argument("--run", nargs="+", help="instead: re-score the takes saved by these judged stream runs")
    a = ap.parse_args(argv)
    if a.run:
        keys = ["face", "blink_f1", "expr_r", "finger_err", "finger_p90", "tracked", "finger_jit",
                "wrist_pops", "spin_seen", "spin_hidden"]
        print("run".ljust(30) + " ".join(k.rjust(11) for k in keys))
        for name in a.run:
            for w, sm in rescore_run(name).items():
                print(f"{name}:{w}".ljust(30) + " ".join(f"{sm[k][0]:11.3f}" for k in keys))
        return
    from .stream import TAKES, load_clip, offline_ref
    clips = a.clips or sorted(f[:-10] for f in os.listdir(TAKES) if f.endswith(".track.npz"))
    for c in clips:
        trk, sam = load_clip(c)
        take = offline_ref(c, trk, sam)
        tr = (face_truth(trk), hand_truth(trk))
        s, r = score(take, trk, truth=tr), score_raw(trk, truth=tr)
        f, h, rf, rh = s["face"], s["hands"], r["face"], r["hands"]
        line = f"{c:22s}"
        if f:
            line += (f" face {f['face']:.2f} (raw {rf['face']:.2f}) blinks {f['blinks_avatar']}/{f['blinks_true']} "
                     f"false {f['blinks_false']} F1 {f['blink_f1']:.2f} r {f['expr_r']:.2f} (raw {rf['expr_r']:.2f})")
        if h:
            line += (f" | fingers {h['finger_err']:.3f} (raw 3D {rh['finger_err'] or np.nan:.3f}) "
                     f"tracked {h['tracked']:.2f} jit {h['finger_jit']:.3f}")
        print(line, flush=True)


if __name__ == "__main__":
    main()
