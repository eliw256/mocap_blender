"""Gemma as a second pair of eyes on a take: does the avatar strike the same pose as the person?

  python -m mocap.gemma_review dance                     review takes/dance.take.npz
  python -m mocap.gemma_review dance --frames 32         more sample frames
  python -m mocap.gemma_review dance --take other.take.npz --label v5
                                                         review a different solve of the same clip
  python -m mocap.gemma_review --compare reviews/dance/v4.json reviews/dance/v5.json

Writes reviews/<clip>/<label>.json + .md and a contact sheet of the worst frames.

Why describe-then-compare instead of asking "do these match?"
A 7.5B vision model asked to score a side-by-side pair rates nearly everything 5/5, even
a deliberately mismatched pair (avatar side-on, arms forward vs. a dancer facing the
camera, arms out). Asked to *describe* one figure at a time with a fixed vocabulary, its
answers are consistent, and the comparison happens in code. Every run also scores a
control: the same source frames against avatar frames from elsewhere in the clip. If
real pairs don't disagree clearly less than the control, the review means nothing and
the report says so.

Sides are named by the image (left/right side of the picture), never by the figure's own
left/right, which small models mix up. The avatar is rendered facing the camera like the
person, so image sides correspond in both panels.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("MOCAP_REVIEW_MODEL", "gemma4:e4b")
THINK = os.environ.get("MOCAP_REVIEW_THINK", "0") == "1"

# Ordered vocabularies: the distance between two answers is their index distance, so
# "raised" vs. "above head" is a small miss and "above head" vs. "down" a big one.
ARM_HEIGHT = ["above head", "raised above shoulder", "out at shoulder height",
              "lowered diagonally", "hanging down"]
ARM_REACH = ["across the body", "in front of the body", "out to the side", "behind the body"]
ELBOW = ["straight", "slightly bent", "sharply bent"]
STANCE = ["feet together", "about hip width", "wide apart", "one foot lifted", "sitting"]
KNEES = ["straight", "slightly bent", "deeply bent"]
LEAN = ["leaning toward image left", "upright", "leaning toward image right"]
BEND = ["bent forward", "upright", "leaning back"]
FACING = ["turned toward image left", "facing the camera", "turned toward image right",
          "back to the camera"]
HEAD = ["looking down", "level", "looking up"]

FIELDS = {  # field -> (vocabulary, ordered?, weight, solver area it points at)
    "arm_on_image_left_height":   (ARM_HEIGHT, True, 1.0, "arms"),
    "arm_on_image_left_reach":    (ARM_REACH, False, 0.7, "arms"),
    "arm_on_image_left_elbow":    (ELBOW, True, 0.5, "arms"),
    "arm_on_image_right_height":  (ARM_HEIGHT, True, 1.0, "arms"),
    "arm_on_image_right_reach":   (ARM_REACH, False, 0.7, "arms"),
    "arm_on_image_right_elbow":   (ELBOW, True, 0.5, "arms"),
    "stance":                     (STANCE, False, 0.8, "legs"),
    "knees":                      (KNEES, True, 0.5, "legs"),
    "side_lean":                  (LEAN, True, 0.6, "torso"),
    "forward_bend":               (BEND, True, 0.6, "torso"),
    "facing":                     (FACING, False, 1.0, "facing"),
    "head":                       (HEAD, True, 0.4, "head"),
}
NOT_VISIBLE = "not visible"
LEG_FIELDS = {"stance", "knees"}

# Where to look in the code when an area disagrees.
AREA_HINTS = {
    "arms": "solve.py solve_body / lift_from_2d (arm directions, depth), vrc_mocap.py arm retarget + face-contact IK",
    "legs": "solve.py solve_body leg priors + solve_root grounding, vrc_mocap.py foot lock / leg IK",
    "torso": "solve.py body_frame / level_camera (camera tilt), torso frame in vrc_mocap.py",
    "facing": "solve.py fix_pose_flips / apply_sam3d (left-right flips, hip yaw)",
    "head": "solve.py solve_head (face vs. body yaw fallback)",
}

VISIBILITY = {"arm_on_image_left_visible": [f for f in FIELDS if f.startswith("arm_on_image_left")],
              "arm_on_image_right_visible": [f for f in FIELDS if f.startswith("arm_on_image_right")],
              "legs_visible": sorted(LEG_FIELDS)}

PROMPT = """This picture shows one {who}. Describe its pose.
First say which body parts are in the picture (true/false). Then, for every field, pick the
allowed answer that fits best, even for parts you marked as not visible (those are ignored).
Name arms by which SIDE OF THE PICTURE they are on (image left / image right), not by the
figure's own left or right. Ignore clothing, style and body proportions.

Allowed answers:
{choices}"""


def _prompt(who):
    choices = "\n".join(f"- {f}: " + " | ".join(v[0]) for f, v in FIELDS.items())
    return PROMPT.format(who=who, choices=choices)


def _schema():
    props = {v: {"type": "boolean"} for v in VISIBILITY}
    for f, (vocab, *_rest) in FIELDS.items():
        props[f] = {"type": "string", "enum": vocab}
    return {"type": "object", "properties": props, "required": list(props)}


def ask_gemma(img_bgr, who, retries=2):
    ok, jpg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    body = {"model": MODEL, "stream": False, "think": THINK, "format": _schema(),
            "options": {"temperature": 0, "num_predict": 4000 if THINK else 400},
            "messages": [{"role": "user", "content": _prompt(who),
                          "images": [base64.b64encode(jpg.tobytes()).decode()]}]}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(retries + 1):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=180))
            out = json.loads(r["message"]["content"])
            hidden = {f for v, fs in VISIBILITY.items() if out.get(v) is False for f in fs}
            return {f: NOT_VISIBLE if f in hidden else out.get(f, NOT_VISIBLE) for f in FIELDS}
        except Exception as e:  # malformed JSON or a transient server error
            if attempt == retries:
                raise RuntimeError(f"Gemma request failed: {e}") from e
            time.sleep(1)


def disagreement(a, b):
    """Per-field mismatch in [0, 1] (None where either side can't see the part)."""
    out = {}
    for f, (vocab, ordered, _w, _area) in FIELDS.items():
        if a[f] == NOT_VISIBLE or b[f] == NOT_VISIBLE:
            out[f] = None
        elif ordered:
            out[f] = abs(vocab.index(a[f]) - vocab.index(b[f])) / (len(vocab) - 1)
        else:
            out[f] = 0.0 if a[f] == b[f] else 1.0
    return out


def frame_score(d):
    num = sum(FIELDS[f][2] * v for f, v in d.items() if v is not None)
    den = sum(FIELDS[f][2] for f, v in d.items() if v is not None)
    return num / den if den else None


# ------------------------------------------------------------------ frames and crops
def read_frames(video, idxs):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    out = {}
    for i in sorted(set(idxs)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            out[i] = fr
    cap.release()
    return out


def _fit(img, h=512):
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def crop_person(frame, pose_px, track_size):
    """Box around the tracked body joints (in tracking pixels, rescaled to this frame)."""
    H, W = frame.shape[:2]
    sx, sy = W / track_size[0], H / track_size[1]
    p = pose_px[:, :2] * [sx, sy]
    vis = pose_px[:, 3] > 0.3
    if vis.sum() < 4:
        return _fit(frame)
    x0, y0 = p[vis].min(0)
    x1, y1 = p[vis].max(0)
    pad = 0.18 * max(x1 - x0, y1 - y0)
    x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad * 1.4))  # extra room for hair/hands
    x1, y1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
    return _fit(frame[y0:y1, x0:x1])


def crop_avatar(frame):
    """The preview background is flat per row (wall, then floor): anything that differs
    from its row's median is avatar."""
    g = frame.astype(np.int16)
    diff = np.abs(g - np.median(g, axis=1, keepdims=True)).max(2) > 14
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(diff)
    if len(xs) < 50:
        return _fit(frame)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(0.12 * max(x1 - x0, y1 - y0))
    H, W = frame.shape[:2]
    return _fit(frame[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)])


# ------------------------------------------------------------------ inputs
def resolve_video(stored, clip):
    """Takes made on another machine store that machine's path; fall back to stock_videos/."""
    for cand in (str(stored), os.path.join(ROOT, "stock_videos", os.path.basename(str(stored))),
                 os.path.join(ROOT, "stock_videos", clip + ".mp4")):
        if os.path.exists(cand):
            return cand
    sys.exit(f"source video not found (take says {stored})")


def render_preview(take, out_mp4, blend, profile):
    from .devices import blender_exe
    cmd = [blender_exe(), "-b", blend, "--python", os.path.join(ROOT, "blender", "vrc_mocap.py"),
           "--", "apply", "--take", take, "--profile", profile, "--preview", out_mp4,
           "--preview-size", "540x960"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(out_mp4):
        sys.exit("preview render failed:\n" + (p.stdout + p.stderr)[-2000:])


def pick_frames(take, n_uniform, n_motion):
    """Evenly spaced frames plus the frames where the solved body moves fastest (where
    flips and pops show up)."""
    n = int(take["n"])
    idx = set(np.linspace(3, n - 4, n_uniform).astype(int).tolist())
    j = take["joints"]
    speed = np.linalg.norm(np.diff(j[:, 11:29], axis=0), axis=2).sum(1)
    for i in np.argsort(speed)[::-1]:
        if len(idx) >= n_uniform + n_motion:
            break
        if all(abs(i - k) > 6 for k in idx):
            idx.add(int(i))
    return sorted(idx)


# ------------------------------------------------------------------ review
def review(clip, take_path, body_mp4, label, n_frames, n_motion, out_dir, log=print):
    take = np.load(take_path)
    track = np.load(take_path.replace(".take.npz", ".track.npz"))
    video = resolve_video(take["video"], clip)
    idxs = pick_frames(take, n_frames, n_motion)
    n = int(take["n"])
    # Control: the same source frames against avatar frames a third of the clip away.
    ctrl = {i: (i + n // 3) % n for i in idxs}
    src = read_frames(video, idxs)
    av = read_frames(body_mp4, idxs + list(ctrl.values()))

    desc_src, desc_av, rows = {}, {}, []
    t0 = time.time()
    for k, i in enumerate(idxs):
        if i not in src or i not in av:
            continue
        desc_src[i] = ask_gemma(crop_person(src[i], track["pose_px"][i], track["size"]), "real person")
        for j in (i, ctrl[i]):
            if j not in desc_av and j in av:
                desc_av[j] = ask_gemma(crop_avatar(av[j]), "cartoon character")
        d = disagreement(desc_src[i], desc_av[i])
        dc = disagreement(desc_src[i], desc_av[ctrl[i]]) if ctrl[i] in desc_av else None
        rows.append({"frame": i, "time_s": round(i / float(take["fps"]), 2), "score": frame_score(d),
                     "control_score": frame_score(dc) if dc else None, "fields": d,
                     "person": desc_src[i], "avatar": desc_av[i]})
        log(f"[review] {k + 1}/{len(idxs)} frame {i}: mismatch {rows[-1]['score']:.2f}"
            f" (control {rows[-1]['control_score'] or 0:.2f})")
    log(f"[review] {len(rows)} frames in {time.time() - t0:.0f}s")

    real = [r["score"] for r in rows if r["score"] is not None]
    ctrl_s = [r["control_score"] for r in rows if r["control_score"] is not None]
    areas = {}
    for f, (_v, _o, _w, area) in FIELDS.items():
        vals = [r["fields"][f] for r in rows if r["fields"][f] is not None]
        if vals:
            a = areas.setdefault(area, [])
            a.extend(vals)
    summary = {
        "clip": clip, "label": label, "take": os.path.relpath(take_path, ROOT), "model": MODEL,
        "frames": len(rows), "mismatch": float(np.mean(real)) if real else None,
        "control_mismatch": float(np.mean(ctrl_s)) if ctrl_s else None,
        "areas": {a: float(np.mean(v)) for a, v in areas.items()},
        "fields": {f: float(np.mean(vs)) for f in FIELDS
                   if (vs := [r["fields"][f] for r in rows if r["fields"][f] is not None])},
    }
    summary["separation"] = (summary["control_mismatch"] - summary["mismatch"]
                             if real and ctrl_s else None)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, label)
    with open(base + ".json", "w") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=1)
    worst = sorted([r for r in rows if r["score"] is not None], key=lambda r: -r["score"])[:6]
    sheet = contact_sheet(worst, src, av, track, base + "_worst.jpg")
    write_markdown(summary, rows, worst, base + ".md", sheet)
    return summary


def contact_sheet(worst, src, av, track, path):
    tiles = []
    for r in worst:
        i = r["frame"]
        a = crop_person(src[i], track["pose_px"][i], track["size"])
        b = crop_avatar(av[i])
        t = np.hstack([_fit(a, 360), _fit(b, 360)])
        cv2.putText(t, f"frame {i}  mismatch {r['score']:.2f}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
    if not tiles:
        return None
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 4, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    rows = [np.hstack(tiles[k:k + 2]) if k + 1 < len(tiles) else
            np.hstack([tiles[k], np.zeros_like(tiles[k])]) for k in range(0, len(tiles), 2)]
    cv2.imwrite(path, np.vstack(rows))
    return path


def write_markdown(s, rows, worst, path, sheet):
    trust = s["separation"] is not None and s["separation"] > 0.08
    L = [f"# Gemma review: {s['clip']} ({s['label']})", "",
         f"Take `{s['take']}`, {s['frames']} frames, model `{s['model']}`.", "",
         f"- **Pose mismatch: {s['mismatch']:.3f}** (0 = Gemma describes person and avatar identically)",
         f"- Control (avatar frames from elsewhere in the clip): {s['control_mismatch']:.3f}",
         f"- Separation: {s['separation']:+.3f} "
         + ("— the reviewer can tell matching frames from non-matching ones."
            if trust else "— **too small: Gemma can't tell real pairs from shuffled ones here, "
                          "so don't tune against this clip's score.**"), "",
         "## By area (higher = worse)", "", "| area | mismatch | where to look |", "|---|---|---|"]
    for a, v in sorted(s["areas"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {a} | {v:.2f} | {AREA_HINTS[a]} |")
    L += ["", "## Worst frames", ""]
    if sheet:
        L += [f"![worst frames]({os.path.basename(sheet)})", ""]
    for r in worst:
        diffs = [f"{f}: person *{r['person'][f]}*, avatar *{r['avatar'][f]}*"
                 for f, v in r["fields"].items() if v]
        L.append(f"- **frame {r['frame']}** ({r['time_s']} s, mismatch {r['score']:.2f}): "
                 + "; ".join(diffs))
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def compare(paths):
    data = [json.load(open(p))["summary"] for p in paths]
    areas = sorted({a for d in data for a in d["areas"]})
    print(f"{'':24s}" + "".join(f"{d['label']:>12s}" for d in data))
    for key in ("mismatch", "control_mismatch", "separation"):
        print(f"{key:24s}" + "".join(f"{d[key]:12.3f}" for d in data))
    for a in areas:
        print(f"  {a:22s}" + "".join(f"{d['areas'].get(a, float('nan')):12.3f}" for d in data))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.gemma_review", description=__doc__.split("\n")[0])
    ap.add_argument("clip", nargs="?", help="clip name, e.g. dance (uses takes/<clip>.take.npz)")
    ap.add_argument("--take", help="take to review (default takes/<clip>.take.npz)")
    ap.add_argument("--render", help="existing body preview mp4 for that take (skips rendering)")
    ap.add_argument("--label", default="current")
    ap.add_argument("--frames", type=int, default=24, help="evenly spaced frames")
    ap.add_argument("--motion-frames", type=int, default=8, help="extra frames at fastest motion")
    ap.add_argument("--blend", default=os.path.join(ROOT, "skip4D_Chibi_Base_MAMMAL_V1.2.1.blend"))
    ap.add_argument("--profile", default=os.path.join(ROOT, "profiles", "skip4d_chibi.json"))
    ap.add_argument("--compare", nargs="+", metavar="JSON", help="compare saved reviews")
    a = ap.parse_args(argv)
    if a.compare:
        return compare(a.compare)
    if not a.clip:
        ap.error("clip name required")
    take = os.path.abspath(a.take or os.path.join(ROOT, "takes", f"{a.clip}.take.npz"))
    out_dir = os.path.join(ROOT, "reviews", a.clip)
    os.makedirs(out_dir, exist_ok=True)
    body = a.render
    if not body:
        # Always render from the take under review, so the avatar matches the solve.
        body = os.path.join(out_dir, f"{a.label}_body.mp4")
        print(f"[review] rendering avatar preview -> {os.path.relpath(body, ROOT)}")
        render_preview(take, body, a.blend, a.profile)
    s = review(a.clip, take, body, a.label, a.frames, a.motion_frames, out_dir)
    print(f"[review] mismatch {s['mismatch']:.3f}, control {s['control_mismatch']:.3f}, "
          f"separation {s['separation']:+.3f}")
    print(f"[review] areas: " + ", ".join(f"{k} {v:.2f}" for k, v in
                                          sorted(s['areas'].items(), key=lambda kv: -kv[1])))
    print(f"[review] report: reviews/{a.clip}/{a.label}.md")


if __name__ == "__main__":
    main()
