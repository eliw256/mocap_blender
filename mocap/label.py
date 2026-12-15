"""Mark the moments that look wrong in the tuner's videos, then check who agrees with you.

  python -m mocap.label                 open the labeling page (http://localhost:8765)
  python -m mocap.label --report        how well the judge and Gemma match your marks

The page lists every video under reviews/tuning/*/videos. Step through a video, press a
key (or click the avatar) where it looks wrong, and when you have watched the whole video
press "Done" so the frames you did NOT mark count as clean. Labels are saved after every
change to reviews/labels/labels.json.

The report replays each reviewed video's solve to get the judge's per-frame penalty, and
asks Gemma about every frame you marked plus as many clean frames, so you see:
  - judge: where your marked moments rank among the judge's worst frames, and how many
    of them its worst windows would have caught
  - Gemma: how often it agrees there's a glitch at your marks (hit rate) and how often
    it calls a clean frame a glitch (false alarms)
Gemma answers are cached in reviews/labels/gemma_cache.json, so re-running is cheap.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import threading
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUNING = os.path.join(ROOT, "reviews", "tuning")
LABEL_DIR = os.path.join(ROOT, "reviews", "labels")
LABELS = os.path.join(LABEL_DIR, "labels.json")
GEMMA_CACHE = os.path.join(LABEL_DIR, "gemma_cache.json")
UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_ui.html")
NEAR = 6          # a mark and a detection within this many frames are the same moment
_lock = threading.Lock()


# ------------------------------------------------------------------ storage
def load_labels():
    if os.path.exists(LABELS):
        with open(LABELS) as fh:
            return json.load(fh)
    return {"videos": {}}


def save_labels(data):
    os.makedirs(LABEL_DIR, exist_ok=True)
    tmp = LABELS + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, LABELS)


def parse_video(rel):
    """'nov30/dance_trial51.mp4' -> (study, clip, variant). variant: baseline, trialN, compare."""
    study, name = rel.split("/", 1)
    m = re.match(r"(.+)_(baseline|compare|trial\d+)\.mp4$", name)
    if not m:
        return study, name[:-4], "other"
    return study, m.group(1), m.group(2)


def compare_trial(study):
    """The candidate shown on the right of a study's compare videos (the recommendation)."""
    rep = os.path.join(TUNING, study, "report.md")
    if os.path.exists(rep):
        m = re.search(r"(?:Recommendation|For review): trial (\d+)", open(rep).read())
        if m:
            return f"trial{m.group(1)}"
    return None


def list_videos():
    import cv2
    out = []
    for p in sorted(glob.glob(os.path.join(TUNING, "*", "videos", "*.mp4"))):
        rel = os.path.relpath(p, TUNING).replace(os.sep, "/").replace("/videos/", "/")
        study, clip, variant = parse_video(rel)
        cap = cv2.VideoCapture(p)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        out.append({"id": rel, "study": study, "clip": clip, "variant": variant, "fps": fps,
                    "frames": n, "mtime": os.path.getmtime(p),
                    "right": compare_trial(study) if variant == "compare" else None})
    return out


def video_path(rel):
    study, name = rel.split("/", 1)
    p = os.path.realpath(os.path.join(TUNING, study, "videos", name))
    if not p.startswith(os.path.realpath(TUNING) + os.sep) or not p.endswith(".mp4"):
        raise FileNotFoundError(rel)
    return p


# ------------------------------------------------------------------ web server
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            return self._send(200, open(UI, "rb").read(), "text/html; charset=utf-8")
        if u.path == "/api/videos":
            return self._send(200, list_videos())
        if u.path == "/api/labels":
            with _lock:
                return self._send(200, load_labels())
        if u.path.startswith("/video/"):
            try:
                return self._video(video_path(urllib.parse.unquote(u.path[len("/video/"):])))
            except FileNotFoundError:
                return self._send(404, {"error": "no such video"})
        self._send(404, {"error": "not found"})

    def _video(self, path):
        """Serve with HTTP range support, which browsers need to seek."""
        size = os.path.getsize(path)
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a) if a else max(0, size - int(b))
            end = int(b) if a and b else size - 1
            end = min(end, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as fh:
            fh.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/api/labels":
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        vid = body.get("video")
        if not vid:
            return self._send(400, {"error": "video missing"})
        video_path(vid)            # validates the id
        with _lock:
            data = load_labels()
            entry = {"marks": sorted(body.get("marks", []), key=lambda m: m["frame"]),
                     "done": bool(body.get("done")), "fps": body.get("fps"),
                     "right": body.get("right"), "updated": dt.datetime.now().isoformat(timespec="seconds")}
            if not entry["marks"] and not entry["done"]:
                data["videos"].pop(vid, None)
            else:
                data["videos"][vid] = entry
            save_labels(data)
        self._send(200, {"ok": True})


def serve(port):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[label] open http://localhost:{port}  (labels: {os.path.relpath(LABELS, ROOT)}; Ctrl+C to stop)",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ------------------------------------------------------------------ agreement report
def reviewed_units():
    """Flatten labels to the single (un-composited) videos they describe.
    Returns {(study, clip, variant): {"glitch": [frames], "done": bool, "parts": [...]}}"""
    data = load_labels()
    units = {}
    for vid, e in data["videos"].items():
        study, clip, variant = parse_video(vid)
        sides = {"whole": variant}
        if variant == "compare":
            sides = {"left": "baseline", "right": e.get("right") or compare_trial(study)}
        for side, var in sides.items():
            if not var:
                continue
            u = units.setdefault((study, clip, var), {"glitch": [], "parts": [], "done": False})
            u["done"] |= e["done"]
            for m in e["marks"]:
                if m.get("side", "whole") in (side, "both") or variant != "compare":
                    u["glitch"].append(int(m["frame"]))
                    u["parts"].append(m.get("part") or "")
    return units


def save_cache(cache):
    """Merge with what's on disk (another report may be running) and write atomically."""
    os.makedirs(LABEL_DIR, exist_ok=True)
    with _lock:
        try:
            disk = json.load(open(GEMMA_CACHE))
        except (OSError, ValueError):
            disk = {}
        merged = {**disk, **cache}
        tmp = f"{GEMMA_CACHE}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(merged, fh, indent=1)
        os.replace(tmp, GEMMA_CACHE)
    return merged


def unit_params(study, variant):
    from . import params
    if variant == "baseline":
        return dict(params.DEFAULTS)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.load_study(study_name=study, storage=f"sqlite:///{os.path.join(TUNING, study, 'study.db')}")
    t = st.trials[int(variant[5:])]
    return {**params.DEFAULTS, **t.params}


def judge_per_frame(clip, prm):
    import tempfile
    import shutil
    from .tune import evaluate_clip
    work = tempfile.mkdtemp(prefix="mocap_label_")
    try:
        return evaluate_clip(clip, prm, work)[1]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def clean_frames(n, marks, k, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    pool = [f for f in range(5, n - 5) if all(abs(f - m) > 3 * NEAR for m in marks)]
    return sorted(int(f) for f in rng.choice(pool, size=min(k, len(pool)), replace=False)) if pool else []


def report(use_gemma=True):
    import numpy as np
    from . import glitch_check
    units = {k: v for k, v in reviewed_units().items() if v["done"]}
    if not units:
        print("[label] no videos marked Done yet: watch one to the end in the labeling page and press Done")
        return
    try:
        cache = json.load(open(GEMMA_CACHE))
    except (OSError, ValueError):     # missing or half-written: start fresh, answers get re-asked
        cache = {}
    gem_ok = use_gemma and glitch_check.available()
    rows, J_pct, J_hit, J_tot, J_prec, G = [], [], 0, 0, [], {"hit": 0, "marks": 0, "fa": 0, "clean": 0}
    for (study, clip, var), u in sorted(units.items()):
        vpath = os.path.join(TUNING, study, "videos", f"{clip}_{var}.mp4")
        marks = sorted(set(u["glitch"]))
        print(f"[label] {study}/{clip} {var}: {len(marks)} marks; replaying the judge...", flush=True)
        pf = judge_per_frame(clip, unit_params(study, var))
        n = len(pf)
        # judge, threshold-free: the worst judge score near each mark, as a percentile
        near_max = np.array([pf[max(0, f - NEAR // 2):f + NEAR // 2 + 1].max() for f in range(n)])
        pct = [float((near_max < near_max[min(f, n - 1)]).mean()) for f in marks]
        # judge as a detector: its K worst windows, K = 2 x your marks (at least 3)
        K = max(3, 2 * len(marks))
        win = glitch_check.worst_windows(pf, K, min_gap=NEAR * 2)
        hit = sum(any(abs(f - w) <= NEAR for w in win) for f in marks)
        prec = sum(any(abs(w - f) <= NEAR for f in marks) for w in win) / max(1, len(win))
        J_pct += pct
        J_hit += hit
        J_tot += len(marks)
        J_prec.append(prec)
        row = {"unit": f"{study}/{clip} {var}", "marks": len(marks), "judge_pct": pct,
               "judge_hit": hit, "judge_prec": prec, "frames": n}
        # Gemma at your marks and at as many clean frames
        if gem_ok and os.path.exists(vpath):
            seed = zlib.crc32(f"{study}/{clip}/{var}".encode())     # same clean frames every run
            clean = clean_frames(n, marks, max(3, len(marks)), seed=seed)
            res = {}
            for f in marks + clean:
                key = f"{glitch_check.MODEL}|{study}/{clip}_{var}|{f}|{int(os.path.getmtime(vpath))}"
                if key not in cache:
                    cache[key] = glitch_check.ask(vpath, f)
                    cache = save_cache(cache)
                res[f] = bool(cache[key]["glitch"])
            row["gemma_hit"] = sum(res[f] for f in marks)
            row["gemma_fa"] = sum(res[f] for f in clean)
            row["gemma_clean"] = len(clean)
            G["hit"] += row["gemma_hit"]
            G["marks"] += len(marks)
            G["fa"] += row["gemma_fa"]
            G["clean"] += len(clean)
        rows.append(row)
    write_report(rows, J_pct, J_hit, J_tot, J_prec, G, gem_ok)


def write_report(rows, J_pct, J_hit, J_tot, J_prec, G, gem_ok):
    import numpy as np
    L = ["# Your marks vs. the judge and Gemma", "",
         f"{len(rows)} reviewed videos, {J_tot} moments you marked as wrong. "
         "Only videos you pressed Done on count, so unmarked frames there are treated as clean.", ""]
    if J_tot:
        L += ["## Judge", "",
              f"- Your marked moments sit, on median, in the judge's worst **{1 - np.median(J_pct):.0%}** of frames "
              "(100% = it thought they were fine; a few % = it agrees they're among the worst).",
              f"- Its worst windows caught **{J_hit}/{J_tot}** of your marks; "
              f"**{np.mean(J_prec):.0%}** of those windows were moments you marked (the rest it flagged and you didn't).", ""]
    if gem_ok and G["marks"]:
        L += ["## Gemma", "",
              f"- Agreed there was a glitch at **{G['hit']}/{G['marks']}** of your marks.",
              f"- Called **{G['fa']}/{G['clean']}** clean moments a glitch (false alarms).", ""]
    elif not gem_ok:
        L += ["Gemma was skipped or not reachable.", ""]
    L += ["## Per video", "", "| video | frames | your marks | judge rank (median worst %) | judge caught | Gemma hits | Gemma false alarms |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        jp = f"{1 - np.median(r['judge_pct']):.0%}" if r["judge_pct"] else "-"
        gh = f"{r['gemma_hit']}/{r['marks']}" if "gemma_hit" in r else "-"
        gf = f"{r['gemma_fa']}/{r['gemma_clean']}" if "gemma_fa" in r else "-"
        L.append(f"| {r['unit']} | {r['frames']} | {r['marks']} | {jp} | {r['judge_hit']}/{r['marks']} | {gh} | {gf} |")
    os.makedirs(LABEL_DIR, exist_ok=True)
    out = os.path.join(LABEL_DIR, "report.md")
    with open(out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[label] written: {os.path.relpath(out, ROOT)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.label", description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--report", action="store_true", help="compare your marks with the judge and Gemma")
    ap.add_argument("--no-gemma", action="store_true")
    a = ap.parse_args(argv)
    if a.report:
        return report(use_gemma=not a.no_gemma)
    serve(a.port)


if __name__ == "__main__":
    main()
