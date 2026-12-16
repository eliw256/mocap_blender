"""Live viewport: camera (or a video played as one) -> trackers -> zero-lag solver, shown
in a browser and readable by agents, frame by frame.

  python -m mocap.live                          webcam 0 at 10 fps, http://localhost:8770
  python -m mocap.live --video stock_videos/dance.mp4 --loop
  python -m mocap.live --camera 1 --fps 10 --port 8770

For people: open http://localhost:8770 - the camera image with the tracked 2D overlay,
the solved 3D skeleton from the front and the side, and per-stage timings.

For agents (and scripts), plain HTTP and files:
  GET /frame.json         the newest frame: timings, latency, drops, solved joints...
  GET /frame.jpg          the newest camera image with the 2D overlay
  GET /history.json?n=50  the last n frames' timing summaries
  reviews/live/<run>/frames.jsonl   every processed frame, one JSON object per line

The loop always works on the NEWEST captured frame; frames that arrive while it is busy
are dropped and counted, so the numbers show what live really costs. The solver is the
causal (zero-lag) one from mocap/stream.py; the avatar retarget is not in the loop yet.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
# MediaPipe pose skeleton, for the 2D overlay
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30), (15, 19), (16, 20), (0, 11), (0, 12)]


# ------------------------------------------------------------------ capture
class Capture(threading.Thread):
    """Keeps only the newest frame. A camera delivers at its own pace; a video file is
    paced to `fps` in real time (as a camera would be)."""

    def __init__(self, camera, video, fps, max_side, loop):
        super().__init__(daemon=True)
        self.camera, self.video, self.fps, self.max_side, self.loop = camera, video, fps, max_side, loop
        self.lock = threading.Lock()
        self.latest = None            # (seq, capture_time, rgb frame)
        self.seq = 0
        self.done = False
        self.size = None
        self.error = None

    def _put(self, frame):
        with self.lock:
            self.seq += 1
            self.latest = (self.seq, time.time(), frame)

    def _scale(self, rgb):
        h, w = rgb.shape[:2]
        s = min(1.0, self.max_side / max(w, h))
        if s < 1:
            rgb = cv2.resize(rgb, (int(round(w * s)) // 2 * 2, int(round(h * s)) // 2 * 2), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(rgb)

    def run(self):
        try:
            if self.video:
                self._run_video()
            else:
                self._run_camera()
        except Exception as e:                       # surfaced in /frame.json
            self.error = repr(e)
        self.done = True

    def _run_camera(self):
        cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            raise RuntimeError(f"camera {self.camera} did not open")
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        period = 1.0 / self.fps
        nxt = time.time()
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            now = time.time()
            if now < nxt:                            # the camera may run faster than fps
                continue
            nxt = max(nxt + period, now - period)
            frame = self._scale(bgr[..., ::-1])
            self.size = frame.shape[1::-1]
            self._put(frame)

    def _run_video(self):
        from .video import probe, read_frames
        info = probe(self.video)
        while True:
            t0 = time.time()
            for k, (_i, frame) in enumerate(read_frames(info, self.max_side, 0, None, 3, out_fps=self.fps)):
                self.size = frame.shape[1::-1]
                wait = t0 + k / self.fps - time.time()
                if wait > 0:
                    time.sleep(wait)
                self._put(frame)
            if not self.loop:
                break


# ------------------------------------------------------------------ processing
class Live:
    def __init__(self, cap, fps, run_dir, window):
        self.cap, self.fps, self.run_dir = cap, fps, run_dir
        self.window = window
        self.latest = {"status": "starting"}
        self.jpg = None
        self.history = collections.deque(maxlen=600)
        self.lock = threading.Lock()
        self.log = open(os.path.join(run_dir, "frames.jsonl"), "a")

    def run(self):
        from .stream import CausalSolver
        from .track import ARKIT, FrameTracker
        from . import params
        while self.cap.size is None and not self.cap.done:
            time.sleep(0.05)
        if self.cap.size is None:
            self._set({"status": "no frames", "error": self.cap.error})
            return
        W, H = self.cap.size
        tracker = FrameTracker(W, H, gpu=False, timing=True)       # MediaPipe's GPU path fails on Linux here
        params.load({})
        solver = CausalSolver(window=self.window)
        static = {"fps": np.float64(self.fps), "size": np.array([W, H]), "src_size": np.array([W, H]),
                  "video": "", "arkit": np.array(ARKIT)}
        solver.reset(static, self.fps)
        last_seq, processed, dropped, last_ms = 0, 0, 0, 0
        t_start = time.time()
        rate = None
        prev_done = None
        while True:
            with self.cap.lock:
                item = self.cap.latest
            if item is None or item[0] == last_seq:
                if self.cap.done:
                    self._set({**self.latest, "status": "source ended", "error": self.cap.error})
                    return
                time.sleep(0.003)
                continue
            seq, t_cap, frame = item
            dropped += max(0, seq - last_seq - 1) if last_seq else 0
            last_seq = seq
            t0 = time.perf_counter()
            t_ms = max(last_ms + 1, int((t_cap - t_start) * 1000) + 1)   # MediaPipe needs strictly increasing
            last_ms = t_ms
            res = tracker(frame, t_ms)
            ms = dict(tracker.last_ms)
            t1 = time.perf_counter()
            emitted = solver.push(res, None)
            ms["solve"] = (time.perf_counter() - t1) * 1e3
            ms["total"] = (time.perf_counter() - t0) * 1e3
            t_done = time.time()
            processed += 1
            if prev_done is not None:
                inst = 1.0 / max(t_done - prev_done, 1e-6)
                rate = inst if rate is None else 0.8 * rate + 0.2 * inst
            prev_done = t_done
            rec = self._record(seq, processed, dropped, t_cap, t_done, t_start, ms, rate, res, emitted, W, H)
            jpg = self._overlay(frame, res, rec)
            with self.lock:
                self.latest, self.jpg = rec, jpg
                self.history.append({k: rec[k] for k in ("frame", "t", "latency_ms", "ms", "fps", "dropped", "person")})
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()

    def _record(self, seq, processed, dropped, t_cap, t_done, t_start, ms, rate, res, emitted, W, H):
        px = res["pose_px"]
        person = bool(np.isfinite(px[0, 0]))
        rec = {"status": "running", "frame": seq, "processed": processed, "dropped": dropped,
               "t": round(t_cap - t_start, 3), "latency_ms": round((t_done - t_cap) * 1e3, 1),
               "fps": round(rate, 2) if rate else None, "target_fps": self.fps,
               "ms": {k: round(v, 1) for k, v in ms.items()}, "person": person, "size": [W, H],
               "pose_2d": np.round(np.nan_to_num(px[:, [0, 1, 3]], nan=-1), 1).tolist() if person else None,
               "hands_seen": [bool(s > 0) for s in res["hand_score"]],
               "face_seen": bool(np.isfinite(res["face_bs"][0])),
               "solved": None}
        if emitted:
            _f, fr = emitted[-1]
            rec["solved"] = {"joints": np.round(fr["joints"].astype(float), 3).tolist(),     # Blender axes, m
                             "root": np.round(fr["root"].astype(float), 3).tolist(),
                             "head_quat": np.round(fr["head_quat"].astype(float), 3).tolist(),
                             "contacts": np.round(fr["contacts"].astype(float), 2).tolist(),
                             "joint_conf": np.round(fr["joint_conf"].astype(float), 2).tolist()}
        return rec

    def _overlay(self, rgb, res, rec):
        img = np.ascontiguousarray(rgb[..., ::-1])
        px = res["pose_px"]
        if rec["person"]:
            for a, b in BONES:
                if px[a, 3] > 0.3 and px[b, 3] > 0.3:
                    cv2.line(img, tuple(int(v) for v in px[a, :2]), tuple(int(v) for v in px[b, :2]), (80, 220, 255), 2,
                             cv2.LINE_AA)
            for side, col in ((0, (90, 200, 90)), (1, (220, 120, 80))):
                h = res["hand_px"][side]
                if np.isfinite(h[0, 0]):
                    for p in h[:, :2]:
                        cv2.circle(img, (int(p[0]), int(p[1])), 2, col, -1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    def _set(self, rec):
        with self.lock:
            self.latest = rec


# ------------------------------------------------------------------ server
def make_handler(live):
    page_path = os.path.join(HERE, "live_viewer.html")       # read per request: edits apply on reload

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(open(page_path, "rb").read(), "text/html; charset=utf-8")
            if u.path == "/frame.json":
                with live.lock:
                    body = json.dumps(live.latest).encode()
                return self._send(body, "application/json")
            if u.path == "/frame.jpg":
                with live.lock:
                    jpg = live.jpg
                return self._send(jpg, "image/jpeg") if jpg else self._send(b"no frame yet", "text/plain", 503)
            if u.path == "/history.json":
                n = int(urllib.parse.parse_qs(u.query).get("n", ["50"])[0])
                with live.lock:
                    body = json.dumps(list(live.history)[-n:]).encode()
                return self._send(body, "application/json")
            self._send(b"not found", "text/plain", 404)
    return H


def main():
    ap = argparse.ArgumentParser(prog="mocap.live", description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="play a video file as the camera instead")
    ap.add_argument("--loop", action="store_true", help="with --video: start over at the end")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--window", type=float, default=3.0, help="seconds of history the causal solver re-solves")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    run = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(ROOT, "reviews", "live", run)
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run_dir, "config.json"), "w"), indent=1)
    cap = Capture(a.camera, a.video, a.fps, a.max_side, a.loop)
    cap.start()
    live = Live(cap, a.fps, run_dir, a.window)
    threading.Thread(target=live.run, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(live))
    print(f"[live] http://{a.host}:{a.port}  (frames.json log: {run_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
