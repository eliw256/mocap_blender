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
  GET /window.npz?after=N the last 3 s of solved frames as a take (Blender live link)
  GET /avatar?frame=N&ms=X Blender reports the frame it showed (shown in /frame.json)
  GET /control?action=pause|play|toggle|step|seek&value=SECONDS|speed&value=X|loop&value=0/1
                          playback, with --video
  reviews/live/<run>/frames.jsonl   every processed frame, one JSON object per line

The loop always works on the NEWEST captured frame; frames that arrive while it is busy
are dropped and counted, so the numbers show what live really costs. The solver is the
causal (zero-lag) one from mocap/stream.py; the avatar retarget is not in the loop yet.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import io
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
        self.latest = None            # (seq, capture_time, rgb frame, video time, epoch)
        self.seq = 0
        self.done = False
        self.size = None
        self.error = None
        # playback (video sources only)
        self.paused, self.speed, self.seek_to, self.steps = False, 1.0, None, 0
        self.epoch = 0                # +1 at every seek or loop: the stream is not continuous there
        self.pos, self.duration = 0.0, None
        self.ended = False

    def _put(self, frame, pos=None):
        with self.lock:
            self.seq += 1
            self.pos = pos if pos is not None else self.pos
            self.latest = (self.seq, time.time(), frame, pos, self.epoch)

    def control(self, action, value=None):
        """play | pause | toggle | step | seek (seconds) | speed (x) | loop (0/1). Video only."""
        if not self.video:
            return {"error": "playback controls need --video"}
        with self.lock:
            if action == "play":
                self.paused = False
            elif action == "pause":
                self.paused = True
            elif action == "toggle":
                self.paused = not self.paused
            elif action == "step":
                self.paused, self.steps = True, self.steps + 1
            elif action == "seek":
                self.seek_to = min(max(0.0, float(value)), max(0.0, (self.duration or 0) - 1.0 / self.fps))
            elif action == "speed":
                self.speed = min(4.0, max(0.1, float(value)))
            elif action == "loop":
                self.loop = str(value) in ("1", "true", "on")
            else:
                return {"error": f"unknown action {action!r}"}
        return self.status()

    def status(self):
        if not self.video:
            return {"kind": "camera", "camera": self.camera}
        return {"kind": "video", "file": os.path.basename(self.video), "position": round(self.pos, 2),
                "duration": round(self.duration, 2) if self.duration else None, "paused": self.paused,
                "speed": self.speed, "loop": self.loop, "ended": self.ended}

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
        self.duration = info.duration or info.n_frames / info.fps
        start = 0.0
        while True:
            seek = None
            due = time.time()
            for k, (_i, frame) in enumerate(read_frames(info, self.max_side, int(round(start * info.fps)), None, 3,
                                                       out_fps=self.fps)):
                self.size = frame.shape[1::-1]
                # wait while paused (a step lets one frame through), and for this frame's turn
                while True:
                    with self.lock:
                        if self.seek_to is not None:
                            seek, self.seek_to = self.seek_to, None
                            break
                        if not self.paused:
                            break
                        if self.steps:
                            self.steps -= 1
                            break
                    time.sleep(0.02)
                    due = time.time()
                if seek is not None:
                    break
                wait = due - time.time()
                if wait > 0:
                    time.sleep(wait)
                due = max(due, time.time() - 0.5) + 1.0 / (self.fps * self.speed)
                self._put(frame, start + k / self.fps)
            if seek is None and not self.loop:
                # at the end: hold the last frame until someone seeks (or turns loop on)
                self.ended = True
                while seek is None:
                    with self.lock:
                        if self.seek_to is not None:
                            seek, self.seek_to = self.seek_to, None
                        elif self.loop:
                            seek = 0.0
                    time.sleep(0.05)
                self.ended = False
            start = seek if seek is not None else 0.0
            with self.lock:
                self.epoch += 1


# ------------------------------------------------------------------ processing
class Live:
    def __init__(self, cap, fps, run_dir, window, hands="holistic", parallel=True, pose_model="full",
                 pipeline=True):
        self.cap, self.fps, self.run_dir, self.hands, self.parallel = cap, fps, run_dir, hands, parallel
        self.pose_model, self.pipeline = pose_model, pipeline
        self.window = window
        self.latest = {"status": "starting"}
        self.jpg = None
        self.history = collections.deque(maxlen=600)
        self.take_frames = collections.deque(maxlen=int(round(3.0 * fps)))   # for the Blender link
        self.take_static = {}
        self.take_seq = 0
        self.avatar = None             # what Blender reported last (GET /avatar?...)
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
        # MediaPipe's GPU path fails on Linux here; for the hands choice see FrameTracker
        tracker = FrameTracker(W, H, gpu=False, timing=True, hands=self.hands, parallel=self.parallel,
                               pose_model=self.pose_model)
        params.load({})
        solver = CausalSolver(window=self.window)
        static = {"fps": np.float64(self.fps), "size": np.array([W, H]), "src_size": np.array([W, H]),
                  "video": "", "arkit": np.array(ARKIT)}
        solver.reset(static, self.fps)
        self._t_start = time.time()
        # Pipeline: this thread tracks; a second one solves, so the tracker can start on
        # the next frame while the last one is being solved (the solver is ~30 ms of small
        # numpy calls; with tracking ~60 ms a frame otherwise waits ~half a frame interval).
        import queue
        q = queue.Queue(maxsize=2)
        state = {"processed": 0, "rate": None, "prev_done": None, "epoch": 0}

        def finish(item):
            seq, t_cap, frame, vpos, epoch, res, ms, t0, dropped = item
            if epoch != state["epoch"]:            # seek or loop: start the solver afresh
                solver.reset(static, self.fps)
                with self.lock:
                    self.take_frames.clear()
                state["epoch"] = epoch
            t1 = time.perf_counter()
            emitted = solver.push(res, None)
            ms["solve"] = (time.perf_counter() - t1) * 1e3
            ms["total"] = (time.perf_counter() - t0) * 1e3
            t_done = time.time()
            state["processed"] += 1
            if state["prev_done"] is not None:
                inst = 1.0 / max(t_done - state["prev_done"], 1e-6)
                state["rate"] = inst if state["rate"] is None else 0.8 * state["rate"] + 0.2 * inst
            state["prev_done"] = t_done
            rec = self._record(seq, state["processed"], dropped, t_cap, t_done, self._t_start, ms, state["rate"],
                               res, emitted, W, H)
            rec["video_t"] = None if vpos is None else round(vpos, 2)
            jpg = self._overlay(frame, res, rec)
            with self.lock:
                if emitted:
                    for _f, fr in emitted:
                        self.take_frames.append(fr)
                    self.take_static = solver.take_static()
                    self.take_seq = seq
                self.latest, self.jpg = rec, jpg
                self.history.append({k: rec[k] for k in ("frame", "t", "latency_ms", "ms", "fps", "dropped", "person")})
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()

        def solver_loop():
            while True:
                item = q.get()
                if item is None:
                    return
                finish(item)
        if self.pipeline:
            threading.Thread(target=solver_loop, daemon=True, name="solver").start()

        last_seq, dropped, last_ms, last_epoch = 0, 0, 0, 0
        while True:
            with self.cap.lock:
                item = self.cap.latest
            if item is None or item[0] == last_seq:
                if self.cap.done:
                    self._set({**self.latest, "status": "source ended", "error": self.cap.error})
                    return
                time.sleep(0.003)
                continue
            seq, t_cap, frame, vpos, epoch = item
            if epoch != last_epoch:                # seek or loop: the tracker forgets the last frame
                tracker.prev_face, tracker.prev_hand, tracker.prev_gray, tracker.prev_mask = None, [None, None], None, None
                tracker.prev_pose = None
                last_epoch = epoch
            dropped += max(0, seq - last_seq - 1) if last_seq else 0
            last_seq = seq
            t0 = time.perf_counter()
            t_ms = max(last_ms + 1, int((t_cap - self._t_start) * 1000) + 1)   # MediaPipe needs strictly increasing
            last_ms = t_ms
            res = tracker(frame, t_ms)
            ms = dict(tracker.last_ms)
            ms["tracking"] = (time.perf_counter() - t0) * 1e3
            work = (seq, t_cap, frame, vpos, epoch, res, ms, t0, dropped)
            if self.pipeline:
                q.put(work)                        # blocks only if the solver is 2 frames behind
            else:
                finish(work)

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
                    rec = dict(live.latest)
                rec["source"] = live.cap.status()
                av = live.avatar
                if av is not None:
                    rec["avatar"] = {**av, "frames_behind": rec.get("frame", 0) - av["frame"],
                                     "age_ms": round((time.time() - av["at"]) * 1e3)}
                return self._send(json.dumps(rec).encode(), "application/json")
            if u.path == "/window.npz":
                # the last few seconds of solved frames, as a take (for the Blender live link)
                after = int(urllib.parse.parse_qs(u.query).get("after", ["-1"])[0])
                with live.lock:
                    if not live.take_frames or live.take_seq <= after:
                        return self._send(b"", "application/octet-stream", 204)
                    frames, st, seq = list(live.take_frames), dict(live.take_static), live.take_seq
                take = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
                take.update({k: v for k, v in st.items() if k not in ("solver_params",)})
                take.update(fps=np.float64(live.fps), n=np.int64(len(frames)), video="", frame_seq=np.int64(seq))
                bio = io.BytesIO()
                np.savez(bio, **take)
                return self._send(bio.getvalue(), "application/octet-stream")
            if u.path == "/avatar":
                # Blender reports what it showed: frame, retarget ms
                q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
                with live.lock:
                    live.avatar = {"frame": int(q.get("frame", -1)), "retarget_ms": float(q.get("ms", 0)),
                                   "at": time.time()}
                return self._send(b"{}", "application/json")
            if u.path == "/control":
                q = urllib.parse.parse_qs(u.query)
                out = live.cap.control(q.get("action", [""])[0], q.get("value", [None])[0])
                return self._send(json.dumps(out).encode(), "application/json", 400 if "error" in out else 200)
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
    ap.add_argument("--hands", default="holistic", choices=["holistic", "none", "crops"],
                    help="MediaPipe hands: holistic (default), none = RTMW3D's hands only (saves ~42 ms, "
                         "but 3D finger curl is much further from offline), crops (slower, finds fewer)")
    ap.add_argument("--pose-model", default="full", choices=["full", "heavy", "lite"],
                    help="MediaPipe pose model. full (default live): 25 ms vs heavy's 60 on the 2070's CPU, "
                         "as close to SAM 3D Body as heavy (8 clips)")
    ap.add_argument("--sequential", action="store_true",
                    help="run the trackers one after another (as offline) instead of on threads")
    ap.add_argument("--no-pipeline", action="store_true",
                    help="track and solve one frame at a time (no overlap between frames)")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    run = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(ROOT, "reviews", "live", run)
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run_dir, "config.json"), "w"), indent=1)
    cap = Capture(a.camera, a.video, a.fps, a.max_side, a.loop)
    cap.start()
    live = Live(cap, a.fps, run_dir, a.window, a.hands, not a.sequential, a.pose_model, not a.no_pipeline)
    threading.Thread(target=live.run, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(live))
    print(f"[live] http://{a.host}:{a.port}  (frames.json log: {run_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
