"""Live viewport: camera (or a video played as one) -> trackers -> zero-lag solver, shown
in a browser and readable by agents, frame by frame.

  python -m mocap.live                          the server, idle: start sessions from the page
  python -m mocap.live --video stock_videos/dance.mp4 --loop      ...and a session right away
  python -m mocap.live --camera 1 --fps 10 --port 8770

The server stays up; a session is one source (a webcam, or a video played as one) with
its options and its own run folder. Start, stop and start again from the page, or:
  GET /session/start?source=video&path=stock_videos/dance.mp4&fps=10&loop=1
                      &pose_model=full|heavy|lite&hands=holistic|none|crops&solver=incremental|window
                      &body=pipeline|student  (student: the distilled student + temporal head's body and hands)
  GET /session/start?source=camera&camera=0
  GET /session/stop       stops it (webcam released, ffmpeg killed, trackers closed)
  GET /session.json       status idle|starting|running|stopping|error|ended, the session
                          (config, run dir, live summary), the cameras that open, stock videos
  GET /cameras/rescan     look for webcams again (one plugged in after the server started)
  GET /sessions.json?n=10 recent sessions: start, source, duration, frames, latency p50/p95, drops
Errors come back as 4xx with {"error": "..."} (409: a session is already running / none is).

For people: open http://localhost:8770 - the session bar, the camera image with the
tracked 2D overlay, the solved 3D skeleton from the front and the side, and per-stage timings.

For agents (and scripts), plain HTTP and files (the current session; idle: {"status":
"idle"}, 204, 503 or []):
  GET /frame.json         the newest frame: timings, latency, drops, solved joints...
  GET /frame.jpg          the newest camera image with the 2D overlay
  GET /history.json?n=50  the last n frames' timing summaries
  GET /window.npz?after=N the last 3 s of solved frames as a take (Blender live link)
  GET /avatar?frame=N&ms=X Blender reports the frame it showed (shown in /frame.json)
  GET /control?action=pause|play|toggle|step|seek&value=SECONDS|speed&value=X|loop&value=0/1
                          playback, video sessions
  reviews/live/<run>/frames.jsonl   every processed frame, one JSON object per line
  reviews/live/<run>/config.json, summary.json   the session's options, and its numbers
Frame numbers carry on from one session to the next, so the Blender live link (which
asks for frames after the last one it showed) follows a new session without a restart.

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
import sys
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

    def __init__(self, camera, video, fps, max_side, loop, seq0=0):
        super().__init__(daemon=True, name="capture")
        self.camera, self.video, self.fps, self.max_side, self.loop = camera, video, fps, max_side, loop
        self.lock = threading.Lock()
        self.latest = None            # (seq, capture_time, rgb frame, video time, epoch)
        self.seq = seq0               # frame numbers carry on across sessions (Blender asks ?after=N)
        self.stopping = threading.Event()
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
            return {"error": "playback controls need a video source"}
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
            self.error = str(e) if isinstance(e, RuntimeError) else repr(e)
        self.done = True

    def _run_camera(self):
        cap = cv2.VideoCapture(self.camera)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"camera {self.camera} did not open")
            self._camera_loop(cap)
        finally:
            cap.release()

    def _camera_loop(self, cap):
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        period = 1.0 / self.fps
        nxt = time.time()
        while not self.stopping.is_set():
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"camera {self.camera} stopped delivering frames")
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
        stop = self.stopping
        while not stop.is_set():
            frames = read_frames(info, self.max_side, int(round(start * info.fps)), None, 3, out_fps=self.fps)
            try:
                seek = self._play(frames, start)
            finally:
                frames.close()                       # kills ffmpeg
            if stop.is_set():
                return
            if seek is None and not self.loop:
                # at the end: hold the last frame until someone seeks (or turns loop on)
                self.ended = True
                while seek is None and not stop.is_set():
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

    def _play(self, frames, start):
        """Deliver frames in real time; returns a seek position if one was asked for."""
        seek = None
        due = time.time()
        stop = self.stopping
        for k, (_i, frame) in enumerate(frames):
            self.size = frame.shape[1::-1]
            # wait while paused (a step lets one frame through), and for this frame's turn
            while not stop.is_set():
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
            if seek is not None or stop.is_set():
                break
            wait = due - time.time()
            if wait > 0 and stop.wait(wait):
                break
            due = max(due, time.time() - 0.5) + 1.0 / (self.fps * self.speed)
            self._put(frame, start + k / self.fps)
        return seek


# ------------------------------------------------------------------ processing
class Live:
    def __init__(self, cap, fps, run_dir, window, hands="holistic", parallel=True, pose_model="full", solver="incremental",
                 pipeline=True, student=None, lean=False, face="off"):
        self.student = student         # a mocap.distill.live_student.StudentClient: body + hands from the student
        self.lean, self.face_mode = lean, face   # lean: no FrameTracker / solver (S1); face: off | mediapipe
        self.cap, self.fps, self.run_dir, self.hands, self.parallel = cap, fps, run_dir, hands, parallel
        self.pose_model, self.pipeline, self.solver_kind = pose_model, pipeline, solver
        self.window = window
        self.latest = {"status": "starting"}
        self.jpg = None
        self.history = collections.deque(maxlen=600)
        self.take_frames = collections.deque(maxlen=int(round(3.0 * fps)))   # for the Blender link
        self.take_static = {}
        self.take_seq = 0
        self.lock = threading.Lock()
        self.log = open(os.path.join(run_dir, "frames.jsonl"), "a")
        self.stopping = threading.Event()
        self.error = None
        self.latencies = []            # every processed frame's capture->solved ms, for the session summary
        self.processed = self.dropped = 0
        self.t_first = self.t_last = None

    def run(self):
        """The session's processing thread. Returns when the source ends, on an error, or
        soon after stopping is set; the tracker and the solver thread are gone by then."""
        try:
            self._run()
        except Exception as e:                       # surfaced in /frame.json and /session.json
            import traceback
            traceback.print_exc()
            self.error = self.error or (str(e) if isinstance(e, RuntimeError) else repr(e))
            self._set({**self.latest, "status": "error", "error": self.error})
        finally:
            self.log.close()

    def _run(self):
        from .track import FrameTracker
        while self.cap.size is None and not self.cap.done and not self.stopping.is_set():
            time.sleep(0.02)
        if self.stopping.is_set():
            return
        if self.cap.size is None:
            raise RuntimeError(self.cap.error or "the source gave no frames")
        W, H = self.cap.size
        # MediaPipe's GPU path fails on Linux here; for the hands choice see FrameTracker
        # with the student, RTMW3D and MediaPipe's hands are redundant (its body and hands replace
        # theirs): MediaPipe pose (the student's box, the solver's root) and the face are left
        tracker = FrameTracker(W, H, gpu=False, timing=True, hands="none" if self.student else self.hands,
                               parallel=self.parallel, pose_model=self.pose_model, rtm=self.student is None)
        try:
            if self.lean and self.student is not None:
                self._lean(tracker, W, H)
            else:
                self._process(tracker, W, H)
        finally:
            tracker.close()                          # MediaPipe landmarkers + the tracker thread pool

    def _process(self, tracker, W, H):
        from .stream import CausalSolver
        from .track import ARKIT
        from . import params
        params.load({})
        if self.solver_kind == "incremental":
            from .incremental import IncrementalSolver
            solver = IncrementalSolver(window=self.window)
        else:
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
        state = {"processed": 0, "rate": None, "prev_done": None, "epoch": 0, "hq": None}
        pend = collections.deque(maxlen=1 + (self.student.lag if self.student is not None else 0))
        if self.student is not None:
            self.student.reset()

        def finish(item):
            seq, t_cap, frame, vpos, epoch, res, ms, t0, dropped, rel = item
            if epoch != state["epoch"]:            # seek or loop: start the solver afresh
                solver.reset(static, self.fps)
                with self.lock:
                    self.take_frames.clear()
                state["epoch"] = epoch
                pend.clear()
            t1 = time.perf_counter()
            try:
                emitted = solver.push(res, None)
            except RuntimeError as e:              # nobody in the whole window (an empty room):
                if "No person" not in str(e):      # warm up afresh once someone shows up
                    raise
                solver.reset(static, self.fps)
                emitted = []
            ms["solve"] = (time.perf_counter() - t1) * 1e3
            t_shown = t_cap
            if self.student is not None:
                t2 = time.perf_counter()
                rel, sms = rel.result()
                ms.update(sms)
                ms["student_wait"] = (time.perf_counter() - t2) * 1e3           # the student's body and hands on the solver's frame
                pend.append((emitted[-1] if emitted else None, t_cap))
                emitted = []
                if rel is not None and len(pend) == pend.maxlen and pend[0][0] is not None:
                    (f, fr), t_shown = pend[0]
                    emitted = [(f, self._compose(fr, rel, solver, state))]
                ms["student_lag"] = float(self.student.lag)
            ms["total"] = (time.perf_counter() - t0) * 1e3
            t_done = time.time()
            state["processed"] += 1
            if state["prev_done"] is not None:
                inst = 1.0 / max(t_done - state["prev_done"], 1e-6)
                state["rate"] = inst if state["rate"] is None else 0.8 * state["rate"] + 0.2 * inst
            state["prev_done"] = t_done
            rec = self._record(seq, state["processed"], dropped, t_cap, t_done, self._t_start, ms, state["rate"],
                               res, emitted, W, H)
            # what the avatar shows is the frame the student's lookahead lags behind: that is its delay
            rec["latency_ms"] = round((t_done - t_shown) * 1e3, 1)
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
            self.latencies.append(rec["latency_ms"])
            self.processed, self.dropped, self.t_last = state["processed"], dropped, t_done
            if self.t_first is None:
                self.t_first = t_cap
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()

        def solver_loop():
            while True:
                item = q.get()
                if item is None:
                    return
                try:
                    finish(item)
                except Exception as e:             # end the session with the message
                    import traceback
                    traceback.print_exc()
                    self.error = f"solver: {e!r}"
                    self.stopping.set()
                    return
        solver_thread = None
        if self.pipeline:
            solver_thread = threading.Thread(target=solver_loop, daemon=True, name="solver")
            solver_thread.start()
        try:
            self._track(tracker, q, finish)
        finally:
            if solver_thread is not None:          # it finishes what is queued, then ends
                while solver_thread.is_alive():
                    try:
                        q.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                solver_thread.join()
        if self.error:
            raise RuntimeError(self.error)

    def _track(self, tracker, q, finish):
        import queue
        last_seq, dropped, last_ms, last_epoch = 0, 0, 0, 0
        student_epoch = 0
        from concurrent.futures import ThreadPoolExecutor
        student_pool = ThreadPoolExecutor(1, thread_name_prefix="student")   # one at a time, in order
        while not self.stopping.is_set():
            if self.student is not None and self.pipeline and not q.empty():
                # the solver is the slowest stage here: a frame queued behind it only gets older,
                # so take the camera's newest frame once it is free (the rest count as dropped)
                time.sleep(0.002)
                continue
            with self.cap.lock:
                item = self.cap.latest
            if item is None or item[0] == last_seq:
                if self.cap.done:
                    if self.cap.error:
                        raise RuntimeError(self.cap.error)
                    self._set({**self.latest, "status": "source ended"})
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
            rel = None
            if self.student is not None:           # on its own thread: the GPU works while the solver does
                reset = epoch != student_epoch     # a new track for the temporal head
                student_epoch = epoch
                rel = student_pool.submit(self._student_push, frame, res["pose_px"], reset)
            work = (seq, t_cap, frame, vpos, epoch, res, ms, t0, dropped, rel)
            if self.pipeline:
                while not self.stopping.is_set():  # waits only if the solver is 2 frames behind
                    try:
                        q.put(work, timeout=0.1)
                        break
                    except queue.Full:
                        pass
            else:
                finish(work)

    def _student_push(self, frame, pose_px, reset):
        if reset:
            self.student.reset()
        rel, _box = self.student.push(frame, pose_px)
        return rel, {("student_" + k if not k.startswith("student") else k): v for k, v in self.student.ms.items()}

    def _compose(self, fr, rel, solver, state):
        """The solver's frame with the student's body joints and hand orientation / shape."""
        from .distill.live_student import student_pose
        pitch = float(solver.take_static().get("camera_pitch_deg", 0.0))
        joints, hq, hs = student_pose(rel[None], pitch)
        hq = hq[0]
        if state["hq"] is not None:                # q and -q: stay on the previous frame's side
            flip = np.sum(hq * state["hq"], -1) < 0
            hq[flip] *= -1
        state["hq"] = hq
        fr = dict(fr)
        fr["joints"], fr["hand_quat"], fr["hand_shape"] = joints[0], hq, hs[0]
        fr["hand_conf"] = np.ones_like(np.asarray(fr["hand_conf"]))
        return fr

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

    # ------------------------------------------------------------------ lean path (S1)
    def _lean(self, tracker, W, H):
        """--body student --lean: no per-frame MediaPipe, no solver. Per frame, on the newest frame:
          box   from the student's own 2D (mocap.distill.crop_track); MediaPipe pose only to (re)detect: in the
                background while a box exists (this frame uses the tracked box, the detection lands next frame),
                in line at the start and after a loss
          body  student + temporal head (sidecar, TensorRT), placement (mocap.placement: root, contacts, floor)
          head  rotation from the student's face points (solve.solve_head on its body); --face mediapipe adds
                MediaPipe's face on a head crop (blendshapes, and its matrix for the head), in parallel
        The frame dict has the take's keys, so /window.npz and Blender are unchanged."""
        import concurrent.futures as cf
        from . import solve as S
        from .distill.crop_track import CropTracker, ScaleGuard
        from .distill.live_student import box_for, student_pose
        from .placement import Placement
        from .track import ARKIT
        fps = self.fps
        st = self.student
        pool = cf.ThreadPoolExecutor(2, thread_name_prefix="lean")
        quiet = lambda *a, **k: None
        mpimg = lambda f: tracker.mp.Image(image_format=tracker.FMT, data=np.ascontiguousarray(f))

        def detect(frame, t_ms):
            px, _w = tracker._pose(mpimg(frame), t_ms)
            if px is None:
                return None
            return box_for(px, W, H, None)

        def fresh():
            st.reset()
            return CropTracker(W, H, fps), Placement(W, H, fps), collections.deque(maxlen=max(8, int(fps))), \
                ScaleGuard(W, H, fps)
        ct, pl, body_hist, guard = fresh()
        det, hq_prev, uv_prev, probe = None, None, None, None
        last_seq, dropped, last_ms, last_epoch, processed, rate, prev_done = 0, 0, 0, 0, 0, None, None
        self._t_start = time.time()
        n51 = len(ARKIT)
        while not self.stopping.is_set():
            with self.cap.lock:
                item = self.cap.latest
            if item is None or item[0] == last_seq:
                if self.cap.done:
                    if self.cap.error:
                        raise RuntimeError(self.cap.error)
                    self._set({**self.latest, "status": "source ended"})
                    return
                time.sleep(0.002)
                continue
            seq, t_cap, frame, vpos, epoch = item
            if epoch != last_epoch:                          # seek or loop: a new track
                ct, pl, body_hist, guard = fresh()
                det, hq_prev, uv_prev, probe = None, None, None, None
                with self.lock:
                    self.take_frames.clear()
                last_epoch = epoch
            dropped += max(0, seq - last_seq - 1) if last_seq else 0
            last_seq = seq
            t0 = time.perf_counter()
            t_ms = max(last_ms + 1, int((t_cap - self._t_start) * 1000) + 1)
            last_ms = t_ms
            ms = {}
            # ---- the box
            if det is not None and det.done():               # a background detection landed
                ct.detected(det.result())
                det = None
            want = ct.want
            if want is None:
                bx = ct.box()
            elif ct.cur is None or want in ("start", "lost"):
                ct.box()
                t1 = time.perf_counter()
                bx = ct.detected(detect(frame, t_ms))
                ms["detect"] = (time.perf_counter() - t1) * 1e3
            else:                                            # keep tracking; detect in the background
                if det is None:
                    ct.box()
                    det = pool.submit(detect, frame.copy(), t_ms)
                else:
                    ct.frames += 1
                bx = ct.cur
            person = bx is not None
            if not person:
                probe = None
            rec_solved, joints = None, None
            if person:
                c, side = bx
                face_f = None
                if self.face_mode == "mediapipe" and uv_prev is not None:
                    hint = np.c_[uv_prev[:33], np.zeros(33), np.ones((33, 2))].astype(np.float32)
                    face_f = pool.submit(tracker._face, frame, hint, t_ms)
                rel, uv = st.push_box(frame, c, side, probe=probe, gain=guard.gain)
                if probe is not None:
                    print(f"[live] scale guard probe x{probe[1] / side:.1f}: {'kept' if st.kept else 'rejected'}",
                          flush=True)
                if st.kept:                             # the probe's wider crop gave the bigger body: it is the box
                    guard.accepted += 1
                    bx = probe
                probe = None
                ms.update({("student_" + k if not k.startswith("student") else k): v for k, v in st.ms.items()})
                ct.update(uv, bx)
                if rel is not None:                     # the student's own scale says the crop was wrong: probe
                    probe = guard.next_box(rel, bx)     # a wider crop next frame, beside the tracker's
                uv_prev = uv
                face = (None, None, None)
                if face_f is not None:
                    t1 = time.perf_counter()
                    face = face_f.result() or (None, None, None)
                    ms["face_wait"] = (time.perf_counter() - t1) * 1e3
                if rel is not None:
                    t1 = time.perf_counter()
                    plo = pl.step(rel, uv)
                    jt, hq, hs = student_pose(rel[None], plo["pitch_deg"])
                    hq = hq[0]
                    if hq_prev is not None:
                        flip = np.sum(hq * hq_prev, -1) < 0
                        hq[flip] *= -1
                    hq_prev = hq
                    joints = jt[0]
                    body_hist.append(joints.astype(np.float64))
                    fm = np.full((len(body_hist), 4, 4), np.nan)
                    if face[2] is not None:                  # MediaPipe's face matrix, levelled like the solver's
                        th = np.radians(plo["pitch_deg"])
                        cg, sg = np.cos(-th), np.sin(-th)
                        Rg = np.array([[1, 0, 0], [0, cg, sg], [0, -sg, cg]])
                        m = np.asarray(face[2], np.float64).copy()
                        m[:3, :3] = Rg @ m[:3, :3]
                        fm[-1] = m
                    head_q, head_conf = S.solve_head({"face_mat": fm}, np.array(body_hist), fps, quiet)
                    f32 = lambda a: np.asarray(a, np.float32)
                    fr = {"joints": f32(joints), "joint_conf": np.ones(33, np.float32), "hand_quat": f32(hq),
                          "hand_shape": f32(hs[0]), "hand_conf": np.ones(2, np.float32), "head_quat": f32(head_q[-1]),
                          "head_conf": f32(head_conf[-1]),
                          "face": f32(face[1]) if face[1] is not None else np.zeros(n51, np.float32),
                          "face_conf": np.float32(1.0 if face[1] is not None else 0.0),
                          "gaze": np.zeros(2, np.float32), "visemes": np.zeros(15, np.float32),
                          "root": plo["root"], "airborne": plo["airborne"], "contacts": plo["contacts"],
                          "leg_conf": plo["leg_conf"], "vert": plo["vert"], "contact_w": np.zeros((2, 8), np.float32)}
                    ms["place_head"] = (time.perf_counter() - t1) * 1e3
                    leg = np.median([np.linalg.norm(b[S.L_HIP] - b[S.L_KNEE]) + np.linalg.norm(b[S.L_KNEE] - b[S.L_ANK])
                                     for b in body_hist])
                    with self.lock:
                        self.take_frames.append(fr)
                        self.take_static = {"face_names": np.array(ARKIT), "viseme_names": np.array(S.VISEMES),
                                            "contact_names": np.array(S.CONTACT_ANCHORS),
                                            "camera_pitch_deg": float(plo["pitch_deg"]), "human_leg_len": float(leg)}
                        self.take_seq = seq
                    rec_solved = {"joints": np.round(joints.astype(float), 3).tolist(),
                                  "root": np.round(plo["root"].astype(float), 3).tolist(),
                                  "head_quat": np.round(head_q[-1].astype(float), 3).tolist(),
                                  "contacts": np.round(plo["contacts"].astype(float), 2).tolist(),
                                  "joint_conf": [1.0] * 33, "cam_t": np.round(plo["cam_t"].astype(float), 3).tolist()}
            ms["total"] = (time.perf_counter() - t0) * 1e3
            t_done = time.time()
            processed += 1
            if prev_done is not None:
                inst = 1.0 / max(t_done - prev_done, 1e-6)
                rate = inst if rate is None else 0.8 * rate + 0.2 * inst
            prev_done = t_done
            rec = {"status": "running", "frame": seq, "processed": processed, "dropped": dropped,
                   "t": round(t_cap - self._t_start, 3), "latency_ms": round((t_done - t_cap) * 1e3, 1),
                   "fps": round(rate, 2) if rate else None, "target_fps": self.fps,
                   "ms": {k: round(v, 1) for k, v in ms.items()}, "person": person, "size": [W, H],
                   "pose_2d": np.round(np.c_[uv_prev[:33], np.ones(33)], 1).tolist() if (person and uv_prev is not None) else None,
                   "hands_seen": [person, person], "face_seen": bool(self.face_mode == "mediapipe" and person),
                   "solved": rec_solved, "video_t": None if vpos is None else round(vpos, 2),
                   "crop": {"want": ct.want, **ct.stats()}}
            jpg = self._overlay_lean(frame, uv_prev if person else None, bx)
            with self.lock:
                self.latest, self.jpg = rec, jpg
                self.history.append({k: rec[k] for k in ("frame", "t", "latency_ms", "ms", "fps", "dropped", "person")})
            self.latencies.append(rec["latency_ms"])
            self.processed, self.dropped, self.t_last = processed, dropped, t_done
            if self.t_first is None:
                self.t_first = t_cap
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()
        pool.shutdown(wait=False)

    def _overlay_lean(self, rgb, uv, bx):
        img = np.ascontiguousarray(rgb[..., ::-1])
        if uv is not None:
            for a, b in BONES:
                cv2.line(img, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b]), (80, 220, 255), 2, cv2.LINE_AA)
            for side, col in ((0, (90, 200, 90)), (1, (220, 120, 80))):
                for p in uv[33 + 21 * side:54 + 21 * side]:
                    cv2.circle(img, (int(p[0]), int(p[1])), 2, col, -1, cv2.LINE_AA)
        if bx is not None:
            c, s_ = bx
            cv2.rectangle(img, (int(c[0] - s_ / 2), int(c[1] - s_ / 2)), (int(c[0] + s_ / 2), int(c[1] + s_ / 2)),
                          (200, 200, 200), 1)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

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


# ------------------------------------------------------------------ sessions
POSE_MODELS = ("full", "heavy", "lite")
SOLVERS = ("incremental", "window")     # incremental: ~0.6x the window solver's time, same quality
HANDS = ("holistic", "none", "crops")
BODIES = ("pipeline", "student")        # student: body + hands from the distilled student + temporal head
LIVE_DIR = os.path.join(ROOT, "reviews", "live")
ACTIVE = ("starting", "running", "stopping")


class ApiError(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def probe_cameras():
    """The camera indices that open and deliver a frame (at startup, and on GET /cameras/rescan)."""
    import glob
    import re
    idx = sorted(int(m.group(1)) for d in glob.glob("/dev/video*") if (m := re.fullmatch(r"/dev/video(\d+)", d)))
    if not idx and sys.platform == "darwin":        # no /dev/video* there: try the first few
        idx = [0, 1, 2]
    out = []
    # V4L2 by name on Linux: with the default backend a metadata node (/dev/video1 next to
    # a webcam's /dev/video0) "opens" through a fallback backend that shows the same camera
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    for i in idx:
        cap = cv2.VideoCapture(i, backend)
        try:
            if cap.isOpened() and cap.read()[0]:
                out.append(i)
        finally:
            cap.release()
    return out


def _libc():
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes
        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


def limit_malloc_arenas(n=2):
    """MediaPipe's landmarkers, created and closed once per session on several threads,
    scatter freed memory over glibc's per-thread arenas: RSS grew ~400 MB a session (the
    Python objects were gone). With 2 arenas and a trim after each session it stays flat
    (8 tracker create/close cycles: 1.3 GB throughout). Call before the threads start."""
    libc = _libc()
    if libc is not None:
        libc.mallopt(-8, n)                          # M_ARENA_MAX


def malloc_trim():
    libc = _libc()
    if libc is not None:
        libc.malloc_trim(0)


def stock_videos():
    d = os.path.join(ROOT, "stock_videos")
    return sorted(os.path.join("stock_videos", f) for f in os.listdir(d) if f.lower().endswith(".mp4")) \
        if os.path.isdir(d) else []


def _percentile(xs, q):
    return round(float(np.percentile(xs, q)), 1) if len(xs) else None


def _source_label(cfg):
    if cfg.get("video"):
        return os.path.basename(cfg["video"])
    return f"camera {cfg.get('camera', 0)}"


class Session:
    """One capture source + options + its own run folder reviews/live/<id>/ (config.json,
    frames.jsonl, and summary.json once it has stopped)."""

    def __init__(self, cfg, seq0, student=None):
        self.cfg = cfg
        base = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.id, k = base, 1
        while os.path.exists(os.path.join(LIVE_DIR, self.id)):
            k += 1
            self.id = f"{base}-{k}"
        self.run_dir = os.path.join(LIVE_DIR, self.id)
        os.makedirs(self.run_dir)
        self.started, self.ended, self.stopping = time.time(), None, False
        json.dump({**cfg, "id": self.id, "started": dt.datetime.fromtimestamp(self.started).isoformat(timespec="seconds")},
                  open(os.path.join(self.run_dir, "config.json"), "w"), indent=1)
        self.cap = Capture(cfg["camera"], cfg["video"], cfg["fps"], cfg["max_side"], cfg["loop"], seq0)
        self.live = Live(self.cap, cfg["fps"], self.run_dir, cfg["window"], cfg["hands"], not cfg["sequential"],
                         cfg["pose_model"], cfg["solver"], cfg["pipeline"], student, cfg.get("lean", False),
                         cfg.get("face", "off"))
        self.thread = threading.Thread(target=self.live.run, daemon=True, name="live")

    def start(self):
        self.cap.start()
        self.thread.start()

    def error(self):
        return self.live.error or (self.cap.error if self.cap.done else None)

    def status(self):
        if self.ended is not None:
            return "error" if self.error() else "stopped"
        if self.stopping:
            return "stopping"
        if self.error():
            return "error"
        if not self.thread.is_alive():
            return "ended"                           # the source ended (e.g. a camera unplugged)
        return "running" if self.live.processed else "starting"

    def stop(self, timeout=20.0):
        """Stop the capture (camera released, ffmpeg killed) and the processing (solver
        thread, FrameTracker closed), then write summary.json."""
        if self.ended is not None:
            return
        self.stopping = True
        self.cap.stopping.set()
        self.live.stopping.set()
        self.thread.join(timeout)
        self.cap.join(timeout)
        if self.thread.is_alive() or self.cap.is_alive():
            print(f"[live] session {self.id}: threads still running after {timeout} s", flush=True)
        self.ended = time.time()
        json.dump(self.summary(), open(os.path.join(self.run_dir, "summary.json"), "w"), indent=1)

    def summary(self):
        lv = self.live
        lat = list(lv.latencies)
        span = (lv.t_last - lv.t_first) if lv.t_first is not None and lv.processed > 1 else None
        return {"id": self.id, "status": self.status(), "error": self.error(),
                "started": dt.datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                "source": _source_label(self.cfg),
                "duration_s": round((self.ended or time.time()) - self.started, 1),
                "processed": lv.processed, "dropped": lv.dropped,
                "drop_pct": round(100.0 * lv.dropped / (lv.processed + lv.dropped), 1) if lv.processed else None,
                "fps": round((lv.processed - 1) / span, 2) if span else None,
                "latency_p50": _percentile(lat, 50), "latency_p95": _percentile(lat, 95),
                "config": self.cfg}

    def info(self):
        return {**self.summary(), "run_dir": os.path.relpath(self.run_dir, ROOT),
                "playback": self.cap.status() if self.cfg["video"] else None}


_SUMMARY_CACHE = {}


def run_summary(run_dir):
    """A past run's summary: its summary.json, or (older runs, or a crash) worked out from
    frames.jsonl, cached until the file changes."""
    p = os.path.join(run_dir, "summary.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except ValueError:
            pass
    rid = os.path.basename(run_dir)
    try:
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
    except (OSError, ValueError):
        cfg = {}
    log = os.path.join(run_dir, "frames.jsonl")
    try:
        st = os.stat(log)
        key = (st.st_size, st.st_mtime)
    except OSError:
        key = None
    hit = _SUMMARY_CACHE.get(run_dir)
    if hit and hit[0] == key:
        return hit[1]
    lat, n, dropped, t0, t1 = [], 0, 0, None, None
    if key:
        with open(log) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                n += 1
                lat.append(r.get("latency_ms", 0))
                dropped = r.get("dropped", dropped)
                t0 = r.get("t") if t0 is None else t0
                t1 = r.get("t", t1)
    try:
        started = dt.datetime.strptime(rid[:15], "%Y%m%d-%H%M%S").isoformat(timespec="seconds")
    except ValueError:
        started = None
    span = (t1 - t0) if n > 1 and t1 is not None and t0 is not None else None
    out = {"id": rid, "status": "stopped", "error": None, "started": cfg.get("started", started),
           "source": _source_label(cfg) if cfg else "?",
           "duration_s": round(t1, 1) if t1 is not None else None,     # from the tracker start
           "processed": n, "dropped": dropped,
           "drop_pct": round(100.0 * dropped / (n + dropped), 1) if n else None,
           "fps": round((n - 1) / span, 2) if span else None,
           "latency_p50": _percentile(lat, 50), "latency_p95": _percentile(lat, 95), "config": cfg}
    _SUMMARY_CACHE[run_dir] = (key, out)
    return out


class Manager:
    """The server's sessions: at most one runs at a time; start / stop any number of times."""

    def __init__(self, defaults, cameras):
        self.defaults, self.cameras = defaults, cameras
        self.op = threading.Lock()                   # serialises start and stop
        self.current = None                          # the running session (or the one that failed)
        self.last = None                             # the last one stopped
        self.seq = 0                                 # frame numbers carry on across sessions
        self.avatar = None                           # what Blender reported last (GET /avatar?...)
        self.student = None                          # the student sidecar (body=student sessions)

    def student_client(self):
        """The student sidecar, started on the first student session and kept for the next ones
        (loading DINOv2 and warming up takes ~15 s)."""
        if self.student is None or self.student.p.poll() is not None:
            from .distill.live_student import StudentClient
            d = self.defaults
            print(f"[live] starting the student: {d['student']} + head {d['student_head']}", flush=True)
            self.student = StudentClient(d["student"], d["student_head"] or None)
        return self.student

    def live(self):
        s = self.current
        return s.live if s is not None else None

    def config(self, q):
        """A session config from query parameters (the CLI's options are the defaults)."""
        d = self.defaults
        g = lambda k, default=None: (q.get(k) or q.get(k.replace("_", "-")) or [default])[0]
        flag = lambda v: str(v).lower() in ("1", "true", "on", "yes")
        source = g("source") or ("video" if g("path") or g("video") else "camera")
        cfg = {"source": source, "camera": None, "video": None}
        try:
            cfg["fps"] = float(g("fps", d["fps"]))
            cfg["max_side"] = int(g("max_side", d["max_side"]))
            cfg["window"] = float(g("window", d["window"]))
        except ValueError as e:
            raise ApiError(f"bad number: {e}")
        if not 0 < cfg["fps"] <= 60:
            raise ApiError("fps must be in (0, 60]")
        cfg["pose_model"] = g("pose_model", d["pose_model"])
        if cfg["pose_model"] not in POSE_MODELS:
            raise ApiError(f"pose_model must be one of {', '.join(POSE_MODELS)}")
        cfg["solver"] = g("solver", d["solver"])
        if cfg["solver"] not in SOLVERS:
            raise ApiError(f"solver must be one of {', '.join(SOLVERS)}")
        cfg["body"] = g("body", d["body"])
        cfg["lean"] = flag(g("lean", d.get("lean", False)))
        cfg["face"] = g("face", d.get("face", "off"))
        if cfg["face"] not in ("off", "mediapipe"):
            raise ApiError("face must be off or mediapipe")
        if cfg["body"] not in BODIES:
            raise ApiError(f"body must be one of {', '.join(BODIES)}")
        if cfg["body"] == "student" and cfg["solver"] != "incremental":
            raise ApiError("body=student needs solver=incremental")
        cfg["hands"] = g("hands", d["hands"])
        if cfg["hands"] not in HANDS:
            raise ApiError(f"hands must be one of {', '.join(HANDS)}")
        if cfg["body"] == "student":
            cfg["hands"] = "none"                    # the student's hands replace MediaPipe's (and RTMW3D is off)
        cfg["loop"] = flag(g("loop", d["loop"]))
        cfg["sequential"] = flag(g("sequential", d["sequential"]))
        cfg["pipeline"] = flag(g("pipeline", d["pipeline"]))
        if source == "camera":
            try:
                cfg["camera"] = int(g("camera", 0))
            except ValueError:
                raise ApiError("camera must be an index (0, 1, ...)")
        elif source == "video":
            path = g("path") or g("video")
            if not path:
                raise ApiError("source=video needs path=FILE")
            full = path if os.path.isabs(path) else os.path.join(ROOT, path)
            if not os.path.isfile(full) and os.path.isfile(os.path.abspath(path)):
                full = os.path.abspath(path)
            if not os.path.isfile(full):
                raise ApiError(f"no such video file: {path}")
            cfg["video"] = os.path.abspath(full)
        else:
            raise ApiError("source must be camera or video")
        return cfg

    def start(self, cfg, wait=10.0):
        with self.op:
            s = self.current
            if s is not None and s.status() in ACTIVE:
                raise ApiError(f"session {s.id} is {s.status()}: stop it first (GET /session/stop)", 409)
            if s is not None:                        # one that failed or ended: tidy it up
                self._retire(s)
            student = None
            if cfg["body"] == "student":
                student = self.student_client()
            s = Session(cfg, self.seq, student)
            self.current = s
            s.start()
            print(f"[live] session {s.id}: {_source_label(cfg)} at {cfg['fps']:g} fps -> {s.run_dir}", flush=True)
            # wait until the source delivers (or fails), so a bad source is an error here
            t_end = time.time() + wait
            while s.cap.size is None and not s.cap.done and time.time() < t_end:
                time.sleep(0.02)
            if s.cap.done and s.cap.error:
                self._retire(s)
                self.current = None
                raise ApiError(f"source failed: {s.cap.error}")
            return s.info()

    def _retire(self, s):
        s.stop()
        self.seq = max(self.seq, s.cap.seq)
        self.last = s
        import gc
        gc.collect()
        malloc_trim()                                # give the tracker's memory back (see limit_malloc_arenas)

    def stop(self):
        with self.op:
            s = self.current
            if s is None:
                raise ApiError("no session is running", 409)
            self._retire(s)
            self.current = None
            print(f"[live] session {s.id} stopped: {s.live.processed} frames", flush=True)
            return s.info()

    def rescan(self):
        """Look for webcams again (one plugged in, or back, after the server started). A camera
        the running session holds can't be opened twice: it is kept in the list unprobed."""
        with self.op:
            s = self.current
            busy = s.cfg["camera"] if (s is not None and s.status() in ACTIVE and s.cfg["source"] == "camera") else None
            found = probe_cameras()
            self.cameras = sorted(set(found) | ({busy} if busy is not None else set()))
            print(f"[live] cameras that open: {self.cameras or 'none'}", flush=True)
        return self.state()

    def state(self):
        s = self.current
        return {"status": s.status() if s is not None else "idle",
                "session": s.info() if s is not None else None,
                "last": self.last.summary() if self.last is not None else None,
                "cameras": self.cameras, "videos": stock_videos(),
                "defaults": {k: self.defaults[k] for k in ("fps", "pose_model", "hands", "loop", "solver")}}

    def sessions(self, n=10):
        cur = self.current
        out = []
        dirs = sorted((d for d in os.listdir(LIVE_DIR) if os.path.isdir(os.path.join(LIVE_DIR, d))), reverse=True) \
            if os.path.isdir(LIVE_DIR) else []
        for d in dirs[:n]:
            if cur is not None and d == cur.id:
                out.append(cur.summary())
            else:
                out.append(run_summary(os.path.join(LIVE_DIR, d)))
        return out

    def shutdown(self):
        if self.current is not None:
            with self.op:
                self._retire(self.current)
        if self.student is not None:
            self.student.close()


# ------------------------------------------------------------------ server
def make_handler(mgr):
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

        def _json(self, obj, code=200):
            return self._send(json.dumps(obj).encode(), "application/json", code)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            try:
                return self._route(u.path, q)
            except ApiError as e:
                return self._json({"error": str(e)}, e.code)
            except (ValueError, KeyError) as e:
                return self._json({"error": f"bad request: {e}"}, 400)

        do_POST = do_GET

        def _route(self, path, q):
            if path in ("/", "/index.html"):
                return self._send(open(page_path, "rb").read(), "text/html; charset=utf-8")
            # ---- sessions
            if path == "/session/start":
                return self._json(mgr.start(mgr.config(q)))
            if path == "/session/stop":
                return self._json(mgr.stop())
            if path == "/session.json":
                return self._json(mgr.state())
            if path == "/cameras/rescan":
                return self._json(mgr.rescan())
            if path == "/sessions.json":
                return self._json(mgr.sessions(int(q.get("n", ["10"])[0])))
            # ---- the current session's frames
            s = mgr.current
            live = s.live if s is not None else None
            if path == "/frame.json":
                if live is None:
                    return self._json({"status": "idle"})
                with live.lock:
                    rec = dict(live.latest)
                st = s.status()
                if st == "error":
                    rec.update(status="error", error=s.error())
                elif st != "running":                # starting / stopping / ended
                    rec["status"] = st
                rec["source"] = live.cap.status()
                rec["session"] = s.id
                av = mgr.avatar
                if av is not None and "frame" in rec:
                    rec["avatar"] = {**av, "frames_behind": rec["frame"] - av["frame"],
                                     "age_ms": round((time.time() - av["at"]) * 1e3)}
                return self._json(rec)
            if path == "/window.npz":
                # the last few seconds of solved frames, as a take (for the Blender live link)
                after = int(q.get("after", ["-1"])[0])
                if live is None:
                    return self._send(b"", "application/octet-stream", 204)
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
            if path == "/avatar":
                # Blender reports what it showed: frame, retarget ms
                a = {k: v[0] for k, v in q.items()}
                mgr.avatar = {"frame": int(a.get("frame", -1)), "retarget_ms": float(a.get("ms", 0)),
                              "at": time.time()}
                return self._send(b"{}", "application/json")
            if path == "/control":
                if live is None:
                    raise ApiError("no session is running", 409)
                out = live.cap.control(q.get("action", [""])[0], q.get("value", [None])[0])
                return self._json(out, 400 if "error" in out else 200)
            if path == "/frame.jpg":
                jpg = None
                if live is not None:
                    with live.lock:
                        jpg = live.jpg
                return self._send(jpg, "image/jpeg") if jpg else self._send(b"no frame yet", "text/plain", 503)
            if path == "/history.json":
                n = int(q.get("n", ["50"])[0])
                if live is None:
                    return self._json([])
                with live.lock:
                    body = list(live.history)[-n:]
                return self._json(body)
            self._send(b"not found", "text/plain", 404)
    return H


def main():
    ap = argparse.ArgumentParser(prog="mocap.live", description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int, help="start a session on this webcam right away")
    ap.add_argument("--video", help="start a session playing this video file as the camera right away")
    ap.add_argument("--loop", action="store_true", help="videos: start over at the end")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--window", type=float, default=3.0, help="seconds of history the causal solver re-solves")
    ap.add_argument("--hands", default="holistic", choices=list(HANDS),
                    help="MediaPipe hands: holistic (default), none = RTMW3D's hands only (saves ~42 ms, "
                         "but 3D finger curl is much further from offline), crops (slower, finds fewer)")
    ap.add_argument("--pose-model", default="full", choices=list(POSE_MODELS),
                    help="MediaPipe pose model. full (default live): 25 ms vs heavy's 60 on the 2070's CPU, "
                         "as close to SAM 3D Body as heavy (8 clips)")
    ap.add_argument("--solver", default="incremental", choices=list(SOLVERS),
                    help="incremental (default): running state, ~0.6x the time of window (re-solve 3 s per frame)")
    ap.add_argument("--sequential", action="store_true",
                    help="run the trackers one after another (as offline) instead of on threads")
    ap.add_argument("--no-pipeline", action="store_true",
                    help="track and solve one frame at a time (no overlap between frames)")
    ap.add_argument("--lean", action="store_true",
                    help="with --body student: no per-frame MediaPipe and no solver; the student tracks its own crop, "
                         "mocap.placement gives root and contacts (S1)")
    ap.add_argument("--face", default="off", choices=["off", "mediapipe"], help="lean path: MediaPipe face (blendshapes)")
    ap.add_argument("--body", default="pipeline", choices=list(BODIES),
                    help="student: body joints and hands from the distilled student + causal temporal head "
                         "(mocap.distill.live_student, a .venv-trt sidecar); root, head, face from the pipeline")
    ap.add_argument("--student", default=os.path.join(ROOT, "out", "distill", "runs", "dec18_full", "best.pt"))
    ap.add_argument("--student-head", default=os.path.join(ROOT, "out", "distill", "temporal", "runs", "dec19_base_L0",
                                                           "best.pt"),
                    help="temporal head ('' for none). Default L0 (no lookahead): 84/100 ms p50/p95 at 26 fps; "
                         "dec19_base_L1 waits one frame for 11%% fewer pops, 122/139 ms")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    limit_malloc_arenas()
    defaults = {"fps": a.fps, "max_side": a.max_side, "window": a.window, "hands": a.hands,
                "pose_model": a.pose_model, "loop": a.loop, "sequential": a.sequential, "pipeline": not a.no_pipeline,
                "solver": a.solver, "body": a.body, "student": a.student, "student_head": a.student_head,
                "lean": a.lean, "face": a.face}
    os.makedirs(LIVE_DIR, exist_ok=True)
    cameras = probe_cameras()
    print(f"[live] cameras that open: {cameras or 'none'}", flush=True)
    mgr = Manager(defaults, cameras)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(mgr))
    if a.video or a.camera is not None:
        q = {"source": ["video" if a.video else "camera"], "path": [a.video] if a.video else [],
             "camera": [str(a.camera if a.camera is not None else 0)]}
        try:
            mgr.start(mgr.config(q))
        except ApiError as e:
            print(f"[live] could not start the session: {e}", flush=True)
    print(f"[live] http://{a.host}:{a.port}  ({'session ' + mgr.current.id if mgr.current else 'idle: start a session on the page'})",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        mgr.shutdown()


if __name__ == "__main__":
    main()
