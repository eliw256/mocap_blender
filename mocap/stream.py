"""Stream-replay harness: score a live (causal) solver against the offline pipeline.

  python -m mocap.stream                                  all cached clips, 10 fps, defaults
  python -m mocap.stream dance winner --fps 10 15 30      some clips, several stream rates
  python -m mocap.stream --solver window --window 3 --lag 0.5 --name lag05
  python -m mocap.stream --sam3d oracle                   pretend SAM 3D Body keeps up (upper bound)
  python -m mocap.stream --no-blender                     skip the avatar/judge appeal step (fast)

Live at 10 fps means 100 ms per frame and only the past. Each cached clip
(takes/<clip>.track.npz, so no neural nets run) is resampled to the stream rate and pushed
into a live solver one frame at a time; every push is timed. The solver emits frames when
it is ready to commit to them (a fixed-lag solver emits frame t - L when frame t arrives).
The emitted frames make a take that is scored three ways, all at the stream rate:

  ref      the offline take (full frame rate, whole clip, SAM 3D Body), resampled.
           This is today's quality bar: what "same quality as offline" means.
  offline  the offline solver run on the resampled clip (whole clip, same SAM setting as
           live). live vs. offline isolates the cost of being causal; offline vs. ref the
           cost of the frame rate and of losing SAM 3D Body.
  live     the solver under test.

Scores per clip (README of the numbers is in the report):
  vs. ref     body_deg (3D bone-direction error), root_cm, head_deg, face, hand_curl
  judge       appeal + fidelity cost relative to ref via mocap/judge.py on the avatar as
              Blender evaluates it (1.00 = as good as offline; lower is better)
  latency     compute ms per push (p50/p95/max), the solver's lag, and their sum: how far
              behind the performer the avatar is. Real time when p95 compute < 1000/fps ms.

Not included: tracking cost (MediaPipe, RTMW, SAM 3D Body: see the "Profile the live
path" card), and audio visemes (live has no clip file; visual visemes only).

Adding a solver: subclass LiveSolver, register it in SOLVERS. Results go to
reviews/stream/<name>/ (report.md, results.json).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import judge, params
from .solve import SEGMENTS, solve_arrays

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAKES = os.path.join(ROOT, "takes")
BLEND = os.path.join(ROOT, "skip4D_Chibi_Base_MAMMAL_V1.2.1.blend")
PROFILE = os.path.join(ROOT, "profiles", "skip4d_chibi.json")
ADDON = os.path.join(ROOT, "blender", "vrc_mocap.py")

# Per-clip (not per-frame) fields of each file kind; everything else is per frame.
STATIC = {"fps", "n", "size", "src_size", "video", "arkit", "face_names", "viseme_names",
          "contact_names", "camera_pitch_deg", "human_leg_len", "solver_params"}


def log(msg):
    print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)


def _quiet(*_a, **_k):
    pass


# ------------------------------------------------------------------ resampling
def per_frame_keys(d, n):
    return [k for k, v in d.items()
            if k not in STATIC and isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n]


def resample_index(n_src, fps_src, fps_out):
    """Source frame for each output frame: the latest source frame at or before the
    output time (a camera delivering fps_out frames would show that one)."""
    n_out = int(np.floor((n_src - 1) / fps_src * fps_out + 1e-9)) + 1
    return np.minimum(np.floor(np.arange(n_out) / fps_out * fps_src + 1e-6).astype(int), n_src - 1)


def take_slice(d, idx, n=None, fps=None):
    """Pick frames idx from a track/sam/take dict; static fields are kept."""
    n = n if n is not None else len(next(v for k, v in d.items() if k in ("pose_px", "joints", "valid")))
    pf = set(per_frame_keys(d, n))
    out = {k: (v[idx] if k in pf else v) for k, v in d.items()}
    if fps is not None and "fps" in d:
        out["fps"] = np.float64(fps)
    if "n" in d:
        out["n"] = np.int64(len(idx))
    return out


# ------------------------------------------------------------------ live solvers
class LiveSolver:
    """One stream at a time. reset() gets the clip's static fields (fps, size, ...);
    push() gets one frame of tracking (and SAM 3D Body, or None) and returns the output
    frames it commits to now as [(frame_index, {take field: value})]; flush() is the end of
    the stream. lag_s is the delay the solver adds on purpose (reported in latency)."""
    name = "base"
    lag_s = 0.0

    def reset(self, static: dict, fps: float):
        raise NotImplementedError

    def push(self, frame: dict, sam: dict | None) -> list:
        raise NotImplementedError

    def flush(self) -> list:
        return []

    def take_static(self) -> dict:
        """Per-clip take fields (camera pitch, leg length, names...) as last known."""
        return {}

    def describe(self) -> str:
        return self.name


class WindowResolve(LiveSolver):
    """Reference live solver: re-run the offline solver on the last `window` seconds at
    every frame and commit to the frame `lag` seconds behind live. No state is carried
    between windows except root travel, which the offline solver measures from the first
    frame of its input: here each emitted frame's travel is the previous emitted frame's
    plus the window's own step, so the avatar doesn't jump back every frame."""
    name = "window"

    def __init__(self, window=3.0, lag=0.5, min_s=1.0):
        self.window, self.lag_s, self.min_s = window, lag, min_s

    def describe(self):
        return f"window re-solve (window {self.window:g} s, lag {self.lag_s:g} s)"

    def reset(self, static, fps):
        self.static, self.fps = dict(static), fps
        self.W = max(2, int(round(self.window * fps)))
        self.L = int(round(self.lag_s * fps))
        self.min_n = max(self.L + 1, int(round(self.min_s * fps)), 8)
        self.frames, self.sams = [], []
        self.base = 0                  # absolute index of self.frames[0] (old frames are trimmed)
        self.next_emit = None          # next frame index to commit to
        self.last_root = None
        self.last = None               # (start index, solved window) of the latest solve
        self._static_out = {}

    def _solve(self):
        t = len(self.frames)
        sl = max(0, t - self.W)                 # window start in self.frames
        s = self.base + sl                      # ... as an absolute frame index
        trk = {k: np.stack([f[k] for f in self.frames[sl:]]) for k in self.frames[0]}
        trk.update(self.static)
        trk["fps"] = np.float64(self.fps)
        sam = None
        got = [f for f in self.sams[sl:] if f is not None]
        if got:                                  # every frame, or sparse anchors that have arrived
            blank = {k: (np.zeros_like(v) if k == "valid" else np.full_like(v, np.nan, dtype=np.float64))
                     for k, v in got[0].items()}
            sam = {k: np.stack([(f if f is not None else blank)[k] for f in self.sams[sl:]]) for k in got[0]}
            sam["size"] = self.static["_sam_size"]
        trk.pop("_sam_size", None)
        out = solve_arrays(trk, sam, log=_quiet, audio=False)
        out.pop("_vis_info", None)
        self._static_out = {k: v for k, v in out.items() if k in STATIC}
        self.last = (s, out)

    def _emit(self, upto):
        s, out = self.last
        n = int(out["n"])
        pf = per_frame_keys(out, n)
        res = []
        while self.next_emit is not None and self.next_emit <= upto:
            f = self.next_emit
            i = f - s
            fr = {k: out[k][i] for k in pf}
            if self.last_root is not None and i > 0:
                fr["root"] = self.last_root + (out["root"][i] - out["root"][i - 1])
            self.last_root = fr["root"].copy()
            res.append((f, fr))
            self.next_emit += 1
        return res

    def sam_arrive(self, k, sam):
        """A SAM 3D Body result for frame k, arriving late (it ran in the background)."""
        if 0 <= k - self.base < len(self.sams):
            self.sams[k - self.base] = sam

    def push(self, frame, sam):
        self.frames.append(frame)
        self.sams.append(sam)
        if len(self.frames) > 4 * self.W + self.L:          # a live session can run for hours
            drop = len(self.frames) - 2 * self.W - self.L
            del self.frames[:drop], self.sams[:drop]
            self.base += drop
        t = self.base + len(self.frames) - 1
        if len(self.frames) < self.min_n:
            return []
        self._solve()
        if self.next_emit is None:
            self.next_emit = t - self.L        # warm-up: earlier frames are never shown
        return self._emit(t - self.L)

    def flush(self):
        return self._emit(self.base + len(self.frames) - 1) if self.last else []

    def take_static(self):
        return self._static_out


class CausalSolver(WindowResolve):
    """Zero-lag live solver: the offline solver on the last `window` seconds, committing
    to the newest frame at once, plus causal clean-up of what that frame can't know.

    Measured on 4 clips (judge vs. offline, lower is better): adding a spike gate or
    One Euro filters on the output made it WORSE (3.84 -> 4.5-5.5): any smoothing at
    zero lag trails the tracking and the judge's fidelity terms see it, and a gate that
    holds then releases a sample turns spikes into steps (pops). So the output stays as
    solved, except foot contacts, which flicker at the newest frame (20-45% more on/off
    switches than offline): they get hysteresis, which costs no delay.
    """
    name = "causal"

    def __init__(self, window=3.0, lag=0.0, min_s=1.0, on=0.65, off=0.35):
        super().__init__(window=window, lag=0.0, min_s=min_s)
        self.on, self.off = on, off

    def describe(self):
        return f"causal (window {self.window:g} s, lag 0, contact hysteresis {self.off:g}/{self.on:g})"

    def reset(self, static, fps):
        super().reset(static, fps)
        self.planted = np.zeros(2, bool)

    def _emit(self, upto):
        res = super()._emit(upto)
        for _f, fr in res:
            c = fr["contacts"].astype(np.float64)
            self.planted = np.where(self.planted, c > self.off, c > self.on)
            # keep the soft value inside the band, snapped to the planted state's side
            fr["contacts"] = np.where(self.planted, np.maximum(c, 0.51), np.minimum(c, 0.49)).astype(np.float32)
        return res


SOLVERS = {"window": WindowResolve, "causal": CausalSolver}


# ------------------------------------------------------------------ replay one clip
def load_clip(clip):
    trk = dict(np.load(os.path.join(TAKES, f"{clip}.track.npz"), allow_pickle=False))
    sp = os.path.join(TAKES, f"{clip}.sam3d.npz")
    sam = dict(np.load(sp)) if os.path.exists(sp) else None
    return trk, sam


def offline_ref(clip, trk, sam):
    """The offline take at full frame rate, solved now with the current code and default
    parameters (the saved takes/<clip>.take.npz can predate solver changes)."""
    params.load({})
    out = solve_arrays(trk, sam, log=_quiet)
    out.pop("_vis_info", None)
    return out


def anchor_schedule(n, fps, delay_s):
    """SAM 3D Body in the background, one frame at a time: it starts on the newest frame
    whenever it is free, and its result arrives delay_s later. Returns {arrival frame:
    source frame}. On the RTX 2070 SUPER it measured ~0.65 s/frame (fp32), so at 10 fps
    every 7th frame gets SAM, 7 frames late."""
    d = max(1, int(np.ceil(delay_s * fps - 1e-9)))
    return {k + d: k for k in range(0, n, d) if k + d < n}


def replay(solver: LiveSolver, trk, sam, fps, anchors=None):
    """Push every frame; returns (take dict, per-push seconds, first emitted index).
    anchors: {arrival frame: source frame} for SAM 3D Body results that arrive late
    (sam then holds SAM for every frame, but the solver only sees the scheduled ones)."""
    n = len(trk["pose_px"])
    pf = per_frame_keys(trk, n)
    static = {k: v for k, v in trk.items() if k not in pf}
    static["video"] = ""
    if sam is not None:
        static["_sam_size"] = sam["size"]
        spf = per_frame_keys(sam, n)
    solver.reset(static, fps)
    solver.skipped = 0
    got, times = {}, []
    for t in range(n):
        fr = {k: trk[k][t] for k in pf}
        sf = {k: sam[k][t] for k in spf} if (sam is not None and anchors is None) else None
        t0 = time.perf_counter()
        if anchors is not None and t in anchors:
            k = anchors[t]
            solver.sam_arrive(k, {kk: sam[kk][k] for kk in spf})
        for f, o in solver.push(fr, sf):
            got[f] = o
        times.append(time.perf_counter() - t0)
    for f, o in solver.flush():
        got[f] = o
    if not got:
        raise RuntimeError("solver emitted nothing")
    first = min(got)
    # a frame the solver never emitted is shown as the last one it did (that is what a
    # viewer sees); delay doesn't matter here, frames are matched by capture time
    prev = None
    for f in range(first, n):
        if f in got:
            prev = got[f]
        else:
            got[f] = prev
            solver.skipped = getattr(solver, "skipped", 0) + 1
    keys = list(got[first])
    take = {k: np.stack([got[f][k] for f in range(first, n)]) for k in keys}
    take.update(solver.take_static())
    take.update(fps=np.float64(fps), n=np.int64(n - first), video="")
    return take, np.array(times), first


# ------------------------------------------------------------------ scoring
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _curl(h):
    palm = np.linalg.norm(h[..., 9, :] - h[..., 0, :], axis=-1, keepdims=True)
    return np.linalg.norm(h[..., [4, 8, 12, 16, 20], :] - h[..., :1, :], axis=-1) / np.maximum(palm, 1e-6)


def vs_ref(a, r):
    """How far take a is from take r (same frames), in plain units."""
    ja, jr = a["joints"].astype(np.float64), r["joints"].astype(np.float64)
    da = _unit(np.stack([ja[:, c] - ja[:, p] for p, c, _ in SEGMENTS], 1))
    dr = _unit(np.stack([jr[:, c] - jr[:, p] for p, c, _ in SEGMENTS], 1))
    body = np.degrees(np.arccos(np.clip((da * dr).sum(-1), -1, 1)))
    qa, qr = a["head_quat"].astype(np.float64), r["head_quat"].astype(np.float64)
    head = np.degrees(2 * np.arccos(np.clip(np.abs((qa * qr).sum(-1)), 0, 1)))
    ra, rr = a["root"].astype(np.float64), r["root"].astype(np.float64)
    root = np.linalg.norm((ra - ra[0]) - (rr - rr[0]), axis=-1) * 100
    hand = np.abs(_curl(a["hand_shape"].astype(np.float64)) - _curl(r["hand_shape"].astype(np.float64)))
    # depth direction: where a segment clearly points toward/away from the camera in r
    # (Blender y = depth), does a point the same way? 2D checks can't see this.
    deep = np.abs(dr[..., 1]) > 0.3
    wrong = deep & (np.sign(da[..., 1]) != np.sign(dr[..., 1]))
    main = [i for i, (_p, _c, k) in enumerate(SEGMENTS) if k in ("upper", "fore", "thigh", "shin")]
    return {"body_deg": float(np.nanmean(body)), "body_deg_p95": float(np.nanpercentile(body, 95)),
            "limb_deg": float(np.nanmean(body[:, main])),
            "limb_depth_wrong": float(wrong[:, main].sum() / max(1, deep[:, main].sum())),
            "depth_wrong": float(wrong.sum() / max(1, deep.sum())),
            "root_cm": float(np.nanmean(root)), "head_deg": float(np.nanmean(head)),
            "face": float(np.nanmean(np.abs(a["face"] - r["face"]))),
            "hand_curl": float(np.nanmean(hand))}


# ------------------------------------------------------------------ skeleton scores
SK_JITTER = [15, 16, 27, 28, 0]          # wrists, ankles, nose
SK_W = {"pops": 1.0, "jitter": 0.5}


def skeleton_appeal(take):
    """judge.py's pops and jitter, on the solved skeleton (Blender axes) instead of the
    avatar's bones. Same formulas, including judge.py's per-frame (not per-second)
    angular-acceleration dead zone - see pops_fps_note()."""
    J = take["joints"].astype(np.float64)
    fps = float(take["fps"])
    k30 = 30.0 / fps
    d = _unit(np.stack([J[:, c] - J[:, p] for p, c, _ in SEGMENTS], 1))
    ang = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))) / k30
    pop = np.maximum(np.abs(np.diff(ang, axis=0)) - 6.0, 0)
    acc = np.linalg.norm(np.diff(J[:, SK_JITTER], 2, axis=0), axis=-1) / (k30 ** 2)
    hf = acc - np.minimum(acc, np.median(acc, axis=0))
    return {"pops": float(pop.sum(1).mean()) * fps / 30, "jitter": float(hf.mean()) * 30}


def sk_cost(take, base, trk):
    """sk_cost: how clean the motion is, as a ratio to `base` (the offline solve of the
    same frames). pops + 0.5 x jitter on the skeleton, plus judge.py's fidelity
    penalties; base against itself reads exactly 1.00. Lower is better."""
    def metrics(t):
        m = {**skeleton_appeal(t), **judge.fidelity_metrics(t, trk)}
        hz = t["root"][:, 2].astype(np.float64)              # hips' height = root's vertical travel
        w = max(1, int(1.5 * float(t["fps"])))
        lvl = np.array([np.median(hz[max(0, i - w):i + w]) for i in range(len(hz))])
        rise = np.sort(hz - lvl)[::-1]
        m["jump_height"] = float(rise[:max(1, len(rise) // 50)].mean())
        return m
    m, b = metrics(take), metrics(base)
    terms = {k: w * m[k] / max(b[k], judge.FLOORS[k]) for k, w in SK_W.items()}
    norm = sum(w * b[k] / max(b[k], judge.FLOORS[k]) for k, w in SK_W.items())   # base vs itself
    for k, tol in judge.FID_TOL.items():
        if k in m and k in b:
            if k == "fid_motion":
                kept, kept0 = 1 - m[k], max(1 - b[k], judge.FLOORS[k])
                loss = (kept0 - kept) / kept0
            elif k == "jump_height":
                loss = (b[k] - m[k]) / max(b[k], judge.FLOORS[k])
            else:
                loss = m[k] / max(b[k], judge.FLOORS[k]) - 1
            terms[k] = judge.FID_PENALTY * max(0.0, loss - tol)
    return float(sum(terms.values()) / norm), {k: v / norm for k, v in terms.items()}, m


def dev(take, base):
    """dev: how far the pose shape drifts from `base`, frame by frame: the mean 3D angle
    between live and offline directions over the 18 limb segments. Frames are matched
    by capture time, so pure delay doesn't count; a skipped frame (held) does."""
    a, r = take["joints"].astype(np.float64), base["joints"].astype(np.float64)
    da = _unit(np.stack([a[:, c] - a[:, p] for p, c, _ in SEGMENTS], 1))
    dr = _unit(np.stack([r[:, c] - r[:, p] for p, c, _ in SEGMENTS], 1))
    per = np.degrees(np.arccos(np.clip((da * dr).sum(-1), -1, 1))).mean(1)
    return {"mean": float(np.mean(per)), "p95": float(np.percentile(per, 95))}


def blender_motion(take, work, tag, causal=0.0):
    from .devices import blender_exe
    tp, mp = os.path.join(work, f"{tag}.take.npz"), os.path.join(work, f"{tag}.motion.npz")
    np.savez_compressed(tp, **{k: v for k, v in take.items() if not k.startswith("_")})
    p = subprocess.run([blender_exe(), "-b", BLEND, "--python", ADDON, "--", "apply", "--take", tp,
                        "--profile", PROFILE, "--export", mp, "--causal-window", str(causal)],
                       capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0 or not os.path.exists(mp):
        raise RuntimeError(f"Blender failed on {tag}:\n{(p.stdout + p.stderr)[-1500:]}")
    return dict(np.load(mp))


def judge_costs(takes, trk, work, clip, workers, causal=None):
    """Judge every take on the avatar; cost relative to takes['ref'] (1.0 = offline).
    causal: {name: seconds} of takes retargeted causally (live: only the past)."""
    causal = causal or {}
    with cf.ThreadPoolExecutor(workers) as ex:
        mo = dict(zip(takes, ex.map(lambda kv: blender_motion(kv[1], work, f"{clip}_{kv[0]}", causal.get(kv[0], 0.0)),
                                    takes.items())))
    mets = {k: judge.clip_metrics(t, trk, mo[k])[0] for k, t in takes.items()}
    out = {}
    for k, m in mets.items():
        cost, terms = judge.relative_cost(m, mets["ref"])
        out[k] = {"cost": cost, "terms": terms, "metrics": m}
    return out


def run_clip(clip, fps, solver, sam_mode, blender, work, workers, prm=None, base_defaults=False,
             causal_retarget=3.0):
    """base_defaults: score sk_cost/dev against the offline solve with DEFAULT parameters
    (for tuning, so candidates are compared with a fixed yardstick, not with themselves)."""
    trk_full, sam_full = load_clip(clip)
    fps_src = float(trk_full["fps"])
    ref_full = offline_ref(clip, trk_full, sam_full)
    idx = resample_index(len(trk_full["pose_px"]), fps_src, fps)
    trk = take_slice(trk_full, idx, fps=fps)
    use_sam = sam_full is not None and (sam_mode == "oracle" or sam_mode.startswith("anchor"))
    sam = take_slice(sam_full, idx, n=len(trk_full["pose_px"])) if use_sam else None
    anchors = None
    sam_off = sam                       # what offline@fps gets: the same SAM evidence as live
    if sam is not None and sam_mode.startswith("anchor"):
        anchors = anchor_schedule(len(idx), fps, float(sam_mode.split(":")[1]) if ":" in sam_mode else 0.65)
        sam_off = dict(sam)
        keep = np.zeros(len(idx), bool)
        keep[list(anchors.values())] = True
        sam_off["valid"] = np.asarray(sam["valid"], bool) & keep
    ref = take_slice(ref_full, idx, n=len(trk_full["pose_px"]), fps=fps)

    if base_defaults:
        params.load({})
        off = solve_arrays(trk, sam_off, log=_quiet)
    params.load(prm or {})
    if not base_defaults:
        # offline@fps sees what live sees: no SAM unless live has it on every frame
        off = solve_arrays(trk, sam_off, log=_quiet)
    off.pop("_vis_info", None)
    live, times, first = replay(solver, trk, sam, fps, anchors)

    # score the frames the live solver actually showed
    n = len(idx)
    keep = np.arange(first, n)
    crop = lambda d: take_slice(d, keep, n=n)
    ref_c, off_c, trk_c = crop(ref), crop(off), take_slice(trk, keep, n=n)
    for d in (ref_c, off_c):
        d["video"] = ""
    res = {"clip": clip, "fps": fps, "src_fps": fps_src, "frames": int(n), "warmup_s": first / fps,
           "lag_s": solver.lag_s,
           "compute_ms": {"p50": float(np.percentile(times, 50) * 1e3),
                          "p95": float(np.percentile(times, 95) * 1e3),
                          "max": float(times.max() * 1e3)},
           "vs_ref": {"offline": vs_ref(off_c, ref_c), "live": vs_ref(live, ref_c)},
           "fidelity": {k: judge.fidelity_metrics(t, trk_c) for k, t in
                        (("ref", ref_c), ("offline", off_c), ("live", live))}}
    c_live, t_live, _ = sk_cost(live, off_c, trk_c)
    c_self, _, _ = sk_cost(off_c, off_c, trk_c)
    if abs(c_self - 1.0) > 1e-9 or dev(off_c, off_c)["mean"] > 1e-6:
        raise RuntimeError(f"sk self-check failed: {c_self} / {dev(off_c, off_c)['mean']}")
    res["sk"] = {"cost": c_live, "terms": t_live, "self_check": c_self,
                 "dev": dev(live, off_c), "dev_self": dev(off_c, off_c)["mean"],
                 "skipped": int(getattr(solver, "skipped", 0))}
    # face + fingers against the full-rate track's landmark geometry and 2D hands (finejudge)
    from . import finejudge
    tr = (finejudge.face_truth(trk_full), finejudge.hand_truth(trk_full))
    shown = idx[keep]
    res["fine"] = {"ref": finejudge.score(ref_full, trk_full, truth=tr),
                   "offline": finejudge.score(off_c, trk_full, idx=shown, truth=tr),
                   "live": finejudge.score(live, trk_full, idx=shown, truth=tr),
                   "raw": finejudge.score_raw(trk_full, idx=shown, truth=tr)}
    res["delay_ms_p95"] = res["lag_s"] * 1e3 + res["compute_ms"]["p95"]
    res["realtime"] = res["compute_ms"]["p95"] < 1000.0 / fps
    if blender:
        res["judge"] = judge_costs({"ref": ref_c, "offline": off_c, "live": live}, trk_c,
                                   work, f"{clip}_{fps:g}", workers, {"live": causal_retarget})
        res["causal_retarget_s"] = causal_retarget
    return res


# ------------------------------------------------------------------ report
def fmt_report(results, cfg):
    L = [f"# Stream replay: {cfg['name']}", "",
         f"{cfg['when']} · solver: **{cfg['solver']}** · SAM 3D Body: {cfg['sam3d']} · "
         f"{len({r['clip'] for r in results})} clips · live retarget: "
         + (f"causal ({cfg.get('causal_retarget'):g} s)" if cfg.get("causal_retarget") else "whole take (looks ahead)")
         + (f" · params: `{cfg['params']}`" if cfg.get("params") else ""), ""]
    if cfg.get("note"):
        L += [f"*{cfg['note']}.*", ""]
    for fps in sorted({r["fps"] for r in results}):
        rs = [r for r in results if r["fps"] == fps]
        m = lambda f: float(np.mean([f(r) for r in rs]))
        L += [f"## {fps:g} fps (budget {1000 / fps:.0f} ms/frame)", ""]
        L.append("| | offline @ fps | live |")
        L.append("|---|---|---|")
        L.append(f"| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | "
                 f"{m(lambda r: r['sk']['self_check']):.2f} (self-check) | **{m(lambda r: r['sk']['cost']):.2f}** |")
        L.append(f"| **dev**: pose drift from offline, mean / p95 (deg) | {m(lambda r: r['sk']['dev_self']):.1f} (self-check) | "
                 f"**{m(lambda r: r['sk']['dev']['mean']):.1f}** / {m(lambda r: r['sk']['dev']['p95']):.1f} |")
        if all("judge" in r for r in rs):
            L.append(f"| **judge cost vs. offline take** (1.00 = same; lower better) | "
                     f"{m(lambda r: r['judge']['offline']['cost']):.2f} | "
                     f"**{m(lambda r: r['judge']['live']['cost']):.2f}** |")
        for k, lab in (("body_deg", "body bone error vs. offline take (deg)"),
                       ("depth_wrong", "depth backwards vs. offline take (share of deep segments)"),
                       ("limb_deg", "main limbs (upper/fore arm, thigh, shin) vs. offline take (deg)"),
                       ("limb_depth_wrong", "main limbs: depth backwards (share)"), ("root_cm", "root travel error (cm)"),
                       ("head_deg", "head error (deg)"), ("face", "face blendshape error"),
                       ("hand_curl", "finger curl error")):
            L.append(f"| {lab} | {m(lambda r: r['vs_ref']['offline'][k]):.3g} | {m(lambda r: r['vs_ref']['live'][k]):.3g} |")
        L.append(f"| fidelity to 2D tracking, fid_body (deg; offline take: "
                 f"{m(lambda r: r['fidelity']['ref']['fid_body']):.3g}) | "
                 f"{m(lambda r: r['fidelity']['offline']['fid_body']):.3g} | {m(lambda r: r['fidelity']['live']['fid_body']):.3g} |")
        if all("judge" in r for r in rs):
            for k in ("offline", "live"):
                terms = {t: m(lambda r: r["judge"][k]["terms"].get(t, 0.0)) for t in rs[0]["judge"][k]["terms"]}
                top = sorted(terms.items(), key=lambda kv: -kv[1])[:4]
                L.append(f"| judge cost drivers, {k} | " + ", ".join(f"{t} {v:.2f}" for t, v in top) + " | |")
        p95 = [r["compute_ms"]["p95"] for r in rs]
        L += ["", f"**Latency:** compute p50 {m(lambda r: r['compute_ms']['p50']):.0f} ms, "
                  f"p95 {np.mean(p95):.0f} ms (worst clip {max(p95):.0f} ms, max push "
                  f"{max(r['compute_ms']['max'] for r in rs):.0f} ms) + lag {rs[0]['lag_s'] * 1e3:.0f} ms "
                  f"= **{m(lambda r: r['delay_ms_p95']):.0f} ms behind live** (p95). "
                  f"Real time on {sum(r['realtime'] for r in rs)}/{len(rs)} clips. "
                  f"Warm-up {rs[0]['warmup_s']:.1f} s.", ""]
        L += ["| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |",
              "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: -r["sk"]["cost"]):
            j = r.get("judge")
            L.append(f"| {r['clip']} | {r['sk']['cost']:.2f} | {r['sk']['dev']['mean']:.1f} / {r['sk']['dev']['p95']:.1f} | ")
            L[-1] += f"{j['live']['cost']:.2f} | {j['offline']['cost']:.2f} | " if j else "– | – | "
            L[-1] += f"{r['vs_ref']['live']['body_deg']:.1f} | {r['vs_ref']['live']['root_cm']:.1f} | {r['compute_ms']['p95']:.0f} |"
        L.append("")
    L += fmt_fine(results)
    L += ["Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. "
          "Live visemes are visual only (no audio).", ""]
    return "\n".join(L)


def fmt_fine(results):
    """Face + fingers table (mocap/finejudge.py): offline take at full rate, offline and
    live at the stream rate, and the raw tracker at the stream rate."""
    from . import finejudge
    rs = [r for r in results if "fine" in r]
    if not rs:
        return []
    L = []
    for fps in sorted({r["fps"] for r in rs}):
        rr = [r for r in rs if r["fps"] == fps]
        S = {k: finejudge.summarize([r["fine"][k] for r in rr]) for k in ("ref", "offline", "live", "raw")}
        def cell(k, key, fmt="{:.2f}"):
            v, n = S[k][key] if isinstance(S[k][key], tuple) else (S[k][key], None)
            return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)
        nf = S["live"]["face"][1]
        nh = S["live"]["finger_err"][1]
        L += [f"### Face + fingers @ {fps:g} fps (finejudge; face on {nf} clips with a big enough face, "
              f"fingers on {nh} clips)", "",
              "| | offline take (full rate) | offline @ fps | **live** | raw tracker @ fps |", "|---|---|---|---|---|"]
        rows = [("face", "**face score** (mean of blink F1 and expression r; higher better)"),
                ("blink_f1", "blink F1"), ("blink_recall", "blinks caught (recall)"),
                ("blink_precision", "avatar blinks that were real (precision)"),
                ("expr_r", "expression r (jaw, smile, brow vs. landmark geometry)"),
                ("finger_err", "**finger error**: solved hand vs. 2D hand keypoints (palm lengths; lower better)"),
                ("finger_p90", "finger error p90"), ("tracked", "share of seen-hand frames with tracked fingers"),
                ("finger_jit", "finger jitter (curl change, per 1/30 s)"),
                ("wrist_pops", "wrist pops (judge's pop formula on the hand direction; lower better)"),
                ("spin_seen", "wrist turns > 900 deg/s, hand seen (share of frames; tracker backs them)"),
                ("spin_hidden", "wrist turns > 900 deg/s, hand not seen (share; noise)")]
        for key, lab in rows:
            L.append(f"| {lab} | " + " | ".join(cell(k, key) for k in ("ref", "offline", "live", "raw")) + " |")
        L.append(f"| blinks: true / avatar / false | " + " | ".join(
            f"{S[k]['blinks_true']} / {S[k]['blinks_avatar']} / {S[k]['blinks_false']}" for k in ("ref", "offline", "live", "raw")) + " |")
        L.append("")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.stream", description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="*", help="clip names in takes/ (default: all with a .track.npz)")
    ap.add_argument("--fps", type=float, nargs="+", default=[10.0])
    ap.add_argument("--solver", default="window", choices=sorted(SOLVERS) + ["incremental"])
    ap.add_argument("--window", type=float, default=3.0, help="seconds of history the solver re-solves")
    ap.add_argument("--lag", type=float, default=0.5, help="window solver: commit this far behind live (s)")
    ap.add_argument("--sam3d", default="none",
                    help="none: no SAM 3D Body (it can't run at 10 fps); oracle: every frame, on time; "
                         "anchor[:DELAY]: in the background, one frame at a time, each result DELAY s late "
                         "(default 0.65, measured on the RTX 2070 SUPER)")
    ap.add_argument("--no-blender", action="store_true", help="skip the judge (no avatar retarget)")
    ap.add_argument("--causal-retarget", type=float, default=3.0,
                    help="retarget live takes from only the last N seconds per frame (0 = whole take, which "
                         "looks ahead and flatters live)")
    ap.add_argument("--name", help="results folder under reviews/stream/ (default: timestamp)")
    ap.add_argument("--workers", type=int, default=3, help="parallel Blender jobs per clip")
    ap.add_argument("--jobs", type=int, default=1,
                    help="clips in parallel (faster, but compute times are then not trustworthy)")
    ap.add_argument("--params", help="JSON of solver parameter overrides for the live and offline@fps solves")
    a = ap.parse_args(argv)

    clips = a.clips or sorted(f[:-10] for f in os.listdir(TAKES) if f.endswith(".track.npz"))
    name = a.name or dt.datetime.now().strftime("%Y%m%d-%H%M")
    out_dir = os.path.join(ROOT, "reviews", "stream", name)
    work = os.path.join(out_dir, "work")
    os.makedirs(work, exist_ok=True)
    if a.solver == "incremental":                # imported here: incremental.py imports this module
        from .incremental import IncrementalSolver
        SOLVERS["incremental"] = IncrementalSolver
    solver = SOLVERS[a.solver](window=a.window, lag=a.lag)
    cfg = {"name": name, "when": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "solver": solver.describe(),
           "sam3d": a.sam3d, "fps": a.fps, "clips": clips, "argv": sys.argv[1:],
           "params": a.params, "causal_retarget": a.causal_retarget}
    results = []
    jobs = [(clip, fps) for clip in clips for fps in a.fps]
    run = lambda cf_: run_clip(cf_[0], cf_[1], solver, a.sam3d, not a.no_blender, work, a.workers, a.params,
                               False, a.causal_retarget)

    def done(cf_, r, t0):
        results.append(r)
        j = r.get("judge")
        log(f"[stream] {cf_[0]} @ {cf_[1]:g} fps: body {r['vs_ref']['live']['body_deg']:.1f} deg "
            f"(offline {r['vs_ref']['offline']['body_deg']:.1f}), "
            + (f"judge {j['live']['cost']:.2f} (offline {j['offline']['cost']:.2f}), " if j else "")
            + f"p95 {r['compute_ms']['p95']:.0f} ms ({time.time() - t0:.0f} s)")
        json.dump({"config": cfg, "results": results}, open(os.path.join(out_dir, "results.json"), "w"), indent=1)

    if a.jobs > 1:
        cfg["note"] = f"{a.jobs} clips in parallel: compute times are not trustworthy"
        t0 = time.time()
        with cf.ProcessPoolExecutor(a.jobs) as ex:
            futs = {ex.submit(run_clip, c, f, solver, a.sam3d, not a.no_blender, work, a.workers, a.params,
                              False, a.causal_retarget): (c, f)
                    for c, f in jobs}
            for fu in cf.as_completed(futs):
                try:
                    done(futs[fu], fu.result(), t0)
                except Exception as e:
                    log(f"[stream] {futs[fu][0]} @ {futs[fu][1]:g} fps FAILED: {e}")
    else:
        for cf_ in jobs:
            t0 = time.time()
            try:
                done(cf_, run(cf_), t0)
            except Exception as e:                                     # one bad clip shouldn't end the run
                log(f"[stream] {cf_[0]} @ {cf_[1]:g} fps FAILED: {e}")
    if not results:
        sys.exit("no clip finished")
    rep = fmt_report(results, cfg)
    open(os.path.join(out_dir, "report.md"), "w").write(rep)
    print("\n" + rep)
    log(f"[stream] -> {out_dir}")


if __name__ == "__main__":
    main()
