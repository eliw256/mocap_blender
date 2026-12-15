"""Stream replay: score a live (causal) solver against the offline take, on cached clips.

  python -m mocap.replay                                   every cached clip, 10 fps, built-in solvers
  python -m mocap.replay --fps 10 15 30                    same, at three frame rates
  python -m mocap.replay --solver window --lag 3 --window 4
  python -m mocap.replay --solver mypkg.mod:MySolver       any LiveSolver subclass
  python -m mocap.replay --no-blender                      skeleton + fidelity only (no Blender, no .blend)
  python -m mocap.replay --no-sam3d                        the candidate gets no SAM 3D Body (live-realistic)

What happens to each clip:
  1. The cached tracking (takes/<clip>.track.npz, plus .sam3d.npz when present) is resampled
     to the target fps, the way a camera running at that rate would have produced it.
     Camera-motion deltas are composed across the skipped frames, not just dropped.
  2. Reference: the offline solver (solve.solve_arrays) on that whole resampled clip. This
     is "the offline take": same frames, same rate, but it sees the future.
  3. Candidate: a LiveSolver is fed the frames one at a time on a simulated clock. Frame k
     arrives at k/fps. Each push() is timed on this machine (wall clock), plus --track-ms
     for the trackers that the cached clips skip. If the solver is still busy when frames
     arrive, the default policy drops them and gives it the newest one, as a live system
     would; --policy queue keeps every frame and lets latency grow instead.
  4. Each frame's latency is the simulated time it was emitted minus the time it arrived.
     Frames the solver never emitted are shown by holding the last emitted pose (what the
     avatar would do), and counted in coverage.
  5. Both takes are scored the same way and the candidate is divided by the reference, so
     1.00 means "as good as offline" and lower is better:
       cost        judge.py on the retargeted avatar (needs Blender and the avatar .blend)
       sk_cost     the same idea on the solved skeleton before retargeting: pops and jitter
                   of limb directions, plus judge.py's fidelity guardrail vs. the raw 2D.
                   Works without Blender, and isn't softened by the retarget's smoothing.
       dev         how far the candidate's limbs point from the offline take's (degrees)

Caveat on `cost`: Blender's retarget step (blender/vrc_mocap.py) still smooths and plans
over the whole take, so it can hide jitter that a fully live pipeline would show. sk_cost
and dev don't have that blind spot; trust them for solver-side changes.

Timing is only as good as the machine it runs on: run it on the live target (the RTX 2070
box) for latency numbers that count. Clips run one at a time so timings don't interfere;
the Blender scoring afterwards runs in parallel.

Writing a live solver: subclass LiveSolver below. push() gets one frame and returns any
frames it is ready to commit, as {frame_index: {channel: value}} with the per-frame take
channels in solve.TAKE_FRAME_KEYS; take_meta() returns the per-take fields at the end.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import importlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAKES = os.path.join(ROOT, "takes")

TRACK_META = {"fps", "size", "src_size", "video", "arkit"}
SAM_META = {"size"}
BUDGET_S = 0.5            # Eli's maximum accepted delay, camera frame to avatar


def log(msg):
    print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)


def _quiet(*_a, **_k):
    pass


# ------------------------------------------------------------------ data plumbing
def frame_keys(d: dict, n: int, meta: set) -> list[str]:
    """Keys of d that hold one entry per frame."""
    return [k for k, v in d.items() if k not in meta and isinstance(v, np.ndarray)
            and v.ndim >= 1 and len(v) == n]


def available_clips(takes=TAKES):
    return sorted(f[:-10] for f in os.listdir(takes) if f.endswith(".track.npz"))


def load_clip(clip, takes=TAKES):
    trk = dict(np.load(os.path.join(takes, f"{clip}.track.npz"), allow_pickle=False))
    sp = os.path.join(takes, f"{clip}.sam3d.npz")
    sam = dict(np.load(sp)) if os.path.exists(sp) else None
    return trk, sam


def _compose_cam(cam, groups):
    """Camera motion over each group of source frames as one step. cam rows are
    (dx, dy, log scale, valid) from the previous frame; track.py measures them with
    optical flow. Composition follows solve_root: D <- s*D + d, S <- s*S."""
    out = np.zeros((len(groups), 4), cam.dtype)
    for g, rows in enumerate(groups):
        D, logS, ok = np.zeros(2), 0.0, False
        for j in rows:
            if cam[j, 3] > 0:
                s = np.exp(cam[j, 2])
                D = s * D + cam[j, :2]
                logS += cam[j, 2]
                ok = True
        if ok:
            out[g] = (D[0], D[1], logS, 1)
    return out


def resample(trk, sam, fps):
    """The clip as a camera at `fps` would have produced it. Returns (trk, sam, src)
    where src[k] is the source frame behind resampled frame k."""
    native = float(trk["fps"])
    n = len(trk["pose_px"])
    if fps >= native - 1e-6:
        src, fps = np.arange(n), native
    else:
        src = np.round(np.arange(0, n - 0.5, native / fps)).astype(int)
        src = np.unique(src[src < n])
    out = {k: v for k, v in trk.items()}
    for k in frame_keys(trk, n, TRACK_META):
        out[k] = trk[k][src]
    if "cam" in trk and len(src) != n:
        groups = [[src[0]]] + [list(range(a + 1, b + 1)) for a, b in zip(src[:-1], src[1:])]
        out["cam"] = _compose_cam(trk["cam"], groups)
    out["fps"] = np.float64(fps)
    sam_out = None
    if sam is not None:
        ns = len(sam["valid"])
        sam_out = {k: v for k, v in sam.items()}
        for k in frame_keys(sam, ns, SAM_META):
            v = sam[k]
            if ns < n:                              # runner stopped early (--limit): pad
                pad = np.zeros if v.dtype == bool else (lambda s, dtype: np.full(s, np.nan, dtype))
                v = np.concatenate([v, pad((n - ns,) + v.shape[1:], dtype=v.dtype)])
            sam_out[k] = v[src]
    return out, sam_out, src


def frame_row(d, keys, k):
    return {key: d[key][k] for key in keys}


def stack_rows(rows, keys, meta):
    out = {k: np.stack([r[k] for r in rows]) for k in keys}
    out.update(meta)
    return out


# ------------------------------------------------------------------ live solvers
class LiveSolver:
    """One frame in, any committed frames out.

    reset() gets the per-clip constants: track and SAM fields that aren't per frame (size,
    fps, video, ...) and the names of the per-frame fields. push(k, frame, sam_frame) gets
    frame k's per-frame fields (sam_frame is None without SAM 3D Body) and returns
    {frame_index: take_row}. flush() is called once after the last frame. Rows hold the
    channels in solve.TAKE_FRAME_KEYS for one frame."""
    name = "base"

    def reset(self, meta: dict, keys: list, sam_meta: dict | None, sam_keys: list | None):
        self.meta, self.keys, self.sam_meta, self.sam_keys = meta, keys, sam_meta, sam_keys

    def push(self, k: int, frame: dict, sam_frame: dict | None) -> dict:
        raise NotImplementedError

    def flush(self) -> dict:
        return {}

    def take_meta(self) -> dict:
        """Per-take fields: face_names, viseme_names, contact_names, human_leg_len, ..."""
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


def _take_meta(take):
    from .solve import TAKE_FRAME_KEYS
    return {k: v for k, v in take.items() if k not in TAKE_FRAME_KEYS and not k.startswith("_")}


class OfflineSolver(LiveSolver):
    """Today's program: wait for the whole clip, then solve it. Its output is the
    reference itself, so it must score exactly 1.00 (a self-check of the harness) and its
    latency is the clip length plus the solve."""
    name = "offline"

    def reset(self, *a):
        super().reset(*a)
        self.rows, self.sam_rows, self._take = [], [], None

    def push(self, k, frame, sam_frame):
        self.rows.append(frame)
        self.sam_rows.append(sam_frame)
        return {}

    def flush(self):
        from .solve import TAKE_FRAME_KEYS, solve_arrays
        trk = stack_rows(self.rows, self.keys, self.meta)
        sam = stack_rows(self.sam_rows, self.sam_keys, self.sam_meta) if self.sam_meta is not None else None
        self._take = solve_arrays(trk, sam, log=_quiet, audio=False)
        return {i: frame_row(self._take, TAKE_FRAME_KEYS, i) for i in range(len(self.rows))}

    def take_meta(self):
        return _take_meta(self._take)


class WindowSolver(LiveSolver):
    """The naive live path: on every frame, run the unchanged offline solver on the last
    `window` seconds and commit the frame `lag` frames behind the newest. lag > 0 lets
    the zero-phase filters see a little of the future at the price of lag/fps seconds.
    Each window is solved from scratch, so consecutive commits can disagree (pops); the
    only state carried over is root motion, which the solver measures relative to the
    window's first frame and which is stitched here to continue the committed path.
    When frames are dropped the window holds only the frames it was given, solved as if
    evenly spaced. This is the baseline any real live solver has to beat."""
    name = "window"

    def __init__(self, window_s=4.0, lag=0, min_s=1.0):
        self.window_s, self.lag, self.min_s = float(window_s), int(lag), float(min_s)

    def describe(self):
        return f"window({self.window_s:g}s, lag {self.lag})"

    def reset(self, *a):
        super().reset(*a)
        self.fps = float(self.meta["fps"])
        self.rows, self.sam_rows, self.idx = [], [], []    # what was pushed, and its frame index
        self.committed = {}             # position in self.rows -> committed row
        self.errors = 0
        self._last_take = None

    def _span(self):
        hi = len(self.rows)
        return max(0, hi - max(2, int(round(self.window_s * self.fps)))), hi

    def _solve(self, lo, hi):
        from .solve import solve_arrays
        trk = stack_rows(self.rows[lo:hi], self.keys, self.meta)
        sam = (stack_rows(self.sam_rows[lo:hi], self.sam_keys, self.sam_meta)
               if self.sam_meta is not None else None)
        try:
            take = solve_arrays(trk, sam, log=_quiet, audio=False)
        except Exception:               # e.g. no person anywhere in this window
            self.errors += 1
            return None
        self._last_take = take
        return take

    def _commit(self, take, lo, positions):
        """Commit pushed frames at these positions from a window solved over rows[lo:]."""
        from .solve import TAKE_FRAME_KEYS
        out = {}
        for pos in positions:
            if pos in self.committed or pos < lo:
                continue
            row = frame_row(take, TAKE_FRAME_KEYS, pos - lo)
            row["root"] = np.array(row["root"], copy=True)
            prev = max((p for p in self.committed if lo <= p < pos), default=None)
            if prev is not None:        # continue the committed path (x, depth)
                row["root"][:2] += self.committed[prev]["root"][:2] - take["root"][prev - lo, :2]
            self.committed[pos] = row
            out[self.idx[pos]] = row
        return out

    def push(self, k, frame, sam_frame):
        self.rows.append(frame)
        self.sam_rows.append(sam_frame)
        self.idx.append(k)
        lo, hi = self._span()
        pos = hi - 1 - self.lag
        if hi < max(2, int(round(self.min_s * self.fps))) or pos < lo:
            return {}
        take = self._solve(lo, hi)
        return {} if take is None else self._commit(take, lo, [pos])

    def flush(self):
        # The stream has ended: commit whatever is still pending from one last window.
        lo, hi = self._span()
        pending = [p for p in range(lo, hi) if p not in self.committed]
        if hi < 2 or not pending:
            return {}
        take = self._solve(lo, hi)
        return {} if take is None else self._commit(take, lo, pending)

    def take_meta(self):
        return _take_meta(self._last_take) if self._last_take is not None else {}


SOLVERS = {"offline": OfflineSolver, "window": WindowSolver}


def make_solver(spec, a):
    if spec == "window":
        return WindowSolver(a.window, a.lag)
    if spec in SOLVERS:
        return SOLVERS[spec]()
    mod, _, cls = spec.partition(":")
    return getattr(importlib.import_module(mod), cls)()


# ------------------------------------------------------------------ the replay
def replay(solver, trk, sam, track_ms=0.0, policy="drop", clock=time.perf_counter):
    """Feed trk (already at the target rate) to solver on a simulated real-time clock.
    Returns (take dict, timing dict). clock is injectable so tests can fake time."""
    fps = float(trk["fps"])
    period = 1.0 / fps
    n = len(trk["pose_px"])
    keys = frame_keys(trk, n, TRACK_META)
    meta = {k: v for k, v in trk.items() if k not in keys}
    if sam is not None:
        sam_keys = frame_keys(sam, n, SAM_META)
        sam_meta = {k: v for k, v in sam.items() if k not in sam_keys}
    else:
        sam_keys = sam_meta = None
    solver.reset(meta, keys, sam_meta, sam_keys)

    rows, emit_t = {}, np.full(n, np.nan)
    pushed, compute = [], []
    free_at, last = 0.0, -1

    def take_out(out, t):
        for i, r in out.items():
            if 0 <= i < n and i not in rows:
                rows[i] = r
                emit_t[i] = t

    while last < n - 1:
        if policy == "queue":
            k = last + 1
        else:   # drop: the newest frame that has arrived, or wait for the next one
            k = min(n - 1, max(last + 1, int(np.floor(free_at * fps + 1e-9))))
        start = max(k * period, free_at)
        t0 = clock()
        out = solver.push(k, frame_row(trk, keys, k), frame_row(sam, sam_keys, k) if sam is not None else None)
        dt_s = clock() - t0 + track_ms / 1000.0
        free_at = start + dt_s
        pushed.append(k)
        compute.append(dt_s)
        take_out(out, free_at)
        last = k
    t0 = clock()
    out = solver.flush()
    flush_s = clock() - t0
    take_out(out, free_at + flush_s)
    if not rows:
        raise RuntimeError(f"{solver.describe()} emitted no frames")

    # What the avatar shows: every frame holds the last committed pose (frames before the
    # first commit show the first one).
    order = sorted(rows)
    shown, j = [], 0
    for i in range(n):
        while j + 1 < len(order) and order[j + 1] <= i:
            j += 1
        shown.append(rows[order[j]] if order[j] <= i else rows[order[0]])
    take = {k: np.stack([np.asarray(r[k]) for r in shown]) for k in rows[order[0]]}
    take.update(solver.take_meta())
    take.update(fps=fps, n=n)

    emitted = ~np.isnan(emit_t)
    lat = emit_t[emitted] - np.arange(n)[emitted] * period
    dur = n * period
    timing = {
        "frames": n, "pushed": len(pushed), "emitted": int(emitted.sum()),
        "coverage": float(emitted.mean()),
        "fps_in": len(pushed) / dur,                  # frames the pipeline kept up with
        "lat_p50": float(np.percentile(lat, 50)), "lat_p95": float(np.percentile(lat, 95)),
        "lat_max": float(lat.max()),
        "compute_ms_p50": float(np.percentile(compute, 50) * 1000),
        "compute_ms_p95": float(np.percentile(compute, 95) * 1000),
        "flush_ms": flush_s * 1000,
        "errors": int(getattr(solver, "errors", 0)),
    }
    timing["within_budget"] = bool(timing["lat_p95"] <= BUDGET_S)
    return take, timing


# ------------------------------------------------------------------ scoring
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def skeleton_metrics(take):
    """judge.py's pops and jitter, on the solved skeleton instead of the avatar."""
    from .solve import L_ANK, L_WR, NOSE, R_ANK, R_WR, SEGMENTS
    fps = float(take["fps"])
    J = np.asarray(take["joints"], np.float64)
    k30 = 30.0 / fps
    d = _unit(np.stack([J[:, c] - J[:, p] for p, c, _k in SEGMENTS], 1))
    ang = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))) / k30
    pop = np.maximum(np.abs(np.diff(ang, axis=0)) - 6.0, 0)
    ext = [L_WR, R_WR, L_ANK, R_ANK, NOSE]
    acc = np.linalg.norm(np.diff(J[:, ext], 2, axis=0), axis=-1) / (k30 ** 2)
    hf = acc - np.minimum(acc, np.median(acc, axis=0))
    return {"sk_pops": float(pop.sum(1).mean()) * fps / 30, "sk_jitter": float(hf.mean()) * 30}


def deviation(take, ref):
    """How far the candidate is from the offline take, frame by frame."""
    from .solve import SEGMENTS
    a, b = np.asarray(take["joints"], np.float64), np.asarray(ref["joints"], np.float64)
    da = _unit(np.stack([a[:, c] - a[:, p] for p, c, _k in SEGMENTS], 1))
    db = _unit(np.stack([b[:, c] - b[:, p] for p, c, _k in SEGMENTS], 1))
    e = np.degrees(np.arccos(np.clip((da * db).sum(-1), -1, 1)))
    per_frame = e.mean(1)
    return {"dev_deg": float(per_frame.mean()), "dev_p95_deg": float(np.percentile(per_frame, 95)),
            "dev_face": float(np.abs(np.asarray(take["face"]) - np.asarray(ref["face"])).mean()),
            "dev_root_m": float(np.linalg.norm(np.asarray(take["root"]) - np.asarray(ref["root"]), axis=1).mean())}


def skeleton_cost(m, base):
    """1.00 = the offline take. Pops + half-weighted jitter, plus judge.py's fidelity
    penalties (same tolerances)."""
    from . import judge
    def cost(x):
        t = 1.0 * x["sk_pops"] / max(base["sk_pops"], 1.0) + 0.5 * x["sk_jitter"] / max(base["sk_jitter"], 0.02)
        return t + sum(judge.fidelity_penalties(x, base).values())
    return cost(m) / cost(base)


def score_take(take, trk):
    from . import judge
    return {**skeleton_metrics(take), **judge.fidelity_metrics(take, trk)}


def blender_metrics(take_path, trk, take, work):
    from . import judge
    from .devices import blender_exe
    from .tune import ADDON, BLEND, PROFILE
    motion = take_path.replace(".take.npz", ".motion.npz")
    cmd = [blender_exe(), "-b", BLEND, "--python", ADDON, "--", "apply", "--take", take_path,
           "--profile", PROFILE, "--export", motion]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0 or not os.path.exists(motion):
        raise RuntimeError(f"Blender failed on {os.path.basename(take_path)}:\n{(p.stdout + p.stderr)[-1500:]}")
    a, _pf = judge.appeal_metrics(np.load(motion), float(take["fps"]), take)
    return a


# ------------------------------------------------------------------ main
def run(a):
    from . import params
    from .solve import solve_arrays
    params.load(a.params)
    clips = a.clips or available_clips()
    name = a.name or dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    out_dir = os.path.join(ROOT, "reviews", "replay", name)
    os.makedirs(out_dir, exist_ok=True)
    work = a.keep or tempfile.mkdtemp(prefix="mocap_replay_")
    os.makedirs(work, exist_ok=True)
    solvers = a.solver or ["offline", "window"]
    log(f"[replay] {len(clips)} clips at {a.fps} fps; solvers {solvers}; "
        f"policy {a.policy}, tracker cost {a.track_ms:g} ms/frame; candidate SAM 3D Body "
        f"{'off' if a.no_sam3d else 'as cached'}; {'no Blender' if a.no_blender else 'Blender scoring'}")
    results = []
    jobs = []
    try:
        for fps in a.fps:
            for clip in clips:
                trk0, sam0 = load_clip(clip, a.takes)
                trk, sam, _src = resample(trk0, sam0, fps)
                t0 = time.perf_counter()
                ref = solve_arrays(trk, sam, log=_quiet, audio=False)
                ref.pop("_vis_info", None)
                ref_s = time.perf_counter() - t0
                ref_m = score_take(ref, trk)
                ref_path = os.path.join(work, f"{clip}@{fps:g}_reference.take.npz")
                np.savez_compressed(ref_path, **ref)
                jobs.append((ref_path, trk, ref))
                ref_m["_path"] = ref_path
                for spec in solvers:
                    solver = make_solver(spec, a)
                    take, timing = replay(solver, trk, None if a.no_sam3d else sam, a.track_ms, a.policy)
                    m = score_take(take, trk)
                    row = {"clip": clip, "fps": float(trk["fps"]), "solver": solver.describe(),
                           **timing, **m, **deviation(take, ref),
                           "sk_cost": skeleton_cost(m, ref_m), "reference": ref_m,
                           "reference_solve_s": ref_s}
                    path = os.path.join(work, f"{clip}@{fps:g}_{spec.replace(':', '_')}.take.npz")
                    np.savez_compressed(path, **take)
                    row["_take"] = path
                    jobs.append((path, trk, take))
                    results.append(row)
                    log(f"[replay] {clip} @{fps:g} {solver.describe()}: sk_cost {row['sk_cost']:.2f}, "
                        f"dev {row['dev_deg']:.1f} deg, latency p95 {timing['lat_p95'] * 1000:.0f} ms, "
                        f"fps {timing['fps_in']:.1f}, coverage {timing['coverage']:.0%}")
        if not a.no_blender:
            log(f"[replay] retargeting {len(jobs)} takes in Blender ({a.workers} at a time)")
            with cf.ThreadPoolExecutor(a.workers) as ex:
                futs = {p: ex.submit(blender_metrics, p, trk, take, work) for p, trk, take in jobs}
                appeal = {p: f.result() for p, f in futs.items()}
            from . import judge
            for row in results:
                ref_path = row["reference"]["_path"]
                fid = {k: v for k, v in row["reference"].items() if k in judge.FID_TOL}
                base = {**fid, **appeal[ref_path]}
                cand = {**{k: row[k] for k in fid if k in row}, **appeal[row["_take"]]}
                row["cost"] = judge.relative_cost(cand, base)[0]
                row["appeal"], row["reference_appeal"] = appeal[row["_take"]], appeal[ref_path]
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    for r in results:
        r.pop("_take", None)
        r["reference"].pop("_path", None)
    info = {"name": name, "clips": clips, "fps": a.fps, "solvers": solvers, "policy": a.policy,
            "track_ms": a.track_ms, "candidate_sam3d": not a.no_sam3d, "blender": not a.no_blender,
            "window_s": a.window, "lag": a.lag, "budget_s": BUDGET_S, "machine": machine(),
            "date": dt.datetime.now().isoformat(timespec="seconds")}
    json.dump({"info": info, "results": results}, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    write_report(out_dir, info, results)
    return results


def machine():
    s = f"{platform.system()} {platform.machine()}, {platform.processor() or 'cpu'}"
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5)
        if g.returncode == 0 and g.stdout.strip():
            s += f", {g.stdout.strip().splitlines()[0]}"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return s


def summarize(results):
    groups = {}
    for r in results:
        groups.setdefault((r["fps"], r["solver"]), []).append(r)
    rows = []
    for (fps, solver), rs in sorted(groups.items()):
        g = lambda k: float(np.mean([r[k] for r in rs])) if all(k in r for r in rs) else None
        rows.append({"fps": fps, "solver": solver, "clips": len(rs), "cost": g("cost"),
                     "sk_cost": g("sk_cost"), "dev_deg": g("dev_deg"),
                     "lat_p95": float(np.max([r["lat_p95"] for r in rs])), "fps_in": g("fps_in"),
                     "coverage": g("coverage"), "compute_ms_p95": float(np.max([r["compute_ms_p95"] for r in rs])),
                     "within_budget": all(r["within_budget"] for r in rs)})
    return rows


def write_report(d, info, results):
    f2 = lambda v, fmt: "-" if v is None else f"{v:{fmt}}"
    L = [f"# Stream replay: {info['name']}", "",
         f"{len(info['clips'])} clips, {info['date']} on {info['machine']}. Policy `{info['policy']}`, "
         f"tracker cost {info['track_ms']:g} ms/frame added, candidate SAM 3D Body "
         f"{'as cached' if info['candidate_sam3d'] else 'off'}, budget {info['budget_s'] * 1000:.0f} ms (p95).", "",
         "Costs are relative to the offline take of the same frames (1.00 = offline quality, lower is better). "
         "`cost` is judge.py on the avatar (Blender); `sk_cost` is the solved skeleton; `dev` is the mean angle "
         "between the candidate's limbs and the offline take's. Latency is the worst clip's p95.", "",
         "## Summary", "",
         "| fps | solver | cost | sk_cost | dev (deg) | p95 latency (ms) | fps kept | coverage | compute p95 (ms) | in budget |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summarize(results):
        L.append(f"| {s['fps']:g} | {s['solver']} | {f2(s['cost'], '.2f')} | {f2(s['sk_cost'], '.2f')} | "
                 f"{f2(s['dev_deg'], '.1f')} | {s['lat_p95'] * 1000:.0f} | {f2(s['fps_in'], '.1f')} | "
                 f"{f2(s['coverage'], '.0%')} | {s['compute_ms_p95']:.0f} | {'yes' if s['within_budget'] else 'no'} |")
    L += ["", "## Per clip", "",
          "| clip | fps | solver | cost | sk_cost | dev (deg) | dev p95 | pops sk (ref → cand) | motion lost (ref → cand) | p95 latency (ms) | fps kept | errors |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        ref = r["reference"]
        L.append(f"| {r['clip']} | {r['fps']:g} | {r['solver']} | {f2(r.get('cost'), '.2f')} | {r['sk_cost']:.2f} | "
                 f"{r['dev_deg']:.1f} | {r['dev_p95_deg']:.1f} | {ref['sk_pops']:.2f} → {r['sk_pops']:.2f} | "
                 f"{f2(ref.get('fid_motion'), '.0%')} → {f2(r.get('fid_motion'), '.0%')} | "
                 f"{r['lat_p95'] * 1000:.0f} | {r['fps_in']:.1f} | {r['errors']} |")
    with open(os.path.join(d, "report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    log(f"[replay] report: {os.path.relpath(os.path.join(d, 'report.md'), ROOT)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.replay", description=__doc__.split("\n")[0])
    ap.add_argument("--clips", nargs="+", help="default: every takes/*.track.npz")
    ap.add_argument("--takes", default=TAKES, help="folder of cached .track.npz / .sam3d.npz")
    ap.add_argument("--fps", nargs="+", type=float, default=[10.0], help="stream rate(s) (default 10)")
    ap.add_argument("--solver", nargs="+", help="offline, window, or module:Class (default: offline window)")
    ap.add_argument("--window", type=float, default=4.0, help="window solver: seconds of history solved per frame")
    ap.add_argument("--lag", type=int, default=0, help="window solver: frames of look-ahead before committing")
    ap.add_argument("--policy", choices=["drop", "queue"], default="drop",
                    help="drop (default): busy solver skips to the newest frame; queue: every frame, latency grows")
    ap.add_argument("--track-ms", type=float, default=0.0,
                    help="tracker time per frame to add to each push (cached clips skip tracking)")
    ap.add_argument("--no-sam3d", action="store_true", help="candidate solvers get no SAM 3D Body")
    ap.add_argument("--no-blender", action="store_true", help="skip the avatar (judge) cost")
    ap.add_argument("--params", help="solver parameter overrides (JSON), as for mocap solve")
    ap.add_argument("--workers", type=int, default=5, help="Blender scorings in parallel")
    ap.add_argument("--name", help="report folder under reviews/replay/ (default: date_time)")
    ap.add_argument("--keep", help="keep the takes in this folder instead of a temporary one")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
