"""Profile the live path: milliseconds per stage per frame, at the stream's frame rate,
on this machine.

  python -m mocap.profile_live                         default clips, 10 fps, MediaPipe CPU and GPU
  python -m mocap.profile_live dance --frames 150 --sam-background

A 10 fps camera is simulated by reading the video at 10 fps (ffmpeg's fps filter), and
every stage of the live path runs in order, one frame at a time, in one process:

  decode          waiting for the next frame (ffmpeg, hardware decode where available)
  mediapipe_pose  PoseLandmarker (heavy) on the whole frame
  rtmw3d          RTMW3D whole-body (ONNX Runtime; CUDA on the RTX 2070)
  face_crop       head crop + FaceLandmarker (blendshapes, head pose)
  hands_holistic  HolisticLandmarker for the hands
  hands_crop      per-side hand crop + HandLandmarker, only where Holistic missed
  camera_flow     background optical flow (camera pan/zoom)
  solve           the zero-lag causal solver (mocap/stream.py CausalSolver), per push
  retarget        the causal retarget in Blender (each frame from the last 3 s)

Not measured: sending the pose to a live viewport (not built yet). With
--sam-background, SAM 3D Body runs concurrently on the same GPU (as the live anchor
would), to see what it costs the other stages.

Results: reviews/profile/<name>/report.md and results.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = ["decode", "mediapipe_pose", "rtmw3d", "face_crop", "hands_holistic", "hands_crop", "camera_flow"]
BUDGET_MS = 100.0


def video_of(clip):
    """The clip's video: as recorded in its track, else by name in stock_videos/ (tracks
    made on another machine keep that machine's path)."""
    v = str(np.load(os.path.join(ROOT, "takes", f"{clip}.track.npz"))["video"])
    if os.path.exists(v):
        return v
    local = os.path.join(ROOT, "stock_videos", os.path.basename(v))
    if os.path.exists(local):
        return local
    raise FileNotFoundError(f"video for {clip} not found ({v}, {local})")


def track_timed(video, frames, fps, gpu, max_side):
    """Run the tracker frame by frame with timers (fresh process state: gpu is per call)."""
    from .track import _track_chunk, ARKIT
    from .video import probe
    info = probe(video)
    W, H = info.scaled_size(max_side)
    _start, out = _track_chunk((video, max_side, 0, frames, gpu, fps, True))
    tm = out.pop("_timing")
    used_gpu = out.pop("_gpu")
    n = int(np.isfinite(out["pose_px"][:, 0, 0]).sum()) if len(out["pose_px"]) else 0
    trk = {**out, "fps": np.float64(fps), "size": np.array([W, H]), "src_size": np.array([info.width, info.height]),
           "video": "", "arkit": np.array(ARKIT)}
    nn = min(len(v) for v in tm.values())
    trk = {k: (v[:nn] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(out["pose_px"]) else v)
           for k, v in trk.items()}
    return trk, {k: np.array(v[:nn]) for k, v in tm.items()}, used_gpu, n


def solve_timed(trk, fps):
    from .stream import CausalSolver, replay
    from . import params
    params.load({})
    take, times, first = replay(CausalSolver(window=3.0), trk, None, fps)
    return take, times * 1e3


def retarget_timed(take, work):
    """Per-frame causal retarget time, as Blender logs it."""
    from .devices import blender_exe
    tp = os.path.join(work, "profile.take.npz")
    np.savez_compressed(tp, **{k: v for k, v in take.items() if not k.startswith("_")})
    p = subprocess.run([blender_exe(), "-b", os.path.join(ROOT, "skip4D_Chibi_Base_MAMMAL_V1.2.1.blend"),
                        "--python", os.path.join(ROOT, "blender", "vrc_mocap.py"), "--", "apply", "--take", tp,
                        "--profile", os.path.join(ROOT, "profiles", "skip4d_chibi.json"), "--causal-window", "3"],
                       capture_output=True, text=True, cwd=ROOT)
    for line in p.stdout.splitlines():
        if "ms/frame" in line:
            p50 = float(line.split("p50 ")[1].split()[0])
            p95 = float(line.split("p95 ")[1].split()[0])
            return p50, p95
    raise RuntimeError("Blender did not report retarget timing:\n" + (p.stdout + p.stderr)[-1500:])


def stat(a, skip=5):
    a = np.asarray(a, float)[skip:] if len(a) > skip + 5 else np.asarray(a, float)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}


def start_sam_background(video):
    """SAM 3D Body on the same GPU, looping, as the live anchor would run."""
    py = os.path.join(ROOT, ".venv-sam3d", "bin", "python")
    if not os.path.exists(py):
        return None
    track = os.path.join(ROOT, "takes", "dance.track.npz")
    out = os.path.join(ROOT, "reviews", "profile", "_sam_bg.npz")
    cmd = ["bash", "-c", f"while true; do {py} {ROOT}/mocap/sam3d_runner.py {video} {track} {out} --limit 400; done"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(40)          # model load, then it is busy on the GPU
    return proc


def main():
    ap = argparse.ArgumentParser(prog="mocap.profile_live", description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="*", default=["dance", "aist_LH_adv", "phone"])
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--frames", type=int, default=120, help="frames per clip at the stream rate")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--mediapipe", nargs="+", default=["cpu", "gpu"], choices=["cpu", "gpu"])
    ap.add_argument("--sam-background", action="store_true")
    ap.add_argument("--name")
    a = ap.parse_args()
    name = a.name or dt.datetime.now().strftime("%Y%m%d-%H%M")
    out_dir = os.path.join(ROOT, "reviews", "profile", name)
    os.makedirs(out_dir, exist_ok=True)
    from .devices import summary
    rows, results = [], []
    sam = start_sam_background(video_of(a.clips[0])) if a.sam_background else None
    try:
        for mode in a.mediapipe:
            for clip in a.clips:
                t0 = time.time()
                trk, tm, used_gpu, n = track_timed(video_of(clip), a.frames, a.fps, mode == "gpu", a.max_side)
                take, solve_ms = solve_timed(trk, a.fps)
                r50, r95 = retarget_timed(take, out_dir)
                st = {k: stat(tm[k]) for k in STAGES if k in tm}
                st["solve"] = stat(solve_ms)
                st["retarget"] = {"p50": r50, "p95": r95, "mean": r50}
                per_frame = sum(np.asarray(tm[k]) for k in STAGES if k in tm)
                res = {"clip": clip, "mediapipe": "gpu" if used_gpu else "cpu", "asked": mode, "frames": len(per_frame),
                       "person_frames": n, "stages": st, "tracking_total": stat(per_frame),
                       "sam_background": bool(sam)}
                res["total_p50"] = res["tracking_total"]["p50"] + st["solve"]["p50"] + r50
                results.append(res)
                print(f"[profile] {clip} mediapipe={res['mediapipe']}: tracking p50 {res['tracking_total']['p50']:.0f} ms, "
                      f"solve {st['solve']['p50']:.0f}, retarget {r50:.0f} -> {res['total_p50']:.0f} ms/frame "
                      f"({time.time() - t0:.0f} s)", flush=True)
    finally:
        if sam is not None:
            os.killpg(sam.pid, 9)
    json.dump({"devices": summary() if callable(summary) else str(summary), "fps": a.fps, "results": results},
              open(os.path.join(out_dir, "results.json"), "w"), indent=1, default=str)
    open(os.path.join(out_dir, "report.md"), "w").write(fmt_report(results, a, name))
    print(open(os.path.join(out_dir, "report.md")).read())


def fmt_report(results, a, name):
    L = [f"# Live path profile: {name}", "",
         f"{dt.datetime.now():%Y-%m-%d %H:%M} · {a.fps:g} fps · {', '.join(a.clips)} · {a.frames} frames each · "
         f"SAM 3D Body in the background: {'yes' if a.sam_background else 'no'} · budget {BUDGET_MS:.0f} ms total delay", ""]
    for mode in sorted({r["mediapipe"] for r in results}):
        rs = [r for r in results if r["mediapipe"] == mode]
        L += [f"## MediaPipe on the {mode.upper()}", "", "| stage | p50 ms | p95 ms |", "|---|---|---|"]
        for k in STAGES + ["solve", "retarget"]:
            if all(k in r["stages"] for r in rs):
                L.append(f"| {k} | {np.mean([r['stages'][k]['p50'] for r in rs]):.1f} | "
                         f"{np.mean([r['stages'][k]['p95'] for r in rs]):.1f} |")
        tot = np.mean([r["total_p50"] for r in rs])
        L.append(f"| **total (sequential)** | **{tot:.0f}** | |")
        L += ["", f"Sequential p50 total is **{tot:.0f} ms** against a {BUDGET_MS:.0f} ms budget"
                  f" ({'within' if tot <= BUDGET_MS else 'over by ' + format(tot - BUDGET_MS, '.0f') + ' ms'}).", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
