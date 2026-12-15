"""Command line for the whole pipeline.

  python -m mocap run   VIDEO [--blend AVATAR.blend] [--profile P.json] [--preview]
        track + solve + apply into a copy of the avatar .blend (the original is never touched)
  python -m mocap take  VIDEO [-o OUT.take.npz]        track + solve only
  python -m mocap track VIDEO [-o OUT.track.npz]       stage 1 only
  python -m mocap solve TRACK.npz [-o OUT.take.npz]    stage 2 only
  python -m mocap profile AVATAR.blend [-o P.json]     auto-detect an avatar profile

Why three stages with files in between? Tracking is the slow part (neural nets on
every frame). Solving and retargeting take seconds. Keeping the outputs on disk
means you can re-tune smoothing, try another avatar, or change a profile without
ever re-running the trackers.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from .devices import blender_exe

BLENDER = blender_exe()
ADDON = os.path.join(ROOT, "blender", "vrc_mocap.py")


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def _blender(blend, *args):
    cmd = [BLENDER, "-b", blend, "--python", ADDON, "--", *args]
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("["):
            print(line)
    if p.returncode != 0 or "Traceback (most recent call last)" in p.stdout + p.stderr.replace(
            "Extension bl_ext", ""):
        tb = [l for l in (p.stdout + p.stderr).splitlines() if "vrc_mocap" in l or "Error" in l]
        if any("vrc_mocap" in l for l in tb):
            sys.exit("Blender step failed:\n" + "\n".join(tb[-12:]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "take", "track"):
        s = sub.add_parser(name)
        s.add_argument("video")
        s.add_argument("-o", "--out")
        s.add_argument("--max-side", type=int, default=1280,
                       help="downscale long side for tracking (default 1280)")
        s.add_argument("--workers", type=int)
        s.add_argument("--cpu", action="store_true", help="force MediaPipe onto the CPU")
        s.add_argument("--focal", type=float, default=0.8,
                       help="camera focal length as a fraction of the long image side")
        s.add_argument("--sam3d-full", action="store_true",
                       help="SAM 3D Body with its detailed hand pass (about 3x slower)")
        s.add_argument("--fp16", action="store_true",
                       help="SAM 3D Body in half precision on an NVIDIA GPU (faster)")
        s.add_argument("--no-sam3d", action="store_true",
                       help="skip SAM 3D Body even if installed (faster, less accurate body)")
        if name == "run":
            s.add_argument("--blend", default=os.path.join(ROOT, "skip4D_Chibi_Base_MAMMAL_V1.2.1.blend"))
            s.add_argument("--profile", help="avatar profile JSON (auto-detected if omitted)")
            s.add_argument("--preview", action="store_true", help="also render body+face review videos")
            s.add_argument("--retrack", action="store_true", help="ignore cached tracking")
    s = sub.add_parser("solve")
    s.add_argument("track")
    s.add_argument("-o", "--out")
    s.add_argument("--params", help="JSON of solver parameter overrides (see mocap/params.py)")
    s = sub.add_parser("profile")
    s.add_argument("blend")
    s.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, "takes"), exist_ok=True)

    if a.cmd == "profile":
        out = a.out or os.path.join(ROOT, "profiles", _stem(a.blend) + ".json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        _blender(os.path.abspath(a.blend), "profile", "--out", os.path.abspath(out))
        print(f"Review/tune it, then: python -m mocap run VIDEO --blend {a.blend} --profile {out}")
        return
    if a.cmd == "solve":
        from .solve import solve_take
        solve_take(a.track, a.out or a.track.replace(".track.npz", ".take.npz"), params=a.params)
        return

    from .track import track_video
    from .solve import solve_take
    t0 = time.time()
    stem = _stem(a.video)
    track_path = os.path.join(ROOT, "takes", stem + ".track.npz")
    if a.cmd == "track":
        track_video(a.video, a.out or track_path, a.max_side, a.workers, False if a.cpu else None)
        return
    take_path = (a.out if a.cmd == "take" and a.out else os.path.join(ROOT, "takes", stem + ".take.npz"))
    if not os.path.exists(track_path) or getattr(a, "retrack", False) or \
            os.path.getmtime(track_path) < os.path.getmtime(a.video):
        track_video(a.video, track_path, a.max_side, a.workers, False if a.cpu else None)
    else:
        print(f"[track] using cached {track_path}")
    sam_py = os.path.join(ROOT, ".venv-sam3d", "bin", "python")
    sam_out = track_path.replace(".track.npz", ".sam3d.npz")
    if os.path.exists(sam_py) and not a.no_sam3d and (
            not os.path.exists(sam_out) or os.path.getmtime(sam_out) < os.path.getmtime(track_path)):
        print("[sam3d] running SAM 3D Body (about 2 s per frame)...", flush=True)
        cmd = [sam_py, os.path.join(ROOT, "mocap", "sam3d_runner.py"), a.video, track_path, sam_out]
        cmd += ["--max-side", str(a.max_side)]
        if a.sam3d_full:
            cmd.append("--full")
        if a.fp16:
            cmd.append("--fp16")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print("[sam3d] failed; continuing without it")
    solve_take(track_path, take_path, focal=a.focal)
    if a.cmd == "take":
        print(f"done in {time.time() - t0:.1f}s -> {take_path}")
        return

    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    blend_out = os.path.join(ROOT, "out", f"{stem}.blend")
    args = ["apply", "--take", take_path, "--save", blend_out]
    if a.profile:
        args += ["--profile", os.path.abspath(a.profile)]
    if a.preview:
        os.makedirs(os.path.join(ROOT, "renders"), exist_ok=True)
        args += ["--preview", os.path.join(ROOT, "renders", f"{stem}_body.mp4")]
    _blender(os.path.abspath(a.blend), *args)
    print(f"done in {time.time() - t0:.1f}s -> {blend_out}")


if __name__ == "__main__":
    main()
