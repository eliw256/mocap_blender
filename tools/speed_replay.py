"""Latency by replay (S1): play recorded clips through the real live server as a 30 fps camera, no one at the webcam.

  .venv/bin/python tools/speed_replay.py --clips dance phone winner --mode lean --face off
  .venv/bin/python tools/speed_replay.py --mode student          # today's --body student (L0) for comparison

Starts `python -m mocap.live` on a spare port (default 8795; never 8770, Eli's viewport), one session per clip
(looped), waits `--warm` seconds, then reads the last `--secs` seconds of /history.json: capture -> done latency
p50/p95, processing rate, dropped frames, per-stage medians. Stops its own server (its PID) at the end.
Results: out/distill/speed/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "/home/eli/Documents/mocap_blender/out/distill/speed"


def get(port, path, timeout=30):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["dance", "phone", "winner", "excited", "aist2_WA_sBM_c01", "aist_JS_adv"])
    ap.add_argument("--mode", choices=["lean", "student", "pipeline"], default="lean")
    ap.add_argument("--face", default="off")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--port", type=int, default=8795)
    ap.add_argument("--warm", type=float, default=8.0)
    ap.add_argument("--secs", type=float, default=15.0)
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    assert a.port != 8770, "never on Eli's viewport port"
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", a.port)) != 0, f"port {a.port} is in use"
    args = [os.path.join(ROOT, ".venv", "bin", "python"), "-m", "mocap.live", "--port", str(a.port), "--fps", str(a.fps)]
    if a.mode != "pipeline":
        args += ["--body", "student"]
    if a.mode == "lean":
        args += ["--lean", "--face", a.face]
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(OUT, f"server_{a.port}.log"), "w")
    proc = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    res = {}
    try:
        t_end = time.time() + 60
        while time.time() < t_end:
            try:
                get(a.port, "/session.json", 2)
                break
            except Exception:
                time.sleep(1)
        for clip in a.clips:
            q = urllib.parse.urlencode({"source": "video", "path": f"stock_videos/{clip}.mp4", "loop": 1, "fps": a.fps})
            get(a.port, "/session/start?" + q, 120)
            time.sleep(a.warm + a.secs)
            h = get(a.port, f"/history.json?n={int(a.secs * a.fps)}")
            get(a.port, "/session/stop", 60)
            lat = np.array([r["latency_ms"] for r in h if r.get("person")])
            fpsv = np.array([r["fps"] for r in h if r.get("fps")])
            keys = sorted({k for r in h for k in r["ms"]})
            med = {k: round(float(np.median([r["ms"][k] for r in h if k in r["ms"]])), 1) for k in keys}
            p95 = {k: round(float(np.percentile([r["ms"][k] for r in h if k in r["ms"]], 95)), 1) for k in keys}
            res[clip] = {"frames": len(h), "latency_p50": round(float(np.median(lat)), 1) if len(lat) else None,
                         "latency_p95": round(float(np.percentile(lat, 95)), 1) if len(lat) else None,
                         "fps_median": round(float(np.median(fpsv)), 2) if len(fpsv) else None,
                         "dropped_frac": round((h[-1]["dropped"] - h[0]["dropped"]) / max(1, h[-1]["frame"] - h[0]["frame"]), 3),
                         "ms_median": med, "ms_p95": p95}
            print(clip, {k: v for k, v in res[clip].items() if k not in ("ms_median", "ms_p95")}, flush=True)
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    allv = lambda k: [r[k] for r in res.values() if r[k] is not None]
    summ = {"latency_p50": round(float(np.median(allv("latency_p50"))), 1),
            "latency_p95": round(float(np.median(allv("latency_p95"))), 1),
            "latency_p95_worst": round(float(np.max(allv("latency_p95"))), 1),
            "fps_median": round(float(np.median(allv("fps_median"))), 2), "clips": len(res)}
    print(summ)
    name = a.name or f"{a.mode}_face{a.face}"
    json.dump({"args": vars(a), "summary": summ, "per_clip": res}, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
