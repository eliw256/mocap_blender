"""Video I/O helpers built on ffmpeg.

Why ffmpeg pipes instead of cv2.VideoCapture?
  * ffmpeg can hardware-decode (VideoToolbox on Apple Silicon) and downscale in
    the same step, so a 4K file never has to exist as 4K numpy arrays in Python.
    For phone.mp4 (3840x2160) this alone makes decoding several times faster.
  * Seeking with `-ss` before `-i` is fast *and* frame-accurate when decoding,
    which lets several worker processes each decode their own slice of the video.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import numpy as np


@dataclass
class VideoInfo:
    path: str
    width: int          # source size
    height: int
    fps: float
    n_frames: int
    duration: float
    has_audio: bool
    rotation: int = 0

    def scaled_size(self, max_side: int) -> tuple[int, int]:
        """Size after downscaling so the long side is <= max_side (even numbers)."""
        w, h = (self.height, self.width) if self.rotation in (90, 270) else (self.width, self.height)
        s = min(1.0, max_side / max(w, h))
        return int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)


def probe(path: str) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    meta = json.loads(out)
    v = next(s for s in meta["streams"] if s["codec_type"] == "video")
    num, den = (int(x) for x in v.get("avg_frame_rate", "0/1").split("/"))
    if not num:
        num, den = (int(x) for x in v["r_frame_rate"].split("/"))
    fps = num / den
    duration = float(v.get("duration") or meta["format"]["duration"])
    n = int(v.get("nb_frames") or round(duration * fps))
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"]) % 360
    rot = int(v.get("tags", {}).get("rotate", rot)) % 360
    has_audio = any(s["codec_type"] == "audio" for s in meta["streams"])
    return VideoInfo(path, int(v["width"]), int(v["height"]), fps, n, duration, has_audio, rot)


def read_frames(info: VideoInfo, max_side: int, start: int = 0, count: int | None = None,
                channels: int = 3, out_fps: float | None = None):
    """Yield (frame_index, uint8 HxWxC) for frames [start, start+count). C=3 RGB, C=4 RGBA
    (the Metal GPU delegate of MediaPipe only accepts 4-channel images).

    ffmpeg applies the display rotation for us, so frames are always upright.
    """
    w, h = info.scaled_size(max_side)
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    # Hardware decode where available: VideoToolbox on macOS, NVDEC ('cuda') with an
    # NVIDIA GPU on Linux (see devices.py). Frames come back to system memory either
    # way, so the scale filter and raw output below are the same on every machine.
    from .devices import decode_hwaccel
    acc = decode_hwaccel()
    if acc:
        cmd += ["-hwaccel", acc]
    if start:
        cmd += ["-ss", f"{start / info.fps:.6f}"]
    cmd += ["-i", info.path]
    if count is not None:
        cmd += ["-frames:v", str(count)]
    vf = (f"fps={out_fps}," if out_fps else "") + f"scale={w}:{h}:flags=area"   # out_fps: a slower camera
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgba" if channels == 4 else "rgb24", "-an", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * channels * 4)
    frame_bytes = w * h * channels
    i = start
    try:
        while count is None or i < start + count:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w, channels)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def read_audio(path: str, sr: int = 16000) -> np.ndarray | None:
    """Mono float32 audio at `sr` Hz, or None when the file has no audio track."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1", "-ar", str(sr),
         "-f", "f32le", "-"], capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, np.float32).copy()
