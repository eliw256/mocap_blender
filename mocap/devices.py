"""Pick the fastest working hardware for each piece, on macOS or Linux.

Every choice can be forced with an environment variable, so a machine where the
automatic pick misbehaves never needs a code change:

  MOCAP_DECODE   ffmpeg hardware decode: videotoolbox | cuda | auto | none
  MOCAP_MP_GPU   MediaPipe GPU delegate: 1 | 0
  MOCAP_ONNX     RTMW3D device for rtmlib: mps (CoreML) | cuda | cpu
  BLENDER        path to the Blender executable

Defaults and why:
  * macOS: VideoToolbox decode, MediaPipe on Metal, RTMW3D on CoreML - all measured
    on an M2 (pose 62 -> 11 ms, RTMW3D 257 -> 36 ms).
  * Linux + NVIDIA: NVDEC decode via ffmpeg's `cuda` hwaccel, RTMW3D on ONNX
    Runtime's CUDA provider. MediaPipe stays on the CPU: its Python GPU delegate on
    Linux needs an EGL/OpenGL ES setup that is easy to get wrong, and a wrong setup
    can crash the process instead of raising an error. Set MOCAP_MP_GPU=1 to try it.
  * Anything else: plain CPU, which always works.
  SAM 3D Body chooses for itself (CUDA > MPS > CPU) inside its own environment.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys

IS_MAC = sys.platform == "darwin"


@functools.lru_cache(None)
def has_nvidia() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


@functools.lru_cache(None)
def ffmpeg_hwaccels() -> set[str]:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True,
                             timeout=10).stdout
        return {l.strip() for l in out.splitlines()[1:] if l.strip()}
    except Exception:
        return set()


def decode_hwaccel() -> str | None:
    """ffmpeg -hwaccel value, or None for software decoding."""
    forced = os.environ.get("MOCAP_DECODE")
    if forced:
        return None if forced == "none" else forced
    acc = ffmpeg_hwaccels()
    if IS_MAC and "videotoolbox" in acc:
        return "videotoolbox"
    if has_nvidia() and "cuda" in acc:
        return "cuda"
    return None


def mediapipe_gpu() -> bool:
    forced = os.environ.get("MOCAP_MP_GPU")
    if forced is not None:
        return forced == "1"
    return IS_MAC


@functools.lru_cache(None)
def onnx_device() -> str:
    """rtmlib device string for RTMW3D's pose model."""
    forced = os.environ.get("MOCAP_ONNX")
    if forced:
        return forced
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
    except Exception:
        return "cpu"
    if "CUDAExecutionProvider" in prov:
        return "cuda"
    if IS_MAC and "CoreMLExecutionProvider" in prov:
        return "mps"            # rtmlib's name for the CoreML provider
    return "cpu"


def detector_device() -> str:
    """RTMW3D's person detector (YOLOX). Never CoreML: ONNX Runtime's CoreML
    provider mis-shapes this model's output. CUDA is fine."""
    return "cuda" if onnx_device() == "cuda" else "cpu"


def blender_exe() -> str:
    env = os.environ.get("BLENDER")
    if env:
        return env
    found = shutil.which("blender")
    if found:
        return found
    for p in ("/Applications/Blender.app/Contents/MacOS/Blender",
              os.path.expanduser("~/Applications/Blender.app/Contents/MacOS/Blender"),
              "/snap/bin/blender", "/usr/bin/blender", "/opt/blender/blender"):
        if os.path.exists(p):
            return p
    return "blender"


def summary() -> str:
    return (f"decode={decode_hwaccel() or 'software'}  mediapipe={'gpu' if mediapipe_gpu() else 'cpu'}  "
            f"rtmw3d={onnx_device()}  blender={blender_exe()}")


if __name__ == "__main__":
    print(summary())
