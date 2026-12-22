"""RTMW (RTMPose wholebody, 133 points, official mmpose ONNX via rtmlib's URLs) as a TensorRT FP16 engine, top-down
on a box, mapped to our 75 points. For the S2 bake-off's arm B.

  .venv-trt/bin/python -m mocap.distill.rtmw_trt build [--model l|x]     fp16 ONNX -> engine, + timing
Models (out/rtmw/): l = rtmw-dw-l-m 256x192, x = rtmw-dw-x-l 384x288 (cocktail14, 270e).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

REPO = "/home/eli/Documents/mocap_blender"
DIR = os.path.join(REPO, "out", "rtmw")
MODELS = {"l": ("rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122", (192, 256)),
          "x": ("rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122", (288, 384))}
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)

# COCO-WholeBody 133 -> our 75 (33 BlazePose-order body, then left and right hand in MediaPipe order)
F = 23                                                   # face block start (68 landmarks)
MAP75 = [0, F + 42, 1, F + 45, F + 39, 2, F + 36, 3, 4, F + 54, F + 48, 5, 6, 7, 8, 9, 10,
         91 + 17, 112 + 17, 91 + 5, 112 + 5, 91 + 2, 112 + 2, 11, 12, 13, 14, 15, 16, 19, 22, 17, 20]
MAP75 += [91 + i for i in range(21)] + [112 + i for i in range(21)]


def paths(model):
    name, (w, h) = MODELS[model]
    base = os.path.join(DIR, name)
    return os.path.join(base, "end2end.onnx"), os.path.join(base, "fp16.onnx"), os.path.join(base, "fp16.plan"), (w, h)


def build(model="l"):
    import onnx
    import tensorrt as trt
    from onnxconverter_common import float16
    src, f16, plan, (w, h) = paths(model)
    if not os.path.exists(f16):
        m = float16.convert_float_to_float16(onnx.load(src), keep_io_types=True)
        onnx.save(m, f16)
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, log)
    if not parser.parse_from_file(f16):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    prof = b.create_optimization_profile()
    prof.set_shape("input", (1, 3, h, w), (1, 3, h, w), (8, 3, h, w))
    cfg.add_optimization_profile(prof)
    t0 = time.time()
    ser = b.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("TensorRT build failed")
    open(plan, "wb").write(ser)
    print(f"[rtmw] engine {plan} in {time.time() - t0:.0f} s")
    return plan


class RTMW:
    """Top-down RTMW on one box per frame -> (75, 2) image px + (75,) scores (and the raw 133)."""

    def __init__(self, model="l"):
        import tensorrt as trt
        import torch
        self.torch = torch
        _, _, plan, (self.w, self.h) = paths(model)
        if not os.path.exists(plan):
            build(model)
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = rt.deserialize_cuda_engine(open(plan, "rb").read())
        self.ctx = self.engine.create_execution_context()
        self.ctx.set_input_shape("input", (1, 3, self.h, self.w))
        self.stream = torch.cuda.Stream()
        self.x = torch.empty((1, 3, self.h, self.w), dtype=torch.float32, device="cuda")
        self.ctx.set_tensor_address("input", self.x.data_ptr())
        self.out = {}
        for n in ("simcc_x", "simcc_y"):
            shp = tuple(self.ctx.get_tensor_shape(n))
            self.out[n] = torch.empty(shp, dtype=torch.float32, device="cuda")
            self.ctx.set_tensor_address(n, self.out[n].data_ptr())

    def __call__(self, img, center, side):
        """img RGB uint8 (H, W, 3); the person's square box (center, side) -> uv75 (75, 2) px, score75 (75,), uv133."""
        torch = self.torch
        # RTMPose's box: aspect w:h of the model input, padded x1.25 around the person (we already have x1.2)
        bw = side * 1.25 / 1.2
        bh = bw * self.h / self.w
        if bh < side * 1.25 / 1.2:
            bh = side * 1.25 / 1.2
            bw = bh * self.w / self.h
        s = self.w / bw
        M = np.array([[s, 0, self.w / 2 - s * center[0]], [0, s, self.h / 2 - s * center[1]]], np.float32)
        crop = cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderValue=0)
        x = ((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        self.x.copy_(torch.from_numpy(x))
        torch.cuda.current_stream().synchronize()
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        sx, sy = self.out["simcc_x"][0], self.out["simcc_y"][0]
        vx, ix = sx.max(-1)
        vy, iy = sy.max(-1)
        k = torch.stack([ix.float() / 2.0, iy.float() / 2.0], -1).cpu().numpy()     # SimCC split ratio 2.0
        sc = torch.minimum(vx, vy).cpu().numpy()
        uv133 = (k - M[:, 2]) / s
        return uv133[MAP75], sc[MAP75], uv133

    def flops_g(self):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--model", default="l", choices=list(MODELS))
    a = ap.parse_args(argv)
    build(a.model)
    r = RTMW(a.model)
    img = cv2.imread(os.path.join(REPO, "stock_videos", "AIST_SOURCE.txt")) if False else None
    cap = cv2.VideoCapture(os.path.join(REPO, "stock_videos", "dance.mp4"))
    ok, fr = cap.read()
    fr = fr[..., ::-1].copy()
    H, W = fr.shape[:2]
    ts = []
    for _ in range(60):
        t0 = time.perf_counter()
        uv, sc, _ = r(fr, (W / 2, H / 2), H * 0.9)
        ts.append((time.perf_counter() - t0) * 1e3)
    print(f"[rtmw] {a.model}: {np.median(ts[10:]):.2f} ms median per frame (crop + engine + decode)")


if __name__ == "__main__":
    sys.exit(main())
