"""Can one network replace tracker + solver live? Time an off-the-shelf HMR-class model
(SAM 3D Body: DINOv3 ViT-H/16+ backbone at 512x512, promptable decoders, MHR rig) on this
GPU, in PyTorch and with the backbone in TensorRT, plus smaller backbones/inputs as
distillation targets, and inside a capture loop.

Runs in .venv-trt (torch 2.15 cu132 + tensorrt-cu13 + onnx):
  .venv-trt/bin/python tools/hmr_trt_timing.py torch  [--clip dance --frames 60]
  .venv-trt/bin/python tools/hmr_trt_timing.py export  # backbone -> ONNX -> TensorRT FP32/FP16
  .venv-trt/bin/python tools/hmr_trt_timing.py sizes   # student backbones/inputs, TensorRT FP16
  .venv-trt/bin/python tools/hmr_trt_timing.py loop    # decode -> crop -> upload -> infer, per stage
  .venv-trt/bin/python tools/hmr_trt_timing.py head    # a single-pass HMR 2.0-style head, TensorRT FP16
Results: reviews/hmr_trt/<cmd>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "sam-3d-body"))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = os.path.join(ROOT, "reviews", "hmr_trt")
WORK = os.path.join(ROOT, "out", "hmr_trt")          # ONNX files and engines (large, untracked)
REPO = "facebook/sam-3d-body-dinov3"


def pct(a, q):
    return float(np.percentile(np.asarray(a, float), q))


def summary(ms):
    return {"p50": round(pct(ms, 50), 2), "p95": round(pct(ms, 95), 2), "n": len(ms)}


def save(name, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(data, f, indent=1)
    print(json.dumps(data, indent=1))


def gpu_info():
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "vram_gb": round(p.total_memory / 2**30, 1), "torch": torch.__version__}


def clip_frames(clip, n, max_side=1280):
    """Frames and person boxes as the SAM 3D Body runner makes them."""
    from mocap.sam3d_runner import person_box
    from mocap.video import probe, read_frames
    trk = np.load(os.path.join(ROOT, "takes", clip + ".track.npz"))
    video = os.path.join(ROOT, "stock_videos", clip + ".mp4")
    if not os.path.exists(video):
        video = os.path.join("/home/eli/Documents/mocap_blender/stock_videos", clip + ".mp4")
    info = probe(video)
    W, H = info.scaled_size(max_side)
    px = trk["pose_px"].copy()
    tw, th = (float(x) for x in trk["size"])
    px[..., 0] *= W / tw
    px[..., 1] *= H / th
    out = []
    for fi, frame in read_frames(info, max_side, 0, n):
        box = person_box(px[fi], W, H)
        if box is not None:
            out.append((np.ascontiguousarray(frame), box))
    return out, info, (W, H)


class _RigFP32(torch.nn.Module):
    """Meta's MHR rig (TorchScript) uses a sparse matmul with no half kernel: under FP16
    autocast it fails, so it always runs in FP32 (it is small). Also times each call."""

    def __init__(self, rig, log):
        super().__init__()
        self.rig, self.log = rig, log

    def forward(self, *args, **kw):
        cast = lambda x: x.float() if torch.is_tensor(x) and x.is_floating_point() else x
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.autocast("cuda", enabled=False):
            out = self.rig(*[cast(x) for x in args], **{k: cast(v) for k, v in kw.items()})
        e.record()
        torch.cuda.synchronize()
        self.log.append(s.elapsed_time(e))
        return out


# ------------------------------------------------------------------ A. whole model, PyTorch
def cmd_torch(a):
    from mocap.sam3d_runner import load_estimator
    est = load_estimator(REPO)
    model = est.model
    rig_ms = []
    model.head_pose.mhr = _RigFP32(model.head_pose.mhr, rig_ms)
    model.head_pose_hand.mhr = _RigFP32(model.head_pose_hand.mhr, rig_ms)
    frames, _, size = clip_frames(a.clip, a.frames)
    bb_ms = []
    ev = {}

    def pre(_m, _i):
        ev["s"] = torch.cuda.Event(enable_timing=True)
        ev["e"] = torch.cuda.Event(enable_timing=True)
        ev["s"].record()

    def post(_m, _i, _o):
        ev["e"].record()
        torch.cuda.synchronize()
        bb_ms.append(ev["s"].elapsed_time(ev["e"]))
    model.backbone.register_forward_pre_hook(pre)
    model.backbone.register_forward_hook(post)
    res = {"cmd": "torch", "clip": a.clip, "frame_size": size, **gpu_info(), "runs": {}}
    for mode in ("body", "full"):
        for prec in ("fp32", "fp16"):
            amp = torch.autocast("cuda", dtype=torch.float16) if prec == "fp16" else torch.autocast("cuda", enabled=False)
            tot = []
            bb_ms.clear()
            rig_ms.clear()
            for k, (frame, box) in enumerate(frames):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), amp:
                    est.process_one_image(frame, bboxes=box, inference_type=mode)
                torch.cuda.synchronize()
                tot.append((time.perf_counter() - t0) * 1e3)
            w = min(5, len(tot) // 3)                       # warm-up frames dropped
            bbs = bb_ms[-len(tot):][w:] if bb_ms else []
            n_rig = len(rig_ms) / max(len(tot), 1)
            rig_frame = [sum(rig_ms[int(i * n_rig):int((i + 1) * n_rig)]) for i in range(len(tot))][w:]
            res["runs"][f"{mode}_{prec}"] = {"total_ms": summary(tot[w:]),
                                             "backbone_ms": summary(bbs) if bbs else None,
                                             "rig_ms_per_frame": summary(rig_frame), "rig_calls_per_frame": round(n_rig, 1),
                                             "backbone_calls_per_frame": round(len(bb_ms) / max(len(tot), 1), 2)}
            print(mode, prec, res["runs"][f"{mode}_{prec}"], flush=True)
    res["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    save("torch", res)


# ------------------------------------------------------------------ B. backbone in TensorRT
class _Backbone(torch.nn.Module):
    def __init__(self, bb):
        super().__init__()
        self.bb = bb

    def forward(self, x):
        y = self.bb(x)
        return y[-1] if isinstance(y, tuple) else y


def export_onnx(module, x, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        torch.onnx.export(module, (x,), path, input_names=["x"], output_names=["y"], opset_version=20,
                          dynamo=True, external_data=True)
    return path


def build_engine(onnx_path, plan_path, workspace_gb=4):
    """Strongly typed (TensorRT 11): each layer runs in the precision the ONNX graph has."""
    import tensorrt as trt
    if os.path.exists(plan_path):
        return plan_path, None
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, log)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    t0 = time.time()
    ser = b.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("TensorRT build failed")
    with open(plan_path, "wb") as f:
        f.write(ser)
    return plan_path, round(time.time() - t0, 1)


class TRTModule:
    """A TensorRT engine run on torch CUDA tensors (one input x, one output y)."""

    def __init__(self, plan_path):
        import tensorrt as trt
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(plan_path, "rb") as f:
            self.engine = self.rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.io = {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            self.io[n] = torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=dt[self.engine.get_tensor_dtype(n)],
                                     device="cuda")
            self.ctx.set_tensor_address(n, self.io[n].data_ptr())

    def __call__(self, x):
        self.io["x"].copy_(x)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.io["y"]


def time_fn(fn, x, n=50, warm=10):
    for _ in range(warm):
        fn(x)
    torch.cuda.synchronize()
    ms = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn(x)
        e.record()
        torch.cuda.synchronize()
        ms.append(s.elapsed_time(e))
    return summary(ms)


def compare(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return {"cosine": round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 6),
            "max_abs_err": round(float((a - b).abs().max()), 4), "ref_abs_mean": round(float(a.abs().mean()), 4)}


def _free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def real_backbone_cpu():
    """SAM 3D Body's trained backbone, on the CPU; the rest of the model is dropped (8 GB card)."""
    import copy
    from mocap.sam3d_runner import load_estimator
    est = load_estimator(REPO)
    bb = copy.deepcopy(est.model.backbone).cpu().eval()
    del est
    _free()
    return bb


def time_backbone(bb_cpu, S, tag, res, ref=None, torch_runs=True, precs=("fp32", "fp16")):
    """bb_cpu: a backbone module on the CPU. Times it in PyTorch (FP32, FP16 autocast) and as
    TensorRT engines (FP32, FP16); one copy on the GPU at a time. Returns the FP32 output."""
    import copy
    x = torch.randn(1, 3, S, S, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    with torch.no_grad():
        m = _Backbone(copy.deepcopy(bb_cpu)).float().cuda()
        if ref is None:
            ref = m(x).clone()
        if torch_runs:
            res[f"{tag}torch_fp32"] = time_fn(m, x)
            with torch.autocast("cuda", dtype=torch.float16):
                res[f"{tag}torch_fp16_autocast"] = time_fn(m, x)
        onnx32 = export_onnx(m, x, os.path.join(WORK, f"{tag}{S}_fp32.onnx")) if "fp32" in precs else None
        del m
        _free()
        m = _Backbone(copy.deepcopy(bb_cpu)).half().cuda()
        onnx16 = export_onnx(m, x.half(), os.path.join(WORK, f"{tag}{S}_fp16.onnx"))
        del m
        _free()
        for prec, onnx_p, xi in (("fp32", onnx32, x), ("fp16", onnx16, x.half())):
            if prec not in precs:
                continue
            plan, build_s = build_engine(onnx_p, onnx_p.replace(".onnx", ".plan"))
            eng = TRTModule(plan)
            res[f"{tag}trt_{prec}"] = {**time_fn(eng, xi), "build_s": build_s, "vs_fp32": compare(ref, eng(xi))}
            print(tag, prec, res[f"{tag}trt_{prec}"], flush=True)
            del eng
            _free()
    return ref


def cmd_export(a):
    bb = real_backbone_cpu()
    S = a.size
    res = {"cmd": "export", "model": "SAM 3D Body backbone (DINOv3 ViT-H/16+), trained weights", "input": [1, 3, S, S],
           **gpu_info(), "params_M": round(sum(p.numel() for p in bb.parameters()) / 1e6, 1), "runs": {}}
    time_backbone(bb, S, "sam3db_backbone_", res["runs"])
    res["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    save(f"export_{S}", res)


def student_cpu(name):
    """A DINOv3 backbone of another size, random weights (timing only), as SAM 3D Body builds it."""
    from sam_3d_body.models.backbones import create_backbone
    from types import SimpleNamespace
    cfg = SimpleNamespace(MODEL=SimpleNamespace(BACKBONE=SimpleNamespace(DROP_PATH_RATE=0.0)))
    return create_backbone(name, cfg).eval()


def cmd_sizes(a):
    res = {"cmd": "sizes", **gpu_info(), "note": "TensorRT FP16, batch 1; S/B/L random weights (speed only)", "runs": {}}
    prev = os.path.join(OUT, "sizes.json")
    if os.path.exists(prev):                 # one config per process if the 8 GB card fills up
        res["runs"] = json.load(open(prev))["runs"]
    import copy
    real = real_backbone_cpu()
    for name in a.backbones:
        bb = real if name == "dinov3_vith16plus" else student_cpu(name)
        params = round(sum(p.numel() for p in bb.parameters()) / 1e6, 1)
        for S in a.sizes:
            if name == "dinov3_vith16plus" and S == 512 and os.path.exists(os.path.join(OUT, "export_512.json")):
                continue                                   # timed by `export`
            r = {}
            time_backbone(bb, S, f"{name}_", r, precs=("fp16",))
            res["runs"][f"{name}@{S}"] = {"params_M": params, "tokens": (S // 16) ** 2,
                                          "trt_fp16": {k: v for k, v in r[f"{name}_trt_fp16"].items() if k in ("p50", "p95")},
                                          "torch_fp16": {k: v for k, v in r[f"{name}_torch_fp16_autocast"].items() if k in ("p50", "p95")},
                                          "trt_fp16_vs_fp32_cosine": r[f"{name}_trt_fp16"]["vs_fp32"]["cosine"]}
            save("sizes", res)
        if bb is not real:
            del bb
        _free()


class _TRTBackbone(torch.nn.Module):
    """Stands in for model.backbone: the TensorRT engine, same call signature."""

    def __init__(self, plan, ref_mod):
        super().__init__()
        self.eng = TRTModule(plan)
        self.embed_dim = self.embed_dims = ref_mod.embed_dims
        self.patch_size = ref_mod.patch_size
        self.fp16 = self.eng.io["x"].dtype == torch.float16

    def forward(self, x, extra_embed=None):
        return self.eng(x.half() if self.fp16 else x.float()).clone().float()


def cmd_loop(a):
    """Real frames: decode -> crop/preprocess -> backbone (TensorRT) -> decoder + rig, per stage.
    Pass 1 runs the PyTorch FP32 model for reference keypoints; pass 2 the TensorRT backbone."""
    from mocap.sam3d_runner import load_estimator
    from mocap.sam3d_runner import person_box
    from mocap.video import probe, read_frames
    est = load_estimator(REPO)
    model = est.model
    rig_ms = []
    model.head_pose.mhr = _RigFP32(model.head_pose.mhr, rig_ms)
    model.head_pose_hand.mhr = _RigFP32(model.head_pose_hand.mhr, rig_ms)
    trk = np.load(os.path.join(ROOT, "takes", a.clip + ".track.npz"))
    video = os.path.join("/home/eli/Documents/mocap_blender/stock_videos", a.clip + ".mp4")
    info = probe(video)
    W, H = info.scaled_size(1280)
    px = trk["pose_px"].copy()
    tw, th = (float(x) for x in trk["size"])
    px[..., 0] *= W / tw
    px[..., 1] *= H / th
    mark = {}

    def pre(_m, _i):
        torch.cuda.synchronize()
        mark["bb0"] = time.perf_counter()

    def post(_m, _i, _o):
        torch.cuda.synchronize()
        mark["bb1"] = time.perf_counter()

    def run(tag, amp):
        out, st = [], {k: [] for k in ("decode", "preprocess", "backbone", "decoder_rig_post", "rig", "total_model", "frame")}
        h1 = model.backbone.register_forward_pre_hook(pre)
        h2 = model.backbone.register_forward_hook(post)
        gen = read_frames(info, 1280, 0, a.frames)
        t_prev = time.perf_counter()
        for fi, frame in gen:
            t_dec = time.perf_counter()
            box = person_box(px[fi], W, H)
            if box is None:
                t_prev = time.perf_counter()
                continue
            rig_ms.clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), amp:
                r = est.process_one_image(np.ascontiguousarray(frame), bboxes=box, inference_type="body")
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            st["decode"].append((t_dec - t_prev) * 1e3)
            st["preprocess"].append((mark["bb0"] - t0) * 1e3)
            st["backbone"].append((mark["bb1"] - mark["bb0"]) * 1e3)
            st["decoder_rig_post"].append((t1 - mark["bb1"]) * 1e3)
            st["rig"].append(sum(rig_ms))
            st["total_model"].append((t1 - t0) * 1e3)
            st["frame"].append((t1 - t_prev) * 1e3)
            out.append(np.asarray(r[0]["pred_keypoints_3d"], np.float64) if r else None)
            t_prev = time.perf_counter()
        h1.remove()
        h2.remove()
        w = 5
        return out, {k: summary(v[w:]) for k, v in st.items()}

    res = {"cmd": "loop", "clip": a.clip, "frames": a.frames, "frame_size": [W, H], **gpu_info(), "passes": {}}
    ref, res["passes"]["torch_fp32"] = run("torch_fp32", torch.autocast("cuda", enabled=False))
    print("torch_fp32", res["passes"]["torch_fp32"], flush=True)
    bb_torch = model.backbone
    model.backbone = None
    bb_torch.cpu()
    _free()
    for prec in a.precs:
        model.backbone = _TRTBackbone(os.path.join(WORK, f"sam3db_backbone_512_{prec}.plan"), bb_torch)
        amp = torch.autocast("cuda", dtype=torch.float16) if prec == "fp16" else torch.autocast("cuda", enabled=False)
        kp, stats = run(f"trt_{prec}", amp)
        errs = [np.linalg.norm(k - r_, axis=-1).mean() * 100 for k, r_ in zip(kp, ref) if k is not None and r_ is not None]
        stats["kp3d_vs_torch_fp32_cm"] = {"mean": round(float(np.mean(errs)), 2), "p95": round(pct(errs, 95), 2)}
        res["passes"][f"trt_{prec}_backbone"] = stats
        print(prec, stats, flush=True)
        del model.backbone
        model.backbone = None
        _free()
    save(f"loop_{a.clip}", res)


class _Head(torch.nn.Module):
    """A single-pass HMR 2.0-style head: one query token cross-attends to the image tokens
    through `layers` transformer decoder layers, then a linear layer gives body parameters
    (MHR body pose ~ 260 + shape 45 + camera 3). Random weights: speed only."""

    def __init__(self, ctx_dim, dim=1024, layers=6, out=308):
        super().__init__()
        self.proj = torch.nn.Linear(ctx_dim, dim)
        self.query = torch.nn.Parameter(torch.zeros(1, 1, dim))
        layer = torch.nn.TransformerDecoderLayer(dim, 8, dim_feedforward=dim, batch_first=True, norm_first=True)
        self.dec = torch.nn.TransformerDecoder(layer, layers)
        self.out = torch.nn.Linear(dim, out)

    def forward(self, x):                       # x: (1, C, h, w) backbone features
        mem = self.proj(x.flatten(2).transpose(1, 2))
        return self.out(self.dec(self.query.expand(x.shape[0], -1, -1), mem))[:, 0]


def cmd_head(a):
    res = {"cmd": "head", **gpu_info(), "note": "HMR 2.0-style single-pass head, TensorRT FP16, random weights", "runs": {}}
    for ctx_dim, S, tag in ((768, 256, "vitb@256"), (768, 384, "vitb@384"), (1024, 256, "vitl@256"), (1024, 384, "vitl@384")):
        for layers in (2, 6):
            m = _Head(ctx_dim, layers=layers).eval().half().cuda()
            x = torch.randn(1, ctx_dim, S // 16, S // 16, device="cuda").half()
            name = f"head{layers}_{tag}"
            onnx_p = export_onnx(m, x, os.path.join(WORK, name + "_fp16.onnx"))
            plan, _ = build_engine(onnx_p, onnx_p.replace(".onnx", ".plan"))
            eng = TRTModule(plan)
            with torch.no_grad():
                ref = m.float()(x.float())
            res["runs"][name] = {**time_fn(eng, x), "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                                 "vs_fp32_cosine": compare(ref, eng(x))["cosine"]}
            print(name, res["runs"][name], flush=True)
            del eng, m
            _free()
    save("head", res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("torch")
    t.add_argument("--clip", default="dance")
    t.add_argument("--frames", type=int, default=60)
    e = sub.add_parser("export")
    e.add_argument("--size", type=int, default=512)
    z = sub.add_parser("sizes")
    z.add_argument("--backbones", nargs="+", default=["dinov3_vits16", "dinov3_vitb16", "dinov3_vitl16", "dinov3_vith16plus"])
    z.add_argument("--sizes", type=int, nargs="+", default=[256, 384, 512])
    lp = sub.add_parser("loop")
    lp.add_argument("--clip", default="dance")
    lp.add_argument("--frames", type=int, default=80)
    lp.add_argument("--precs", nargs="+", default=["fp16", "fp32"])
    sub.add_parser("head")
    a = ap.parse_args()
    {"torch": cmd_torch, "export": cmd_export, "sizes": cmd_sizes, "loop": cmd_loop, "head": cmd_head}[a.cmd](a)


if __name__ == "__main__":
    main()
