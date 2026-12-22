"""The distilled student + causal temporal head, live: a sidecar process the live server feeds crops to.

  live (.venv, MediaPipe, no torch)  --crop + box-->  sidecar (.venv-trt, torch)  --3D-->  live

mocap.live runs in .venv (MediaPipe, ONNX Runtime) and the student in .venv-trt (torch, TensorRT),
so the student lives in its own process, spoken to over its stdin / stdout: per frame a 384 px crop
(442 KB, well under a millisecond through a pipe) and its box; back the head's 3D for the frame L
frames ago (L = the head's lookahead, 1 frame = 33 ms at 30 fps), or nothing while the first L frames
of a track arrive. The crop rule is the one the student and the head were trained and evaluated
with (mocap.distill.infer.boxes): the box of the confidently tracked MediaPipe body points, x1.2,
square, the last box held while nobody is tracked.

Client side (torch-free, used by mocap.live):
  st = StudentClient(ckpt, head_ckpt);  st.reset();  rel, lag = st.push(rgb, pose_px)
  joints, hand_quat, hand_shape = student_pose(rel[None], pitch_deg)   # take conventions

TensorRT engine for the student (the sidecar uses it when it exists, else torch fp16):
  .venv-trt/bin/python -m mocap.distill.live_student export CKPT
Self-test / timing (no MediaPipe): .venv/bin/python -m mocap.distill.live_student bench CKPT HEAD
"""
from __future__ import annotations

import collections
import os
import struct
import subprocess
import sys
import time

import cv2
import numpy as np

RES, N_KP = 384, 75
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRT_PY = os.path.join(REPO, ".venv-trt", "bin", "python")


# ------------------------------------------------------------------ shared, torch-free
def crop_square(img, center, side, res=RES):
    """Same as mocap.distill.bedlam.crop_square (that module needs pandas)."""
    s = res / side
    M = np.array([[s, 0, res / 2 - s * center[0]], [0, s, res / 2 - s * center[1]]])
    return cv2.warpAffine(img, M, (res, res), flags=cv2.INTER_LINEAR, borderValue=0)


def box_for(px, W, H, last):
    """One frame of mocap.distill.infer.boxes: (center, side) from MediaPipe pose_px (33, 5) in
    frame pixels; `last` when nobody is tracked."""
    from .. import solve as SV
    p = np.asarray(px, np.float64)
    conf = SV.joint_confidence(p, (W, H))
    ok = conf[:33] > 0.5
    q = p[:33][ok] if ok.sum() >= 4 else p[:33][np.isfinite(p[:33, 0])]
    if len(q) >= 2:
        lo, hi = np.nanmin(q[:, :2], 0), np.nanmax(q[:, :2], 0)
        if np.max(hi - lo) > 1:
            return (lo + hi) / 2, float(np.max(hi - lo)) * 1.2
    return last


def student_pose(rel, pitch_deg):
    """rel (n, 75, 3) hip-relative camera axes (x right, y down, z away), metres -> take arrays:
    joints (n, 33, 3) Blender axes levelled by the camera pitch, hand_quat (n, 2, 4), hand_shape
    (n, 2, 21, 3). The conversion mocap.distill.infer.to_take uses."""
    from .. import solve as SV
    pitch = np.radians(float(pitch_deg))
    c, s_ = np.cos(-pitch), np.sin(-pitch)
    R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])               # solve.level_camera's rotation
    P = SV.mp_to_blender(np.einsum("ij,...j->...i", R, rel))
    hq = np.zeros((len(P), 2, 4))
    hs = np.zeros((len(P), 2, 21, 3))
    for side, sl in ((0, slice(33, 54)), (1, slice(54, 75))):
        hw = P[:, sl]
        R_h = SV.hand_frame(hw)
        local = np.einsum("nji,nkj->nki", R_h, hw - hw[:, :1])
        local /= np.maximum(np.linalg.norm(local[:, 9], axis=1), 1e-6)[:, None, None]
        hq[:, side] = SV.make_continuous(SV.mat_to_quat(R_h))
        hs[:, side] = local
    return P[:, :33].astype(np.float32), hq.astype(np.float32), hs.astype(np.float32)


# ------------------------------------------------------------------ client (live server side)
class StudentClient:
    """Starts the sidecar; push() is synchronous (crop out, 3D back)."""

    def __init__(self, ckpt, head=None, python=TRT_PY):
        args = [python, "-m", "mocap.distill.live_student", "serve", ckpt] + ([head] if head else [])
        self.p = subprocess.Popen(args, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        hello = self._read(8)                    # model loaded and warmed up: lag, ready
        self.lag = struct.unpack("<i", hello[:4])[0]
        self.last_box = None
        self.prev_q = None
        self.ms = {}
        self.kept = False

    def _read(self, n):
        b = bytearray()
        while len(b) < n:
            chunk = self.p.stdout.read(n - len(b))
            if not chunk:
                raise RuntimeError("student sidecar exited (see the server log)")
            b += chunk
        return bytes(b)

    def reset(self):
        """A new track: the head's history restarts (as after a seek or a loop)."""
        self.p.stdin.write(b"R")
        self._read(1)
        self.last_box = None

    def push(self, rgb, pose_px):
        """rgb (H, W, 3) uint8, pose_px (33, 5) MediaPipe frame pixels -> (rel (75, 3) or None, box)."""
        H, W = rgb.shape[:2]
        self.last_box = box_for(pose_px, W, H, self.last_box or (np.array([W / 2, H / 2]), float(min(W, H))))
        rel, _uv = self.push_box(rgb, *self.last_box)
        return rel, self.last_box

    def push_box(self, rgb, c, side, probe=None, gain=1.1):
        """Crop at (c, side) -> (rel (75, 3) or None while the lookahead fills, uv (75, 2): the student's own 2D for
        this frame in image px). The lean path's tracker gives the box (mocap.distill.crop_track).
        probe (center, side): ScaleGuard's probe crop. The sidecar runs the student on both, keeps the probe only if
        crop_track.probe_wins, and only the kept one enters the head's history; self.kept says which won."""
        t0 = time.perf_counter()
        H, W = rgb.shape[:2]
        rgb = np.ascontiguousarray(rgb)
        crop = crop_square(rgb, c, side)
        box = np.array([c[0] / W, c[1] / H, side / max(W, H)], np.float32)
        msg = b"F" + box.tobytes() + crop.tobytes()
        if probe is not None:
            pc, ps = probe
            pbox = np.array([pc[0] / W, pc[1] / H, ps / max(W, H)], np.float32)
            msg = b"Q" + box.tobytes() + crop.tobytes() + pbox.tobytes() + crop_square(rgb, pc, ps).tobytes() + \
                struct.pack("<f", gain)
        t1 = time.perf_counter()
        self.p.stdin.write(msg)
        self.kept = probe is not None and self._read(1) == b"\x01"
        if self.kept:
            c, side = probe
        flag = self._read(1)
        rest = self._read(N_KP * 5 * 4 + 8)
        t2 = time.perf_counter()
        rel = np.frombuffer(rest[:N_KP * 12], np.float32).reshape(N_KP, 3)
        s2 = np.frombuffer(rest[N_KP * 12:N_KP * 20], np.float32).reshape(N_KP, 2)
        gpu_ms, head_ms = struct.unpack("<ff", rest[N_KP * 20:])
        self.ms = {"crop": (t1 - t0) * 1e3, "student": gpu_ms, "head": head_ms, "student_rt": (t2 - t1) * 1e3}
        uv = np.asarray(c, np.float32)[None] + s2 * (side / 2)
        return (rel.copy() if flag == b"\x01" else None), uv

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


# ------------------------------------------------------------------ sidecar (.venv-trt)
class Stream:
    """Student per frame + the causal head over its last HIST + 1 + L outputs."""

    def __init__(self, ckpt, head_ckpt=None):
        import torch
        from . import smoke as S
        from .temporal import HIST, load_head
        self.torch, self.S, self.HIST = torch, S, HIST
        plan = plan_path(ckpt)
        self.trt = TRTModule(plan) if os.path.exists(plan) else None
        if self.trt is None:
            print(f"[live_student] no TensorRT engine ({plan}): torch fp16. Build one with: "
                  f".venv-trt/bin/python -m mocap.distill.live_student export {ckpt}", file=sys.stderr, flush=True)
            self.m = load_student(ckpt)
        else:
            self.side = self.trt.io["x"].shape[-1]
        self.head = None
        if head_ckpt:
            self.head, sh = load_head(head_ckpt)
            if sh is not None:
                raise SystemExit("live: heads with sigma input are not supported")
        self.L = self.head.L if self.head else 0
        self.reset()

    def reset(self):
        n = self.HIST + 1 + self.L
        self.buf = collections.deque(maxlen=n)

    def student(self, crop):
        torch = self.torch
        x = self.S.to_input(crop[None])
        if self.trt is not None:
            if x.shape[-1] != self.side:
                x = torch.nn.functional.interpolate(x, size=(self.side, self.side), mode="bilinear", align_corners=False)
            y, h, c = self.trt(x)
            y = y[0].float()
            return y[:, :3], y[:, 3:], h[0].float(), c[0].float()
        m = self.m
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if x.shape[-1] != m.side:
                x = torch.nn.functional.interpolate(x, size=(m.side, m.side), mode="bilinear", align_corners=False)
            ff = m.bb.forward_features(x)
            h = m.dec(m.query.expand(1, -1, -1), m.proj(ff["x_norm_patchtokens"]) + m.pos)[:, 0]
            y = m.out(h).view(1, m.n, 5)
        return y[0, :, :3].float(), y[0, :, 3:].float(), h[0].float(), ff["x_norm_clstoken"][0].float()

    def push_pair(self, crop, box, crop2, box2, gain):
        """ScaleGuard's probe: the student on both crops; the probe's outputs go on only if it wins -> (won, push())."""
        from .crop_track import probe_wins
        t0 = time.perf_counter()
        a, b = self.student(crop), self.student(crop2)
        won = probe_wins(a[0].cpu().numpy(), b[0].cpu().numpy(), gain)
        rel, gms, hms = self.push(crop2 if won else crop, box2 if won else box, pre=b if won else a)
        return won, rel, (time.perf_counter() - t0) * 1e3 - hms, hms

    def push(self, crop, box, pre=None):
        torch = self.torch
        t0 = time.perf_counter()
        s3, s2, tok, cls = self.student(crop) if pre is None else pre
        bx = torch.as_tensor(box, device="cuda")
        dbox = bx - self.buf[-1]["box"] if self.buf else torch.zeros_like(bx)
        self.buf.append({"s3": s3, "s2": s2, "tok": tok, "cls": cls, "box": bx, "bx": torch.cat([bx, dbox])})
        torch.cuda.synchronize()
        self.last_s2 = s2.cpu().numpy()
        t1 = time.perf_counter()
        if self.head is None:
            return s3.cpu().numpy(), (t1 - t0) * 1e3, 0.0
        if len(self.buf) <= self.L:                   # the target frame's lookahead is not in yet
            return None, (t1 - t0) * 1e3, 0.0
        # window for target t = newest - L: frames t-HIST .. t+L, the track's first frame repeated before it
        items = list(self.buf)
        items = [items[0]] * (self.head.win - len(items)) + items
        w = {k: torch.stack([it[k] for it in items])[None] for k in ("s3", "s2", "bx") + tuple(
            k for k in ("cls", "tok") if k in self.head.inputs)}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = self.head(w).float()[0].cpu().numpy()
        return out, (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3


# ------------------------------------------------------------------ TensorRT (.venv-trt)
TRT_DIR = os.path.join(REPO, "out", "distill", "trt")


def plan_path(ckpt):
    """out/distill/trt/<run>_<checkpoint>.plan"""
    ck = os.path.abspath(ckpt)
    return os.path.join("/home/eli/Documents/mocap_blender/out/distill/trt",
                        os.path.basename(os.path.dirname(ck)) + "_" + os.path.basename(ck).replace(".pt", "") + ".plan")


def load_student(ckpt):
    import torch
    from . import smoke as S
    m = S.Student("dinov2_vitb14", dropout=0.1).cuda().eval()
    m.load_state_dict(torch.load(ckpt, map_location="cuda")["model"])
    return m


def student_net(m):
    """The student as one graph: normalised image (1, 3, side, side) -> y (1, 75, 5), token, CLS."""
    import torch

    # DINOv2 resizes its position embeddings (bicubic, antialiased) to the input size on every call;
    # in the engine that resize came out different (13 mm off torch). The input size is fixed: bake it in.
    bb = m.bb
    with torch.no_grad():
        x0 = torch.zeros(1, 1 + (m.side // 14) ** 2, bb.embed_dim, device="cuda")
        pe = bb.interpolate_pos_encoding(x0, m.side, m.side).detach().clone()
    bb.register_buffer("pe_fixed", pe, persistent=False)
    bb.interpolate_pos_encoding = lambda x, w, h: bb.pe_fixed.to(x.dtype)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, x):
            ff = self.m.bb.forward_features(x)
            pt = ff["x_norm_patchtokens"].to(self.m.pos.dtype)
            h = self.m.dec(self.m.query.expand(1, -1, -1), self.m.proj(pt) + self.m.pos)[:, 0]
            return self.m.out(h).view(1, self.m.n, 5), h, ff["x_norm_clstoken"]
    return Net().eval()


def mixed(net):
    """fp16 backbone, fp32 decoder: TensorRT's fp16 decoder (one query attending to 729 patch
    tokens) drifted 2-9% on some frames, up to 58 mm in 3D; torch's fp16 stays within 2 mm."""
    net = fp32_norms(net.half())
    m = net.m
    for mod in (m.proj, m.dec, m.out):
        mod.float()
    m.query.data, m.pos.data = m.query.data.float(), m.pos.data.float()
    return net


def fp32_norms(net):
    """LayerNorms in fp32 inside an fp16 graph: TensorRT's fp16 LayerNorm put the engine 13 mm
    off torch fp32 (torch's own fp16: 1.75 mm)."""
    import torch

    class LN32(torch.nn.Module):
        def __init__(self, ln):
            super().__init__()
            self.ln = ln.float()

        def forward(self, x):
            return self.ln(x.float()).to(x.dtype)
    for name, mod in list(net.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, torch.nn.LayerNorm):
                setattr(mod, cn, LN32(ch))
    return net


def export(ckpt):
    """FP16 ONNX -> strongly typed TensorRT 11 engine (TRT 11 has no fp16 flag: the graph's types
    are the engine's), then the engine's outputs vs. torch fp32 on real crops."""
    import tensorrt as trt
    import torch
    plan = plan_path(ckpt)
    os.makedirs(os.path.dirname(plan), exist_ok=True)
    onnx_path = plan.replace(".plan", ".onnx")
    m = load_student(ckpt)
    x = torch.randn(1, 3, m.side, m.side, device="cuda")
    if not os.path.exists(onnx_path):
        prec = os.environ.get("STUDENT_TRT_PREC", "fp16")
        net16 = mixed(student_net(m)) if prec == "fp16" else student_net(m)
        with torch.no_grad():
            torch.onnx.export(net16, (x.half() if prec == "fp16" else x,), onnx_path, input_names=["x"], output_names=["y", "h", "cls"],
                              opset_version=20, dynamo=True, external_data=True)
        m = load_student(ckpt)                        # fp32 again for the comparison
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, log)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 << 30)
    t0 = time.time()
    ser = b.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("TensorRT build failed")
    with open(plan, "wb") as f:
        f.write(ser)
    print(f"[live_student] engine {plan} in {time.time() - t0:.0f} s", flush=True)
    del ser, b, net, parser
    check(ckpt)


def check(ckpt):
    """Engine vs. torch fp32 on real crops of a stock clip: 3D difference and engine time."""
    import torch
    from . import smoke as S
    m = load_student(ckpt)
    ref_net = student_net(m)
    eng = TRTModule(plan_path(ckpt))
    cap = cv2.VideoCapture("/home/eli/Documents/mocap_blender/stock_videos/dance.mp4")
    d3, ms = [], []
    for i in range(60):
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        crop = crop_square(np.ascontiguousarray(img[..., ::-1]), (W / 2, H / 2), min(W, H) * 0.9)
        xi = torch.nn.functional.interpolate(S.to_input(crop[None]), size=(m.side, m.side), mode="bilinear",
                                             align_corners=False)
        with torch.no_grad():
            ref = ref_net(xi)[0][0, :, :3]
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = eng(xi)[0][0, :, :3].float()
        ms.append((time.perf_counter() - t) * 1e3)
        d3.append(float((y - ref).norm(dim=-1).mean()) * 1000)
        if os.environ.get("CHECK_VERBOSE"):
            print(i, round(d3[-1], 2), file=sys.stderr)
    print(f"[live_student] engine vs torch fp32: {np.mean(d3):.2f} mm mean 3D difference; "
          f"engine {np.median(ms[5:]):.2f} ms median", flush=True)


class EngineStudent:
    """The student's TensorRT engine behind infer.run_student's interface (stream_eval --trt)."""

    def __init__(self, ckpt):
        from . import smoke as S
        self.S, self.eng = S, TRTModule(plan_path(ckpt))
        self.side = self.eng.io["x"].shape[-1]

    def run_crops(self, crops):
        import torch
        out = [[], [], [], []]
        for c in crops:
            x = torch.nn.functional.interpolate(self.S.to_input(np.asarray(c)[None]), size=(self.side, self.side),
                                                mode="bilinear", align_corners=False)
            y, h, cls = (t.float().cpu().numpy() for t in self.eng(x))
            for o, v in zip(out, (y[..., :3], y[..., 3:], h, cls)):
                o.append(v)
        return tuple(np.concatenate(o) for o in out)


class TRTModule:
    """A TensorRT engine on torch CUDA tensors: input x, outputs in engine order (y, h, cls)."""

    def __init__(self, plan):
        import tensorrt as trt
        import torch
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(plan, "rb") as f:
            self.engine = self.rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.io, self.outs = {}, []
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            self.io[n] = torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=dt[self.engine.get_tensor_dtype(n)],
                                     device="cuda")
            self.ctx.set_tensor_address(n, self.io[n].data_ptr())
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                self.outs.append(n)

    def __call__(self, x):
        import torch
        self.io["x"].copy_(x)
        torch.cuda.current_stream().synchronize()
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return [self.io[n] for n in self.outs]


def serve(ckpt, head_ckpt=None):
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)                                  # anything printed goes to stderr, not the protocol
    inp = os.fdopen(0, "rb", buffering=0)

    def read(n):
        b = bytearray()
        while len(b) < n:
            chunk = inp.read(n - len(b))
            if not chunk:
                return None
            b += chunk
        return bytes(b)
    st = Stream(ckpt, head_ckpt)
    dummy = np.zeros((RES, RES, 3), np.uint8)
    for _ in range(3 + st.L):                       # warm up (cuDNN autotune, allocator)
        st.push(dummy, np.array([0.5, 0.5, 0.5], np.float32))
    st.reset()
    out.write(struct.pack("<i", st.L) + b"\0" * 4)
    print(f"[live_student] ready: lookahead {st.L}, head {head_ckpt}", file=sys.stderr, flush=True)
    while True:
        cmd = read(1)
        if cmd is None:
            return
        if cmd == b"R":
            st.reset()
            out.write(b"\x01")
            continue
        box = np.frombuffer(read(12), np.float32)
        crop = np.frombuffer(read(RES * RES * 3), np.uint8).reshape(RES, RES, 3)
        if cmd == b"Q":                                # ScaleGuard probe: two crops, keep one
            box2 = np.frombuffer(read(12), np.float32)
            crop2 = np.frombuffer(read(RES * RES * 3), np.uint8).reshape(RES, RES, 3)
            gain = struct.unpack("<f", read(4))[0]
            won, rel, gms, hms = st.push_pair(crop, box, crop2, box2, gain)
            out.write(b"\x01" if won else b"\x00")
        else:
            rel, gms, hms = st.push(crop, box)
        flag = b"\x00" if rel is None else b"\x01"
        rel = np.zeros((N_KP, 3), np.float32) if rel is None else rel.astype(np.float32)
        out.write(flag + rel.tobytes() + st.last_s2.astype(np.float32).tobytes() + struct.pack("<ff", gms, hms))


def bench(ckpt, head_ckpt, n=200):
    """Round-trip timing through the real sidecar, on a stock clip's frames."""
    st = StudentClient(ckpt, head_ckpt)
    cap = cv2.VideoCapture("/home/eli/Documents/mocap_blender/stock_videos/dance.mp4")
    assert cap.isOpened()
    px = np.full((33, 5), np.nan)
    ms = collections.defaultdict(list)
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        px[:, 0], px[:, 1], px[:, 3:] = W * np.linspace(0.4, 0.6, 33), H * np.linspace(0.1, 0.9, 33), 1.0
        t0 = time.perf_counter()
        st.push(img[..., ::-1], px)
        ms["total"].append((time.perf_counter() - t0) * 1e3)
        for k, v in st.ms.items():
            ms[k].append(v)
    st.close()
    print({k: (round(float(np.median(v[10:])), 2), round(float(np.percentile(v[10:], 95)), 2)) for k, v in ms.items()},
          "(median, p95 ms)")


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(*sys.argv[2:4])
    elif sys.argv[1] == "export":
        export(sys.argv[2])
    elif sys.argv[1] == "check":
        check(sys.argv[2])
    elif sys.argv[1] == "bench":
        bench(*sys.argv[2:4])
