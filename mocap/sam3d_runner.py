"""Optional stage 1b - SAM 3D Body (Meta, 2026) on every frame.

Runs in its own environment (.venv-sam3d, Python 3.11) because its dependencies
differ from MediaPipe's; `python -m mocap` launches it as a subprocess.

Why this model: it recovers a full 3D body mesh (Meta's Momentum Human Rig) from one
image, including hands and feet, and is trained to infer body parts that are hidden
or cut off by the frame. MediaPipe and RTMW mostly *see* joints; SAM 3D Body *infers a
whole body*. Its 3D is used as the main body estimate; the other trackers still
supply face, blinks, gaze and fine 2D alignment.

Apple Silicon: the official code assumes an NVIDIA GPU ("cuda"). Instead of editing
Meta's files, this runner redirects those calls to Apple's GPU (MPS) at import time,
so the vendored repo can be updated untouched.

Usage (normally called by `python -m mocap`):
  .venv-sam3d/bin/python mocap/sam3d_runner.py VIDEO TRACK.npz OUT.npz [--repo facebook/sam-3d-body-dinov3]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # rare unsupported ops run on CPU

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "third_party", "sam-3d-body")
sys.path.insert(0, REPO)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def _patch_cuda(device: str):
    """Redirect the official code's hard-coded 'cuda' to the device we actually have."""
    if device == "cuda":
        return
    _orig_cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self.to(device)
    import sam_3d_body.sam_3d_body_estimator as est_mod
    import sam_3d_body.models.meta_arch.sam3d_body as arch_mod
    for mod in (est_mod, arch_mod):
        if hasattr(mod, "recursive_to"):
            orig = mod.recursive_to

            def redirected(x, target, _orig=orig):
                return _orig(x, device if target == "cuda" else target)
            mod.recursive_to = redirected
    return _orig_cuda


class _OnCPU(torch.nn.Module):
    """Runs a wrapped module on the CPU and hands its results back on `device`.
    Meta's body rig (MHR) computes skeleton transforms in 64-bit floats, which Apple's
    GPU doesn't support; the rig is small, so the CPU round-trip costs little while
    the large network stays on the GPU."""

    def __init__(self, inner, device):
        super().__init__()
        self.inner = inner.to("cpu")
        self.device = device

    def _move(self, x, dev):
        if torch.is_tensor(x):
            return x.to(dev)
        if isinstance(x, (list, tuple)):
            return type(x)(self._move(v, dev) for v in x)
        if isinstance(x, dict):
            return {k: self._move(v, dev) for k, v in x.items()}
        return x

    def forward(self, *args, **kwargs):
        out = self.inner(*self._move(args, "cpu"), **self._move(kwargs, "cpu"))
        return self._move(out, self.device)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


def _rig_on_cpu(model):
    from sam_3d_body.models.heads.mhr_head import MHRHead
    for m in model.modules():
        if isinstance(m, MHRHead) and not isinstance(m.mhr, _OnCPU):
            m.mhr = _OnCPU(m.mhr, DEV)


def load_estimator(repo_id: str):
    from huggingface_hub import snapshot_download
    local = snapshot_download(repo_id=repo_id)
    ckpt = os.path.join(local, "model.ckpt")
    mhr = os.path.join(local, "assets", "mhr_model.pt")
    if not os.path.exists(mhr):          # the ViT-H repo ships without the MHR asset
        mhr = os.path.join(snapshot_download(repo_id="facebook/sam-3d-body-dinov3",
                                             allow_patterns=["assets/*"]), "assets", "mhr_model.pt")
    _patch_cuda(DEV)
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    model, cfg = load_sam_3d_body(ckpt, device=DEV, mhr_path=mhr)
    if DEV == "mps":
        _rig_on_cpu(model)
    return SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg, human_detector=None,
                              human_segmentor=None, fov_estimator=None)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def person_box(pose_px, W, H):
    if pose_px is None or np.isnan(pose_px[0, 0]):
        return None
    pts = pose_px[pose_px[:, 4] > 0.2, :2]
    if len(pts) < 6:
        return None
    lo, hi = pts.min(0), pts.max(0)
    pad = (hi - lo) * 0.12 + 8
    x0, y0 = lo[0] - pad[0], lo[1] - pad[1] * 2.0
    x1, y1 = hi[0] + pad[0], hi[1] + pad[1]
    return np.array([[max(0, x0), max(0, y0), min(W, x1), min(H, y1)]], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("track")
    ap.add_argument("out")
    ap.add_argument("--repo", default="facebook/sam-3d-body-dinov3")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (testing)")
    ap.add_argument("--fp16", action="store_true",
                    help="half-precision autocast on an NVIDIA GPU (tensor cores); ignored elsewhere")
    ap.add_argument("--full", action="store_true",
                    help="also run the separate high-detail hand pass (~6.6 s/frame on an M2 instead of ~2 s); "
                         "fingers otherwise come from MediaPipe/RTMW")
    a = ap.parse_args()

    from mocap.video import probe, read_frames
    trk = np.load(a.track)
    pose_px = trk["pose_px"]
    info = probe(a.video)
    W, H = info.scaled_size(a.max_side)
    # The track may have been made at a different working size; its pixel coordinates
    # must be brought into this run's frame or the person boxes land beside the person.
    if "size" in trk.files:
        tw, th = (float(x) for x in trk["size"])
        if (round(tw), round(th)) != (W, H):
            pose_px = pose_px.copy()
            pose_px[..., 0] *= W / tw
            pose_px[..., 1] *= H / th
            print(f"[sam3d] track is {tw:.0f}x{th:.0f}, running at {W}x{H}: rescaled boxes", flush=True)
    n = len(pose_px) if not a.limit else min(a.limit, len(pose_px))
    t0 = time.time()
    est = load_estimator(a.repo)
    print(f"[sam3d] model loaded on {DEV} in {time.time() - t0:.0f}s", flush=True)

    out = {k: None for k in ("kp3d", "kp2d", "cam_t", "focal", "joints", "jrot", "global_rot")}
    valid = np.zeros(n, bool)
    t0 = time.time()
    for fi, frame in read_frames(info, a.max_side, 0, n):
        box = person_box(pose_px[fi], W, H)
        if box is None:
            continue
        amp = torch.autocast("cuda", dtype=torch.float16) if (a.fp16 and DEV == "cuda") else _nullctx()
        with torch.no_grad(), amp:
            res = est.process_one_image(np.ascontiguousarray(frame), bboxes=box,
                                        inference_type="full" if a.full else "body")
        if not res:
            continue
        r = res[0]
        vals = {"kp3d": r["pred_keypoints_3d"], "kp2d": r["pred_keypoints_2d"], "cam_t": r["pred_cam_t"],
                "focal": np.atleast_1d(r["focal_length"]), "joints": r["pred_joint_coords"],
                "jrot": r["pred_global_rots"], "global_rot": r["global_rot"]}
        for k, v in vals.items():
            v = np.asarray(v, np.float32)
            if out[k] is None:
                out[k] = np.full((n,) + v.shape, np.nan, np.float32)
            out[k][fi] = v
        valid[fi] = True
        if fi % 25 == 0:
            el = time.time() - t0
            print(f"[sam3d] frame {fi}/{n}  {el / (fi + 1):.2f} s/frame", flush=True)
    out = {k: v for k, v in out.items() if v is not None}
    np.savez_compressed(a.out, valid=valid, size=np.array([W, H]), **out)
    print(f"[sam3d] done: {valid.sum()}/{n} frames in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
