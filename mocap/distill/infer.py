"""Run a trained student on a clip and write a take whose body and hands come from it.

  .venv-trt/bin/python -m mocap.distill.infer CKPT CLIP OUT.take.npz

Everything else (root motion, head, face, gaze, contacts) is copied from takes/<CLIP>.take.npz,
so a render compares the student's body and hands with today's pipeline on equal terms. The
student runs per frame with no smoothing; crops use its training rule (box of the visible body
joints from the cached track, x1.2, square).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

from .. import solve as SV
from ..video import probe, read_frames
from . import smoke as S

STOCK = "/home/eli/Documents/mocap_blender/stock_videos"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def boxes(px, size, W, H):
    """Per frame (center, side): bbox of the confidently tracked body points, x1.2, square."""
    p = px.astype(np.float64).copy()
    p[..., 0] *= W / size[0]
    p[..., 1] *= H / size[1]
    conf = SV.joint_confidence(px, size)
    out, last = [], (np.array([W / 2, H / 2]), float(min(W, H)))
    for f in range(len(p)):
        ok = conf[f, :33] > 0.5
        q = p[f, :33][ok] if ok.sum() >= 4 else p[f, :33][np.isfinite(p[f, :33, 0])]
        if len(q) >= 2:                                 # no person tracked: hold the last box
            lo, hi = np.nanmin(q[:, :2], 0), np.nanmax(q[:, :2], 0)
            if np.max(hi - lo) > 1:
                last = ((lo + hi) / 2, float(np.max(hi - lo)) * 1.2)
        out.append(last)
    return out


@torch.no_grad()
def run_student(m, crops, bs=16):
    """crops (n, 384, 384, 3) uint8 -> the student's 3D (n,75,3), 2D (n,75,2), head token (n,768)."""
    s3, s2, tok, cls = [], [], [], []
    for i in range(0, len(crops), bs):
        x = S.to_input(np.stack(crops[i:i + bs]))
        with torch.autocast("cuda", dtype=torch.float16):
            if x.shape[-1] != m.side:
                x = torch.nn.functional.interpolate(x, size=(m.side, m.side), mode="bilinear", align_corners=False)
            ff = m.bb.forward_features(x)
            h = m.dec(m.query.expand(x.shape[0], -1, -1), m.proj(ff["x_norm_patchtokens"]) + m.pos)[:, 0]
            y = m.out(h).view(-1, m.n, 5)
        s3.append(y[..., :3].float().cpu().numpy())
        s2.append(y[..., 3:].float().cpu().numpy())
        tok.append(h.float().cpu().numpy())
        cls.append(ff["x_norm_clstoken"].float().cpu().numpy())
    return np.concatenate(s3), np.concatenate(s2), np.concatenate(tok), np.concatenate(cls)


def head_inputs(head_pair, tok, cls):
    """Extra inputs a temporal head needs, from the student's token / CLS (sigma via its head)."""
    h, sh = head_pair
    extra = {}
    if "sig" in h.inputs:
        from .sigma import apply as sig_apply
        extra["sig"] = sig_apply(sh, tok)
    if "cls" in h.inputs:
        extra["cls"] = cls
    if "tok" in h.inputs:
        extra["tok"] = tok
    return extra


def predict(ckpt, clip, bs=16, model=None, head=None):
    """The student's 3D for every frame of a clip; with head=(temporal head, sigma head), its output."""
    trk = np.load(os.path.join(ROOT, "takes", clip + ".track.npz"))
    info = probe(os.path.join(STOCK, clip + ".mp4"))
    W, H = info.scaled_size(1280)
    bx = boxes(trk["pose_px"], [float(v) for v in trk["size"]], W, H)
    m = model
    if m is None:
        m = S.Student("dinov2_vitb14", dropout=0.1).cuda().eval()
        m.load_state_dict(torch.load(ckpt, map_location="cuda")["model"])
    from .bedlam import crop_square
    crops = []
    for fi, frame in read_frames(info, 1280, 0, len(bx)):
        c, side = bx[fi]
        crops.append(crop_square(np.ascontiguousarray(frame), c, side, S.RES))
    s3, s2, tok, cls = run_student(m, crops, bs)
    if head is None:
        return s3
    from .temporal import apply_track
    box = np.array([[c[0] / W, c[1] / H, side / max(W, H)] for c, side in bx[:len(s3)]], np.float32)
    return apply_track(head[0], s3, s2, box, **head_inputs(head, tok, cls))


def to_take(rel, base, out):
    """rel: (n, 75, 3) hip-relative, camera axes (x right, y down, z away), metres."""
    take = dict(np.load(base, allow_pickle=True))
    n = min(len(rel), int(take["n"]))
    rel = rel[:n]
    pitch = np.radians(float(take.get("camera_pitch_deg", 0.0)))
    c, s_ = np.cos(-pitch), np.sin(-pitch)
    R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])               # solve.level_camera's rotation
    P = SV.mp_to_blender(np.einsum("ij,...j->...i", R, rel))
    J = take["joints"].copy()
    J[:n] = P[:, :33]
    take["joints"] = J
    hq, hs = take["hand_quat"].copy(), take["hand_shape"].copy()
    for side, sl in ((0, slice(33, 54)), (1, slice(54, 75))):
        hw = P[:, sl]
        R_h = SV.hand_frame(hw)
        local = np.einsum("nji,nkj->nki", R_h, hw - hw[:, :1])
        local /= np.maximum(np.linalg.norm(local[:, 9], axis=1), 1e-6)[:, None, None]
        hq[:n, side] = SV.make_continuous(SV.mat_to_quat(R_h)) if hasattr(SV, "make_continuous") else SV.mat_to_quat(R_h)
        hs[:n, side] = local
    take["hand_quat"], take["hand_shape"] = hq.astype(np.float32), hs.astype(np.float32)
    take["hand_conf"] = np.ones_like(take["hand_conf"])
    take["video"] = os.path.join(STOCK, os.path.basename(str(take["video"])))
    np.savez_compressed(out, **take)
    print("[infer]", out, n, "frames")


def main(argv=None):
    ckpt, clip, out = (argv or sys.argv[1:])[:3]
    rel = predict(ckpt, clip)
    to_take(rel, os.path.join(ROOT, "takes", clip + ".take.npz"), out)


if __name__ == "__main__":
    sys.exit(main())
