"""Candidate masks for erasing the tracked person (card M1). Runs in .venv-trt (torch).

- YoloPerson: YOLO11s-seg instance masks (AGPL-3.0). The tracked person is the instance holding most of the
  student's body keypoints (box IoU breaks ties); held objects are erased too (Eli, Dec 22): any non-person
  instance touching a hand that is smaller than half the person (so the couch they sit on stays).
- RVM: Robust Video Matting, MobileNetV3 (GPL-3.0). Recurrent alpha for every human in frame; combined as
  alpha x the dilated instance mask, with hysteresis, so it only refines the tracked person's edge.
- Capsules: the student's own body drawn as capsules along projected bones (full-size avatar proxy, and a union
  into the mask for blurred limbs).
- Reference: SAM 2.1-b prompted with the tracked box (offline only, ~165 ms a frame on the 2070)."""
import os
import sys

import cv2
import numpy as np

REPO = "/home/eli/Documents/mocap_blender"
MODELS = os.path.join(REPO, "out", "mask", "models")
BODY = list(range(33))
HANDS = [15, 16, 17, 18, 19, 20, 21, 22] + list(range(33, 75))


def disk(r):
    r = int(round(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)) if r > 0 else None


def dilate(m, r):
    k = disk(r)
    return m if k is None else cv2.dilate(m, k)


class YoloPerson:
    def __init__(self, weights=os.path.join(MODELS, "yolo11s-seg.pt"), conf=0.25, half=True):
        from ultralytics import YOLO
        self.m, self.conf, self.half = YOLO(weights), conf, half

    def __call__(self, rgb, uv):
        """rgb (H, W, 3), uv (75, 2) the student's 2D for this frame (None: nobody tracked) ->
        (person mask u8 0/255, held-object mask u8 0/255)."""
        H, W = rgb.shape[:2]
        empty = np.zeros((H, W), np.uint8)
        r = self.m(np.ascontiguousarray(rgb[..., ::-1]), retina_masks=True, conf=self.conf, half=self.half,
                   verbose=False)[0]
        if r.masks is None or uv is None:
            return empty, empty
        masks = (r.masks.data.cpu().numpy() > 0.5)
        cls = r.boxes.cls.cpu().numpy().astype(int)
        xyxy = r.boxes.xyxy.cpu().numpy()
        kp = np.round(np.asarray(uv)).astype(int)
        body = kp[BODY]
        ok = (body[:, 0] >= 0) & (body[:, 0] < W) & (body[:, 1] >= 0) & (body[:, 1] < H)
        sb = np.r_[body[ok].min(0), body[ok].max(0)] if ok.any() else None
        best, score = None, (0, 0.0)
        for i in np.flatnonzero(cls == 0):
            inside = int(masks[i][body[ok, 1], body[ok, 0]].sum())
            iou = box_iou(xyxy[i], sb) if sb is not None else 0.0
            if (inside, iou) > score:
                best, score = i, (inside, iou)
        if best is None or score[0] < 3:
            return empty, empty
        person = masks[best]
        held = np.zeros((H, W), bool)
        area = person.sum()
        hand = kp[HANDS]
        hand = hand[(hand[:, 0] >= 0) & (hand[:, 0] < W) & (hand[:, 1] >= 0) & (hand[:, 1] < H)]
        if len(hand):
            near = np.zeros((H, W), np.uint8)
            rad = max(6, int(0.03 * np.sqrt(area)))
            for p in hand:
                cv2.circle(near, (int(p[0]), int(p[1])), rad, 1, -1)
            for i in np.flatnonzero(cls != 0):
                if masks[i].sum() < 0.5 * area and (masks[i] & (near > 0)).any():
                    held |= masks[i]
        return person.astype(np.uint8) * 255, held.astype(np.uint8) * 255


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


class RVM:
    """Recurrent matte over the whole frame. step(rgb) -> alpha u8. reset() at a cut."""

    def __init__(self, ratio=0.4, half=True):
        import torch
        sys.path.insert(0, os.path.join(REPO, "third_party", "RobustVideoMatting"))
        from model import MattingNetwork
        self.torch, self.ratio, self.half = torch, ratio, half
        m = MattingNetwork("mobilenetv3").eval().cuda()
        m.load_state_dict(torch.load(os.path.join(MODELS, "rvm_mobilenetv3.pth"), map_location="cuda"))
        self.m = m.half() if half else m
        self.rec = [None] * 4

    def reset(self):
        self.rec = [None] * 4

    def step(self, rgb):
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(rgb)).cuda().permute(2, 0, 1)[None].float() / 255.0
            x = x.half() if self.half else x
            fgr, pha, *self.rec = self.m(x, *self.rec, downsample_ratio=self.ratio)
            return (pha[0, 0].float().clamp(0, 1) * 255).byte().cpu().numpy()


class Hysteresis:
    """Per-pixel on/off with two thresholds, so a flickering alpha never blinks the erase."""

    def __init__(self, on=0.6, off=0.3):
        self.on, self.off, self.state = int(on * 255), int(off * 255), None

    def reset(self):
        self.state = None

    def __call__(self, alpha_u8):
        if self.state is None or self.state.shape != alpha_u8.shape:
            self.state = alpha_u8 >= self.on
        else:
            self.state = (alpha_u8 >= self.on) | (self.state & (alpha_u8 > self.off))
        return self.state.astype(np.uint8) * 255


# 3D capsule radii (m) per bone: an adult-sized body, for the full-size avatar proxy
CAPSULES = [((11, 13), .055), ((13, 15), .045), ((12, 14), .055), ((14, 16), .045),
            ((15, 19), .045), ((16, 20), .045),
            ((23, 25), .085), ((25, 27), .060), ((24, 26), .085), ((26, 28), .060),
            ((27, 31), .050), ((28, 32), .050), ((27, 29), .045), ((28, 30), .045)]
BONES_2D = [b for b, _ in CAPSULES] + [(11, 12), (23, 24), (11, 23), (12, 24), (0, 11), (0, 12)]


def project(P, f, W, H):
    z = np.maximum(P[:, 2], 1e-3)
    return np.stack([f * P[:, 0] / z + W / 2, f * P[:, 1] / z + H / 2], -1), z


def capsule_body(rel, cam_t, f, W, H):
    """The student's 3D (75, 3) placed at cam_t, drawn as an adult-sized capsule body -> u8 0/255 (the
    full-size avatar proxy: what an avatar of the person's own size would cover, from the live pose)."""
    P = np.asarray(rel, float) + np.asarray(cam_t, float)
    uv, z = project(P, f, W, H)
    m = np.zeros((H, W), np.uint8)
    px = lambda r, i: max(1, int(round(f * r / z[i])))
    for (a, b), r in CAPSULES:
        cv2.line(m, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), 255, 2 * px(r, a))
    torso = np.round(uv[[11, 12, 24, 23]]).astype(np.int32)
    cv2.fillConvexPoly(m, torso, 255)
    cv2.polylines(m, [torso], True, 255, 2 * px(.06, 11))
    neck = np.round((uv[11] + uv[12]) / 2).astype(int)
    head = np.round(uv[[0, 7, 8]].mean(0)).astype(int)
    cv2.line(m, tuple(neck), tuple(head), 255, 2 * px(.055, 0))
    cv2.circle(m, tuple(head), px(.11, 0), 255, -1)
    return m


def bone_sweep(uv_now, uv_prev, lag, W, H):
    """Per-bone motion dilation: every bone grows by its keypoints' speed (px/frame) x lag -> u8 0/255."""
    m = np.zeros((H, W), np.uint8)
    if lag <= 0 or uv_prev is None:
        return m
    v = np.linalg.norm(np.asarray(uv_now) - np.asarray(uv_prev), axis=-1)
    for a, b in BONES_2D:
        r = int(round(max(v[a], v[b]) * lag))
        if r > 0:
            cv2.line(m, tuple(np.round(uv_now[a]).astype(int)), tuple(np.round(uv_now[b]).astype(int)), 255, 2 * r)
    for i in BODY:
        r = int(round(v[i] * lag))
        if r > 0:
            cv2.circle(m, tuple(np.round(uv_now[i]).astype(int)), r, 255, -1)
    return m


class SamRef:
    """Offline reference person mask: SAM 2.1-b prompted with the tracked box (student 2D bbox, padded 8%)."""

    def __init__(self, weights=os.path.join(MODELS, "sam2.1_b.pt")):
        from ultralytics import SAM
        self.m = SAM(weights)

    def __call__(self, rgb, uv, points=False):
        """points=True adds the visible torso/head/limb keypoints as positive prompts (the box alone sometimes
        segments the wall behind a close-up person: 42 of 208 frames on Eli's phone clip)."""
        H, W = rgb.shape[:2]
        p = np.asarray(uv)
        b = np.r_[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
        pad = 0.08 * max(b[2] - b[0], b[3] - b[1])
        b = np.clip(b + [-pad, -pad, pad, pad], [0, 0, 0, 0], [W - 1, H - 1, W - 1, H - 1])
        kw = {}
        if points:
            ins = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
            sel = [i for i in (0, 11, 12, 23, 24, 13, 14, 25, 26) if ins[i]]
            if sel:
                kw = {"points": [p[sel].tolist()], "labels": [[1] * len(sel)]}
        r = self.m(np.ascontiguousarray(rgb[..., ::-1]), bboxes=[b.tolist()], verbose=False, **kw)[0]
        if r.masks is None:
            return np.zeros((H, W), np.uint8)
        return (r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255


class FastMask:
    """The live form of the yrvm mask, all on the GPU: YOLO11s-seg TensorRT engine at 384x640 (low-res masks,
    upsampled on the GPU), person match by keypoints sampled on the GPU, held objects, RVM alpha x dilated
    instance mask, hysteresis, then the erase dilation. step(rgb, uv) -> erase mask, torch bool (H, W) on CUDA."""

    def __init__(self, engine=os.path.join(MODELS, "yolo11s-seg.engine"), rvm_ratio=0.4, dil=10, gate=15,
                 rvm_every=1):
        import torch
        from ultralytics import YOLO
        self.torch = torch
        self.y = YOLO(engine, task="segment")
        self.rvm = RVM(ratio=rvm_ratio)
        self.dil, self.gate, self.rvm_every = dil, gate, rvm_every
        self.state, self.alpha, self.i = None, None, 0

    def _dilate(self, m, r):
        F = self.torch.nn.functional
        return F.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5 if r > 0 else m

    def step(self, rgb, uv):
        torch = self.torch
        from ultralytics.utils import ops
        H, W = rgb.shape[:2]
        r = self.y(np.ascontiguousarray(rgb[..., ::-1]), imgsz=(384, 640), retina_masks=False, conf=0.25,
                   half=True, verbose=False)[0]
        if self.alpha is None or self.i % self.rvm_every == 0:
            x = torch.from_numpy(np.ascontiguousarray(rgb)).cuda().permute(2, 0, 1)[None].half() / 255.0
            with torch.no_grad():
                _, pha, *self.rvm.rec = self.rvm.m(x, *self.rvm.rec, downsample_ratio=self.rvm.ratio)
            self.alpha = pha[0, 0].float()
        self.i += 1
        empty = torch.zeros((H, W), dtype=torch.bool, device="cuda")
        if r.masks is None or uv is None:
            self.state = empty
            return empty
        m = ops.scale_masks(r.masks.data[None].float(), (H, W))[0] > 0.5      # (n, H, W) on the GPU
        cls = r.boxes.cls.int()
        kp = torch.as_tensor(np.round(np.asarray(uv)).astype(np.int64), device="cuda")
        body = kp[:33]
        ok = (body[:, 0] >= 0) & (body[:, 0] < W) & (body[:, 1] >= 0) & (body[:, 1] < H)
        body = body[ok]
        inside = m[:, body[:, 1], body[:, 0]].sum(1) * (cls == 0)
        best = int(torch.argmax(inside))
        if int(inside[best]) < 3:
            self.state = empty
            return empty
        person = m[best]
        area = person.sum()
        hand = kp[HANDS]
        hok = (hand[:, 0] >= 0) & (hand[:, 0] < W) & (hand[:, 1] >= 0) & (hand[:, 1] < H)
        hand = hand[hok]
        held = empty
        if len(hand) and len(cls) > 1:
            touch = m[:, hand[:, 1], hand[:, 0]].any(1) & (cls != 0) & (m.sum((1, 2)) < 0.5 * area)
            if bool(touch.any()):
                held = m[touch].any(0)
        a = self.alpha * self._dilate(person, self.gate)
        st = (a >= 0.6) if self.state is None or self.state.shape != a.shape else (a >= 0.6) | (self.state & (a > 0.3))
        self.state = st
        return self._dilate(st | held, self.dil)


def ref_valid(ref_u8, uv, frac=0.6):
    """A reference mask is kept only if it holds at least `frac` of the in-frame body keypoints."""
    H, W = ref_u8.shape
    p = np.round(np.asarray(uv)[:33]).astype(int)
    ins = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
    if ins.sum() < 4:
        return False
    return float((ref_u8[p[ins, 1], p[ins, 0]] > 127).mean()) >= frac
