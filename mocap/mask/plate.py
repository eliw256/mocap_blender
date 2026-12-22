"""Fill for the erased person on a static camera (card M1): a background plate, MI-GAN for what it never saw.

Plate (Eli, Dec 22: must work with people already in frame): per pixel, causal. A pixel enters the plate only
after `k` consecutive frames outside every (dilated) person mask, then follows a slow running average, so lighting
drift is absorbed without ghosting someone who stood still. Pixels the person never left have no history: they
come from a cached empty-room capture when one exists (fallback), else MI-GAN inpaints them once and the result is
kept until real background is seen there.
"""
import os

import numpy as np

REPO = "/home/eli/Documents/mocap_blender"
MODELS = os.path.join(REPO, "out", "mask", "models")


class Plate:
    def __init__(self, H, W, k=5, alpha=0.05, fallback=None):
        self.k, self.alpha = k, alpha
        self.plate = np.zeros((H, W, 3), np.float32)
        self.known = np.zeros((H, W), bool)               # seen as background (k clean frames in a row)
        self.filled = np.zeros((H, W), bool)              # inpainted or from the fallback, not yet seen
        self.run = np.zeros((H, W), np.uint8)
        self.fallback = None if fallback is None else np.asarray(fallback, np.float32)

    def update(self, rgb, person):
        """rgb (H, W, 3) uint8, person (H, W) bool: every pixel to keep out of the plate (dilated masks)."""
        clean = ~person
        self.run = np.where(clean, np.minimum(self.run.astype(np.int16) + 1, 255), 0).astype(np.uint8)
        f = rgb.astype(np.float32)
        new = clean & (self.run >= self.k) & ~self.known
        self.plate[new] = f[new]
        self.known |= new
        self.filled &= ~new
        upd = clean & self.known & ~new
        self.plate[upd] += self.alpha * (f[upd] - self.plate[upd])

    def fill(self, rgb, hole, inpaint=None):
        """-> (frame with `hole` replaced, stats). Unknown hole pixels: fallback, else inpaint (cached), else left."""
        out = rgb.copy()
        need = hole & ~self.known & ~self.filled
        n_need = int(need.sum())
        if n_need and self.fallback is not None:
            self.plate[need] = self.fallback[need]
            self.filled |= need
        elif n_need and inpaint is not None:
            src = np.where((self.known | self.filled)[..., None], self.plate, rgb.astype(np.float32)).astype(np.uint8)
            res = inpaint(src, need)
            self.plate[need] = res[need].astype(np.float32)
            self.filled |= need
        have = hole & (self.known | self.filled)
        out[have] = np.clip(self.plate[have], 0, 255).astype(np.uint8)
        nh = max(int(hole.sum()), 1)
        return out, {"hole_px": int(hole.sum()), "from_plate": float((hole & self.known).sum() / nh),
                     "from_inpaint": float((hole & self.filled & ~self.known).sum() / nh), "inpainted_now": n_need}


class MiGAN:
    """MI-GAN (Places2 512, MIT; the core ONNX model run through onnx2torch on the GPU). Inpaints a crop around the
    hole resized to 512 px, pasted back (the ONNX pipeline's preprocessing, done here)."""

    def __init__(self, size=512):
        import onnx
        import torch
        from onnx2torch import convert
        self.torch, self.size = torch, size
        self.m = convert(onnx.load(os.path.join(MODELS, "migan.onnx"))).cuda().eval()

    def __call__(self, rgb, hole):
        import cv2
        torch = self.torch
        H, W = hole.shape
        ys, xs = np.nonzero(hole)
        if not len(ys):
            return rgb
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        side = int(max(y1 - y0, x1 - x0) * 1.5) + 16
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        side = min(side, max(H, W))
        a, b = max(0, cy - side // 2), max(0, cx - side // 2)
        a, b = min(a, max(0, H - side)), min(b, max(0, W - side))
        crop, hc = rgb[a:a + side, b:b + side], hole[a:a + side, b:b + side]
        ch, cw = hc.shape
        ci = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        hm = cv2.resize(hc.astype(np.uint8), (self.size, self.size), interpolation=cv2.INTER_LINEAR) > 0
        hm = cv2.dilate(hm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        cm = ~hm                                      # known (255) / hole (0), hole grown so no seam pixel leaks in
        ci[hm] = 0
        with torch.no_grad():
            x = torch.from_numpy(ci.transpose(2, 0, 1)[None].copy()).cuda()
            mk = torch.from_numpy((cm * 255).astype(np.uint8)[None, None]).cuda()
            y = self.m(x, mk)[0].permute(1, 2, 0).cpu().numpy()
        y = cv2.resize(y, (cw, ch), interpolation=cv2.INTER_LINEAR)
        out = rgb.copy()
        out[a:a + ch, b:b + cw][hc] = y[hc]
        return out


class TorchPlate:
    """Plate.update + fill + composite on the GPU (the live form; Plate is the offline reference)."""

    def __init__(self, H, W, k=5, alpha=0.05):
        import torch
        self.torch, self.k, self.alpha = torch, k, alpha
        dev = "cuda"
        self.plate = torch.zeros((H, W, 3), device=dev)
        self.known = torch.zeros((H, W), dtype=torch.bool, device=dev)
        self.run = torch.zeros((H, W), dtype=torch.uint8, device=dev)

    def step(self, rgb, person, hole, avatar_rgba):
        """All torch CUDA: rgb (H, W, 3) uint8, person / hole (H, W) bool, avatar_rgba (H, W, 4) uint8 ->
        composited uint8 frame (erase + fill + avatar)."""
        torch = self.torch
        clean = ~person
        self.run = torch.where(clean, (self.run + 1).clamp(max=255), torch.zeros_like(self.run))
        f = rgb.float()
        new = clean & (self.run >= self.k) & ~self.known
        upd = clean & self.known
        self.plate = torch.where(new[..., None], f, torch.where(upd[..., None], self.plate + self.alpha * (f - self.plate),
                                                                self.plate))
        self.known |= new
        out = torch.where((hole & self.known)[..., None], self.plate, f)
        a = avatar_rgba[..., 3:4].float() / 255.0
        return (out * (1 - a) + avatar_rgba[..., :3].float() * a).byte()
