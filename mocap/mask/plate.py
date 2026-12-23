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


def snap_to_border(m, reach=48):
    """A person cut by the image edge leaves a strip between the mask and the edge (motion blur, the mask's soft
    border): where the erase region comes within `reach` px of an edge, extend it to that edge, row by row."""
    H, W = m.shape
    out = m.copy()
    r = min(reach, W // 4)
    left, right = m[:, :r], m[:, W - r:][:, ::-1]
    for band, flip in ((left, False), (right, True)):
        has = band.any(1)
        first = np.argmax(band, 1)
        cols = np.arange(r)[None, :] < first[:, None]
        fill = has[:, None] & cols
        if flip:
            out[:, W - r:] |= fill[:, ::-1]
        else:
            out[:, :r] |= fill
    r = min(reach, H // 4)
    top, bot = m[:r, :], m[H - r:, :][::-1, :]
    for band, flip in ((top, False), (bot, True)):
        has = band.any(0)
        first = np.argmax(band, 0)
        rows = np.arange(r)[:, None] < first[None, :]
        fill = has[None, :] & rows
        if flip:
            out[H - r:, :] |= fill[::-1, :]
        else:
            out[:r, :] |= fill
    return out


def gain_map(rgb, plate, clean, grid=(18, 32), min_px=40, cap=None):
    """Per-channel local gain frame/plate on a coarse grid (median ratio over clean background pixels), holes in
    the grid filled from neighbours, upsampled smoothly -> (H, W, 3). Absorbs auto-exposure, white balance and
    slow lighting changes, which a single global gain does not (M1b: 5.7 -> see report)."""
    import cv2
    H, W = clean.shape
    gh, gw = grid
    f = rgb.astype(np.float32) + 1.0
    p = plate.astype(np.float32) + 1.0
    G = np.ones((gh, gw, 3), np.float32)
    wgt = np.zeros((gh, gw), np.float32)
    ys = np.linspace(0, H, gh + 1).astype(int)
    xs = np.linspace(0, W, gw + 1).astype(int)
    for i in range(gh):
        for j in range(gw):
            c = clean[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if c.sum() >= min_px:
                r = f[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][c] / p[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][c]
                G[i, j] = np.median(r, 0)
                wgt[i, j] = 1.0
    if wgt.sum() == 0:
        return np.ones((H, W, 3), np.float32)
    if wgt.min() == 0:                                     # fill empty cells: normalised blur of the known ones
        k = (0, 0)
        num = cv2.GaussianBlur(G * wgt[..., None], k, 2.0)
        den = cv2.GaussianBlur(wgt, k, 2.0)[..., None]
        glob = np.median(G[wgt > 0], 0)
        Gf = np.where(den > 1e-3, num / np.maximum(den, 1e-6), glob)
        G = np.where(wgt[..., None] > 0, G, Gf)
    G = np.clip(G, 0.5, 2.0)
    if cap is not None:                                    # local gain stays near the frame's overall gain
        g0 = np.median(G[wgt > 0], 0)
        G = np.clip(G, g0 * (1 - cap), g0 * (1 + cap))
    return cv2.resize(G, (W, H), interpolation=cv2.INTER_CUBIC)


class Eraser:
    """Erase v2 (M1b). Per frame:
    1. bg = plate x local gain map (fit on clean background);
    2. change = pixels that differ from bg; the changed blobs that touch the person mask are the person too
       (lagging limbs, edge strips, motion blur, shadows, held objects) and join the erase region;
    3. the erase region minus the avatar is filled from bg (feathered seam), never-seen pixels by the fallback
       capture or MI-GAN (cached);
    4. the plate learns only from pixels outside the dilated erase region."""

    def __init__(self, H, W, k=5, alpha=0.05, touch=20, thr=float(__import__("os").environ.get("ERASE_THR", "18")), fallback=None):
        self.p = Plate(H, W, k=k, alpha=alpha, fallback=fallback)
        self.touch, self.thr = touch, thr
        self.prev_erase = np.zeros((H, W), bool)

    def step(self, rgb, person, avatar=None, inpaint=None):
        import cv2
        from .seg import dilate
        p = self.p
        H, W = person.shape
        av = np.zeros((H, W), bool) if avatar is None else avatar
        near = dilate(person.astype(np.uint8) * 255, 30) > 0
        clean = p.known & ~near & ~self.prev_erase
        if p.known.any():
            # two passes: anything that disagrees strongly with a first fit (a blurred limb no mask caught) is not
            # background and must not tint the gain
            G0 = gain_map(rgb, p.plate, clean)
            r0 = np.abs(rgb.astype(np.float32) - p.plate * G0).max(-1)
            G = gain_map(rgb, p.plate, clean & (r0 < 3 * self.thr), cap=0.15)
        else:
            G = np.ones((H, W, 3), np.float32)
        bg = np.clip(p.plate * G, 0, 255)
        erase = person.copy()
        resid_px = 0
        if p.known.any():
            diff = np.abs(rgb.astype(np.float32) - bg).max(-1)
            noise = float(np.median(diff[clean])) if clean.sum() > 1000 else 4.0
            ch = (diff > max(self.thr, 4.0 * noise)) & p.known
            ch = cv2.morphologyEx(ch.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            nl, lab = cv2.connectedComponents(ch, connectivity=8)
            if nl > 1:
                touch = dilate(person.astype(np.uint8) * 255, self.touch) > 0
                hit = np.unique(lab[touch & (lab > 0)])
                if len(hit):
                    res = np.isin(lab, hit)
                    if res.sum() < 3 * max(person.sum(), 1) + 20000:     # not an exposure blow-out
                        res = dilate(res.astype(np.uint8) * 255, 3) > 0
                        resid_px = int((res & ~person).sum())
                        erase |= res
        erase = snap_to_border(erase)
        hole = erase & ~av
        out = rgb.copy()
        need = hole & ~p.known & ~p.filled
        if need.any() and p.fallback is not None:
            p.plate[need] = p.fallback[need]
            p.filled |= need
        elif need.any() and inpaint is not None:
            src = np.where((p.known | p.filled)[..., None], bg, rgb.astype(np.float32)).astype(np.uint8)
            res_ = inpaint(src, need)
            p.plate[need] = res_[need].astype(np.float32) / np.maximum(G[need], 1e-3)
            p.filled |= need
        bg = np.clip(p.plate * G, 0, 255)                                 # with any new inpaint
        have = hole & (p.known | p.filled)
        a = cv2.GaussianBlur(have.astype(np.float32), (0, 0), 1.5)
        a = np.maximum(a, have.astype(np.float32))[..., None]           # full inside, soft 2-3 px outside
        out = (rgb.astype(np.float32) * (1 - a) + bg * a).astype(np.uint8)
        p.update(rgb, dilate(erase.astype(np.uint8) * 255, 15) > 0)
        self.prev_erase = erase
        nh = max(int(hole.sum()), 1)
        self.last_bg, self.last_clean = bg, clean
        return out, erase, {"hole_px": int(hole.sum()), "residue_added_px": resid_px,
                            "from_plate": float((hole & p.known).sum() / nh),
                            "from_inpaint": float((hole & p.filled & ~p.known).sum() / nh)}
