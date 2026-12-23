"""Avatar placement for an overlay on the camera's own footage (M1b). Causal, per frame, vision only.

The Blender retarget places the avatar for a VR world: a whole-take Gaussian root blur and re-grounding on the
avatar's own floor. On footage that drifts off the person, lags and floats (reviews/mask/m1b_accuracy_plan.md).
Here the avatar's hips sit on the solved hip ray every frame, and only depth along that ray is smoothed, so the
2D never drifts. The avatar is shown only when the person is tracked and the frame's body scale is believable
(ScaleGuard's rule: limb scale >= 0.75 x the person's running reference, kept across gaps).
"""
import collections
import math

import numpy as np

LIMB_SEGS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
# pose-invariant body length: ankle -> knee -> hip, hip -> shoulder middle -> ear middle
CHAIN = "ankle-knee-hip-neck-head"


def limb_scale(rel):
    rel = np.asarray(rel)
    return float(np.mean([np.linalg.norm(rel[a] - rel[b]) for a, b in LIMB_SEGS]))


def body_chain(rel):
    """Ankle -> head length along the body (pose-invariant): shin + thigh + hip->neck + neck->ear middle (m)."""
    r = np.asarray(rel, float)
    hip, neck, head = (r[23] + r[24]) / 2, (r[11] + r[12]) / 2, (r[7] + r[8]) / 2
    leg = np.mean([np.linalg.norm(r[a] - r[b]) + np.linalg.norm(r[b] - r[c]) for a, b, c in ((27, 25, 23), (28, 26, 24))])
    return float(leg + np.linalg.norm(neck - hip) + np.linalg.norm(head - neck))


def level(pitch_deg):
    th = math.radians(pitch_deg)
    c, s = math.cos(-th), math.sin(-th)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def to_blender(a):
    a = np.asarray(a)
    return np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)


class OneEuro:
    def __init__(self, fps, min_cut=1.0, beta=0.3, d_cut=1.0):
        self.fps, self.min_cut, self.beta, self.d_cut = fps, min_cut, beta, d_cut
        self.x = self.dx = None

    def _a(self, cut):
        return 1.0 / (1.0 + self.fps / (2 * math.pi * cut))

    def reset(self):
        self.x = self.dx = None

    def __call__(self, x):
        if self.x is None:
            self.x, self.dx = x, 0.0
            return x
        dx = (x - self.x) * self.fps
        self.dx += self._a(self.d_cut) * (dx - self.dx)
        self.x += self._a(self.min_cut + self.beta * abs(self.dx)) * (x - self.x)
        return self.x


class OverlayPlacer:
    def __init__(self, fps, low=0.75, history_s=3.0, warm=10, min_cut=1.0, beta=0.3, jump=0.3, persist=3):
        self.low, self.warm, self.jump, self.persist = low, warm, jump, persist
        self.last_hip, self.far = None, 0
        self.sizes = collections.deque(maxlen=max(warm, int(round(history_s * fps))))
        self.z = OneEuro(fps, min_cut, beta)
        self.shown = False

    def step(self, rel, cam_t, tracked, hip2d=None, size=None):
        """-> (show: True / False / "hold", cam_t for the avatar's hips or None). rel (75, 3) hip-relative, cam_t (3,) solved hips;
        hip2d / size: the person's 2D hips and max(W, H), for the one-frame jump check."""
        if not tracked:
            self.shown = False
            return False, None
        if hip2d is not None and self.last_hip is not None and self.shown:
            if np.linalg.norm(np.asarray(hip2d) - self.last_hip) > self.jump * size:
                self.far += 1                            # a one-frame leap across the image: a 2D failure
                if self.far < self.persist:
                    return "hold", None                  # keep the last frame's avatar (hiding would flicker)
            else:
                self.far = 0
        if hip2d is not None:
            self.last_hip = np.asarray(hip2d, float)
        sc = limb_scale(rel)
        ref = float(np.median(self.sizes)) if len(self.sizes) >= self.warm else None
        if ref is not None and sc < self.low * ref:
            self.shown = False                           # a collapsed body: its depth is metres off
            return False, None
        self.sizes.append(sc)
        if not self.shown:
            self.z.reset()                               # (re)entry: start where the person is, no glide
        self.shown = True
        t = np.asarray(cam_t, float)
        z = self.z(float(t[2]))
        return True, t / t[2] * z                        # same ray (2D locked), smoothed depth
