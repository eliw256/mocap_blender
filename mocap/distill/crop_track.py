"""The student tracks its own crop: the box for the next frame comes from the student's own 2D on this one.
Torch-free (live path, .venv).

  ct = CropTracker(W, H, fps)
  box = ct.box()                          # (center, side), or None: run a detector (MediaPipe pose) on this frame
  ct.detected(box_or_None)                # ...and hand its box (live_student.box_for rule) back
  ct.update(uv_px, box_used)              # the student's 2D for the frame (75, 2) image px, and the box it saw

Box rule: the training rule (bounding box of the body points x1.2, square) applied to the student's own 33 body
points (those inside the crop it saw), shifted by the box's velocity over the last frame. Re-detect when:
  collapse   the box side < 0.5 x its median over the last second (lost the person, locked onto a part)
  outside    less than half the box is inside the image
  border     more than 30% of the body points sit on the crop border (the person is leaving the crop)
  periodic   every `every` frames (default 30), as a safety net
  lost       nobody was found at the last detection (try again every frame)
Counts per reason, frames without a person and re-acquisition times are kept in `stats()`.
"""
from __future__ import annotations

import collections

import numpy as np

REASONS = ("start", "collapse", "outside", "border", "periodic", "lost")


class CropTracker:
    def __init__(self, W, H, fps, every=30, scale=1.2, vel_gain=0.5, smooth=(3.0, 0.02)):
        """vel_gain: how much of the box's last-frame motion to extrapolate (0 = none). smooth: (min_cut Hz, beta)
        of a One-Euro filter on the box centre and side (None = off): the box comes from the student's own noisy 2D,
        so without it the crop can jitter with the student's noise and feed it back."""
        self.W, self.H, self.fps, self.every, self.scale = W, H, float(fps), every, scale
        self.vel_gain, self.smooth = vel_gain, smooth
        self._fc = self._fs = None
        self.cur = None                                  # (center (2,), side) for the next frame
        self.prev_center = None
        self.sides = collections.deque(maxlen=max(4, int(fps)))
        self.since = 0
        self.want = "start"
        self.counts = {r: 0 for r in REASONS}
        self.frames = self.no_person = 0
        self.lost_at = None
        self.recover = []                                # frames from losing the person to tracking again

    def box(self):
        """The box for this frame, or None if a detector should run (the reason is in self.want)."""
        self.frames += 1
        if self.want is not None or self.cur is None:
            self.counts[self.want or "start"] += 1
            return None
        return self.cur

    def detected(self, box):
        """The detector's box for this frame (None: nobody there)."""
        self.since = 0
        if box is None:
            self.no_person += 1
            if self.lost_at is None:
                self.lost_at = self.frames
            self.want = "lost"
            self.cur = None
            return None
        if self.lost_at is not None:
            self.recover.append(self.frames - self.lost_at)
            self.lost_at = None
        self.want = None
        self.cur = (np.asarray(box[0], np.float64), float(box[1]))
        self.prev_center = None
        self._fc = self._fs = None                        # a detection restarts the box filters
        return self.cur

    def update(self, uv_px, used):
        """The student's 2D for this frame (image px) and the box it saw -> sets the box for the next frame."""
        self.since += 1
        c0, s0 = np.asarray(used[0], np.float64), float(used[1])
        b = np.asarray(uv_px, np.float64)[:33]
        rel = (b - c0) / (s0 / 2)                         # crop coordinates, -1..1 inside the crop
        in_img = (b[:, 0] >= 0) & (b[:, 0] <= self.W) & (b[:, 1] >= 0) & (b[:, 1] <= self.H)
        inside = (np.abs(rel) < 1.0).all(1) & in_img
        # only points the camera can see count: the student also places body parts below or beside the frame
        # (a close-up's legs), and a crop that "cuts" those can't be fixed by re-detecting
        on_border = (np.abs(rel) > 0.95).any(1) & in_img
        if inside.sum() >= 4:
            pts = b[inside]
        elif in_img.sum() >= 2:
            pts = b[in_img]
        else:
            pts = b
        lo, hi = pts.min(0), pts.max(0)
        center = (lo + hi) / 2
        side = float(max(hi - lo)) * self.scale
        raw_center = center.copy()
        if self.prev_center is not None:                  # (part of) one frame of the box's own velocity
            center = center + self.vel_gain * (center - self.prev_center)
        self.prev_center = raw_center
        if self.smooth is not None:
            from ..placement import OneEuro
            if self._fc is None:
                self._fc = OneEuro(self.fps, self.smooth[0], self.smooth[1])
                self._fs = OneEuro(self.fps, self.smooth[0] * 0.5, self.smooth[1])
            center = self._fc(center)
            side = float(self._fs(np.array([side]))[0])
        self.sides.append(side)
        med = float(np.median(self.sides))
        self.cur = (center, side)
        # the box's overlap with the image
        x0, y0, x1, y1 = center[0] - side / 2, center[1] - side / 2, center[0] + side / 2, center[1] + side / 2
        ix = max(0.0, min(x1, self.W) - max(x0, 0.0)) * max(0.0, min(y1, self.H) - max(y0, 0.0))
        frac_in = ix / max(side * side, 1e-6)
        self.want = None
        if len(self.sides) >= 4 and side < 0.5 * med:
            self.want = "collapse"
        elif frac_in < 0.5:
            self.want = "outside"
        elif in_img.sum() >= 4 and on_border.sum() > 0.3 * in_img.sum():
            self.want = "border"
        elif self.since >= self.every:
            self.want = "periodic"
        return self.cur

    def stats(self):
        r = np.array(self.recover, float)
        return {"frames": self.frames, "detections": {k: v for k, v in self.counts.items() if v},
                "detect_frac": round(sum(self.counts.values()) / max(self.frames, 1), 3),
                "no_person_frames": self.no_person,
                "recover_frames": {"n": len(r), "median": float(np.median(r)) if len(r) else None,
                                   "max": float(r.max()) if len(r) else None}}


# ---------------------------------------------------------------------- scale guard (close-up rescue)
LIMB_SEGS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]


def limb_scale(rel):
    """Mean length of the 8 limb segments of one frame's 3D (metres)."""
    rel = np.asarray(rel)
    return float(np.mean([np.linalg.norm(rel[a] - rel[b]) for a, b in LIMB_SEGS]))


class ScaleGuard:
    """Catches a wrong crop from the student's own 3D. On a crop that cuts a close-up person to a fragment, the
    student draws a whole, much smaller body inside it (on Eli's phone clip: limbs 0.13-0.23 m against 0.30-0.36 m
    on good crops of the same person) and everything placed from it is metres off. The person's limb scale is
    estimated live (running median over accepted frames). A collapse below `low` x that median lasting `persist`
    frames makes the guard propose a PROBE crop for the next frame, larger around the same centre: x2, then x3, then
    the whole frame, one step per failing frame. The caller runs the student on both the tracker's crop and the
    probe and keeps the probe only if `accept` says its body is clearly bigger (`gain` x); otherwise the tracker's
    crop stands and nothing moves. When every size has failed, the guard rests for `cooldown_s`.

    Why the probe: an earlier version moved the tracker onto the wider crop unconditionally. On EgoBody's
    egocentric close-ups (person at the image edge, partly out of frame) the student then found a "body" elsewhere
    in the wide view and the self-tracking crop followed it away (overlay 52 -> 179 px median on the frames after a
    widening; val overlay 28.4 -> 31.2 px). One extra student pass, only on probe frames."""

    STEPS = (2.0, 3.0, None)                              # None: the whole frame

    def __init__(self, W, H, fps, low=0.75, history_s=3.0, warm=10, persist=3, gain=1.1, cooldown_s=1.0):
        self.W, self.H, self.low, self.warm, self.persist, self.gain = W, H, low, warm, persist, gain
        self.sizes = collections.deque(maxlen=max(warm, int(round(history_s * fps))))
        self.cooldown = int(round(cooldown_s * fps))
        self.level = self.run = self.cool = 0
        self.flagged = self.accepted = 0                  # probes proposed / probes kept

    def ref(self):
        return float(np.median(self.sizes)) if len(self.sizes) >= self.warm else None

    def next_box(self, s3, box):
        """s3 (75, 3) the student's 3D on `box` (center, side), the crop that was used -> a probe box (center, side)
        to try next frame beside the tracker's, or None."""
        sc = limb_scale(s3)
        ref = self.ref()
        self.cool = max(self.cool - 1, 0)
        if ref is None or sc >= self.low * ref:
            self.sizes.append(sc)
            self.level = self.run = 0
            return None
        self.run += 1
        if self.run < self.persist or self.cool:          # not (yet) a collapse, or resting
            return None
        if self.level >= len(self.STEPS):                 # every size tried; rest
            self.level, self.cool = 0, self.cooldown
            return None
        k = self.STEPS[self.level]
        self.level += 1
        self.flagged += 1
        c, side = np.asarray(box[0], np.float64), float(box[1])
        if k is None:
            return np.array([self.W / 2, self.H / 2]), float(max(self.W, self.H))
        return c, side * k

    def accept(self, s3_track, s3_probe):
        """The probe's body is clearly bigger than the tracker crop's -> use the probe (crop, 3D, 2D)."""
        ok = probe_wins(s3_track, s3_probe, self.gain)
        self.accepted += int(ok)
        return ok


def probe_wins(s3_track, s3_probe, gain):
    """ScaleGuard's rule, shared with the live sidecar (which runs both crops and keeps one)."""
    return limb_scale(s3_probe) >= gain * limb_scale(s3_track)
