"""Two or more people in one camera (card T2, reviews/mask/t2_plan.md). Offline building blocks:

- PersonTracks: BoT-SORT person tracks on YOLO11s (replaces the single-pose MediaPipe re-detect, which handed every
  tracker the same person: T1, 380 of 405 BEDLAM events). Each track then gets its own student crop and history.
- shared_mask: one mask of everyone in view (+ held objects touching a tracked hand) for erase v2. Erasing only the
  tracked person left the other visible on most frames (T1).
- share_tilt: every person's Placement pools its leg/spine evidence, so all avatars get one camera tilt.
- HiddenCarry: what a fully hidden person's avatar does. DEFAULT FROM THE PLANNING SESSION, NOT ELI'S CALL: carry on
  from its last motion for HIDDEN_CARRY_S, fading over the last FADE_S; 0 hides it at once. A person who leaves the
  image is hidden at once.
- draw_order: far to near (painter's order by hip depth).
"""
import os
import sys
import types

import numpy as np

HIDDEN_CARRY_S = float(os.environ.get("HIDDEN_CARRY_S", "1.0"))   # planning-session default; 0 = hide at once
FADE_S = 0.3
REPO = "/home/eli/Documents/mocap_blender"
MODELS = os.path.join(REPO, "out", "mask", "models")


def _scipy_matching():
    """BoT-SORT's matcher imports `lap` and auto-installs it when missing. No installs: a stub makes the import pass
    and the matcher uses SciPy's linear_sum_assignment (its built-in fallback)."""
    os.environ["YOLO_AUTOINSTALL"] = "False"
    if "lap" not in sys.modules:
        stub = types.ModuleType("lap")
        stub.__version__ = "0.5.12"
        stub.lapjv = None
        sys.modules["lap"] = stub
    from ultralytics.trackers.utils import matching
    if not getattr(matching.linear_assignment, "_scipy", False):
        orig = matching.linear_assignment

        def la(cost, thresh, use_lap=True):
            return orig(cost, thresh, use_lap=False)
        la._scipy = True
        matching.linear_assignment = la


class PersonTracks:
    """step(rgb) -> {"ids": (n,), "xyxy": (n, 4), "masks": (n, H, W) bool | None, "cls": (n,)} for every instance;
    person instances carry BoT-SORT ids, kept across frames."""

    def __init__(self, weights=os.path.join(MODELS, "yolo11s-seg.pt"), conf=0.25, masks=True):
        _scipy_matching()
        from ultralytics import YOLO
        self.m, self.conf, self.masks = YOLO(weights), conf, masks

    def step(self, rgb):
        r = self.m.track(np.ascontiguousarray(rgb[..., ::-1]), persist=True, tracker="botsort.yaml", conf=self.conf,
                         verbose=False, retina_masks=self.masks)[0]
        n = 0 if r.boxes is None else len(r.boxes)
        ids = r.boxes.id.cpu().numpy().astype(int) if n and r.boxes.id is not None else np.full(n, -1)
        return {"ids": ids, "xyxy": r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4)),
                "cls": r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int),
                "masks": (r.masks.data.cpu().numpy() > 0.5) if (self.masks and r.masks is not None) else None}


def shared_mask(res, hands, shape):
    """Everyone in view: every person instance, plus non-person instances touching any tracked hand and smaller than
    half the largest person (held objects; the couch stays). hands: list of (k, 2) hand keypoints in px."""
    import cv2
    H, W = shape
    out = np.zeros((H, W), bool)
    if res["masks"] is None or not len(res["cls"]):
        return out
    person = res["cls"] == 0
    for i in np.flatnonzero(person):
        out |= res["masks"][i]
    big = max([res["masks"][i].sum() for i in np.flatnonzero(person)] or [0])
    near = np.zeros((H, W), np.uint8)
    for h in hands:
        for p in np.asarray(h):
            if np.isfinite(p).all() and 0 <= p[0] < W and 0 <= p[1] < H:
                cv2.circle(near, (int(p[0]), int(p[1])), max(6, int(0.03 * np.sqrt(max(big, 1)))), 1, -1)
    for i in np.flatnonzero(~person):
        m = res["masks"][i]
        if m.sum() < 0.5 * big and (m & (near > 0)).any():
            out |= m
    return out


def share_tilt(placements):
    """One camera tilt for everyone: every Placement appends to (and estimates the tilt from) the same leg and spine
    histories."""
    if not placements:
        return
    legs, spine = placements[0].legs, placements[0].spine
    for p in placements[1:]:
        p.legs, p.spine = legs, spine


class HiddenCarry:
    """Per avatar: after its track is lost while it overlapped another person inside the image, keep the last pose
    and move the hips on at the last velocity (damped) for HIDDEN_CARRY_S, alpha fading over the last FADE_S. Lost at
    the image edge, or carry 0: hidden at once."""

    def __init__(self, fps, carry_s=None, fade_s=FADE_S, damp=0.9):
        self.fps, self.carry = fps, HIDDEN_CARRY_S if carry_s is None else carry_s
        self.fade, self.damp = fade_s, damp
        self.last = self.vel = None
        self.lost_for = None

    def step(self, cam_t, hidden_behind):
        """cam_t: this frame's hips (camera space) or None if the track has no output. hidden_behind: the track was
        lost while overlapping another tracked person inside the image. -> (alpha 0..1, hips or None)."""
        if cam_t is not None:
            cam_t = np.asarray(cam_t, float)
            if self.last is not None and self.lost_for is None:
                self.vel = cam_t - self.last
            self.last, self.lost_for = cam_t, None
            return 1.0, cam_t
        if self.last is None or self.carry <= 0 or not hidden_behind and self.lost_for is None:
            self.lost_for = None if self.last is None else (self.lost_for or 0) + 1
            self.last = None
            return 0.0, None
        self.lost_for = (self.lost_for or 0) + 1
        t = self.lost_for / self.fps
        if t > self.carry:
            self.last = None
            return 0.0, None
        if self.vel is not None:
            self.vel = self.vel * self.damp
            self.last = self.last + self.vel
        a = 1.0 if t <= self.carry - self.fade else max(0.0, (self.carry - t) / self.fade)
        return a, self.last


def draw_order(depths):
    """Indices far to near (draw in this order: nearer avatars cover farther ones)."""
    d = np.asarray(depths, float)
    return list(np.argsort(-np.nan_to_num(d, nan=-1e9)))


def _ovl(A, B, frac=0.10):
    iw = max(0, min(A[2], B[2]) - max(A[0], B[0]))
    ih = max(0, min(A[3], B[3]) - max(A[1], B[1]))
    sm = min((A[2] - A[0]) * (A[3] - A[1]), (B[2] - B[0]) * (B[3] - B[1]))
    return sm > 0 and iw * ih >= frac * sm


def reattach(lost, free, last_box, boxes):
    """A person who leaves for longer than BoT-SORT's buffer (1 s) comes back with a new track id. If exactly one
    avatar is waiting for its track and unclaimed person tracks exist, give it the one nearest its last box; with two
    or more waiting it is ambiguous, so they wait (a real matcher's job). lost: avatar keys whose track is missing;
    free: {track id: (x0, y0, x1, y1)} unclaimed; last_box: {avatar: (cx, cy)}; boxes: the other avatars' current
    boxes (x0, y0, x1, y1): a free track overlapping one of them is not taken -> {avatar: new id} (at most one)."""
    if boxes:                       # a track overlapping another avatar's person may be that person: ambiguous
        free = {k: v for k, v in free.items() if not any(_ovl(v, o) for o in boxes)}
    if len(lost) != 1 or len(free) != 1:    # only when unambiguous: one avatar waiting, one unclaimed person in view
        return {}                           # (bystanders broke a looser rule on the ballroom)
    a = lost[0]
    c = last_box.get(a)
    if c is None:
        return {a: max(free, key=lambda k: (free[k][2] - free[k][0]) * (free[k][3] - free[k][1]))}
    return {a: min(free, key=lambda k: np.hypot((free[k][0] + free[k][2]) / 2 - c[0], (free[k][1] + free[k][3]) / 2 - c[1]))}
