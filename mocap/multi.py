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


def _ovl(A, B, frac=0.10):  # noqa: E302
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


class Matcher:
    """T3 (reviews/mask/t3_plan.md): who is who, on top of BoT-SORT's boxes. Nothing stored per person, no training:
    each avatar learns its person's clothing colour during the session.

    Per frame, all avatars are assigned to the person boxes jointly (Hungarian, SciPy) with
        cost = position (predicted centre distance / avatar box height, capped at 3)
             + 0.5 x |log size ratio|
             + colour weight x Bhattacharyya distance of torso hue/saturation histograms
             - 0.3 if the box keeps the avatar's BoT-SORT id,
    and a pair is taken only if cost < GATE. Colour is learned only while the avatar's person stands clear of everyone
    else and frozen while they overlap; while boxes overlap, colour counts less (their torsos mix). Lost avatars rely
    on colour more the longer they are gone (position stops meaning much), which also undoes a swap once two people
    separate: the joint assignment is re-solved every frame against the frozen colours."""

    GATE, W_COLOUR, ID_BONUS = 2.5, 2.0, 0.3

    SWAP_MARGIN = 0.1               # colour-only re-check at separation: swap only if clearly better
    BYSTANDER_S = 1.0               # a track left unassigned this long is somebody else: never assigned
    REENTRY_COLOUR = 0.3            # an avatar lost > 0.5 s comes back only on a clear colour match

    def __init__(self, fps):
        self.fps = fps
        self.av = {}                 # key -> dict(box, vel, hist, n_hist, lost, tid, crowded_with, clear_for)
        self.swaps = 0
        self.unassigned = {}         # BoT-SORT id -> frames seen without an avatar

    @staticmethod
    def torso_hist(rgb, box):
        import cv2
        x0, y0, x1, y1 = [float(v) for v in box]
        w, h = x1 - x0, y1 - y0
        H, W = rgb.shape[:2]
        a, b = int(max(0, x0 + 0.25 * w)), int(min(W, x0 + 0.75 * w))
        c, d = int(max(0, y0 + 0.20 * h)), int(min(H, y0 + 0.55 * h))
        if b - a < 4 or d - c < 4:
            return None
        hsv = cv2.cvtColor(np.ascontiguousarray(rgb[c:d, a:b]), cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
        return hist / max(hist.sum(), 1e-6)

    def add(self, key, box, tid, rgb):
        self.av[key] = {"box": np.asarray(box, float), "vel": np.zeros(4), "hist": self.torso_hist(rgb, box),
                        "n_hist": 1, "lost": 0, "tid": tid, "crowded_with": set(), "clear_for": 99}

    @staticmethod
    def _overlaps(box, others):
        return any(_ovl(box, o, 0.05) for o in others)

    def step(self, rgb, boxes, tids):
        """boxes (n, 4) person boxes this frame, tids (n,) their BoT-SORT ids -> {avatar key: box index}."""
        from scipy.optimize import linear_sum_assignment
        keys = list(self.av)
        n = len(boxes)
        if not keys or not n:
            for k in keys:
                self.av[k]["lost"] += 1
            return {}
        hists = [self.torso_hist(rgb, b) for b in boxes]
        crowded = [self._overlaps(boxes[j], [boxes[i] for i in range(n) if i != j]) for j in range(n)]
        C = np.full((len(keys), n), 1e3)
        for i, k in enumerate(keys):
            a = self.av[k]
            pred = a["box"] + a["vel"] * min(a["lost"] + 1, int(self.fps))
            ah = max(pred[3] - pred[1], 1.0)
            lost_s = a["lost"] / self.fps
            w_pos = 1.0 if lost_s < 0.5 else max(0.1, 1.0 - lost_s)      # far-away returns: colour decides
            for j in range(n):
                b = boxes[j]
                cp = np.hypot((b[0] + b[2] - pred[0] - pred[2]) / 2, (b[1] + b[3] - pred[1] - pred[3]) / 2) / ah
                cs = abs(np.log(max(b[3] - b[1], 1.0) / ah))
                cc = 0.0
                if a["hist"] is not None and hists[j] is not None:
                    cc = float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(a["hist"] * hists[j])))))
                wc = self.W_COLOUR * (0.3 if crowded[j] else 1.0) * (1.0 + min(lost_s, 2.0))
                C[i, j] = w_pos * min(cp, 3.0) + 0.5 * cs + wc * cc - (self.ID_BONUS if tids[j] == a["tid"] else 0.0)
                if tids[j] != a["tid"] and self.unassigned.get(int(tids[j]), 0) >= self.BYSTANDER_S * self.fps:
                    C[i, j] = 1e3                                   # a bystander, seen for a while without an avatar
                if lost_s > 0.5 and not (a["hist"] is not None and hists[j] is not None and cc < self.REENTRY_COLOUR):
                    C[i, j] = 1e3                                   # long gone: back only on a clear colour match
        rows, cols = linear_sum_assignment(C)
        out = {}
        for i, j in zip(rows, cols):
            if C[i, j] < self.GATE:
                out[keys[i]] = int(j)
        # who overlaps whom now (by assigned boxes); an overlap group that has come apart is re-checked by colour alone
        now = {k: {o for o in out if o != k and _ovl(boxes[out[k]], boxes[out[o]], 0.05)} for k in out}
        for k in keys:
            a = self.av[k]
            if k in out and now[k]:
                a["crowded_with"] |= now[k]
                a["clear_for"] = 0
            elif k in out:
                a["clear_for"] += 1
        for k in list(out):
            a = self.av[k]
            partners = [o for o in a["crowded_with"] if o in out and not now.get(o)]
            if a["clear_for"] == 1 and partners and not now[k]:
                for o in partners:
                    hk, ho = self.av[k]["hist"], self.av[o]["hist"]
                    jk, jo = out[k], out[o]
                    if hk is None or ho is None or hists[jk] is None or hists[jo] is None:
                        continue
                    bd = lambda p, q: float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q)))))
                    keep = bd(hk, hists[jk]) + bd(ho, hists[jo])
                    swap = bd(hk, hists[jo]) + bd(ho, hists[jk])
                    if swap + self.SWAP_MARGIN < keep:
                        out[k], out[o] = jo, jk
                        self.av[k]["box"], self.av[o]["box"] = self.av[o]["box"].copy(), self.av[k]["box"].copy()
                        self.av[k]["vel"], self.av[o]["vel"] = np.zeros(4), np.zeros(4)
                        self.swaps += 1
                    self.av[o]["crowded_with"].discard(k)
                a["crowded_with"] = set()
        taken = {int(tids[out[k]]) for k in out}
        for j in range(n):
            t = int(tids[j])
            if t not in taken:
                self.unassigned[t] = self.unassigned.get(t, 0) + 1
        for i, k in enumerate(keys):
            a = self.av[k]
            if k in out:
                j = out[k]
                b = np.asarray(boxes[j], float)
                a["vel"] = 0.7 * a["vel"] + 0.3 * (b - a["box"]) if a["lost"] == 0 else np.zeros(4)
                a["box"], a["lost"], a["tid"] = b, 0, int(tids[j])
                if not crowded[j] and hists[j] is not None and a["clear_for"] >= int(0.5 * self.fps):
                    # learn colour only while standing clear, and not in the first 0.5 s after an overlap
                    a["n_hist"] += 1
                    r = max(0.02, 1.0 / a["n_hist"])
                    a["hist"] = hists[j] if a["hist"] is None else (1 - r) * a["hist"] + r * hists[j]
            else:
                a["lost"] += 1
                a["vel"] = a["vel"] * 0.8
        return out


def _bd(p, q):
    """Bhattacharyya distance between two normalised histograms (0 = same, 1 = disjoint)."""
    if p is None or q is None or not np.isfinite(p).all() or not np.isfinite(q).all():
        return None
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None))))))


class Gatekeeper:
    """T4 (reviews/mask/t4_plan.md): BoT-SORT's tracking frame to frame; the colour matcher acts only when an overlap
    comes apart (separation check) or when a lost person comes back (return check).

    - An avatar whose track vanishes while it overlaps another avatar is HIDDEN: it gets no box (the overlay carries
      it on for HIDDEN_CARRY_S); if BoT-SORT brings the same track back it takes it, else it waits for the checks.
    - Separation check, after K clear frames: the group's avatars are assigned to the group's boxes (and new unclaimed
      boxes near the group) by clothing colour summed over those K frames; BoT-SORT's assignment is changed only if
      the colour cost drops by MARGIN. If the avatars' own colours are within TOO_CLOSE, BoT-SORT's assignment stays
      (counted as too close to call).
    - Return check: a lost avatar takes a new, unclaimed track that isn't a bystander (unclaimed > 1 s) only if their
      colours match within RET over K clear frames of that track.
    - Colour is learned only from clear views (overlapping nobody for 0.5 s)."""

    def __init__(self, fps, K=10, margin=0.1, ret=0.35, too_close=0.15, carry_s=None, bystander_s=1.0, learn_after=15):
        self.fps, self.K, self.margin, self.ret, self.too_close = fps, K, margin, ret, too_close
        self.learn_after = learn_after        # clear frames before colour is learned (tuned on the tuning half)
        self.carry = int(round((HIDDEN_CARRY_S if carry_s is None else carry_s) * fps))
        self.bystander = int(round(bystander_s * fps))
        self.av = {}
        self.unclaimed = {}          # tid -> consecutive frames without an avatar
        self.buf = {}                # tid -> recent clear-frame histograms
        self.stats = {"swaps": 0, "returns": 0, "too_close": 0, "hidden": 0}

    def add(self, key, tid):
        self.av[key] = {"tid": int(tid), "status": "tracked", "hidden": 0, "box": None, "hist": None, "n": 0,
                        "group": set(), "clear": 99}

    def _learn(self, a, h):
        if h is None or not np.isfinite(h).all():
            return
        a["n"] += 1
        r = max(0.02, 1.0 / a["n"])
        a["hist"] = h.copy() if a["hist"] is None else (1 - r) * a["hist"] + r * h

    def step(self, boxes, tids, hists):
        """boxes (n, 4), tids (n,), hists (n, 128) -> {avatar: box index}."""
        n = len(boxes)
        idx = {int(t): j for j, t in enumerate(tids) if t >= 0}
        out = {}
        claimed = set()
        for k, a in self.av.items():                                   # 1. follow BoT-SORT
            if a["status"] in ("tracked", "hidden") and a["tid"] in idx and a["tid"] not in claimed:
                out[k] = idx[a["tid"]]
                claimed.add(a["tid"])
                if a["status"] == "hidden":
                    a["status"], a["hidden"] = "tracked", 0
        crowded = [any(_ovl(boxes[j], boxes[i], 0.05) for i in range(n) if i != j) for j in range(n)]
        for j in range(n):                                             # clear-frame colour buffer per track
            t = int(tids[j])
            if t < 0:
                continue
            if crowded[j]:
                self.buf[t] = []
            else:
                self.buf.setdefault(t, []).append(hists[j])
                self.buf[t] = self.buf[t][-self.K:]
        for k, a in self.av.items():                                   # 2. not found: hidden or lost
            if k in out:
                continue
            if a["status"] == "tracked":
                a["status"] = "hidden" if a["group"] else "lost"
                self.stats["hidden"] += int(a["status"] == "hidden")
            if a["status"] == "hidden":
                a["hidden"] += 1
                if a["hidden"] > self.carry:
                    a["status"] = "lost"
        # 3. overlap groups among the avatars we can see
        for k in out:
            a = self.av[k]
            others = [o for o in out if o != k and _ovl(boxes[out[k]], boxes[out[o]], 0.05)]
            if others:
                a["group"] |= set(others)
                for o in others:
                    self.av[o]["group"].add(k)
                a["clear"] = 0
            else:
                a["clear"] += 1
        for t in list(self.unclaimed):
            if t not in idx:
                del self.unclaimed[t]
        for t in idx:
            self.unclaimed[t] = 0 if t in claimed else self.unclaimed.get(t, 0) + 1
        # separation check: a group whose visible members have all been clear for K frames
        done = set()
        for k in list(out):
            a = self.av[k]
            if not a["group"] or k in done:
                continue
            members = {k} | a["group"]
            vis = [m for m in members if m in out]
            if any(self.av[m]["clear"] < self.K for m in vis):
                continue
            done |= members
            self._separate(members, out, boxes, tids, idx, claimed)
            for m in members:
                self.av[m]["group"] = set()
        # 4. return check for lost avatars
        lost = [k for k, a in self.av.items() if a["status"] == "lost" and a["hist"] is not None]
        free = [t for t in idx if t not in claimed and self.unclaimed.get(t, 0) <= self.bystander
                and len(self.buf.get(t, [])) >= self.K]
        if lost and free:
            from scipy.optimize import linear_sum_assignment
            C = np.full((len(lost), len(free)), 9.0)
            for i, k in enumerate(lost):
                for j, t in enumerate(free):
                    d = _bd(self.av[k]["hist"], np.nanmean(self.buf[t], 0))
                    if d is not None and d < self.ret:
                        C[i, j] = d
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 9.0:
                    k, t = lost[i], free[j]
                    self.av[k].update(tid=t, status="tracked", hidden=0)
                    out[k] = idx[t]
                    claimed.add(t)
                    self.stats["returns"] += 1
        # 5. colour from clear views only
        for k, j in out.items():
            a = self.av[k]
            a["box"], a["tid"] = np.asarray(boxes[j], float), int(tids[j])
            if not crowded[j] and a["clear"] >= self.learn_after:
                self._learn(a, hists[j])
        return out

    def _separate(self, members, out, boxes, tids, idx, claimed):
        from scipy.optimize import linear_sum_assignment
        mem = [m for m in members if self.av[m]["hist"] is not None]
        if len(mem) < 1:
            return
        models = [self.av[m]["hist"] for m in mem]
        if len(mem) > 1:
            close = min(_bd(models[i], models[j]) or 0.0 for i in range(len(mem)) for j in range(i + 1, len(mem)))
            if close < self.too_close:
                self.stats["too_close"] += 1
                return                                                    # keep BoT-SORT's assignment
        cand = [self.av[m]["tid"] for m in mem if m in out]
        near = [t for t in idx if t not in claimed and self.unclaimed.get(t, 0) <= self.bystander
                and any(_ovl(boxes[idx[t]], self.av[m]["box"], 0.0) or
                        np.hypot(*(((boxes[idx[t]][:2] + boxes[idx[t]][2:]) - (self.av[m]["box"][:2] + self.av[m]["box"][2:])) / 2))
                        < 1.5 * (self.av[m]["box"][3] - self.av[m]["box"][1]) for m in mem if self.av[m]["box"] is not None)]
        cand = list(dict.fromkeys(cand + near))
        cand = [t for t in cand if len(self.buf.get(t, [])) >= self.K]
        if not cand:
            return
        C = np.full((len(mem), len(cand)), 9.0)
        for i in range(len(mem)):
            for j, t in enumerate(cand):
                d = _bd(models[i], np.nanmean(self.buf[t], 0))
                if d is not None:
                    C[i, j] = d
        cur = sum(C[i, cand.index(self.av[m]["tid"])] for i, m in enumerate(mem) if m in out and self.av[m]["tid"] in cand)
        rows, cols = linear_sum_assignment(C)
        new = {mem[i]: cand[j] for i, j in zip(rows, cols) if C[i, j] < 9.0}
        new_cost = sum(C[i, j] for i, j in zip(rows, cols) if C[i, j] < 9.0 and mem[i] in out)
        changed = any(new.get(m) != self.av[m]["tid"] for m in mem if m in out)
        if changed and new_cost + self.margin < cur:
            for m, t in new.items():
                if m in out or C[mem.index(m), cand.index(t)] < self.ret:
                    self.av[m].update(tid=t, status="tracked", hidden=0)
                    out[m] = idx[t]
                    claimed.add(t)
            self.stats["swaps"] += 1
        else:                                                             # hidden members: back only on a clear match
            for i, m in enumerate(mem):
                if m not in out and m in new and C[i, cand.index(new[m])] < self.ret and new[m] not in claimed:
                    self.av[m].update(tid=new[m], status="tracked", hidden=0)
                    out[m] = idx[new[m]]
                    claimed.add(new[m])
