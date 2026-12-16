"""Incremental live solver: per frame, only the new frame's work.

The window solver (stream.CausalSolver) re-runs the whole offline solver on the last 3 s
at every frame. That costs ~29 ms, and it barely depends on how many frames are in the
window (10 frames: 20 ms): the time is the ~40k small numpy operations the stages make,
mostly loops over joints and segments and whole-window statistics. This solver keeps
running state instead and does each frame's work once:

  pose flips       forward Viterbi: the 4-state cost vector carries over from the last
                   frame (one step per frame instead of re-solving 3 s)
  RTMW3D fusion    on the new frame only (all joints at once)
  camera tilt      re-estimated once a second from the recent history
  collapse check   per frame against running median bone lengths; a bad frame or
                   joint holds the last good value (what bridging does at the edge)
  2D lift          the new frame only, with running bone lengths and metres-per-pixel
  depth flips      forward Viterbi per limb segment, state carried over
  smoothing        the same filters (hampel, gauss, Butterworth) on the recent history,
                   one call for all joints, so the newest frame comes out as the
                   window solver's newest frame would
  bone directions  the new frame only; "hold the last seen direction" is running state

Hands, head, face, root and contacts still run the offline stage code, on a short
recent history (`tail_s`) fed by the incremental body. No SAM 3D Body support yet.
"""
from __future__ import annotations

import math

import numpy as np

from . import params as prm
from . import solve as S
from .filters import fill_gaps, frames, gauss_smooth, hampel, lowpass, normalize, smoothstep
from .stream import STATIC, LiveSolver, _quiet

_STATES = [(False, False), (True, False), (False, True), (True, True)]
_MIRROR = np.array([1, 1, -1.0])
_LIMBS = list(range(11, 33))
_SEG_IDX = {(p, c): i for i, (p, c, _k) in enumerate(S.SEGMENTS)}


class _Ring:
    """The last `n` per-frame values of one stream, oldest first, kept in one numpy array
    (written in place; arr() is a view, not a copy - callers must not modify it)."""

    def __init__(self, n):
        self.n, self.buf, self.len = n, None, 0

    def push(self, v):
        v = np.asarray(v)
        if self.buf is None:
            self.buf = np.empty((2 * self.n,) + v.shape, v.dtype if v.dtype != bool else bool)
            self.start = 0
        if self.start + self.len == len(self.buf):           # out of room: slide the window back
            self.buf[:self.len] = self.buf[self.start:self.start + self.len]
            self.start = 0
        self.buf[self.start + self.len] = v
        if self.len < self.n:
            self.len += 1
        else:
            self.start += 1

    def arr(self, last=None):
        e = self.start + self.len
        b = self.start if last is None else max(self.start, e - last)
        return self.buf[b:e]

    def last(self):
        return self.buf[self.start + self.len - 1]

    def set_last(self, v):
        self.buf[self.start + self.len - 1] = v

    def __len__(self):
        return self.len


def _nrm(v):
    n = math.sqrt(float(v @ v))
    return v / n if n > 1e-12 else v


def _slerp1(a, b, t, hint):
    """slerp_dirs for one direction (same maths, without the per-row array overhead)."""
    a, b = _nrm(a), _nrm(b)
    dot = min(1.0, max(-1.0, float(a @ b)))
    th = math.acos(dot)
    axis = np.cross(a, b)
    if math.sqrt(float(axis @ axis)) < 1e-3:
        axis = np.cross(a, hint)
    axis = _nrm(axis)
    ang = th * t
    c, s_ = math.cos(ang), math.sin(ang)
    return _nrm(a * c + np.cross(axis, a) * s_ + axis * float(axis @ a) * (1 - c))


_DOWN = np.array([0.0, 0.0, -1.0])


def _prior1(kind, side, lat, up, fwd, pdir):
    """prior_direction for one frame (same formulas)."""
    s = side * lat
    f = _nrm(fwd * np.array([1.0, 1.0, 0.0]) + 1e-6)
    if kind == "upper":
        d = _DOWN + 0.22 * s + 0.05 * f
    elif kind == "fore":
        d = _DOWN + 0.35 * f + 0.06 * s
    elif kind == "handpt":
        d = pdir
    elif kind == "thumbpt":
        d = _nrm(pdir) + 0.6 * f
    elif kind == "thigh":
        d = _DOWN + 0.08 * s
    elif kind == "shin":
        d = _DOWN + 0.02 * s
    elif kind == "heel":
        d = _DOWN * 0.6 - 0.5 * f
    elif kind == "toe":
        d = 0.9 * f + 0.35 * _DOWN
    else:
        d = _DOWN
    return _nrm(d)


_LEG_ROOTS = {S.L_HIP, S.R_HIP, S.L_KNEE, S.R_KNEE, S.L_ANK, S.R_ANK}


class IncrementalSolver(LiveSolver):
    name = "incremental"
    lag_s = 0.0

    def __init__(self, window=3.0, lag=0.0, min_s=1.0, tail_s=1.5):
        self.window, self.min_s, self.tail_s = window, min_s, tail_s

    def describe(self):
        return f"incremental (zero lag, history {self.window:g} s, other stages on {self.tail_s:g} s)"

    # ------------------------------------------------------------------ setup
    def reset(self, static, fps):
        self.static, self.fps = dict(static), float(fps)
        self.size = tuple(int(v) for v in static["size"])
        self.N = max(8, int(round(self.window * fps)))
        self.NT = max(8, int(round(self.tail_s * fps)))
        self.min_n = max(8, int(round(self.min_s * fps)))
        self.t = -1
        self.rings = {}
        self.flip = None                     # (D, W4, Q4) of the last valid frame
        self.pitch, self.R, self.Rg = 0.0, np.eye(3), np.eye(3)
        self.dflip = {}                      # segment -> (D, candidate directions)
        self.hold = {}                       # segment -> (last seen local dir, frames since seen)
        self.med = None                      # running medians (torso/limb/segment lengths)
        self.last_P = None
        self.lengths = None
        self.last_root = None
        self.prev_root_row = None
        self.prev_conf2d = None              # last frame's raw per-joint confidence (leg onsets)
        self._static_out = {}
        for k in [k for k in self.__dict__ if k.startswith(("h0_", "h1_"))]:
            del self.__dict__[k]             # per-hand state (wrist calibration, held reading)

    def _ring(self, name, n=None):
        if name not in self.rings:
            self.rings[name] = _Ring(n or self.N)
        return self.rings[name]

    # ------------------------------------------------------------------ per frame
    def push(self, frame, sam):
        self.t += 1
        fps = self.fps
        world = np.asarray(frame["pose_world"], np.float64)
        px = np.asarray(frame["pose_px"], np.float64)
        valid = bool(np.isfinite(world[0, 0]))
        if not valid and self.last_P is None:      # nobody seen yet: nothing to carry forward
            return []
        if valid:
            world, px = self._flip(world, px, frame)
        trk1 = {k: np.asarray(v)[None] for k, v in frame.items()}
        trk1["pose_world"], trk1["pose_px"] = world[None].astype(np.float32), px[None].astype(np.float32)
        if np.isfinite(np.asarray(frame["rtm"])[0, 0]):
            trk1 = S.fuse_wholebody(trk1, _quiet)
        else:                                   # nothing to fuse with: skip the work
            trk1["rtm_z33"] = np.full((1, 33), np.nan, np.float32)
        px = trk1["pose_px"][0].astype(np.float64)
        # keep the raw (flip-fixed, fused) frame for the tilt estimate and the tail stages
        for k in ("pose_world", "pose_px", "rtm", "rtm_z33"):
            self._ring("raw_" + k).push(np.asarray(trk1[k][0]))
        if self.t % max(1, int(round(fps))) == 0:
            self._update_tilt()
        world = world @ self.R.T
        hand_world = np.asarray(frame["hand_world"], np.float64) @ self.R.T
        fm = np.asarray(frame["face_mat"], np.float64).copy()
        fm[:3, :3] = self.Rg @ fm[:3, :3]
        lev = {"pose_world": world.astype(np.float32), "pose_px": px.astype(np.float32),
               "hand_world": hand_world.astype(np.float32), "face_mat": fm.astype(np.float32),
               "rtm": np.asarray(trk1["rtm"][0]), "rtm_z33": np.asarray(trk1["rtm_z33"][0])}
        for k in ("face_bs", "face_px", "hand_px", "hand_score", "cam"):
            lev[k] = np.asarray(frame[k])
        for k, v in lev.items():
            self._ring("lev_" + k, self.N).push(v)

        body, tw, conf = self._body(world, px, valid, np.asarray(trk1["rtm_z33"][0], np.float64))
        for k, v in (("body", body), ("tw", tw), ("conf", conf)):
            self._ring(k, self.N).push(v)
        out = self._rest(body, tw, conf)        # every frame: hands and root keep their state warm
        if self.t + 1 < self.min_n:
            return []
        return [(self.t, out)]

    # ------------------------------------------------------------------ pose flips (forward Viterbi)
    def _flip(self, world, px, frame):
        W4 = np.stack([world, world[S._PERM], world * _MIRROR, world[S._PERM] * _MIRROR])
        Q4 = np.stack([px, px[S._PERM], px, px[S._PERM]])
        face = np.asarray(frame["face_px"], np.float64)
        nose_d = world[0, 2] - (world[7, 2] + world[8, 2]) / 2
        votes = [nose_d]
        r = np.asarray(frame["rtm"], np.float64)
        votes.append(r[0, 2] - (r[3, 2] + r[4, 2]) / 2)
        votes = [v for v in votes if np.isfinite(v)]
        back = bool(votes) and float(np.mean(votes)) > 0.04
        U = np.array([0.02 * sum(s) for s in _STATES])
        with np.errstate(invalid="ignore", divide="ignore"):
            if np.isfinite(face[0, 0]) and not back:
                eye = np.sign(face[263, 0] - face[33, 0])
                tor = np.linalg.norm((Q4[:, 11, :2] + Q4[:, 12, :2]) / 2 - (Q4[:, 23, :2] + Q4[:, 24, :2]) / 2, axis=-1) + 1e-6
                for a_, b_ in ((S.L_SH, S.R_SH), (S.L_HIP, S.R_HIP)):
                    dx = (Q4[:, a_, 0] - Q4[:, b_, 0]) / tor
                    U += 1.5 * np.maximum(0.0, -dx * eye)
            hf = S._head_forward({"face_mat": np.asarray(frame["face_mat"])[None]})[0]
            if np.isfinite(hf[0]) and not back:
                fwd = S._torso_fwd(S.mp_to_blender(W4))
                dot = (normalize(fwd[:, [0, 1]]) * normalize(hf[[0, 1]])).sum(-1)
                U += np.maximum(0.0, -dot - 0.2)
        U *= 30.0 / self.fps
        if self.flip is None:
            D = U
        else:
            D0, W0, Q0 = self.flip
            tor0 = np.linalg.norm(Q0[:, 11, :2] - Q0[:, 23, :2], axis=-1) + 1e-6
            T = (np.linalg.norm(W4[None, :, _LIMBS] - W0[:, None, _LIMBS], axis=-1).mean(-1) * 4.0
                 + 0.5 * np.linalg.norm(Q4[None, :, _LIMBS, :2] - Q0[:, None, _LIMBS, :2], axis=-1).mean(-1)
                 / tor0[:, None])
            D = (D0[:, None] + T).min(0) + U
        D = D - D.min()
        self.flip = (D, W4, Q4)
        k = int(D.argmin())
        return W4[k], Q4[k]

    # ------------------------------------------------------------------ camera tilt
    def _update_tilt(self):
        w = self._ring("raw_pose_world").arr()
        px = self._ring("raw_pose_px").arr()
        n = len(w)
        tmp = {"pose_world": w, "pose_px": px, "hand_world": np.zeros((n, 2, 21, 3), np.float32),
               "face_mat": np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))}
        if np.isfinite(w[:, 0, 0]).sum() < 5:
            return
        S.level_camera(tmp, _quiet)
        pitch = math.radians(float(tmp["camera_pitch_deg"]))
        c, s_ = math.cos(-pitch), math.sin(-pitch)
        self.pitch = pitch
        self.R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
        self.Rg = np.array([[1, 0, 0], [0, c, s_], [0, -s_, c]])

    # ------------------------------------------------------------------ body
    def _medians(self):
        """Running median lengths from the recent raw history (refreshed once a second)."""
        P = S.mp_to_blender(self._ring("raw_world_bl").arr().astype(np.float64))
        ok = np.isfinite(P[:, 0, 0])
        if ok.sum() < 3:
            return None
        L = lambda a, b: np.linalg.norm(P[ok, a] - P[ok, b], axis=1)
        return {"torso": {(a, b): float(np.median(L(a, b))) for a, b in S._TORSO_SEGS},
                "limb": {(a, b): float(np.median(L(a, b))) for a, b in S._LIMB_SEGS}}

    def _body(self, world, px, valid, rtm_z):
        fps, t = self.fps, self.t
        P = S.mp_to_blender(world) if valid else None
        self._ring("raw_world_bl").push(world if valid else np.full_like(world, np.nan))
        if self.med is None or t % max(1, int(round(fps))) == 0:
            self.med = self._medians() or self.med
        # collapse check: a collapsed torso holds the whole last frame, a bad limb its joint
        if P is not None and self.med is not None:
            bad = any(not (0.6 <= np.linalg.norm(P[a] - P[b]) / max(m, 1e-6) <= 1.5)
                      for (a, b), m in self.med["torso"].items())
            if bad and self.last_P is not None:
                P = self.last_P.copy()
            elif self.last_P is not None:
                for (a, b), m in self.med["limb"].items():
                    r = np.linalg.norm(P[a] - P[b]) / max(m, 1e-6)
                    if r < 0.55 or r > 1.6:
                        P[b] = self.last_P[b]
        if P is None:
            P = self.last_P.copy() if self.last_P is not None else np.zeros((33, 3))
        conf2d = S.joint_confidence(px[None], self.size)[0] if valid else np.zeros(33)
        conf2d = self._confirm_leg_onsets(conf2d)
        P = self._lift(P, px, conf2d, rtm_z) if valid else P
        P = self._depth_flips(P) if valid else P
        self.last_P = P.copy()
        Pr = self._ring("P")
        Pr.push(P)
        cr = self._ring("conf2d")
        cr.push(conf2d)
        # the window solver's smoothing, evaluated at its newest frame
        Pt = Pr.arr()
        Pt = hampel(Pt, frames(3, fps), prm.get("body.hampel_k"))
        Pt = gauss_smooth(Pt, prm.get("body.smooth_hz"), fps)
        Pt = S.stabilize_lateral(Pt, fps)
        ct = np.clip(lowpass(cr.arr(), prm.get("body.conf_hz"), fps), 0, 1)
        Ps, conf = Pt[-1], ct[-1]
        if getattr(self, "lengths", None) is None or self.t % 5 == 0:     # bone lengths move slowly
            self.lengths = self._lengths(Pt, ct)
        lengths = self.lengths
        lat, up, fwd = (v[0] for v in S.body_frame(Ps[None]))
        basis = np.stack([lat, up, fwd], -1)
        out = Ps.copy()
        tw = np.zeros(33)
        for p, c, kind in S.SEGMENTS:
            side = 1 if c in S.LEFT_JOINTS else -1
            d_trk = normalize(Ps[c] - Ps[p])
            parent = next(((pp, cc) for pp, cc, _ in S.SEGMENTS if cc == p), None)
            pdir = normalize(out[p] - out[parent[0]]) if parent else -up
            d_pri = _prior1(kind, side, lat, up, fwd, pdir)
            w = float(smoothstep(0.1, 0.5, conf[c]))
            # hold an unseen limb's last seen direction (torso frame), easing to the prior.
            # As solve_body at its newest frame: "seen" and the held direction come from the
            # CURRENT smoothed history (whose past frames were smoothed with later ones too),
            # and only if the limb was seen at least 3 times in the window.
            seen_h = ct[:, c] > 0.5
            if seen_h.sum() >= 3 and not seen_h.all() and not seen_h[-1]:
                k = int(np.nonzero(seen_h)[0][-1])
                bk = np.stack([v[0] for v in S.body_frame(Pt[k][None])], -1)
                loc = bk.T @ _nrm(Pt[k, c] - Pt[k, p])
                a = math.exp(-((len(seen_h) - 1 - k) / fps) / prm.get("body.hold_s"))
                d_pri = _slerp1(d_pri, basis @ loc, a, fwd)
            d = _slerp1(d_pri, d_trk, w, fwd)
            out[c] = out[p] + d * lengths[(p, c)]
            tw[c] = w
        for j in (S.L_SH, S.R_SH, S.L_HIP, S.R_HIP, S.NOSE, S.L_EAR, S.R_EAR):
            tw[j] = conf[j]
        return out, tw, conf

    LEG_ONSET_JOINTS = (S.L_KNEE, S.R_KNEE, S.L_ANK, S.R_ANK, S.L_HEEL, S.R_HEEL, S.L_TOE, S.R_TOE)

    def _confirm_leg_onsets(self, conf2d):
        """A leg joint that was unseen counts as seen only from its second frame in a row.
        Unseen feet (below the frame, under a desk) get one-frame hallucinations from the
        backup tracker: on phone.mp4 RTMW put an ankle at torso height with a high score,
        won the fusion, and grounding dropped the avatar's hips 29 cm for that frame.
        On the 30 clips at 10 fps, 43 of 89 leg-joint onsets last exactly one frame
        (elbows: 3 of 59). Offline smoothing looks ahead and removes them; live can't, so
        a real leg coming into view is shown one frame (100 ms) later instead."""
        prev, self.prev_conf2d = self.prev_conf2d, conf2d.copy()
        if prev is None:
            return conf2d
        out = conf2d.copy()
        for j in self.LEG_ONSET_JOINTS:
            if prev[j] <= 0.5 < conf2d[j]:
                out[j] = prev[j]
        return out

    def _lengths(self, Pt, ct):
        segs = S.SEGMENTS
        L = np.stack([np.linalg.norm(Pt[:, c] - Pt[:, p], axis=1) for p, c, _ in segs], 1)
        g = np.stack([(ct[:, p] > 0.7) & (ct[:, c] > 0.7) for p, c, _ in segs], 1)
        sw = np.linalg.norm(Pt[:, S.L_SH] - Pt[:, S.R_SH], axis=1)
        good = (ct[:, S.L_SH] > 0.7) & (ct[:, S.R_SH] > 0.7)
        scale = (float(np.median(sw[good])) if good.sum() > 5 else S.TYPICAL_SHOULDER_W) / S.TYPICAL_SHOULDER_W
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(g, L, np.nan), axis=0)
        lengths = {}
        for i, (p, c, kind) in enumerate(segs):
            lengths[(p, c)] = float(med[i]) if g[:, i].sum() > 10 else S.TYPICAL_LEN[kind] * scale
        for p, c, k in segs:
            if p in S.LEFT_JOINTS:
                a, b = lengths[(p, c)], lengths[(p + 1, c + 1)]
                lengths[(p, c)] = lengths[(p + 1, c + 1)] = (a + b) / 2
        return lengths

    def _lift(self, P, px, conf2d, rtm_z):
        """lift_from_2d for the newest frame: 2D direction across the image, depth from the
        bone length, sign voted by MediaPipe's and RTMW3D's depth."""
        P = P.copy()
        q = px[:, :2]
        segs = [(S.L_SH, S.R_SH), (S.L_HIP, S.R_HIP), (S.L_SH, S.L_HIP), (S.R_SH, S.R_HIP)]
        wl = sum(np.linalg.norm(P[a] - P[b]) for a, b in segs)
        pl = sum(np.linalg.norm(q[a] - q[b]) for a, b in segs)
        rr = self._ring("mpp_ratio")
        rr.push(np.array([wl / max(pl, 1)]))
        mpp = float(gauss_smooth(hampel(rr.arr(), frames(5, self.fps), 2.5), 1.0, self.fps)[-1, 0])
        Lr = self._ring("lift_len")
        hip_c, sh_c = (P[S.L_HIP] + P[S.R_HIP]) / 2, (P[S.L_SH] + P[S.R_SH]) / 2
        seg_now = [np.linalg.norm(sh_c - hip_c)] + [np.linalg.norm(P[c] - P[p]) for p, c, _ in S._CHAINS + S._END_SEGS]
        Lr.push(np.array(seg_now))
        Lmed = np.median(Lr.arr(), axis=0)
        # torso first
        v = sh_c - hip_c
        Lw, L = np.linalg.norm(v), Lmed[0]
        u = (q[S.L_SH] + q[S.R_SH]) / 2 - (q[S.L_HIP] + q[S.R_HIP]) / 2
        x, z = u[0] * mpp, -u[1] * mpp
        l = min(math.hypot(x, z), L)
        sc = l / max(math.hypot(x, z), 1e-9)
        x, z = x * sc, z * sc
        vote = v[1] + (np.nan_to_num(rtm_z[11] + rtm_z[12] - rtm_z[23] - rtm_z[24]) / 2)
        depth = math.copysign(math.sqrt(max(L * L - l * l, 0)), vote + 1e-9)
        w = min(conf2d[j] for j in (S.L_SH, S.R_SH, S.L_HIP, S.R_HIP)) * 0.8
        new = normalize(w * normalize(np.array([x, depth, z])) + (1 - w) * normalize(v)) * Lw
        P[list(range(0, 23))] += new - v
        for i, (p, c, kids) in enumerate(S._CHAINS + S._END_SEGS, start=1):
            v = P[c] - P[p]
            Lw, L = np.linalg.norm(v), Lmed[i]
            u = q[c] - q[p]
            x, z = u[0] * mpp, -u[1] * mpp
            l = math.hypot(x, z)
            if l > L:
                x, z, l = x * L / max(l, 1e-9), z * L / max(l, 1e-9), L
            vote = v[1] + float(np.nan_to_num(rtm_z[c] - rtm_z[p]))
            depth = math.copysign(math.sqrt(max(L * L - l * l, 0)), vote + 1e-9)
            w = min(conf2d[p], conf2d[c]) * 0.9
            new = normalize(w * normalize(np.array([x, depth, z])) + (1 - w) * normalize(v)) * Lw
            P[kids] += new - v
        return P

    def _depth_flips(self, P):
        """fix_depth_flips as a forward Viterbi per limb segment (state carried over)."""
        P = P.copy()
        mirror = np.array([1.0, -1.0, 1.0])
        k30 = 30.0 / self.fps
        for p, c, kids in S._CHAINS:
            v = P[c] - P[p]
            cand = np.stack([v, v * mirror])
            d = normalize(cand)
            L = np.linalg.norm(v) + 1e-9
            U = np.array([0.0, 0.15 + 2.0 * abs(v[1]) / L]) * k30
            prev = self.dflip.get((p, c))
            if prev is None:
                D = U
            else:
                D0, d0 = prev
                ang = np.arccos(np.clip(d0 @ d.T, -1, 1))
                k_sw = prm.get("live.flip_switch_legs" if p in _LEG_ROOTS else "live.flip_switch")
                D = (D0[:, None] + ang * 3.0 * k_sw).min(0) + U
            D = D - D.min()
            self.dflip[(p, c)] = (D, d)
            if D.argmin() == 1:
                P[kids] += cand[1] - cand[0]
        return P

    # ------------------------------------------------------------------ root (world motion), per frame
    def _root(self, body, conf, lev):
        """solve_root for the newest frame: depth from apparent size, camera pan/zoom
        undone, travel from the session's first frame, floor, jumps and foot contacts.
        The same formulas; window statistics are taken over the recent history."""
        fps = self.fps
        W, H = self.size
        f = 0.8 * max(W, H)
        cx, cy = W / 2, H / 2
        L, R = S.L_SH, S.R_SH
        px = np.asarray(lev["pose_px"][:, :2], np.float64)
        if not np.isfinite(px[0, 0]):
            px = self._last_px if getattr(self, "_last_px", None) is not None else np.zeros((33, 2))
        self._last_px = px
        # camera motion: accumulated scale and shift, applied once the camera is seen moving
        cam = np.asarray(lev["cam"], np.float64)
        d, s_ = cam[:2] * cam[3], math.exp(cam[2] * cam[3])
        cr = self._ring("cam")
        cr.push(cam)
        cams = cr.arr()
        moving = (np.median(np.abs(cams[:, :2] * cams[:, 3:4])) > 0.15
                  or np.median(np.abs(cams[:, 2] * cams[:, 3])) > 1e-3)
        # accumulate pan/zoom only while the camera is seen moving, so switching between
        # "static" and "moving" never jumps the compensation
        if not hasattr(self, "_S"):
            self._S, self._D = 1.0, np.zeros(2)
        elif moving:
            self._S, self._D = s_ * self._S, s_ * self._D + d
        Sc, Dc = self._S, self._D
        px = (px - Dc) / Sc
        world = np.asarray(lev["pose_world"], np.float64)
        if not np.isfinite(world[0, 0]):
            world = self._last_world if getattr(self, "_last_world", None) is not None else np.zeros((33, 3))
        self._last_world = world
        raw = S.mp_to_blender(world)
        Bh = self.rings["body"].arr()
        segs = [(L, R), (S.L_HIP, S.R_HIP), (L, S.L_HIP), (R, S.R_HIP), (L, S.L_EL), (R, S.R_EL)]
        Zs, Ws = [], []
        for a, b in segs:
            v = raw[a] - raw[b]
            frac = math.hypot(v[0], v[2]) / max(float(np.linalg.norm(v)), 1e-6)
            lpx = float(np.linalg.norm(px[a] - px[b])) * Sc
            Lw = float(np.median(np.linalg.norm(Bh[:, a] - Bh[:, b], axis=1)))
            Zs.append(f * Lw * frac / max(lpx, 1))
            Ws.append(conf[a] * conf[b] * frac ** 2 + 1e-6)
        Zr = self._ring("Zraw")
        z_now = float(np.dot(Zs, Ws) / sum(Ws))
        Zr.push(np.array([z_now if z_now > 0.3 else np.nan]))
        # As solve_root at its newest frame: depth smoothed over the whole history (past
        # frames two-sided), then the travel of every frame rebuilt from that depth, then
        # smoothed again; the newest step of that curve is this frame's step.
        Zh = fill_gaps(Zr.arr()) if np.isfinite(Zr.arr()).any() else np.full((len(Zr), 1), 3.0)
        Zh = gauss_smooth(hampel(Zh, frames(5, fps), 2.5), 0.7, fps)[:, 0]
        Zh = np.where(np.isfinite(Zh) & (Zh > 0.3), Zh, 3.0)
        hip_c = min(conf[S.L_HIP], conf[S.R_HIP])
        hip_px, sh_px = (px[S.L_HIP] + px[S.R_HIP]) / 2, (px[L] + px[R]) / 2
        torso = ((body[S.L_HIP] + body[S.R_HIP]) - (body[L] + body[R])) / 2
        an = self._ring("anchor_in")
        an.push(np.r_[hip_c, hip_px, sh_px, torso[0], -torso[2]])
        A_ = an.arr()
        est = A_[:, 3:5] + A_[:, 5:7] * (f / Zh)[:, None]
        anchor = A_[:, :1] * A_[:, 1:3] + (1 - A_[:, :1]) * est
        X, Yup = (anchor[:, 0] - cx) * Zh / f, -(anchor[:, 1] - cy) * Zh / f
        Rw = np.stack([X - X[0], Zh - Zh[0], Yup], 1)
        rx = gauss_smooth(hampel(Rw[:, 0], frames(4, fps), 3.0), prm.get("root.x_hz"), fps)
        ry = gauss_smooth(Rw[:, 1], prm.get("root.depth_hz"), fps)
        rz = gauss_smooth(hampel(Rw[:, 2], frames(4, fps), 3.0), prm.get("root.z_hz"), fps)
        cur = np.array([rx[-1], ry[-1], rz[-1]])
        if getattr(self, "_root_abs", None) is None or len(Rw) < 2:
            root = cur.copy()
        else:
            root = self._root_abs + (cur - np.array([rx[-2], ry[-2], rz[-2]]))
        self._root_abs = root
        # ground, jumps and foot contacts: as solve_root, from the CURRENT history (this
        # window's root curve and the recent bodies), newest frame taken at the end
        Bh = self.rings["body"].arr()[-len(Rw):]
        Ch = self.rings["conf"].arr()[-len(Rw):]
        n = len(Bh)
        R3 = np.stack([rx, ry, rz], 1)[-n:]
        feet = [S.L_ANK, S.R_ANK, S.L_HEEL, S.R_HEEL, S.L_TOE, S.R_TOE]
        foot_low = Bh[:, feet, 2].min(1)
        leg_c = Ch[:, [S.L_ANK, S.R_ANK, S.L_TOE, S.R_TOE]].mean(1)
        floor_est = R3[:, 2] + foot_low
        win = int(fps * 1.5)
        base = np.array([np.percentile(floor_est[max(0, i - win):i + win], 15) for i in range(n)])
        airborne_h = gauss_smooth(np.clip(floor_est - base - 0.04, 0, None) * smoothstep(0.5, 0.8, leg_c), 4.0, fps)
        zb = np.array([np.median(R3[max(0, i - win):i + win, 2]) for i in range(n)])
        vert_h = gauss_smooth(hampel(R3[:, 2] - zb, frames(3, fps), 3.0), prm.get("root.vert_hz"), fps)
        vert = float(S.gate_small_rises(vert_h, leg_c)[-1])
        contacts = np.zeros(2)
        for side, ids in enumerate(([S.L_ANK, S.L_HEEL, S.L_TOE], [S.R_ANK, S.R_HEEL, S.R_TOE])):
            fz = Bh[:, ids, 2].min(1)
            pos = R3[:, :2] + Bh[:, ids[0], :2]
            vel = lowpass(np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1)] * fps, 4.0, fps)
            c = smoothstep(0.45, 0.2, vel) * smoothstep(0.07, 0.03, fz - foot_low) * (airborne_h < 0.03)
            c = c * smoothstep(0.5, 0.8, Ch[:, ids].mean(1))
            contacts[side] = float(np.clip(lowpass(c, prm.get("contacts.hz"), fps)[-1], 0, 1))
        airborne, leg_conf = float(airborne_h[-1]), float(leg_c[-1])
        return root, airborne, contacts, leg_conf, vert

    # ------------------------------------------------------------------ hands, per frame
    def _hands(self, body, tw, lev):
        """solve_hands for the newest frame. Each hand: MediaPipe's hand (or RTMW3D's when
        MediaPipe has none), sanity checks, the wrist offset to the body's coarse hand
        frame (calibrated over the history, refreshed every 5 frames), a spike test
        against the recent smooth curve, then the same confidence blending and smoothing."""
        from .filters import (average_quat, make_continuous, mat_to_quat, quat_angle, quat_conj, quat_mul,
                              slerp)
        fps = self.fps
        hw_all = S.mp_to_blender(np.asarray(lev["hand_world"], np.float64))
        rtm = np.asarray(lev["rtm"], np.float64)
        px = np.asarray(lev["pose_px"][:, :2], np.float64)
        # metres per pixel at the body (for RTMW3D's 2D hand), smoothed over the history
        tor_px = (np.linalg.norm((px[11] + px[12]) / 2 - (px[23] + px[24]) / 2) + np.linalg.norm(px[11] - px[12]))
        tor_w = (np.linalg.norm((body[11] + body[12]) / 2 - (body[23] + body[24]) / 2) + np.linalg.norm(body[11] - body[12]))
        mr = self._ring("hand_mpp")
        mr.push(np.array([tor_w / max(tor_px, 1) if np.isfinite(tor_px) else np.nan]))
        mh = fill_gaps(mr.arr())
        mpp = float(gauss_smooth(hampel(mh, frames(5, fps), 2.5), 1.0, fps)[-1, 0])
        quats, shapes, confs = np.zeros((2, 4)), np.zeros((2, 21, 3)), np.zeros(2)
        for side in (0, 1):
            psign = -1.0 if side == 0 else 1.0

            def plausible(h):
                return bool(S.hand_plausible(h, side))
            hw = hw_all[side]
            if S.UNMIRROR_HANDS:
                hw = S.unmirror_hands(hw, side)[0]
            ok_m = bool(np.isfinite(hw[0, 0])) and plausible(hw)
            self._ring(f"h{side}_mp", self.N).push(np.array([ok_m]))
            any_mp = bool(self.rings[f"h{side}_mp"].arr().any())
            src_rtm = False
            if not ok_m:
                k0 = 91 if side == 0 else 112
                hr = rtm[k0:k0 + 21]
                sc = float(np.nan_to_num(hr[:, 3]).mean())
                hw_r = np.stack([hr[:, 0] * mpp, hr[:, 2], -hr[:, 1] * mpp], -1)
                hw_r = hw_r - hw_r[:1]
                if S.UNMIRROR_HANDS:
                    hw_r = S.unmirror_hands(hw_r, side)[0]
                if sc > 0.55 and np.isfinite(hw_r[0, 0]) and plausible(hw_r):
                    hw, src_rtm = hw_r, True
            cand = ok_m or src_rtm
            q_pose = mat_to_quat(S.pose_hand_frame(body[None], side, tw[None])[0][None])[0]
            q_raw = None
            if cand:
                R_raw = S.hand_frame(hw[None])[0]
                loc = (hw - hw[:1]) @ R_raw
                palm = np.linalg.norm(loc[9]) + 1e-9
                cand = loc[4, 0] / palm > -0.05 and psign * loc[[8, 12, 16, 20], 2].mean() / palm > -0.12
                q_raw = mat_to_quat(R_raw[None])[0]
            # history of plausible readings for the calibration and the spike test
            qr = self._ring(f"h{side}_qraw", self.N)
            qp = self._ring(f"h{side}_qpose", self.N)
            okr = self._ring(f"h{side}_ok", self.N)
            plr = self._ring(f"h{side}_plaus", self.N)
            qr.push(q_raw if (q_raw is not None and cand) else np.full(4, np.nan))
            qp.push(q_pose)
            plr.push(np.array([cand]))
            key = f"h{side}_off"
            QR, QP = qr.arr(), qp.arr()
            if cand:
                if key not in self.__dict__ or self.t % 5 == 0:
                    # as solve_hands: calibrate on every plausible reading, drop those more
                    # than 80 deg off, calibrate again
                    okh = plr.arr()[:, 0] & np.isfinite(QR[:, 0])
                    q_off = np.array([1.0, 0, 0, 0])
                    for _ in range(2):
                        if okh.sum() < 3:
                            break
                        q_off = average_quat(make_continuous(quat_mul(quat_conj(QP[okh]), QR[okh])))
                        okh = okh & (np.degrees(quat_angle(quat_mul(QP, np.broadcast_to(q_off, QP.shape)), np.nan_to_num(QR))) < S.HAND_CALIB_DEG)
                    self.__dict__[key] = q_off
                q_off = self.__dict__[key]
                exempt = S.HAND_GATE_LIVE == "fills" and not src_rtm  # gate backup fills only (see solve.HAND_GATE)
                cand = exempt or float(np.degrees(quat_angle(quat_mul(q_pose[None], q_off[None]), q_raw[None])[0])) < S.HAND_CALIB_DEG
            okr.push(np.array([cand]))
            OK = okr.arr()[:, 0]
            if cand and OK.sum() >= 5:
                qs = make_continuous(fill_gaps(make_continuous(np.where(OK[:, None], np.nan_to_num(QR), np.nan)), OK))
                ref = normalize(gauss_smooth(qs, 2.0, fps))[-1]
                cand = (S.HAND_GATE_LIVE == "fills" and not src_rtm) or float(np.degrees(quat_angle(ref[None], q_raw[None])[0])) < S.HAND_SPIKE_DEG
                if not cand:
                    OK = OK.copy()
                    OK[-1] = False
                    okr.set_last(np.array([False]))
            # the hand as used: last accepted reading held through gaps
            if cand:
                self.__dict__[f"h{side}_hw"] = hw
                self.__dict__[f"h{side}_gap"] = 0
            else:
                self.__dict__[f"h{side}_gap"] = self.__dict__.get(f"h{side}_gap", 10 ** 6) + 1
            dens_r = self._ring(f"h{side}_dens", self.N)
            dens_r.push(np.array([float(cand) * (1.0 if (src_rtm and not any_mp) else (0.5 if src_rtm else 1.0))]))
            if OK.sum() >= 3 and f"h{side}_hw" in self.__dict__:
                hw_f = self.__dict__[f"h{side}_hw"]
                R_h = S.hand_frame(hw_f[None])[0]
                q_h = mat_to_quat(R_h[None])[0]
                # wrist offset between the body's coarse hand frame and the tracked hand
                if f"h{side}_off2" not in self.__dict__ or self.t % 5 == 0 or cand:
                    qh_r = self._ring(f"h{side}_qh", self.N)
                    qh_r.push(np.where(cand, q_h, np.nan))
                    QH = qh_r.arr()
                    okq = np.isfinite(QH[:, 0])
                    if okq.sum() >= 1 and (f"h{side}_off2" not in self.__dict__ or self.t % 5 == 0):
                        self.__dict__[f"h{side}_off2"] = average_quat(make_continuous(
                            quat_mul(quat_conj(QP[-len(QH):][okq]), QH[okq])))
                q_off2 = self.__dict__.get(f"h{side}_off2", np.array([1.0, 0, 0, 0]))
                q_fb = quat_mul(q_pose[None], q_off2[None])[0]
                dist = self.__dict__[f"h{side}_gap"] / fps
                w = float(smoothstep(0.3, 0.75, gauss_smooth(dens_r.arr(), 1.5, fps)[-1, 0]))
                q = slerp(q_fb[None], q_h[None], np.array([w]))[0]
                local = (hw_f - hw_f[:1]) @ R_h
                local = local / max(np.linalg.norm(local[9]), 1e-6)
                a = float(smoothstep(0.25, 0.7, dist))
                local = (1 - a) * local + a * S.relaxed_hand(side)
                lr = self._ring(f"h{side}_local", self.N)
                lr.push(local)
                shapes[side] = gauss_smooth(hampel(lr.arr(), frames(2, fps), 3.0), prm.get("hands.shape_hz"), fps)[-1]
                confs[side] = w
            else:
                q = q_pose
                shapes[side] = S.relaxed_hand(side)
            qq = self._ring(f"h{side}_q", self.N)
            qq.push(q)
            cc = self._ring(f"h{side}_c", self.N)
            cc.push(np.array([confs[side]]))
            q_new = S.adaptive_quat_smooth(qq.arr(), cc.arr()[:, 0], fps, prm.get("hands.sharp_hz"),
                                           prm.get("hands.soft_hz"))[-1]
            quats[side] = self._confirm_turn(side, q_new)
        return quats, shapes, confs

    def _confirm_turn(self, side, q_new):
        """Zero lag leaves the wrist no smoothing to speak of at 10 fps (a 5 Hz Gaussian
        is a third of a frame wide, and half of it is padding at the newest frame), so a
        flipped tracker reading spins the avatar's wrist in one frame and back in the next.
        Modes (solve.CONFIRM_TURNS), measured on the 30 clips (finger error / wrist pops;
        before this card 0.18 / 1.05):
          half  (default) a step faster than 900 deg/s goes half way: 0.13 / 0.61
          off   follow the tracker: 0.09 / 1.36 (closest to the picture, jumpiest)
          hold  hold a frame, then jump if the reading didn't come back: 0.14 / 2.14
                (the catch-up is itself a pop)"""
        from .filters import make_continuous, quat_angle, slerp
        if S.CONFIRM_TURNS == "off":
            return q_new
        prev = self.__dict__.get(f"h{side}_qout")
        pend = self.__dict__.get(f"h{side}_qpend")
        out = q_new
        if prev is not None:
            q_new = make_continuous(np.stack([prev, q_new]))[1]
            step = float(np.degrees(quat_angle(prev[None], q_new[None])[0]))
            if S.CONFIRM_TURNS == "half":
                if step * self.fps > 900:
                    out = slerp(prev[None], q_new[None], np.array([0.5]))[0]
            elif pend is not None and step * self.fps > 450:
                out, pend = q_new, None                           # it didn't come back: a real turn
            elif step * self.fps > 900:
                out, pend = prev, q_new                           # hold one frame
            else:
                pend = None
        self.__dict__[f"h{side}_qout"] = out
        self.__dict__[f"h{side}_qpend"] = pend
        return out

    # ------------------------------------------------------------------ head, face, contacts
    def _rest(self, body, tw, conf):
        from .audio import visemes_for_take
        from .track import ARKIT
        fps = self.fps
        def hist(n):
            n = min(n, len(self.rings["body"]))
            trk = {k[4:]: self.rings[k].arr(n) for k in self.rings if k.startswith("lev_")}
            trk.update(size=np.asarray(self.size), fps=np.float64(fps), video="", arkit=np.array(ARKIT))
            return n, trk, self.rings["body"].arr(n), self.rings["tw"].arr(n)
        lev = {k[4:]: self.rings[k].last() for k in self.rings if k.startswith("lev_")}
        hq, hs, hc = self._hands(body, tw, lev)
        n, trk, B, TW = hist(self.NT)
        head_q, head_conf = S.solve_head(trk, B, fps, _quiet)
        face, gaze, face_conf = S.solve_face(trk, fps, log=_quiet, causal=True)
        r, airborne, contacts, leg_conf, vert = self._root(body, conf, lev)
        vis, _info = visemes_for_take("", face, fps, n, log=_quiet)
        contact_w = S.solve_contacts(trk, B, fps, _quiet)
        lengths = self.lengths
        leg_len = lengths[(S.L_HIP, S.L_KNEE)] + lengths[(S.L_KNEE, S.L_ANK)]
        self._static_out = {"face_names": np.array(ARKIT), "viseme_names": np.array(S.VISEMES),
                            "contact_names": np.array(S.CONTACT_ANCHORS),
                            "camera_pitch_deg": float(np.degrees(self.pitch)), "human_leg_len": leg_len}
        f32 = lambda a: np.asarray(a, np.float32)
        return {"joints": f32(body), "joint_conf": f32(tw), "hand_quat": f32(hq),
                "hand_shape": f32(hs), "hand_conf": f32(hc), "head_quat": f32(head_q[-1]),
                "head_conf": f32(head_conf[-1]), "face": f32(face[-1]), "face_conf": f32(face_conf[-1]),
                "gaze": f32(gaze[-1]), "visemes": f32(vis[-1]), "root": f32(r), "airborne": f32(airborne),
                "contacts": f32(contacts), "leg_conf": f32(leg_conf), "vert": f32(vert),
                "contact_w": f32(contact_w[-1])}

    def take_static(self):
        return self._static_out
