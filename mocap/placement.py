"""Where the person is: camera-space hip translation from the student's own 3D + 2D, then the world root, floor
and foot contacts for the take. Causal, per frame, numpy only (runs in .venv); replaces the incremental solver's
root and contacts on the lean live path (mocap.live --body student --lean) and is AR1's root solve.

  pl = Placement(W, H, fps)                   # focal 0.8*max(W, H) like the solver, or pass f= / K= (calibrated)
  out = pl.step(rel, uv)                      # rel (33, 3) hip-relative camera axes (m), uv (33, 2) image px

Camera space: the student's 3D is metric and hip-relative in camera axes (x right, y down, z away) and its 2D is
in image pixels, so the hip translation t solves  min  sum_j w_j |pi(K, rel_j + t) - uv_j|^2 : linear least
squares for the start (each point gives two equations linear in t), then Gauss-Newton. Depth comes from the
student's metric limb lengths against their pixel size.

World: camera pitch from the student's own legs (ankle -> hip while straight, like solve.level_camera), re-estimated
once a second; then the take's axes (x right, y depth, z up), relative to the first frame, One-Euro filtered per axis.
Floor: a running low percentile of the feet's world height. Contacts: foot speed + height above the floor, the
incremental solver's formulas on the student's points.
"""
from __future__ import annotations

import collections
import math

import numpy as np

L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32
# weights for the translation solve: torso and legs carry depth; hands and face points are noisier in 2D
W_POINTS = np.ones(33)
W_POINTS[[L_SH, R_SH, L_HIP, R_HIP]] = 3.0
W_POINTS[[L_KNEE, R_KNEE, L_ANK, R_ANK]] = 2.0
W_POINTS[17:23] = 0.3                                   # knuckle points
W_POINTS[:11] = 0.5                                     # face points


def solve_translation(rel, uv, f, c, w=None, iters=3):
    """rel (n, 3) camera axes, metres, relative to the hips; uv (n, 2) px; f focal (px); c principal point.
    -> t (3,): the hips' position in camera space, so that rel + t projects onto uv."""
    w = np.ones(len(rel)) if w is None else np.asarray(w, np.float64)
    X, Y, Z = rel[:, 0], rel[:, 1], rel[:, 2]
    du, dv = uv[:, 0] - c[0], uv[:, 1] - c[1]
    # (u - cx)(Z + tz) = f (X + tx)  ->  f tx - du tz = du Z - f X ; same for y
    n = len(rel)
    A = np.zeros((2 * n, 3))
    b = np.zeros(2 * n)
    A[:n, 0], A[:n, 2], b[:n] = f, -du, du * Z - f * X
    A[n:, 1], A[n:, 2], b[n:] = f, -dv, dv * Z - f * Y
    sw = np.sqrt(np.r_[w, w])
    t = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
    for _ in range(iters):                              # Gauss-Newton on the true reprojection error
        P = rel + t
        z = np.maximum(P[:, 2], 0.05)
        pu, pv = f * P[:, 0] / z + c[0], f * P[:, 1] / z + c[1]
        r = np.r_[pu - uv[:, 0], pv - uv[:, 1]] * sw
        J = np.zeros((2 * n, 3))
        J[:n, 0], J[:n, 2] = f / z, -f * P[:, 0] / z ** 2
        J[n:, 1], J[n:, 2] = f / z, -f * P[:, 1] / z ** 2
        J *= sw[:, None]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        t = t + step
        if np.abs(step).max() < 1e-4:
            break
    if t[2] < 0.3:                                      # behind / inside the camera: keep it sane
        t[2] = 0.3
    return t


class OneEuro:
    def __init__(self, fps, min_cut=1.0, beta=0.5, d_cut=1.0):
        self.fps, self.min_cut, self.beta, self.d_cut = fps, min_cut, beta, d_cut
        self.x = self.dx = None

    @staticmethod
    def _a(cut, fps):
        return 1.0 / (1.0 + fps / (2 * math.pi * cut))

    def __call__(self, x):
        x = np.asarray(x, np.float64)
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        dx = (x - self.x) * self.fps
        self.dx = self.dx + self._a(self.d_cut, self.fps) * (dx - self.dx)
        cut = self.min_cut + self.beta * np.abs(self.dx)
        self.x = self.x + self._a(cut, self.fps) * (x - self.x)
        return self.x


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mp_to_blender(a):
    return np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)


class Placement:
    """Per-frame root, floor and contacts from the student. See the module docstring."""

    def __init__(self, W, H, fps, f=None, K=None, pitch_every_s=1.0, history_s=3.0):
        self.W, self.H, self.fps = W, H, float(fps)
        if K is not None:
            self.f, self.c = float(K[0][0]), (float(K[0][2]), float(K[1][2]))
        else:
            self.f, self.c = float(f or 0.8 * max(W, H)), (W / 2.0, H / 2.0)
        n = max(8, int(round(history_s * fps)))
        self.legs = collections.deque(maxlen=n)          # (hip - ankle, straight?) in camera axes
        self.spine = collections.deque(maxlen=n)
        self.feet_z = collections.deque(maxlen=int(round(1.5 * fps)) * 2)
        self.hip_z = collections.deque(maxlen=int(round(1.5 * fps)) * 2)
        self.prev_feet = None
        self.pitch, self.pitch_target, self.R = 0.0, None, np.eye(3)
        self.every = max(1, int(round(pitch_every_s * fps)))
        self.k = 0
        self.origin = None
        self.f_xy = OneEuro(fps, min_cut=1.5, beta=0.8)
        self.f_depth = OneEuro(fps, min_cut=0.6, beta=0.3)
        self.f_z = OneEuro(fps, min_cut=1.5, beta=0.8)
        self.contact_lp = np.zeros(2)

    def _update_pitch(self):
        legs = [v for v, ok in self.legs if ok]
        if len(legs) > 10:
            v, k = np.array(legs), 1.0
        elif len(self.spine) > 10:
            v, k = np.array(self.spine), 0.5
        else:
            return
        pitch = float(np.median(np.arctan2(v[:, 2], -v[:, 1]))) * k
        self.pitch_target = float(np.clip(pitch, np.radians(-20), np.radians(20)))

    def _ease_pitch(self):
        """The first estimate is taken as is; later changes are eased in at <= 2 deg/s, because a pitch change
        rotates the whole world and would make the root jump."""
        if self.pitch_target is None:
            return
        if self.k <= self.every + 1:
            self.pitch = self.pitch_target
        else:
            step = math.radians(2.0) / self.fps
            self.pitch += float(np.clip(self.pitch_target - self.pitch, -step, step))
        c, s_ = math.cos(-self.pitch), math.sin(-self.pitch)
        self.R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])

    def step(self, rel, uv, valid=True):
        """rel (>=33, 3), uv (>=33, 2) for one frame -> dict(root, contacts, airborne, vert, leg_conf, cam_t, pitch_deg)."""
        rel = np.asarray(rel, np.float64)[:33]
        uv = np.asarray(uv, np.float64)[:33]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] <= self.W) & (uv[:, 1] >= 0) & (uv[:, 1] <= self.H)
        t = solve_translation(rel, uv, self.f, self.c, W_POINTS * np.where(inside, 1.0, 0.2))
        # camera pitch, from the legs when straight (else half the spine lean)
        hip, ank, knee = (rel[L_HIP] + rel[R_HIP]) / 2, (rel[L_ANK] + rel[R_ANK]) / 2, (rel[L_KNEE] + rel[R_KNEE]) / 2
        u1, u2 = hip - knee, knee - ank
        straight = float(u1 @ u2 / max(np.linalg.norm(u1) * np.linalg.norm(u2), 1e-9)) > 0.97
        legs_in = inside[[L_HIP, R_HIP, L_ANK, R_ANK]].all()
        self.legs.append((hip - ank, straight and legs_in))
        self.spine.append((rel[L_SH] + rel[R_SH]) / 2 - hip)
        R_old = self.R
        if self.k % self.every == 0:
            self._update_pitch()
        self._ease_pitch()
        self.k += 1
        if self.origin is not None and R_old is not self.R:
            # a new pitch rotates the world: move the origin with it, so the root stays continuous
            self.origin = self.origin + mp_to_blender(self.R @ t) - mp_to_blender(R_old @ t)
        # world (take axes: x right, y depth, z up), hips and feet
        Pw = mp_to_blender(self.R @ t)
        feet_ids = [L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE]
        Fw = mp_to_blender(np.einsum("ij,nj->ni", self.R, rel[feet_ids] + t))
        if self.origin is None:
            self.origin = Pw.copy()
        d = Pw - self.origin
        xy = self.f_xy(np.array([d[0]]))
        dep = self.f_depth(np.array([d[1]]))
        zz = self.f_z(np.array([d[2]]))
        root = np.array([xy[0], dep[0], zz[0]])
        # floor: a low percentile of the lowest foot point over the last ~3 s
        low = float(Fw[:, 2].min())
        self.feet_z.append(low)
        self.hip_z.append(Pw[2])
        floor = float(np.percentile(np.array(self.feet_z), 15))
        leg_conf = float(inside[[L_ANK, R_ANK, L_TOE, R_TOE]].mean())
        airborne = float(max(0.0, low - floor - 0.04) * smoothstep(0.5, 0.8, leg_conf))
        vert = float(Pw[2] - np.median(np.array(self.hip_z)))
        # contacts: slow and low feet (the solver's thresholds: speed 0.45 -> 0.2 m/s, height 7 -> 3 cm)
        contacts = np.zeros(2)
        for side, ids in enumerate(([0, 2, 4], [1, 3, 5])):
            pos = Fw[ids[0], :2]
            if self.prev_feet is None:
                vel = 0.0
            else:
                vel = float(np.linalg.norm(pos - self.prev_feet[side])) * self.fps
            fz = Fw[ids, 2].min()
            c = float(smoothstep(0.45, 0.2, vel) * smoothstep(0.07, 0.03, fz - floor) * (airborne < 0.03))
            c *= float(smoothstep(0.5, 0.8, leg_conf))
            a = 1.0 / (1.0 + self.fps / (2 * math.pi * 6.0))
            self.contact_lp[side] += a * (c - self.contact_lp[side])
            contacts[side] = float(np.clip(self.contact_lp[side], 0, 1))
        self.prev_feet = [Fw[0, :2], Fw[1, :2]]
        return {"root": root.astype(np.float32), "contacts": contacts.astype(np.float32), "airborne": np.float32(airborne),
                "vert": np.float32(vert), "leg_conf": np.float32(leg_conf), "cam_t": t.astype(np.float32),
                "pitch_deg": float(np.degrees(self.pitch))}
