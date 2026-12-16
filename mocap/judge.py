"""The overnight judge: how good does a solve LOOK, without drifting from the performance?

Appeal is measured on the avatar as Blender evaluates it (after retargeting, IK, foot
lock and contacts), because that's what a viewer sees:
  pops        sudden changes of a bone's angular velocity (snaps, flips)
  roll_pops   the same for a bone's roll about its own axis (a forearm spinning in place)
  jitter      high-frequency shake of head, hands and feet
  foot_slide  feet moving sideways while planted on the floor
  floor       feet sinking through the floor
  hand_head   hands sinking into the head (touching it is fine; the contact IK aims for that)
  levitate    both feet off the floor while the legs are out of view and the take shows no
              jump (floating while talking); real jumps (the solver's airborne or a clear
              camera-seen rise) are excused. With the legs in view the feet follow them.

Guardrail against the opposite mistake: jump_height (the hips' biggest rises) may not
shrink much below the hand-tuned solver's, so the search can't remove floating by
flattening real jumps.

Fidelity is the guardrail, not the goal: the solved skeleton projected onto the image
compared with the raw 2D tracking (limb directions), and the solved face against the raw
face tracking. Smoothing everything into mush would make appeal perfect, so a candidate
may only lose a little fidelity relative to the hand-tuned solver before it is punished
hard. Within that tolerance, appeal decides.

Every metric is divided by the hand-tuned baseline's value for the same clip and the sum
is rescaled so the baseline scores exactly 1.0 on every clip; each clip counts equally.
"""
from __future__ import annotations

import numpy as np

from .solve import SEGMENTS

WEIGHTS = {"pops": 1.0, "roll_pops": 1.0, "jitter": 0.5, "foot_slide": 1.0, "floor": 0.3, "hand_head": 0.5, "levitate": 1.0}
# Absolute floors for normalisation: a baseline that is already near-perfect on a metric
# shouldn't make tiny absolute changes look huge.
FLOORS = {"pops": 1.0, "roll_pops": 1.0, "jitter": 0.02, "foot_slide": 0.02, "floor": 0.002, "hand_head": 0.002, "levitate": 0.002,
          "fid_body": 2.0, "fid_face": 0.01, "fid_hand": 0.01, "fid_motion": 0.05, "jump_height": 0.04}
FID_TOL = {"fid_body": 0.08, "fid_face": 0.15, "fid_hand": 0.15,    # allowed relative fidelity loss
           "fid_motion": 0.05,   # for motion: relative drop in the share of tracked motion kept
           "jump_height": 0.10}  # jumps may lose at most 10% of their height   # for motion: relative drop in the share of tracked motion kept
FID_PENALTY = 20.0                                 # per unit of loss beyond the tolerance

EXTREMITIES = ["head", "hand_l", "hand_r", "foot_l", "foot_r"]
LIMB_BONES = ["upper_arm_l", "forearm_l", "hand_l", "upper_arm_r", "forearm_r", "hand_r",
              "thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r", "head", "chest"]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _roll_rate(d, x):
    """Signed roll per frame (deg) of axes x about bone directions d, both (n, b, 3):
    last frame's x is carried along the shortest turn from d[t-1] to d[t] first, so a
    change of direction alone counts as no roll."""
    a0, a1 = d[:-1], d[1:]
    c = np.cross(a0, a1)
    s = np.linalg.norm(c, axis=-1, keepdims=True)
    cs = (a0 * a1).sum(-1, keepdims=True)
    k = c / np.maximum(s, 1e-12)
    r0 = x[:-1] - (x[:-1] * a0).sum(-1, keepdims=True) * a0
    r0 = r0 * cs + np.cross(k, r0) * s + k * (k * r0).sum(-1, keepdims=True) * (1 - cs)   # Rodrigues
    r1 = x[1:] - (x[1:] * a1).sum(-1, keepdims=True) * a1
    r0, r1 = _unit(r0), _unit(r1)
    return np.degrees(np.arctan2((np.cross(r0, r1) * a1).sum(-1), (r0 * r1).sum(-1)))


def appeal_metrics(motion, fps, take=None):
    names = list(motion["names"])
    H, T = motion["heads"].astype(np.float64), motion["tails"].astype(np.float64)
    k30 = 30.0 / fps                     # express per-frame quantities at 30 fps
    m = {}
    per_frame = np.zeros(len(H))

    # pops: change in angular velocity of bone directions, deg/frame^2 above a threshold
    idx = [names.index(b) for b in LIMB_BONES if b in names]
    d = _unit(T[:, idx] - H[:, idx])
    ang = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))) / k30   # (n-1, b)
    acc = np.abs(np.diff(ang, axis=0))                                              # (n-2, b)
    pop = np.maximum(acc - 6.0, 0)        # real motion rarely changes speed >6 deg/frame^2
    m["pops"] = float(pop.sum(1).mean()) * fps / 30
    per_frame[1:-1] += pop.sum(1)
    # roll_pops: the same on each bone's roll about its own axis, which directions can't
    # see (a forearm spinning in place). Motions exported before xaxes existed skip it.
    if "xaxes" in motion:
        rate = _roll_rate(d, motion["xaxes"][:, idx].astype(np.float64)) / k30            # (n-1, b)
        rpop = np.maximum(np.abs(np.diff(rate, axis=0)) - 6.0, 0)
        m["roll_pops"] = float(rpop.sum(1).mean()) * fps / 30
        per_frame[1:-1] += rpop.sum(1)

    # jitter: second difference of extremity positions, m/s^2-ish at 30 fps
    ex = [names.index(b) for b in EXTREMITIES if b in names]
    acc_p = np.linalg.norm(np.diff(T[:, ex], 2, axis=0), axis=-1) / (k30 ** 2)
    hf = acc_p - np.minimum(acc_p, np.median(acc_p, axis=0))     # only the spiky part
    m["jitter"] = float(hf.mean()) * 30

    # feet: floor contact, sliding, sinking
    feet = [names.index(b) for b in ("toe_l", "toe_r", "foot_l", "foot_r") if b in names]
    if feet:
        P = np.concatenate([H[:, feet], T[:, feet]], 1)            # heads and tails
        z = P[..., 2]
        floor = np.percentile(z.min(1), 2)
        planted = z < floor + 0.02
        vxy = np.linalg.norm(np.diff(P[..., :2], axis=0), axis=-1) * fps     # m/s
        slide = vxy * (planted[1:] & planted[:-1])
        m["foot_slide"] = float(slide.sum() / max(1, (planted[1:] & planted[:-1]).sum()))
        m["floor"] = float(np.maximum(floor - 0.01 - z, 0).max(1).mean())
        per_frame[1:] += 20 * slide.max(1)
        # levitation: the LOWEST foot point above the floor means both feet are up
        lev = np.maximum(z.min(1) - floor - 0.015, 0)
        lev = lev * ~jump_frames(take, len(z)) * (1 - legs_seen(take, len(z)))
        m["levitate"] = float(lev.mean())
        per_frame += 200 * lev
    else:
        m["foot_slide"] = m["floor"] = m["levitate"] = 0.0

    # hands inside the head sphere
    hr = float(motion["head_radius"])
    hc = motion["head_center"].astype(np.float64)
    depth = np.zeros(len(H))
    for hb in ("hand_l", "hand_r"):
        if hb in names:
            j = names.index(hb)
            for P in (H[:, j], T[:, j]):
                dist = np.linalg.norm(P - hc, axis=1)
                depth = np.maximum(depth, np.maximum(0.8 * hr - dist, 0))
    m["hand_head"] = float(depth.mean())
    # jump height: mean of the hips' largest rises above their rolling level (top 2% of
    # frames). Not a cost by itself; a guardrail compared with the baseline.
    if "hips" in names:
        hz = H[:, names.index("hips"), 2]
        w = max(1, int(1.5 * fps))
        base = np.array([np.median(hz[max(0, i - w):i + w]) for i in range(len(hz))])
        rise = np.sort(hz - base)[::-1]
        m["jump_height"] = float(rise[:max(1, len(rise) // 50)].mean())
    per_frame += 200 * depth
    return m, per_frame


def legs_seen(take, n):
    if take is None:
        return np.zeros(n)
    lc = np.asarray(take["leg_conf"], float)[:n]
    t = np.clip((lc - 0.6) / 0.25, 0, 1)
    return np.r_[t * t * (3 - 2 * t), np.zeros(max(0, n - len(lc)))]


def jump_frames(take, n, pad=6):
    """Frames where the take itself shows a jump, plus take-off/landing margins."""
    if take is None:
        return np.zeros(n, bool)
    j = np.asarray(take["airborne"], float)[:n] > 0.03
    if "vert" in take:
        j |= np.asarray(take["vert"], float)[:n] > 0.04
    if j.any():
        j = np.convolve(j.astype(float), np.ones(2 * pad + 1), "same") > 0
    return np.r_[j, np.zeros(max(0, n - len(j)), bool)]


def fidelity_metrics(take, track):
    j = take["joints"].astype(np.float64)
    px = track["pose_px"].astype(np.float64)
    errs = []
    for p, c, _k in SEGMENTS:
        d2 = px[:, c, :2] - px[:, p, :2]
        ok = (px[:, p, 3] > 0.8) & (px[:, c, 3] > 0.8) & (np.linalg.norm(d2, axis=1) > 15)
        d3 = j[:, c] - j[:, p]
        a2 = np.arctan2(d2[:, 1], d2[:, 0])
        a3 = np.arctan2(-d3[:, 2], d3[:, 0])       # image x = +x, image y(down) = -z
        e = np.degrees(np.abs(np.angle(np.exp(1j * (a2 - a3)))))
        errs.append(e[ok])
    e = np.concatenate(errs) if errs else np.zeros(1)
    m = {"fid_body": float(np.mean(e)) if len(e) else 0.0}
    # Motion kept: how much of the tracked limbs' angular movement survives the solve.
    # Average direction error is blind to softening (a smoothed arm still points the
    # right way on average), so this is what stops the tuner from smoothing the dance
    # into something floaty. Raw angles are lightly smoothed first so tracker jitter
    # doesn't count as motion.
    from .filters import gauss_smooth
    fps = float(take["fps"])
    kept, total = 0.0, 0.0
    for p, c, _k in SEGMENTS:
        d2 = px[:, c, :2] - px[:, p, :2]
        ok = (px[:, p, 3] > 0.8) & (px[:, c, 3] > 0.8) & (np.linalg.norm(d2, axis=1) > 15)
        if ok.sum() < 10:
            continue
        a2 = gauss_smooth(np.unwrap(np.arctan2(d2[:, 1], d2[:, 0])), 8.0, fps)
        d3 = j[:, c] - j[:, p]
        a3 = np.unwrap(np.arctan2(-d3[:, 2], d3[:, 0]))
        both = ok[1:] & ok[:-1]
        total += np.abs(np.diff(a2))[both].sum()
        kept += np.minimum(np.abs(np.diff(a3)), np.abs(np.diff(a2)))[both].sum()
    if total > 0:
        m["fid_motion"] = float(1 - kept / total)       # fraction of motion lost
    face_raw = track["face_bs"].astype(np.float64)
    seen = ~np.isnan(face_raw).any(1)
    if seen.sum() > 10:
        # take face channels are ARKit-ordered like the tracker's
        f = take["face"].astype(np.float64)[:, :face_raw.shape[1]]
        m["fid_face"] = float(np.abs(f[seen] - face_raw[seen]).mean())
    # hands: finger curl, as fingertip-to-wrist distances relative to palm size, which
    # doesn't depend on how the hand is rotated or which frame the shapes are stored in
    raw = track["hand_world"].astype(np.float64)
    shp = take["hand_shape"].astype(np.float64)
    ok = ~np.isnan(raw).any((2, 3))
    if ok.sum() > 10:
        def curl(h):
            palm = np.linalg.norm(h[..., 9, :] - h[..., 0, :], axis=-1, keepdims=True)
            return np.linalg.norm(h[..., [4, 8, 12, 16, 20], :] - h[..., :1, :], axis=-1) / np.maximum(palm, 1e-6)
        m["fid_hand"] = float(np.abs(curl(shp)[ok] - curl(raw)[ok]).mean())
    return m


def clip_metrics(take, track, motion):
    fps = float(take["fps"])
    a, per_frame = appeal_metrics(motion, fps, take)
    return {**a, **fidelity_metrics(take, track)}, per_frame


def relative_cost(metrics, base):
    """Cost scaled so the hand-tuned baseline scores exactly 1.0 on every clip (0.9 =
    10% better). Lower is better."""
    c, terms = clip_cost(metrics, base)
    b, _ = clip_cost(base, base)
    return c / b, {k: v / b for k, v in terms.items()}


def clip_cost(metrics, base):
    """Weighted sum of metric ratios vs. the baseline, plus fidelity penalties."""
    terms = {}
    for k, w in WEIGHTS.items():
        if k == "roll_pops" and not (k in metrics and k in base):
            continue                    # motions exported before bone roll was recorded
        terms[k] = w * metrics[k] / max(base[k], FLOORS[k])
    for k, tol in FID_TOL.items():
        if k in metrics and k in base:
            if k == "fid_motion":       # stored as fraction lost; compare fractions kept
                kept, kept0 = 1 - metrics[k], max(1 - base[k], FLOORS[k])
                loss = (kept0 - kept) / kept0
            elif k == "jump_height":    # bigger is fine; only shrinking is a loss
                loss = (base[k] - metrics[k]) / max(base[k], FLOORS[k])
            else:
                loss = metrics[k] / max(base[k], FLOORS[k]) - 1
            terms[k] = FID_PENALTY * max(0.0, loss - tol)
    return float(sum(terms.values())), terms
