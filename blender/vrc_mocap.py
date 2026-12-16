bl_info = {
    "name": "VRC Mocap (video -> avatar)",
    "author": "mocap_blender",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > Mocap",
    "description": "Apply video motion-capture takes to VRChat-style avatars: body, hands, face, "
                   "blinks, gaze, lip sync and world motion.",
    "category": "Animation",
}

"""
Stage 3 - RETARGET (runs inside Blender).

Input:  a take (.take.npz from `mocap solve`) + an avatar profile (.json).
Output: one Action on the armature (bone rotations + hip translation) and one on
        the face mesh's shape keys.

The retargeting idea in one paragraph
-------------------------------------
Copying joint *positions* from a human onto a chibi would tear it apart: the
proportions are completely different. So we copy *directions and orientations*
instead. For each avatar bone we ask "which way should this bone point in the
world?" (e.g. upper arm: from the human's shoulder toward the human's elbow), then
rotate the avatar's bone from its rest direction to that direction. A rotation
looks the same on a 1.7 m human and a 1.1 m chibi; a position does not.

Every bone gets a world-space "delta" rotation Q (how far it has turned away from
its rest orientation). The local pose Blender stores is then
        local = R_rest^-1 * (Q_parent^-1 * Q_bone) * R_rest
which is just the delta measured relative to the parent and expressed in the
bone's own axes. This works for *any* bone roll convention, which is the reason
the system copes with arbitrary VRChat rigs.

Run from the command line:
  blender -b avatar.blend --python vrc_mocap.py -- apply --take x.take.npz
          --profile p.json --save out.blend [--preview out.mp4]
  blender -b avatar.blend --python vrc_mocap.py -- profile --out p.json
"""

import json
import math
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

# ============================================================================ helpers
FWD = Vector((0, -1, 0))   # Blender "front" (avatars face -Y)
UP = Vector((0, 0, 1))


def frame_from_axes(y, x_hint):
    y = y.normalized()
    x = (x_hint - x_hint.dot(y) * y)
    if x.length < 1e-8:
        x = y.orthogonal()
    x.normalize()
    z = x.cross(y)
    return Matrix((x, y, z)).transposed().to_quaternion()


def swing(q_from_dir, to_dir):
    """Smallest rotation turning direction a into b (as a Quaternion)."""
    return q_from_dir.rotation_difference(to_dir)


def signed_angle(a, b, axis):
    a = a - a.dot(axis) * axis
    b = b - b.dot(axis) * axis
    if a.length < 1e-8 or b.length < 1e-8:
        return 0.0
    return math.atan2(axis.dot(a.cross(b)), a.dot(b))


def smoothstep_np(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def smoothstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def lowpass(x, cutoff, fps):
    """Zero-phase moving average (dependency-free stand-in for filtfilt)."""
    k = max(1, int(round(fps / cutoff / 2)))
    if k <= 1 or len(x) < 3:
        return np.asarray(x, float)
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    pad = np.pad(np.asarray(x, float), [(k, k)] + [(0, 0)] * (np.ndim(x) - 1), mode="edge")
    if np.ndim(x) == 1:
        return np.convolve(pad, ker, "valid")
    return np.stack([np.convolve(pad[:, j], ker, "valid") for j in range(pad.shape[1])], 1)


def gauss_np(x, cutoff, fps):
    """Zero-phase Gaussian smoothing along axis 0 (Blender ships without SciPy)."""
    x = np.asarray(x, float)
    sigma = fps / (2 * math.pi * cutoff) * 1.18
    if sigma < 0.3 or len(x) < 3:
        return x
    r = int(math.ceil(3 * sigma))
    t = np.arange(-r, r + 1)
    ker = np.exp(-0.5 * (t / sigma) ** 2)
    ker /= ker.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    flat = pad.reshape(len(pad), -1)
    out = np.stack([np.convolve(flat[:, j], ker, "valid") for j in range(flat.shape[1])], 1)
    return out.reshape(x.shape)


def _frames(n30, fps):
    """n30 frames at 30 fps as a frame count at `fps`: windows keep their duration."""
    return max(1, int(round(n30 * fps / 30.0)))


def hampel_np(x, hw=2, k=3.0):
    x = np.array(x, float, copy=True)
    if len(x) < 2 * hw + 1:
        return x
    pad = np.concatenate([np.repeat(x[:1], hw, 0), x, np.repeat(x[-1:], hw, 0)])
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * hw + 1, axis=0)
    med = np.median(win, axis=-1)
    mad = 1.4826 * np.median(np.abs(win - med[..., None]), axis=-1)
    bad = np.abs(x - med) > k * np.maximum(mad, 1e-6)
    x[bad] = med[bad]
    return x


LIMIT_HITS = {}


def stable_pole(cur_bend, axis_dir, preferred, k=0.04):
    """Direction the middle joint (elbow/knee) should bend toward. The measured bend
    vanishes when the limb is nearly straight, and its direction then flips at
    random, swinging the elbow around. Adding a small anatomical preference keeps it
    well defined: the measurement wins whenever the limb is visibly bent."""
    p = cur_bend - cur_bend.dot(axis_dir) * axis_dir
    pref = preferred - preferred.dot(axis_dir) * axis_dir
    if pref.length > 1e-9:
        pref = pref.normalized() * k
    p = p + pref
    if p.length < 1e-9:
        p = axis_dir.orthogonal()
    return p.normalized()


def limit_twist(q_parent, q, axis_rest, max_angle):
    """Soft-limit how far a bone rolls about its own axis relative to its parent.
    Swing-twist decomposition: rel = swing * twist, where twist is the part about
    the bone's rest axis. Real upper arms roll about +-90 deg, thighs about +-45."""
    rel = q_parent.inverted() @ q
    if rel.w < 0:
        rel = Quaternion((-rel.w, -rel.x, -rel.y, -rel.z))
    proj = Vector((rel.x, rel.y, rel.z)).dot(axis_rest)
    tw = Quaternion((rel.w, *(axis_rest * proj)))
    if tw.magnitude < 1e-9:
        return q
    tw.normalize()
    sw = rel @ tw.inverted()
    tw = limit_rotation(tw, max_angle, "twist")
    return q_parent @ sw @ tw


def limit_rotation(q, max_angle, tag=None):
    """Scale a rotation down so it never exceeds max_angle (radians).
    q and -q are the same rotation; take the short way round first, otherwise a
    277-degree reading of an 83-degree turn gets 'clamped' into a half-turn flip."""
    if q.w < 0:
        q = Quaternion((-q.w, -q.x, -q.y, -q.z))
    ang = q.angle
    knee = 0.6 * max_angle          # below this, untouched
    if ang <= knee or ang < 1e-6:
        return q
    if tag and ang > max_angle:
        LIMIT_HITS[tag] = LIMIT_HITS.get(tag, 0) + 1
    # soft limit: compress smoothly toward max_angle instead of stopping dead, so a
    # joint approaching its limit decelerates rather than jerking at the boundary
    room = max_angle - knee
    soft = knee + room * math.tanh((ang - knee) / room)
    return Quaternion(q.axis, soft)


def q_of(a):
    return Quaternion((float(a[0]), float(a[1]), float(a[2]), float(a[3])))


def V(a):
    return Vector((float(a[0]), float(a[1]), float(a[2])))


# MediaPipe pose landmark indices
J = dict(nose=0, l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16, l_hip=23, r_hip=24,
         l_knee=25, r_knee=26, l_ank=27, r_ank=28, l_heel=29, r_heel=30, l_toe=31, r_toe=32)

# Finger landmark chains in MediaPipe hand order (wrist = 0)
FINGER_LM = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
             "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20]}

# ============================================================================ profile
CANON_BODY = ["hips", "spine", "chest", "upper_chest", "neck", "head", "jaw", "eye_l", "eye_r",
              "shoulder_l", "upper_arm_l", "forearm_l", "hand_l", "shoulder_r", "upper_arm_r",
              "forearm_r", "hand_r", "thigh_l", "shin_l", "foot_l", "toe_l", "thigh_r", "shin_r",
              "foot_r", "toe_r"]


def default_profile():
    return {
        "name": "unnamed",
        "armature": None,
        "face_mesh": None,
        "bones": {},             # canonical -> bone name ; fingers: "index_l": [b1, b2, b3]
        "fingers": {},
        "shape_keys": {},        # shape key name -> expression over ARKit / viseme names
        "lipsync": {"mode": "visemes", "gain": 1.0},
        "gaze": {"mode": "bones", "yaw_deg": 12, "pitch_deg": 8, "shape_gain": 1.0},
        "smoothing": {"body_hz": 6.0, "fingers_hz": 4.0, "eyes_hz": 8.0, "root_hz": 4.0},
        "exaggerate": {"motion": 0.0, "vertical": 1.0},
        "limits": {"wrist_deg": 85, "finger_deg": 100, "thumb_deg": 75, "forearm_twist_deg": 90,
                   "head_swing_deg": 65, "head_twist_deg": 85},
        "blink_gain": 1.0,
        "neck_share": 0.45,
        "shoulder_share": 0.2,
        "forearm_twist_share": 0.5,
        "spine_bend_scale": 1.0,
        "root_motion": True,
        "foot_lock": True,
        "attach": [],            # [{"collection": "Ears", "bone": "head"}] accessory armatures
        "notes": "",
    }


def load_profile(path):
    p = default_profile()
    with open(path) as f:
        user = json.load(f)
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(p.get(k), dict) and k not in ("bones", "fingers", "shape_keys"):
            p[k].update(v)
        else:
            p[k] = v
    return p


# ----------------------------------------------------------- safe expression evaluator
import ast as _ast

_ALLOWED = (_ast.Expression, _ast.BinOp, _ast.UnaryOp, _ast.Add, _ast.Sub, _ast.Mult, _ast.Div,
            _ast.USub, _ast.Constant, _ast.Name, _ast.Load, _ast.Call, _ast.Pow)
_FUNCS = {"max": np.maximum, "min": np.minimum, "clamp": lambda x: np.clip(x, 0, 1),
          "smooth": lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)}


def eval_expr(expr, env):
    """Shape-key formulas in profiles, e.g. "max(mouthSmileLeft, mouthSmileRight) * 0.8".
    Only arithmetic, names and a few functions are allowed (no arbitrary code)."""
    tree = _ast.parse(str(expr), mode="eval")
    for node in _ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"not allowed in shape expression: {expr!r}")
        if isinstance(node, _ast.Call) and not (isinstance(node.func, _ast.Name) and node.func.id in _FUNCS):
            raise ValueError(f"unknown function in {expr!r}")
    return eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}, **_FUNCS}, env)


# ============================================================================ auto profile
ARKIT = ["browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
         "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
         "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
         "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
         "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
         "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
         "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
         "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
         "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
         "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight"]
VISEMES = ["sil", "pp", "ff", "th", "dd", "kk", "ch", "ss", "nn", "rr", "aa", "e", "ih", "oh", "ou"]
# ARKit shapes that would double up with the visemes (both open the jaw).
LIP_ARKIT = {"jawOpen", "mouthClose"}


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _side(name):
    n = name.lower()
    if re.search(r"(^|[^a-z])(l|left)([^a-z]|$)|left|\.l$|_l$|^l_|_l_", n):
        return "l"
    if re.search(r"(^|[^a-z])(r|right)([^a-z]|$)|right|\.r$|_r$|^r_|_r_", n):
        return "r"
    return None


def find_armature():
    """The humanoid armature: the one with the most bones that deforms a skinned mesh."""
    best, score = None, -1
    for o in bpy.data.objects:
        if o.type != "ARMATURE":
            continue
        users = sum(1 for m in bpy.data.objects if m.type == "MESH" and any(
            md.type == "ARMATURE" and md.object == o for md in m.modifiers))
        s = len(o.data.bones) * (1 + users)
        if s > score:
            best, score = o, s
    return best


def auto_profile(arm=None):
    """Structure-first bone mapping. Names differ wildly between rigs (Hips / hips /
    J_Bip_C_Hips / mixamorig:Hips / pelvis ...), but the *shape* of a humanoid
    skeleton doesn't: a root with two chains going down (legs) and one going up
    (spine), a branching bone with a neck and two arms, hands with five fingers.
    We walk that structure, then use names only to break ties."""
    arm = arm or find_armature()
    bones = arm.data.bones
    P = default_profile()
    P["name"] = arm.name
    P["armature"] = arm.name

    def deform_children(b):
        return [c for c in b.children if not re.search(r"twist|ik|pole|target|ctrl", c.name.lower())]

    def chain_len(b):
        return 1 + max((chain_len(c) for c in b.children), default=0)

    def subtree(b):
        return 1 + sum(subtree(c) for c in b.children)

    # hips: has >=2 children going down on opposite sides and one going up
    def hips_score(b):
        kids = deform_children(b)
        down = [c for c in kids if (c.tail_local - c.head_local).z < 0 and subtree(c) >= 3]
        up = [c for c in kids if (c.tail_local - c.head_local).z > 0 and subtree(c) >= 8]
        xs = [c.head_local.x for c in down]
        ok = len(down) >= 2 and up and min(xs) < 0 < max(xs)
        return (2 if ok else 0) + (1 if re.search(r"hip|pelvis", b.name.lower()) else 0)
    hips = max(bones, key=lambda b: (hips_score(b), subtree(b)))
    m = {"hips": hips.name}
    kids = deform_children(hips)
    up = max([c for c in kids if (c.tail_local - c.head_local).z > 0], key=subtree)
    # spine chain up to the branching bone (neck + 2 arms)
    spine = [up]
    while True:
        b = spine[-1]
        big = [c for c in deform_children(b) if subtree(c) >= 3]
        if len(big) >= 3 or not big:
            break
        spine.append(max(big, key=subtree))
    branch = spine[-1]
    m["chest"] = branch.name
    if len(spine) >= 2:
        m["spine"] = spine[0].name
    if len(spine) >= 3:
        m["chest"] = spine[-2].name
        m["upper_chest"] = branch.name
    big = [c for c in deform_children(branch) if subtree(c) >= 2]
    neck = min(big, key=lambda c: abs(c.head_local.x) - (c.tail_local - c.head_local).z)
    m["neck"] = neck.name
    head = neck
    while deform_children(head) and (head.tail_local - head.head_local).z > 0 and not re.search("head", head.name.lower()):
        nxt = [c for c in deform_children(head) if (c.tail_local - c.head_local).z > -0.01]
        if not nxt:
            break
        head = max(nxt, key=subtree)
    if head == neck and deform_children(neck):
        head = max(deform_children(neck), key=subtree)
    m["head"] = head.name
    for c in head.children_recursive:
        n = c.name.lower()
        if "eye" in n and "brow" not in n and "lid" not in n:
            s = _side(c.name) or ("l" if c.head_local.x > 0 else "r")
            # some rigs name eyes inconsistently; prefer the real side from position
            m.setdefault("eye_" + s, c.name)
        if "jaw" in n and "jaw" not in m:
            m["jaw"] = c.name
    for side, sgn in (("l", 1), ("r", -1)):
        arm_root = max([c for c in big if c != neck and sgn * c.head_local.x > 0], key=subtree)
        chain = [arm_root]
        while True:
            ks = [c for c in deform_children(chain[-1]) if subtree(c) >= 1]
            if not ks or len(ks) >= 3:
                break
            chain.append(max(ks, key=subtree))
        # chain: [shoulder?, upper, fore, hand]; the hand is the bone with >=3 children
        hand_i = len(chain) - 1
        if len(chain) >= 4:
            m["shoulder_" + side] = chain[-4].name
        m["upper_arm_" + side] = chain[-3].name
        m["forearm_" + side] = chain[-2].name
        m["hand_" + side] = chain[hand_i].name
        hand = chain[hand_i]
        fingers = [c for c in hand.children if chain_len(c) >= 2]
        names = {}
        thumb = None
        for f in fingers:
            if "thumb" in f.name.lower():
                thumb = f
        if thumb is None and fingers:
            # thumb: the finger furthest from the others (forward and below)
            ctr = sum((f.head_local for f in fingers), Vector()) / len(fingers)
            thumb = max(fingers, key=lambda f: (f.head_local - ctr).length + (f.tail_local - f.head_local).normalized().dot(FWD) * 0.01)
        rest = sorted([f for f in fingers if f != thumb], key=lambda f: f.head_local.y)  # index most forward (-Y)
        order = ["index", "middle", "ring", "pinky"][:len(rest)]
        if len(rest) == 3:
            order = ["index", "middle", "pinky"]
        for nm, f in zip(order, rest):
            names[nm] = f
        if thumb:
            names["thumb"] = thumb
        for nm, f in names.items():
            ch = [f]
            while ch[-1].children:
                ch.append(max(ch[-1].children, key=subtree))
            P["fingers"][f"{nm}_{side}"] = [b.name for b in ch]
    for side, sgn in (("l", 1), ("r", -1)):
        leg = max([c for c in kids if (c.tail_local - c.head_local).z < 0 and sgn * c.head_local.x > 0
                   and subtree(c) >= 3], key=lambda c: (subtree(c), -abs(c.head_local.x)))
        ch = [leg]
        while deform_children(ch[-1]):
            ch.append(max(deform_children(ch[-1]), key=lambda c: (chain_len(c), -("heel" in c.name.lower()))))
        if (ch[0].tail_local - ch[0].head_local).length < 0.3 * (ch[1].tail_local - ch[1].head_local).length and len(ch) > 4:
            ch = ch[1:]   # skip a short pelvis/hip-joint bone
        keys = ["thigh_", "shin_", "foot_", "toe_"]
        for k, b in zip(keys, ch):
            m[k + side] = b.name
    P["bones"] = m

    # ---- face mesh and shape keys
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys and any(
        md.type == "ARMATURE" and md.object == arm for md in o.modifiers)]
    face = max(meshes, key=lambda o: len(o.data.shape_keys.key_blocks), default=None)
    sk = {}
    if face:
        P["face_mesh"] = face.name
        names = [k.name for k in face.data.shape_keys.key_blocks]
        low = {_norm(n): n for n in names}
        n_arkit = 0
        for a in ARKIT:
            for cand in (a, "arkit" + a, a + "arkit"):
                if _norm(cand) in low:
                    sk[low[_norm(cand)]] = a
                    n_arkit += 1
                    break
        for v in VISEMES:
            for cand in ("vrc.v_" + v, "v_" + v, "viseme_" + v, "vrc_v_" + v):
                if _norm(cand) in low:
                    sk[low[_norm(cand)]] = "v_" + v
                    break
        if n_arkit < 10:
            # no ARKit set: map common VRChat expression names
            def first(*cands):
                for c in cands:
                    if _norm(c) in low:
                        return low[_norm(c)]
            b = first("Blink", "Blink.Both", "blink", "eyes_closed", "まばたき", "Fcl_EYE_Close")
            if b:
                sk[b] = "max(eyeBlinkLeft, eyeBlinkRight)"
            bl, br = first("Blink.L", "Blink_L", "Wink.L", "Wink", "Fcl_EYE_Close_L"), first("Blink.R", "Blink_R", "Wink.R", "Fcl_EYE_Close_R")
            if bl and br and not b:
                sk[bl], sk[br] = "eyeBlinkLeft", "eyeBlinkRight"
            for cands, expr in [(("Smile", "Happy", "E Happy", "笑い", "Fcl_ALL_Joy"), "max(mouthSmileLeft, mouthSmileRight)"),
                                (("Angry", "E Angry", "怒り", "Fcl_ALL_Angry"), "(browDownLeft + browDownRight) / 2"),
                                (("Surprised", "E Surprised", "びっくり", "Fcl_ALL_Surprised"), "max(eyeWideLeft, eyeWideRight) * browInnerUp"),
                                (("Sad", "E Sad", "悲しむ", "Fcl_ALL_Sorrow"), "browInnerUp * max(mouthFrownLeft, mouthFrownRight)"),
                                (("Brows up", "BrowUp", "上"), "browInnerUp"),
                                (("Brows down", "BrowDown"), "(browDownLeft + browDownRight) / 2")]:
                c = first(*cands)
                if c and c not in sk:
                    sk[c] = expr
        P["lipsync"]["mode"] = "visemes" if any(v.startswith("v_") for v in sk.values()) else "arkit"
        if P["lipsync"]["mode"] == "visemes" and n_arkit >= 10:
            for k in list(sk):
                if sk[k] in LIP_ARKIT:
                    del sk[k]   # visemes own the mouth; avoid opening the jaw twice
        P["notes"] = f"auto: {n_arkit} ARKit shapes, {sum(v.startswith('v_') for v in sk.values())} visemes"
    P["shape_keys"] = sk
    # Gaze: prefer the avatar's own eyeLook shape keys when it has them. The artist
    # sculpted those to stop at the edge of the eye, so the pupils can't leave it. Eye
    # bones are the fallback; how far a pupil travels per degree depends on where the
    # bone pivots (on this base the pivot is far behind the eye), so the default angle
    # is conservative.
    n_look = sum(1 for v in sk.values() if str(v).startswith("eyeLook"))
    if n_look >= 4:
        P["gaze"]["mode"] = "shapekeys"
    elif "eye_l" in m:
        P["gaze"]["mode"] = "bones"
    else:
        P["gaze"]["mode"] = "off"

    # ---- accessory armatures (un-merged bases: ears/hair/tails as separate rigs)
    for o in bpy.data.objects:
        if o.type == "ARMATURE" and o != arm and o.parent is None and any(
                m2.type == "MESH" and any(md.type == "ARMATURE" and md.object == o for md in m2.modifiers)
                for m2 in bpy.data.objects):
            coll = o.users_collection[0].name if o.users_collection else ""
            bone = m["hips"] if re.search("tail", (coll + o.name).lower()) else m["head"]
            if not any(a["collection"] == coll for a in P["attach"]):
                P["attach"].append({"collection": coll, "bone": bone})
    return P


# ============================================================================ rig model
class Rig:
    def __init__(self, arm, prof):
        self.arm = arm
        self.prof = prof
        self.bm = {k: v for k, v in prof["bones"].items() if v and v in arm.data.bones}
        self.bones = arm.data.bones
        self.R = {b.name: b.matrix_local.to_quaternion() for b in self.bones}
        self.head = {b.name: b.head_local.copy() for b in self.bones}
        self.tail = {b.name: b.tail_local.copy() for b in self.bones}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in self.bones}
        self.order = []
        stack = [b for b in self.bones if b.parent is None]
        while stack:
            b = stack.pop(0)
            self.order.append(b.name)
            stack.extend(b.children)
        self.fingers = {k: [n for n in v if n in self.bones] for k, v in prof.get("fingers", {}).items()}
        self.head_center, self.head_radius = self._head_sphere(prof)

    def _head_sphere(self, prof):
        """Centre and radius of the avatar's head, measured from the vertices weighted
        to the head bone (so hand-to-face contacts land on the actual head surface)."""
        hb = self.bm.get("head")
        face = bpy.data.objects.get(prof.get("face_mesh") or "")
        if hb and face and hb in face.vertex_groups:
            gi = face.vertex_groups[hb].index
            pts = [face.matrix_world @ v.co for v in face.data.vertices
                   if any(g.group == gi and g.weight > 0.5 for g in v.groups)]
            if len(pts) > 50:
                xs = sorted(p.x for p in pts)
                ys = sorted(p.y for p in pts)
                zs = sorted(p.z for p in pts)
                q = lambda a, t: a[int(t * (len(a) - 1))]
                c = Vector(((q(xs, .005) + q(xs, .995)) / 2, (q(ys, .005) + q(ys, .995)) / 2, (q(zs, .005) + q(zs, .995)) / 2))
                r = max(q(xs, .995) - q(xs, .005), q(zs, .995) - q(zs, .005)) / 2
                return self.arm.matrix_world.inverted() @ c, r
        h = self.head.get(hb, Vector()) if hb else Vector()
        L = (self.tail[hb] - self.head[hb]).length if hb else 0.2
        return h + Vector((0, 0, L * 0.5)), L * 0.6

    def h(self, canon):
        return self.head[self.bm[canon]]

    def t(self, canon):
        return self.tail[self.bm[canon]]

    def has(self, *canon):
        return all(c in self.bm for c in canon)

    def between(self, lo, hi):
        """Bones strictly between canonical bones lo and hi in the hierarchy."""
        out = []
        b = self.parent.get(self.bm[hi])
        while b and b != self.bm[lo]:
            out.append(b)
            b = self.parent[b]
        return list(reversed(out)) if b else []

    def toe_tip(self, s):
        if self.has("toe_" + s):
            return self.t("toe_" + s)
        return self.t("foot_" + s)

    def leg_length(self):
        s = "l"
        return (self.h("shin_" + s) - self.h("thigh_" + s)).length + (self.h("foot_" + s) - self.h("shin_" + s)).length


# ============================================================================ retarget
def retarget(rig, take, prof, log=print):
    n = int(take["n"])
    fps = float(take["fps"])
    joints = take["joints"]
    hand_q = take["hand_quat"]
    hand_shape = take["hand_shape"]
    head_q = take["head_quat"]
    head_conf = np.clip(gauss_np(np.asarray(take["head_conf"] if "head_conf" in take else np.ones(len(head_q)), float),
                                 2.0, float(take["fps"])), 0, 1)
    gaze = take["gaze"]
    arm_q = rig.arm.matrix_world.to_quaternion().inverted()   # world -> armature space
    to_arm = lambda v: arm_q @ v
    bm = rig.bm
    s_sides = ("l", "r")
    sgn = {"l": 1, "r": -1}
    jn = {"l": dict(sh=J["l_sh"], el=J["l_el"], wr=J["l_wr"], hip=J["l_hip"], knee=J["l_knee"],
                    ank=J["l_ank"], toe=J["l_toe"]),
          "r": dict(sh=J["r_sh"], el=J["r_el"], wr=J["r_wr"], hip=J["r_hip"], knee=J["r_knee"],
                    ank=J["r_ank"], toe=J["r_toe"])}

    # ---------- rest-pose reference frames on the avatar (same builders as the take)
    sh_mid_r = (rig.h("upper_arm_l") + rig.h("upper_arm_r")) / 2
    hip_mid_r = (rig.h("thigh_l") + rig.h("thigh_r")) / 2
    spine_r = sh_mid_r - hip_mid_r
    F_hips_r = frame_from_axes(spine_r, rig.h("thigh_l") - rig.h("thigh_r"))
    F_chest_r = frame_from_axes(spine_r, rig.h("upper_arm_l") - rig.h("upper_arm_r"))
    F_hand_r, palm_r, finger_rest = {}, {}, {}
    for s in s_sides:
        fl = rig.fingers
        mid = fl.get("middle_" + s) or fl.get("ring_" + s)
        idx, pky = fl.get("index_" + s), fl.get("pinky_" + s) or fl.get("ring_" + s)
        if mid and idx and pky:
            y = rig.head[mid[0]] - rig.h("hand_" + s)
            x = rig.head[idx[0]] - rig.head[pky[0]]
        else:
            y = rig.t("hand_" + s) - rig.h("hand_" + s)
            x = FWD.copy()
        F_hand_r[s] = frame_from_axes(y, x)
        z = F_hand_r[s] @ Vector((0, 0, 1))
        palm_r[s] = -z if s == "l" else z     # measured convention, see solve.relaxed_hand
    F_foot_r = {s: frame_from_axes(rig.toe_tip(s) - rig.h("foot_" + s), Vector((1, 0, 0))) for s in s_sides}
    rest_dir = {b: (rig.tail[b] - rig.head[b]).normalized() for b in rig.order}

    # hinge axes: elbows bend forward, knees backward, fingers toward the palm
    def hinge(bone, bend_dir):
        return rest_dir[bone].cross(bend_dir).normalized()
    H = {}
    for s in s_sides:
        H[bm["upper_arm_" + s]] = hinge(bm["upper_arm_" + s], FWD)
        H[bm["thigh_" + s]] = hinge(bm["thigh_" + s], -FWD)
        for fname, chain in rig.fingers.items():
            if fname.endswith("_" + s) and not fname.startswith("thumb") and chain:
                H[chain[0]] = hinge(chain[0], palm_r[s])

    shoulder_share = prof["shoulder_share"]
    neck_share = prof["neck_share"]
    twist_share = prof["forearm_twist_share"]
    yaw_max = math.radians(prof["gaze"]["yaw_deg"])
    pitch_max = math.radians(prof["gaze"]["pitch_deg"])
    gaze_bones = prof["gaze"]["mode"] in ("bones", "both")

    LIMIT_HITS.clear()
    lim = prof["limits"]
    head_lim = {"swing_deg": lim.get("head_swing_deg", 65), "twist_deg": lim.get("head_twist_deg", 85)}
    arm_twist_lim = math.radians(lim.get("upper_arm_twist_deg", 80))
    leg_twist_lim = math.radians(lim.get("thigh_twist_deg", 50))
    wrist_lim = math.radians(lim["wrist_deg"])
    finger_lim = math.radians(lim["finger_deg"])
    thumb_lim = math.radians(lim["thumb_deg"])
    twist_lim = math.radians(lim["forearm_twist_deg"])
    MAX_TWIST_STEP = math.radians(20)     # hinge correction rate limit per frame

    # Hand-to-face contacts. Where is each wrist relative to the person's head, in
    # head-radius units? Close to the face (phone at the ear, hand over the mouth),
    # copying arm *directions* can't reach a chibi's oversized head, so there the
    # avatar's hand is placed at the same relative spot around ITS head and the arm
    # is solved with IK. Far from the face, direction copying is untouched.
    ears = (joints[:, 7] + joints[:, 8]) / 2
    r_h = float(np.median(np.linalg.norm(joints[:, 7] - joints[:, 8], axis=1))) / 2 + 1e-6
    contact = {}
    elbow_dir = {}
    anchor_w = {}
    # Arms overhead: when the person's wrist is clearly above their own head, the
    # avatar's hand should go above ITS head too (paws on top, elbows out), rather
    # than wherever copied arm directions put it - for a chibi, across its face.
    overhead = {}
    head_top_h = ears[:, 2] + 2.0 * r_h
    for s_, wi_ in (("l", 15), ("r", 16)):
        # only when the hand is OVER the head, not raised up and out to the side
        # (dance.mp4: 171 'above the head' frames, only 19 actually over it)
        side_d = np.linalg.norm((joints[:, wi_] - ears)[:, :2], axis=1) / r_h
        w_ = smoothstep_np(0.0, 0.12, joints[:, wi_, 2] - head_top_h) * smoothstep_np(3.0, 2.0, side_d)
        # short smoothing window: a wide symmetric one ramps in BEFORE the motion
        overhead[s_] = np.clip(gauss_np(w_, 6.0, fps), 0, 1)
    for s, wi, pi_, ii in (("l", 15, 17, 19), ("r", 16, 18, 20)):
        # the part of the hand that touches the face is the fingers, not the wrist
        # (on a phone call the wrist sits ~1.6 head-radii below the ear)
        knuck = (joints[:, pi_] + joints[:, ii]) / 2
        touch = joints[:, wi] + 1.3 * (knuck - joints[:, wi])
        off = (touch - ears) / r_h                               # head-radius units, world axes
        # which way the PERSON's elbow points from their shoulder: the IK takes the part
        # of it across the avatar's own shoulder->target line (stable_pole), so a nearly
        # straight arm gives a tiny offset that the anatomical preference outweighs.
        # Not projected across the person's shoulder->hand line here: with the hand at the
        # ear that line is a few cm long and swings with every wobble of the hand, and the
        # elbow direction measured across it swung 24 deg/frame (p95 101) on phone.mp4
        # while the upper arm itself held still.
        sh_ = joints[:, wi - 4]
        el_ = joints[:, wi - 2]
        L_up = np.median(np.linalg.norm(el_ - sh_, axis=1)) + 1e-9
        elbow_dir[s] = gauss_np((el_ - sh_) / L_up, 3.0, fps)
        d = np.linalg.norm(off, axis=1)
        w = np.clip(gauss_np(smoothstep_np(2.2, 1.4, d), 3.0, fps), 0, 1) * prof.get("contact_strength", 1.0)
        aw = None
        if "contact_w" in take:      # semantic contacts judged in the image by the solver
            aw = np.asarray(take["contact_w"][:, 0 if s == "l" else 1], float)
            w = np.clip(aw.max(1), 0, 1) * prof.get("contact_strength", 1.0)
        contact[s] = (gauss_np(off, 5.0, fps), w)
        anchor_w[s] = aw
    n_contact = 0
    n_avoid = 0
    # IK results are built as FULL orientations (bone direction + elbow hinge axis)
    # matched to the same pair in the rest pose - never as 'the shortest turn from the
    # direction-copied arm'. In contact poses those two arms point nearly opposite
    # ways, where the shortest turn is ambiguous and the twist flips frame to frame.
    R_arm_rest = {}
    for s in s_sides:
        ub, fb = bm["upper_arm_" + s], bm["forearm_" + s]
        R_arm_rest[s] = (frame_from_axes(rest_dir[ub], H[ub]).inverted(),
                         frame_from_axes(rest_dir[fb], H[ub]).inverted())

    def ik_arm_frames(s, S_, E1, W1, pole, dn):
        hinge_ax = pole.cross(dn).normalized()     # = direction of cross(upper, lower)
        return (frame_from_axes(E1 - S_, hinge_ax) @ R_arm_rest[s][0],
                frame_from_axes(W1 - E1, hinge_ax) @ R_arm_rest[s][1])
    hand_reach = {}
    for s in s_sides:
        ch = rig.fingers.get("middle_" + s) or rig.fingers.get("index_" + s)
        tip = rig.tail[ch[-1]] if ch else rig.tail[bm["hand_" + s]]
        hand_reach[s] = (tip - rig.head[bm["hand_" + s]]).length * 0.75
    avoid_head = prof.get("avoid_head", True)

    def fk_pos(Q, b, cache):
        """Head position of bone b in armature space from the per-bone deltas."""
        if b in cache:
            return cache[b]
        p = rig.parent[b]
        if p is None:
            pos = rig.head[b].copy()
        else:
            qp = Q.get(p)
            a = p
            while qp is None and a is not None:
                a = rig.parent[a]
                qp = Q.get(a) if a else None
            qp = qp or I
            pos = fk_pos(Q, p, cache) + qp @ (rig.head[b] - rig.head[p])
        cache[b] = pos
        return pos

    # Two passes. Pass 1 records, per frame, where each hand would have to go for
    # face contacts. Those targets are then smoothed over the whole clip, and pass 2
    # solves the arms from the smooth plan. Solving contacts frame by frame from raw
    # targets made the elbow swing wildly (the same lesson as the flips: decide with
    # the whole clip in view, not one frame at a time).
    plan = None
    any_contact = any(float(contact[s_][1].max()) > 0.01 for s_ in s_sides)
    # Head avoidance is planned the same way: pass 1 records how strongly each arm
    # needs steering around the head, and pass 2 uses that curve widened and smoothed.
    # Decided frame by frame, a fast arm crossed the 5 cm ramp in one or two frames and
    # snapped around the head (aist_JB 24/189, dance 196 in the human glitch marks).
    for contact_pass in ((0, 1) if (any_contact or avoid_head) else (1,)):
        rec = {s_: {"T": np.zeros((n, 3)), "W": np.zeros((n, 3)), "w": np.zeros(n), "pref": np.zeros((n, 3)),
                    "av": np.zeros(n)}
               for s_ in s_sides}
        n_contact = 0
        n_avoid = 0
        prev_pole = {}
        prev_dn = {}      # contact IK: last frame's shoulder->target direction, per side
        LIMIT_HITS.clear()
        Qs = []           # per frame: dict bone -> world delta quaternion
        I = Quaternion()
        mem = {}          # temporal memory: key -> previous frame's rotation relative to parent
        prev_twist = {}
        for f in range(n):
            P = [to_arm(V(p)) for p in joints[f]]
            Q = {}

            def aim(bone, target_dir, parent_q, bend_n=None, bend_w=0.0, key=None):
                """Rotate `bone` so its rest direction points along target_dir.

                key=None  -> swing from the rest pose (fine when the needed turn is always
                             well under 180 degrees: forearm, shin, finger segments).
                key=name  -> TEMPORAL: start from this bone's own pose last frame and make
                             the smallest turn. Upper arms and thighs need this: an arm
                             crossing the body is nearly opposite its T-pose direction, where
                             'the shortest swing from rest' is ambiguous and can snap between
                             two very different twists from one frame to the next.
                Optional hinge twist so elbows/knees bend in the measured plane."""
                inh = parent_q @ mem[key] if key in mem else parent_q
                r = inh @ rest_dir[bone]
                q = swing(r, target_dir) @ inh
                if bend_n is not None and bend_w > 1e-3 and bone in H:
                    h_now = q @ H[bone]
                    ang = signed_angle(h_now, bend_n, target_dir.normalized()) * bend_w
                    if key in mem:
                        ang = max(-MAX_TWIST_STEP, min(MAX_TWIST_STEP, ang))
                    q = Quaternion(target_dir.normalized(), ang) @ q
                if key is not None:
                    mem[key] = parent_q.inverted() @ q
                return q

            # --- torso
            sh_mid = (P[J["l_sh"]] + P[J["r_sh"]]) / 2
            hip_mid = (P[J["l_hip"]] + P[J["r_hip"]]) / 2
            spine_t = sh_mid - hip_mid
            q_hips = frame_from_axes(spine_t, P[J["l_hip"]] - P[J["r_hip"]]) @ F_hips_r.inverted()
            q_chest = frame_from_axes(spine_t, P[J["l_sh"]] - P[J["r_sh"]]) @ F_chest_r.inverted()
            Q[bm["hips"]] = q_hips
            top = "upper_chest" if rig.has("upper_chest") else "chest"
            mids = rig.between("hips", top) + ([bm["chest"]] if top == "upper_chest" else [])
            for i, b in enumerate(mids):
                Q[b] = q_hips.slerp(q_chest, (i + 1) / (len(mids) + 1))
            Q[bm[top]] = q_chest
            qh = arm_q @ q_of(head_q[f])
            # Anatomical head limits relative to the chest: a head can't fold backwards
            # past ~70 deg or turn past ~85 deg. Decompose head-vs-chest into twist about
            # the chest's up axis (turning) and swing (nodding / tilting), soft-limit each.
            rel = q_chest.inverted() @ qh
            if rel.w < 0:
                rel = Quaternion((-rel.w, -rel.x, -rel.y, -rel.z))
            up_l = UP
            proj = Vector((rel.x, rel.y, rel.z)).dot(up_l)
            tw = Quaternion((rel.w, *(up_l * proj)))
            if tw.magnitude > 1e-6:
                tw.normalize()
            else:
                tw = Quaternion()
            sw = rel @ tw.inverted()
            # how far the head may stray from the chest depends on how sure we are of
            # it: tracked face -> full range; hair-covered face (only an ear/nose guess,
            # which made the dance head tip back to the sky) -> stay near the chest
            hc_ = float(head_conf[f])
            rel = limit_rotation(sw, math.radians(25 + (head_lim["swing_deg"] - 25) * hc_), "head") @ \
                limit_rotation(tw, math.radians(40 + (head_lim["twist_deg"] - 40) * hc_), "head")
            qh = q_chest @ rel
            necks = rig.between(top, "head")
            for i, b in enumerate(necks):
                Q[b] = q_chest.slerp(qh, neck_share * (i + 1) / len(necks))
            Q[bm["head"]] = qh
            if gaze_bones and rig.has("eye_l"):
                yaw, pitch = float(gaze[f, 0]) * yaw_max, float(gaze[f, 1]) * pitch_max
                qg = qh @ Quaternion(UP, yaw) @ Quaternion(Vector((1, 0, 0)), -pitch)
                for s in s_sides:
                    if rig.has("eye_" + s):
                        Q[bm["eye_" + s]] = qg

            # --- arms
            for s in s_sides:
                j = jn[s]
                d_up = P[j["el"]] - P[j["sh"]]
                d_lo = P[j["wr"]] - P[j["el"]]
                n_bend = d_up.normalized().cross(d_lo.normalized())
                w_bend = smoothstep(0.12, 0.4, n_bend.length)
                parent = q_chest
                nb_up = n_bend.normalized() if n_bend.length > 1e-6 else None
                if rig.has("shoulder_" + s):
                    b = bm["shoulder_" + s]
                    q_full = aim(bm["upper_arm_" + s], d_up, q_chest, key="upfull_" + s)
                    Q[b] = q_chest.slerp(q_full, shoulder_share)
                    parent = Q[b]
                q_up = aim(bm["upper_arm_" + s], d_up, parent, nb_up, w_bend, key="up_" + s)
                Q[bm["upper_arm_" + s]] = q_up
                q_fo = aim(bm["forearm_" + s], d_lo, q_up)
                off, wc = contact[s]
                q_hand_c = arm_q @ q_of(hand_q[f, 0 if s == "l" else 1]) @ F_hand_r[s].inverted()
                q_fo_dir = q_fo.copy()          # direction-copied forearm (mirrors the person's)
                ik_w = 0.0
                if wc[f] > 0.01 and (contact_pass == 0 or (plan is not None and plan[s]["w"][f] > 1e-3)):
                    cache = {}
                    Q[bm["upper_arm_" + s]], Q[bm["forearm_" + s]] = q_up, q_fo
                    ub, fb, hb_ = bm["upper_arm_" + s], bm["forearm_" + s], bm["hand_" + s]
                    S_ = fk_pos(Q, ub, cache)
                    E0 = S_ + q_up @ (rig.head[fb] - rig.head[ub])
                    W0 = E0 + q_fo @ (rig.head[hb_] - rig.head[fb])
                    l1 = (rig.head[fb] - rig.head[ub]).length
                    l2 = (rig.head[hb_] - rig.head[fb]).length
                    if contact_pass == 0:
                        # pass 1: only RECORD where the hand should go; nothing is applied
                        head_pos = fk_pos(Q, bm["head"], cache)
                        hc = head_pos + Q[bm["head"]] @ (rig.head_center - rig.head[bm["head"]])
                        if anchor_w[s] is not None:
                            # the same NAMED spot on the avatar's head (ear, mouth, ...)
                            qhd = Q[bm["head"]]
                            lat, fwd_, upv = qhd @ Vector((1, 0, 0)), qhd @ FWD, qhd @ UP
                            r_ = rig.head_radius
                            anchors = [lat, -lat, 0.92 * fwd_ - 0.45 * upv, fwd_ - 0.05 * upv,
                                       0.75 * fwd_ - 0.75 * upv, 0.85 * fwd_ + 0.2 * upv + 0.35 * lat,
                                       0.85 * fwd_ + 0.2 * upv - 0.35 * lat, 0.75 * fwd_ + 0.65 * upv]
                            aw_f = anchor_w[s][f]
                            tot = float(aw_f.sum()) + 1e-9
                            T_touch = hc + sum(((a_.normalized() * r_ * 1.12) * float(wk)
                                                for a_, wk in zip(anchors, aw_f)), Vector()) / tot
                        else:
                            T_touch = hc + to_arm(V(off[f])) * rig.head_radius
                        T_ = T_touch - (q_hand_c @ rest_dir[hb_]) * hand_reach[s]
                        cond = smoothstep(0.25 * (l1 + l2), 0.38 * (l1 + l2), (T_ - S_).length)
                        rec[s]["T"][f] = list(T_ - S_)
                        rec[s]["W"][f] = list(W0 - S_)
                        rec[s]["w"][f] = float(wc[f]) * cond
                        rec[s]["pref"][f] = list(q_chest @ Vector((sgn[s] * 1.0, -0.6, -0.15)))   # out + forward
                    else:
                        # pass 2: solve from the time-smoothed plan
                        wf = float(plan[s]["w"][f])
                        T_ = S_ + Vector(plan[s]["W"][f]).lerp(Vector(plan[s]["T"][f]), wf)
                        dv = T_ - S_
                        d_min = 0.35 * (l1 + l2)
                        dist = min(max(dv.length, d_min), l1 + l2 - 1e-4)
                        # A target closer to the shoulder than the arm can fold (a paw at
                        # the ear) can't be reached anyway, and the direction to it is a
                        # few cm vector that turned ~10 deg a frame on phone.mp4. The
                        # closer it is, the more of last frame's direction is kept.
                        if s in prev_dn:
                            keep = smoothstep(d_min, 0.5 * d_min, dv.length)
                            dv = dv + prev_dn[s] * (d_min * keep)
                        dn = dv.normalized()
                        prev_dn[s] = dn.copy()
                        # continuity prior: the elbow should point roughly where it did
                        # last frame (anatomical guess only to start)
                        pref_ = prev_pole.get(s) if s in prev_pole else Vector(plan[s]["pref"][f])
                        pole = stable_pole(Vector(plan[s]["pole"][f]), dn, pref_, k=0.5)
                        prev_pole[s] = pole.copy()
                        a_ = (l1 * l1 + dist * dist - l2 * l2) / (2 * dist)
                        h_ = math.sqrt(max(l1 * l1 - a_ * a_, 0))
                        E1 = S_ + dn * a_ + pole * h_
                        W1 = S_ + dn * dist
                        qu_ik, qf_ik = ik_arm_frames(s, S_, E1, W1, pole, dn)
                        # blend happens in TARGET space (T lerps from the copied wrist);
                        # whole orientations can differ by ~180 deg of twist, where a
                        # slerp has no stable path, so the IK orientation is used as-is
                        ww = smoothstep(0.0, 0.08, wf)
                        q_up, q_fo = q_up.slerp(qu_ik, ww), q_fo.slerp(qf_ik, ww)
                        Q[bm["upper_arm_" + s]] = q_up
                        ik_w = max(ik_w, ww)
                        n_contact += 1
                # Keep the arm out of the head. A chibi's head is wider than its shoulders,
                # so arms raised 'beside the head' (as a human does) would pass straight
                # through it. If the elbow or hand would end up inside the head, move it
                # out to the surface and re-solve the arm with the elbow bending outward.
                if avoid_head:
                    cache = {}
                    Q[bm["upper_arm_" + s]], Q[bm["forearm_" + s]] = q_up, q_fo
                    ub, fb, hb_ = bm["upper_arm_" + s], bm["forearm_" + s], bm["hand_" + s]
                    S_ = fk_pos(Q, ub, cache)
                    E0 = S_ + q_up @ (rig.head[fb] - rig.head[ub])
                    W0 = E0 + q_fo @ (rig.head[hb_] - rig.head[fb])
                    head_pos = fk_pos(Q, bm["head"], cache)
                    hc = head_pos + Q[bm["head"]] @ (rig.head_center - rig.head[bm["head"]])
                    R_ = rig.head_radius * 1.35   # margin covers the snout, which sticks out past the sphere
                    dmin = min((p_ - hc).length for p_ in (W0, E0, (E0 + W0) / 2, (S_ + E0) / 2))
                    # ramp in from 3 cm outside the surface, fully on 2 cm inside: no snap
                    a_av = smoothstep(-0.03, 0.02, R_ - dmin)
                    w_over = float(overhead[s][f])
                    a_av = max(a_av, w_over)
                    if contact_pass == 0:
                        rec[s]["av"][f] = a_av
                    elif plan is not None and "av" in plan[s]:
                        a_av = float(plan[s]["av"][f])
                    if a_av > 1e-3:
                        out_dir = (W0 - hc)
                        lat_out = q_chest @ Vector((sgn[s], 0, 0))
                        if out_dir.length < 1e-6:
                            out_dir = lat_out.copy()
                        out_dir = (out_dir.normalized() + 0.6 * lat_out).normalized()
                        T_av = hc + out_dir * max(R_, (W0 - hc).length)
                        if w_over > 1e-3:
                            qhd = Q[bm["head"]]
                            T_top = hc + (qhd @ UP) * R_ + lat_out * 0.4 * R_
                            T_av = T_av.lerp(T_top, w_over)
                        T_ = W0.lerp(T_av, a_av)
                        l1 = (rig.head[fb] - rig.head[ub]).length
                        l2 = (rig.head[hb_] - rig.head[fb]).length
                        dv = T_ - S_
                        dist = min(max(dv.length, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
                        dn = dv.normalized()
                        pole = stable_pole((E0 - S_) * (1 - a_av) + lat_out * 0.05 * a_av, dn, lat_out - 0.5 * UP)
                        a_ = (l1 * l1 + dist * dist - l2 * l2) / (2 * dist)
                        h_ = math.sqrt(max(l1 * l1 - a_ * a_, 0))
                        E1 = S_ + dn * a_ + pole * h_
                        W1 = S_ + dn * dist
                        qu_ik, qf_ik = ik_arm_frames(s, S_, E1, W1, pole, dn)
                        q_up, q_fo = q_up.slerp(qu_ik, a_av), q_fo.slerp(qf_ik, a_av)
                        Q[bm["upper_arm_" + s]] = q_up
                        ik_w = max(ik_w, a_av)
                        n_avoid += 1
                # Upper-arm roll limit. With an arm overhead the elbow's bend plane is
                # ambiguous and alignment kept adding twist (dance.mp4: up to 156 deg,
                # visibly corkscrewing the shoulder). The forearm keeps pointing where
                # it pointed.
                up_parent = Q[bm["shoulder_" + s]] if rig.has("shoulder_" + s) else q_chest
                fo_dir_world = q_fo @ rest_dir[bm["forearm_" + s]]
                q_up = limit_twist(up_parent, q_up, rest_dir[bm["upper_arm_" + s]], arm_twist_lim)
                Q[bm["upper_arm_" + s]] = q_up
                q_fo = aim(bm["forearm_" + s], fo_dir_world, q_up)
                q_hand = q_hand_c
                if ik_w > 1e-3:
                    # When IK has re-posed the arm, keep the person's WRIST ANGLE (hand
                    # relative to forearm) rather than the hand's absolute direction;
                    # otherwise the wrist would have to bend hard to make up the difference.
                    q_hand = q_hand.slerp(q_fo @ (q_fo_dir.inverted() @ q_hand_c), ik_w)
                # Share the wrist's roll with the forearm (real forearms carry most of it), so
                # the wrist doesn't candy-wrap. Keep the angle continuous across frames and
                # inside the forearm's real roll range.
                fo_axis_l = rest_dir[bm["forearm_" + s]]
                rel = q_fo.inverted() @ q_hand
                proj = Vector((rel.x, rel.y, rel.z)).dot(fo_axis_l)
                ang = 2 * math.atan2(proj, rel.w)
                ang = (ang + math.pi) % (2 * math.pi) - math.pi
                pt = prev_twist.get(s, ang)
                while ang - pt > math.pi:
                    ang -= 2 * math.pi
                while ang - pt < -math.pi:
                    ang += 2 * math.pi
                ang = max(-twist_lim, min(twist_lim, ang))
                prev_twist[s] = ang
                axis = (q_fo @ fo_axis_l).normalized()
                q_fo = Quaternion(axis, ang * twist_share) @ q_fo
                Q[bm["forearm_" + s]] = q_fo
                # wrist limit: the hand can only bend so far from the forearm
                q_hand = q_fo @ limit_rotation(q_fo.inverted() @ q_hand, wrist_lim, "wrist_" + s)
                Q[bm["hand_" + s]] = q_hand
                # --- fingers
                R_h = q_hand @ F_hand_r[s]   # the FINAL hand (after wrist limit / contact), so fingers move with it
                shp = hand_shape[f, 0 if s == "l" else 1]
                for fname, lm in FINGER_LM.items():
                    chain = rig.fingers.get(f"{fname}_{s}")
                    if not chain:
                        continue
                    pts = [R_h @ V(shp[k]) for k in lm]
                    segs = [pts[1] - pts[0], pts[2] - pts[1], pts[3] - pts[2]]
                    if len(chain) == 2:           # 2-bone fingers: proximal, then middle+distal
                        segs = [segs[0], pts[3] - pts[1]]
                    if fname == "thumb" and len(chain) == 2:   # 2-bone thumbs skip the CMC joint
                        segs = [pts[2] - pts[1], pts[3] - pts[2]]
                    pq = q_hand
                    for k, b in enumerate(chain[:len(segs)]):
                        # Fingers: plain swing from the parent, no hinge twist. Fingers rest
                        # straight, so the swing is never ambiguous, while the measured
                        # curl plane is pure noise on a nearly straight finger.
                        q_new = aim(b, segs[k], pq)
                        q_new = pq @ limit_rotation(pq.inverted() @ q_new, thumb_lim if fname == "thumb" else finger_lim, "finger_" + s)
                        pq = q_new
                        Q[b] = pq

            # --- legs (directions from the human; positions fixed later by grounding/IK)
            for s in s_sides:
                j = jn[s]
                d_th = P[j["knee"]] - P[j["hip"]]
                d_sh = P[j["ank"]] - P[j["knee"]]
                n_bend = d_th.normalized().cross(d_sh.normalized())
                w_bend = smoothstep(0.1, 0.35, n_bend.length)
                q_th = aim(bm["thigh_" + s], d_th, q_hips, n_bend.normalized() if n_bend.length > 1e-6 else None,
                           w_bend, key="thigh_" + s)
                q_sh = aim(bm["shin_" + s], d_sh, q_th)
                fy = P[j["toe"]] - P[j["ank"]]
                q_ft = frame_from_axes(fy, P[J["l_hip"]] - P[J["r_hip"]]) @ F_foot_r[s].inverted()
                sh_dir_world = q_sh @ rest_dir[bm["shin_" + s]]
                q_th = limit_twist(q_hips, q_th, rest_dir[bm["thigh_" + s]], leg_twist_lim)
                q_sh = aim(bm["shin_" + s], sh_dir_world, q_th)
                Q[bm["thigh_" + s]], Q[bm["shin_" + s]], Q[bm["foot_" + s]] = q_th, q_sh, q_ft
                if rig.has("toe_" + s):
                    Q[bm["toe_" + s]] = q_ft
            Qs.append(Q)

        if contact_pass == 0:
            plan = {}
            for s_ in s_sides:
                r = rec[s_]
                Ts = gauss_np(r["T"], 3.0, fps)
                Ws = gauss_np(r["W"], 3.0, fps)
                ws = np.clip(gauss_np(r["w"], 4.0, fps), 0, 1)
                pole_raw = np.asarray(elbow_dir[s_], float)
                # avoidance: widen by ~0.1 s each way, then smooth, so it eases in
                # before the arm reaches the head and out after it has passed
                k = max(1, int(round(0.15 * fps)))
                av = r["av"]
                av_w = np.max([np.roll(np.pad(av, k, mode="edge"), sh)[k:-k] for sh in range(-k, k + 1)], axis=0)
                avs = np.clip(gauss_np(av_w, 1.5, fps), 0, 1)
                plan[s_] = {"T": Ts, "W": Ws, "w": ws, "pref": gauss_np(r["pref"], 2.0, fps),
                            "pole": [list(to_arm(V(p_))) for p_ in pole_raw], "av": avs}

    # ---------- world motion: scale, grounding, jumps, foot locking
    k_scale = rig.leg_length() / max(float(take["human_leg_len"]), 0.3)
    root = take["root"]
    T_xy = np.zeros((n, 3))
    if prof["root_motion"]:
        T_xy[:, 0] = gauss_np(root[:, 0], prof["smoothing"]["root_hz"], fps) * k_scale
        T_xy[:, 1] = gauss_np(root[:, 1], prof["smoothing"]["root_hz"] * 0.5, fps) * k_scale

    hips_b = bm["hips"]
    hip_head = rig.head[hips_b]

    def fk_leg(Q, s, hips_pos):
        """Joint positions of one leg from the delta rotations (no Blender depsgraph)."""
        qh = Q[hips_b]
        th, sh, ft = bm["thigh_" + s], bm["shin_" + s], bm["foot_" + s]
        hip = hips_pos + qh @ (rig.head[th] - hip_head)
        knee = hip + Q[th] @ (rig.head[sh] - rig.head[th])
        ank = knee + Q[sh] @ (rig.head[ft] - rig.head[sh])
        toe = ank + Q[ft] @ (rig.toe_tip(s) - rig.head[ft])
        heel = ank + Q[ft] @ (Vector((rig.head[ft].x, rig.head[ft].y + 0.25 * (rig.head[ft] - rig.toe_tip(s)).length, rig.toe_tip(s).z)) - rig.head[ft])
        return hip, knee, ank, toe, heel

    low = np.zeros(n)
    for f in range(n):
        hp = hip_head + Vector(T_xy[f])
        zs = []
        for s in s_sides:
            _, _, ank, toe, heel = fk_leg(Qs[f], s, hp)
            zs += [ank.z - 0.02, toe.z, heel.z]
        low[f] = min(zs)
    ground_z = min(rig.toe_tip("l").z, rig.head[bm["foot_l"]].z - 0.02)   # rest-pose sole height
    sm = prof["smoothing"]
    # How much to trust the legs: feet seen -> ground them every frame (fast);
    # feet unseen -> their pose is a guess, so let the hips move only slowly with it
    # (a seated avatar no longer sinks out of frame) and take bounce/crouch/jump
    # from what the camera saw the hips do instead.
    w_leg = np.clip(gauss_np(smoothstep_np(0.35, 0.75, np.asarray(take["leg_conf"], float)), 1.0, fps), 0, 1)
    g = hampel_np(ground_z - low, _frames(3, fps), 3.0)
    g_fast = gauss_np(g, sm["root_hz"], fps)
    g_slow = gauss_np(g, 0.3, fps)
    vgain = float(prof.get("exaggerate", {}).get("vertical", 1.0))
    lift = w_leg * g_fast + (1 - w_leg) * g_slow + np.asarray(take["airborne"]) * k_scale * vgain
    vert = np.asarray(take["vert"], float) if "vert" in take else np.zeros(n)
    # bounces/crouches seen by the camera; short legs shrink them (k_scale), so the
    # 'vertical' exaggeration gives a cartoony avatar back some of the energy
    lift = lift + (1 - w_leg * 0.5) * vert * k_scale * vgain
    hips_pos = [hip_head + Vector((T_xy[f, 0], T_xy[f, 1], lift[f])) for f in range(n)]
    # Feet that the camera can't see stay planted: if the hips dip (a crouch), bend
    # the knees with IK so the feet stay on the floor instead of sinking through it.
    floor_ank = rig.head[bm["foot_l"]].z
    planted = 0
    for f in range(n):
        if w_leg[f] > 0.95:
            continue
        for s in s_sides:
            hip_j, knee_j, ank, toe, heel = fk_leg(Qs[f], s, hips_pos[f])
            sole = min(ank.z - 0.02, toe.z, heel.z)
            if sole < ground_z - 0.005:
                tgt = Vector((ank.x, ank.y, ank.z + (ground_z - sole)))
                _ik_leg(rig, Qs[f], s, hips_pos[f], tgt, 1.0 - w_leg[f], fk_leg, H)
                planted += 1
    if planted:
        log(f"[retarget] unseen feet kept on the floor (knees bent) in {planted} leg-frames")

    # foot locking: during each contact, pin the ankle where it lands and solve the
    # leg with analytic two-bone IK, so feet don't skate.
    if prof["foot_lock"] and prof["root_motion"]:
        contacts = np.asarray(take["contacts"])
        for si, s in enumerate(s_sides):
            c = contacts[:, si]
            on = c > 0.5
            f = 0
            n_locks = 0
            while f < n:
                if not on[f]:
                    f += 1
                    continue
                e = f
                while e < n and on[e]:
                    e += 1
                if e - f >= _frames(3, fps):
                    pts = [fk_leg(Qs[i], s, hips_pos[i])[2] for i in range(f, e)]
                    pin = sum(pts, Vector()) / len(pts)
                    ramp = _frames(5, fps)
                    for i in range(max(0, f - ramp), min(n, e + ramp)):
                        if f <= i < e:
                            w = min(1.0, (i - f + 1) / ramp, (e - i) / ramp) * 0.5 + 0.5
                        else:
                            d = (f - i) if i < f else (i - e + 1)
                            w = 0.5 * (1 - d / ramp)
                        w = w * w * (3 - 2 * w)      # smoothstep ease in/out
                        _ik_leg(rig, Qs[i], s, hips_pos[i], pin, w, fk_leg, H)
                    n_locks += 1
                f = e
            log(f"[retarget] foot lock {s.upper()}: {n_locks} plants")
    if LIMIT_HITS:
        log(f"[retarget] joint limits engaged: {LIMIT_HITS}")
    log(f"[retarget] arms steered around the head on {n_avoid} arm-frames")
    log(f"[retarget] hand-to-face contact IK active on {n_contact} arm-frames "
        f"(avatar head radius {rig.head_radius:.3f} m)")
    log(f"[retarget] avatar/human leg ratio {k_scale:.2f}, travel "
        f"{np.ptp(T_xy[:, 0]):.2f} x {np.ptp(T_xy[:, 1]):.2f} m, lift {lift.min():+.3f}..{lift.max():+.3f} m")

    # ---------- convert world deltas -> local pose (quaternion per bone per frame)
    driven = set()
    for Q in Qs:
        driven.update(Q.keys())
    local = {}
    for b in rig.order:
        if b not in driven:
            continue
        Rb = rig.R[b]
        Rbi = Rb.inverted()
        arr = np.zeros((n, 4))
        for f in range(n):
            Q = Qs[f]
            p = rig.parent[b]
            qp = I
            while p is not None:     # nearest driven ancestor carries the parent delta
                if p in Q:
                    qp = Q[p]
                    break
                p = rig.parent[p]
            ql = Rbi @ (qp.inverted() @ Q[b]) @ Rb
            arr[f] = (ql.w, ql.x, ql.y, ql.z)
        for f in range(1, n):        # keep quaternions on one hemisphere (no flips)
            if np.dot(arr[f], arr[f - 1]) < 0:
                arr[f] = -arr[f]
        local[b] = arr
    # Final pass on the rotations Blender will actually play back: remove any
    # remaining one-frame spike, then smooth (zero-phase). IK and joint limits can
    # introduce small kinks of their own, and this irons them out.
    sm = prof["smoothing"]
    finger_bones = {b for ch in rig.fingers.values() for b in ch}
    eye_bones = {bm.get("eye_l"), bm.get("eye_r")}
    ex = prof.get("exaggerate", {})
    amp = float(ex.get("motion", 0.0))
    for b, arr in local.items():
        hz = sm["fingers_hz"] if b in finger_bones else sm["eyes_hz"] if b in eye_bones else sm["body_hz"]
        arr = gauss_np(hampel_np(arr, _frames(2, fps), 3.0), hz, fps)
        if amp > 0 and b not in finger_bones and b not in eye_bones:
            # Exaggeration, the animator's way: amplify each bone's deviation from its
            # own slow-moving average. Swings, leans and accents get bigger; the
            # overall pose doesn't drift.
            low = gauss_np(arr, 0.8, fps)
            arr = low + (arr - low) * (1.0 + amp)
        local[b] = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
    Rh = rig.R[hips_b]
    loc = np.array([list(Rh.inverted() @ (hips_pos[f] - hip_head)) for f in range(n)])
    loc = gauss_np(loc, sm["root_hz"], fps)
    return local, loc


def _ik_leg(rig, Q, s, hips_pos, target, w, fk_leg, H):
    """Analytic two-bone IK: move the ankle toward `target` (blend w), keep the knee
    in its current bend plane, keep the foot's world orientation."""
    if w <= 1e-3:
        return
    bm = rig.bm
    th, sh, ft = bm["thigh_" + s], bm["shin_" + s], bm["foot_" + s]
    hip, knee, ank, _, _ = fk_leg(Q, s, hips_pos)
    goal = ank.lerp(target, w)
    l1 = (rig.head[sh] - rig.head[th]).length
    l2 = (rig.head[ft] - rig.head[sh]).length
    d = goal - hip
    dist = min(max(d.length, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
    dn = d.normalized()
    pole = stable_pole(knee - hip, dn, FWD)       # knees bend forward
    a = (l1 * l1 + dist * dist - l2 * l2) / (2 * dist)
    hgt = math.sqrt(max(l1 * l1 - a * a, 0))
    new_knee = hip + dn * a + pole * hgt
    new_ank = hip + dn * dist
    qf = Q[ft]
    rest_th = (rig.tail[th] - rig.head[th]).normalized()
    rest_sh = (rig.tail[sh] - rig.head[sh]).normalized()
    cur_th = Q[th] @ rest_th
    Q[th] = cur_th.rotation_difference(new_knee - hip) @ Q[th]
    cur_sh = Q[sh] @ rest_sh
    Q[sh] = cur_sh.rotation_difference(new_ank - new_knee) @ Q[sh]
    Q[ft] = qf
    if ("toe_" + s) in bm:
        Q[bm["toe_" + s]] = qf


# ============================================================================ shape keys
def face_curves(take, prof, face_obj, log=print):
    n = int(take["n"])
    env = {nm: take["face"][:, i].astype(float) for i, nm in enumerate(take["face_names"])}
    env["tongueOut"] = np.zeros(n)
    vis = take["visemes"]
    for i, v in enumerate(take["viseme_names"]):
        env["v_" + str(v)] = vis[:, i].astype(float)
    bg = prof.get("blink_gain", 1.0)
    env["eyeBlinkLeft"] = np.clip(env["eyeBlinkLeft"] * bg, 0, 1)
    env["eyeBlinkRight"] = np.clip(env["eyeBlinkRight"] * bg, 0, 1)
    gain = prof["lipsync"].get("gain", 1.0)
    mode = prof["lipsync"]["mode"]
    if prof["gaze"]["mode"] in ("shapekeys", "both"):
        g = take["gaze"] * prof["gaze"].get("shape_gain", 1.0)
        env["eyeLookOutLeft"] = np.clip(g[:, 0], 0, 1)
        env["eyeLookInRight"] = np.clip(g[:, 0], 0, 1)
        env["eyeLookInLeft"] = np.clip(-g[:, 0], 0, 1)
        env["eyeLookOutRight"] = np.clip(-g[:, 0], 0, 1)
        for side in ("Left", "Right"):
            env["eyeLookUp" + side] = np.clip(g[:, 1], 0, 1)
            env["eyeLookDown" + side] = np.clip(-g[:, 1], 0, 1)
    keys = face_obj.data.shape_keys.key_blocks
    out = {}
    for sk, expr in prof["shape_keys"].items():
        if sk not in keys:
            continue
        is_vis = isinstance(expr, str) and expr.startswith("v_")
        if is_vis and mode == "arkit":
            continue
        try:
            v = eval_expr(expr, env)
        except Exception as e:
            log(f"[face] skipping {sk!r}: {e}")
            continue
        v = np.broadcast_to(np.asarray(v, float), (n,))
        if is_vis:
            v = v * gain
            if expr == "v_sil":
                continue   # silence = no shape; keying it just fights the other visemes
        out[sk] = np.clip(v, 0, 1)
    return out


# ============================================================================ writing keys
def _channelbag(id_data, action_name, id_type):
    ad = id_data.animation_data or id_data.animation_data_create()
    act = bpy.data.actions.new(action_name)
    ad.action = act
    if hasattr(act, "slots"):
        slot = ad.action_slot
        if slot is None:
            slot = act.slots.new(id_type=id_type, name=id_data.name)
            ad.action_slot = slot
        from bpy_extras import anim_utils
        return act, anim_utils.action_ensure_channelbag_for_slot(act, slot).fcurves
    return act, act.fcurves


def _write_curve(fcurves, path, index, values, frame0, group=None):
    fc = fcurves.new(path, index=index, group_name=group or "")
    n = len(values)
    co = np.empty(2 * n, np.float32)
    co[0::2] = frame0 + np.arange(n)
    co[1::2] = values
    fc.keyframe_points.add(n)
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", np.ones(n, np.int32))  # LINEAR
    fc.update()
    return fc


def write_animation(rig, local, loc, shapes, face_obj, take, frame0=1, name="mocap"):
    """Bulk-write keyframes with foreach_set: roughly 100x faster than calling
    keyframe_insert() once per bone per frame."""
    arm = rig.arm
    act, fcs = _channelbag(arm, f"{name}_body", "OBJECT")
    for b, arr in local.items():
        pb = arm.pose.bones[b]
        pb.rotation_mode = "QUATERNION"
        path = f'pose.bones["{b}"].rotation_quaternion'
        for i in range(4):
            _write_curve(fcs, path, i, arr[:, i], frame0, b)
    hb = rig.bm["hips"]
    for i in range(3):
        _write_curve(fcs, f'pose.bones["{hb}"].location', i, loc[:, i], frame0, hb)
    for pb in arm.pose.bones:        # clear any leftover static pose
        if pb.name not in local:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.location = (0, 0, 0)
    if face_obj is not None and shapes:
        key = face_obj.data.shape_keys
        for kb in key.key_blocks:
            if kb.name in shapes:
                kb.value = 0
        _, sfc = _channelbag(key, f"{name}_face", "KEY")
        for sk, v in shapes.items():
            _write_curve(sfc, f'key_blocks["{sk}"].value', 0, v, frame0, "face")
    sc = bpy.context.scene
    fps = float(take["fps"])
    sc.render.fps = int(round(fps))
    sc.render.fps_base = round(fps) / fps
    sc.frame_start = frame0
    sc.frame_end = frame0 + int(take["n"]) - 1


def attach_accessories(arm, prof, log=print):
    """Parts that live on their own armatures (un-merged ears/hair/tails) get a
    Child Of constraint to the right bone, with the inverse set at rest so nothing
    jumps."""
    for a in prof.get("attach", []):
        coll = bpy.data.collections.get(a["collection"])
        bone = a["bone"]
        if not coll or bone not in arm.data.bones:
            continue
        cnt = 0
        for o in coll.all_objects:
            if o.type != "ARMATURE" or o == arm or o.parent is not None:
                continue
            c = next((c for c in o.constraints if c.type == "CHILD_OF" and c.name == "mocap_attach"), None)
            if c is None:
                c = o.constraints.new("CHILD_OF")
                c.name = "mocap_attach"
            c.target = arm
            c.subtarget = bone
            rest = arm.matrix_world @ arm.data.bones[bone].matrix_local
            c.inverse_matrix = rest.inverted()
            cnt += 1
        log(f"[attach] {cnt} armatures in '{a['collection']}' -> {bone}")


# ============================================================================ top level
_TAKE_STATIC = {"fps", "n", "face_names", "viseme_names", "contact_names", "camera_pitch_deg",
                "human_leg_len", "video", "solver_params"}


def _take_rows(take, idx):
    """The take restricted to frames idx (per-frame arrays sliced, per-clip fields kept)."""
    n = int(take["n"])
    out = {}
    for k, v in take.items():
        a = np.asarray(v)
        out[k] = a[idx] if (k not in _TAKE_STATIC and a.ndim >= 1 and len(a) == n) else v
    out["n"] = len(idx)
    return out


def retarget_causal(rig, take, prof, window_s=3.0, min_frames=8, log=print):
    """retarget(), but every frame sees only the past: for frame t the whole retarget
    (foot lock, ground and root smoothing, the hand-to-face plan, final rotation
    smoothing) runs on the last `window_s` seconds ending at t, and only frame t is kept.
    This is what a live retarget at zero lag can do with today's logic; the stream
    harness uses it so live scores aren't flattered by a retarget that looks ahead.
    Early frames are padded with copies of frame 0 (the past), never with later frames."""
    n = int(take["n"])
    fps = float(take["fps"])
    W = max(min_frames, int(round(window_s * fps)))
    local_out, loc_out = {}, np.zeros((n, 3))
    quiet = lambda *a, **k: None
    import time as _time
    ms = []
    for t in range(n):
        t0 = _time.perf_counter()
        idx = np.arange(max(0, t - W + 1), t + 1)
        if len(idx) < min_frames:
            idx = np.r_[np.zeros(min_frames - len(idx), int), idx]
        local, loc = retarget(rig, _take_rows(take, idx), prof, quiet)
        for b, arr in local.items():
            q = np.asarray(arr[-1], float)
            prev = local_out.setdefault(b, np.zeros((n, 4)))
            if t and np.dot(prev[t - 1], q) < 0:          # one hemisphere across windows
                q = -q
            prev[t] = q
        loc_out[t] = loc[-1]
        for pb in rig.arm.pose.bones:                      # each window starts from the rest pose
            pb.matrix_basis = Matrix.Identity(4)
        ms.append((_time.perf_counter() - t0) * 1e3)
    ms = np.array(ms[min_frames:] or ms)
    log(f"[retarget] causal: {n} frames, each from the {W / fps:.1f} s before it; "
        f"ms/frame p50 {np.percentile(ms, 50):.1f} p95 {np.percentile(ms, 95):.1f}")
    return local_out, loc_out


def apply_take(take_path, profile, frame0=1, log=print, causal_window=0.0):
    take = dict(np.load(take_path, allow_pickle=False))
    arm = bpy.data.objects.get(profile.get("armature") or "") or find_armature()
    rig = Rig(arm, profile)
    missing = [c for c in ("hips", "chest", "head", "upper_arm_l", "forearm_l", "hand_l", "thigh_l",
                           "shin_l", "foot_l") if c not in rig.bm]
    if missing:
        raise RuntimeError(f"Profile is missing required bones: {missing}")
    # retarget against the true rest pose
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    import time
    t0 = time.time()
    if causal_window > 0:
        local, loc = retarget_causal(rig, take, profile, causal_window, log=log)
    else:
        local, loc = retarget(rig, take, profile, log)
    face_obj = bpy.data.objects.get(profile.get("face_mesh") or "")
    shapes = face_curves(take, profile, face_obj, log) if face_obj else {}
    name = os.path.basename(take_path).split(".")[0]
    write_animation(rig, local, loc, shapes, face_obj, take, frame0, name)
    attach_accessories(arm, profile, log)
    log(f"[apply] {int(take['n'])} frames, {len(local)} bones, {len(shapes)} shape keys "
        f"in {time.time() - t0:.1f}s")
    return arm


def setup_preview(arm, profile, out_path, size=(540, 960), engine="BLENDER_WORKBENCH", shot="body"):
    """A simple camera + light for review renders. shot="body" frames the whole
    performance; shot="face" is a close-up that follows the head (for checking
    blinks, gaze and lip sync)."""
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    # Bases like this one hide unused parts with viewport drivers only; mirror that
    # to render visibility so a preview shows exactly what the viewport shows.
    for o in sc.objects:
        ev = o.evaluated_get(dg)
        if o.type == "MESH" and (ev.hide_viewport or not o.visible_get()):
            o.hide_render = True
    hb = arm.pose.bones[profile["bones"]["hips"]]
    headb = arm.pose.bones[profile["bones"]["head"]]
    pts, heads = [], []
    for f in range(sc.frame_start, sc.frame_end + 1, max(1, (sc.frame_end - sc.frame_start) // 30)):
        sc.frame_set(f)
        pts.append(arm.matrix_world @ hb.head)
        heads.append(arm.matrix_world @ headb.head)
    sc.frame_set(sc.frame_start)
    cam_d = bpy.data.cameras.new("MocapPreviewCam")
    cam = bpy.data.objects.new("MocapPreviewCam", cam_d)
    sc.collection.objects.link(cam)
    cam.rotation_euler = (math.radians(90), 0, 0)
    aspect = size[0] / size[1]
    if shot == "face":
        cam_d.lens = 85
        hl = (arm.matrix_world @ headb.bone.tail_local) - (arm.matrix_world @ headb.bone.head_local)
        span = max(hl.length * 2.0, 0.25)            # vertical extent to frame
        dist = span / (36 / 85) / max(1.0, aspect) * 1.0
        cam.location = (0, -dist, 0)
        # follow the head (parented to the head bone's translation only)
        c = cam.constraints.new("COPY_LOCATION")
        c.target, c.subtarget = arm, headb.name
        c.use_offset = True
        c.head_tail = 0.55
    else:
        cam_d.lens = 50
        cam_d.sensor_fit = "AUTO"       # 36 mm maps to the longer image side
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), 0))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(h.z for h in heads)))
        height = hi.z * 1.45 + 0.05                       # head top + margin
        width = (hi.x - lo.x) + height * 0.9              # travel + arm span
        # half-FOV tangents along the image's long and short sides
        t_long = 18 / cam_d.lens
        t_v, t_h = (t_long, t_long * aspect) if aspect < 1 else (t_long / aspect, t_long)
        dist = max(height / 2 / t_v, width / 2 / t_h) * 1.08
        cam.location = ((lo.x + hi.x) / 2, lo.y - dist, height * 0.5)
    sc.camera = cam
    sc.render.engine = engine
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    if engine == "BLENDER_WORKBENCH":
        sh = sc.display.shading
        sh.light = "STUDIO"
        sh.color_type = "TEXTURE"
        sh.show_shadows = False
        sh.show_cavity = True
    else:
        sc.eevee.taa_render_samples = 16
        if not any(o.type == "LIGHT" for o in sc.objects):
            ld = bpy.data.lights.new("MocapKey", "SUN")
            ld.energy = 3
            lo_ = bpy.data.objects.new("MocapKey", ld)
            lo_.rotation_euler = (math.radians(50), 0, math.radians(-30))
            sc.collection.objects.link(lo_)
        if sc.world is None:
            sc.world = bpy.data.worlds.new("MocapWorld")
        sc.world.use_nodes = True
        bg = sc.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.25, 0.27, 0.3, 1)
            bg.inputs[1].default_value = 1.0
    sc.render.filepath = out_path
    try:
        sc.render.image_settings.media_type = "VIDEO"
    except Exception:
        pass
    sc.render.image_settings.file_format = "FFMPEG"
    sc.render.ffmpeg.format = "MPEG4"
    sc.render.ffmpeg.codec = "H264"
    sc.render.ffmpeg.constant_rate_factor = "MEDIUM"
    if shot == "body" and "MocapFloor" not in bpy.data.objects:
        me = bpy.data.meshes.new("MocapFloor")
        me.from_pydata([(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)], [], [(0, 1, 2, 3)])
        fl = bpy.data.objects.new("MocapFloor", me)
        sc.collection.objects.link(fl)
    return cam


def motion_report(arm=None):
    """Print how smooth the animation is: per bone, the largest and 99th-percentile
    rotation per frame. A human limb rarely exceeds ~20 deg/frame at 30 fps; values
    near 180 mean a flip."""
    arm = arm or find_armature()
    ad = arm.animation_data
    if not ad or not ad.action:
        print("[report] no animation")
        return
    from bpy_extras import anim_utils
    cb = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot) if hasattr(ad.action, "slots") else ad.action
    curves = {}
    for fc in cb.fcurves:
        k = len(fc.keyframe_points)
        a = np.empty(2 * k)
        fc.keyframe_points.foreach_get("co", a)
        curves.setdefault(fc.data_path, {})[fc.array_index] = a[1::2]
    rows = []
    for path, c in curves.items():
        if not path.endswith("rotation_quaternion") or len(c) < 4:
            continue
        q = np.stack([c[i] for i in range(4)], 1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        ang = np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1)))
        rows.append((ang.max(), np.percentile(ang, 99), int((ang > 20).sum()), path.split('"')[1]))
    rows.sort(reverse=True)
    allmax = [r[0] for r in rows]
    print(f"[report] bones={len(rows)} worst={max(allmax):.1f} deg/frame, median of per-bone max="
          f"{np.median(allmax):.1f}, frames>20deg total={sum(r[2] for r in rows)}")
    for r in rows[:8]:
        print(f"[report]   {r[3]:16s} max {r[0]:6.1f}  p99 {r[1]:5.1f}  >20deg: {r[2]}")


# ============================================================================ UI (add-on)
class MOCAP_Props(bpy.types.PropertyGroup):
    take: bpy.props.StringProperty(name="Take", subtype="FILE_PATH",
                                   description=".take.npz produced by `mocap run`/`mocap solve`")
    video: bpy.props.StringProperty(name="Video", subtype="FILE_PATH")
    profile: bpy.props.StringProperty(name="Profile", subtype="FILE_PATH")
    tool_dir: bpy.props.StringProperty(name="Mocap folder", subtype="DIR_PATH",
                                       description="Folder containing the mocap package and .venv")
    frame_start: bpy.props.IntProperty(name="Start frame", default=1)
    live_url: bpy.props.StringProperty(name="Live server", default="http://127.0.0.1:8770",
                                       description="A running `python -m mocap.live` (its viewport page's address)")
    live_status: bpy.props.StringProperty(name="Live status", default="")
    garment: bpy.props.StringProperty(name="Clothes", subtype="FILE_PATH",
                                      description=".garment.json from `python -m mocap.garment`: dress the avatar "
                                                  "and run the cloth layer live (empty = no clothes)")


class MOCAP_OT_apply(bpy.types.Operator):
    bl_idname = "mocap.apply_take"
    bl_label = "Apply Take"
    bl_description = "Retarget the take onto the avatar using the profile"

    def execute(self, context):
        p = context.scene.vrc_mocap
        try:
            prof = load_profile(bpy.path.abspath(p.profile)) if p.profile else auto_profile()
            apply_take(bpy.path.abspath(p.take), prof, p.frame_start, log=lambda m: self.report({"INFO"}, m))
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class MOCAP_OT_profile(bpy.types.Operator):
    bl_idname = "mocap.make_profile"
    bl_label = "Auto-detect Profile"
    bl_description = "Detect bones, shape keys and accessories, and save a profile JSON next to the .blend"

    def execute(self, context):
        p = context.scene.vrc_mocap
        prof = auto_profile()
        out = bpy.path.abspath(p.profile) if p.profile else bpy.path.abspath("//mocap_profile.json")
        with open(out, "w") as f:
            json.dump(prof, f, indent=2, ensure_ascii=False)
        p.profile = out
        self.report({"INFO"}, f"Profile written: {out}")
        return {"FINISHED"}


class MOCAP_OT_process_video(bpy.types.Operator):
    bl_idname = "mocap.process_video"
    bl_label = "Track Video"
    bl_description = "Run tracking + solving on the video with the external Python tool (blocks until done)"

    def execute(self, context):
        import subprocess
        p = context.scene.vrc_mocap
        tool = bpy.path.abspath(p.tool_dir) or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        py = os.path.join(tool, ".venv", "bin", "python")
        video = bpy.path.abspath(p.video)
        out = os.path.join(tool, "takes", os.path.splitext(os.path.basename(video))[0] + ".take.npz")
        r = subprocess.run([py, "-m", "mocap", "take", video, "-o", out], cwd=tool, capture_output=True, text=True)
        if r.returncode != 0:
            self.report({"ERROR"}, r.stderr[-500:])
            return {"CANCELLED"}
        p.take = out
        self.report({"INFO"}, f"Take ready: {out}")
        return {"FINISHED"}


class MOCAP_PT_panel(bpy.types.Panel):
    bl_label = "VRC Mocap"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Mocap"

    def draw(self, context):
        p = context.scene.vrc_mocap
        col = self.layout.column()
        col.prop(p, "tool_dir")
        col.prop(p, "video")
        col.operator("mocap.process_video", icon="FILE_MOVIE")
        col.separator()
        col.prop(p, "take")
        col.prop(p, "profile")
        col.operator("mocap.make_profile", icon="ARMATURE_DATA")
        col.prop(p, "frame_start")
        col.separator()
        col.label(text="Live")
        col.prop(p, "live_url")
        col.prop(p, "garment")
        if _LIVE["link"] is None:
            col.operator("mocap.live_start", icon="PLAY")
        else:
            col.operator("mocap.live_stop", icon="PAUSE")
        if p.live_status:
            col.label(text=p.live_status)
        col.operator("mocap.apply_take", icon="PLAY")


# ============================================================================ live link
class LiveLink:
    """Follow a running `python -m mocap.live` server and pose the avatar live.

    Each tick fetches the last ~3 s of solved frames (/window.npz) when there is a new
    one, runs the same retarget as `apply --causal-window` (foot lock, ground, root,
    hand-to-face plan, all from the past only) and poses the bones of the newest frame
    directly: no keyframes. The armature's (and face's) action is set aside while live
    and restored by stop(). Each shown frame is reported back (/avatar) so the viewport
    page and agents can see how far behind the avatar is."""

    def __init__(self, url, prof, log=print, garment=None, fps=10.0):
        self.url, self.prof, self.log = url.rstrip("/"), prof, log
        self.arm = bpy.data.objects.get(prof.get("armature") or "") or find_armature()
        self.rig = Rig(self.arm, prof)
        self.face_obj = bpy.data.objects.get(prof.get("face_mesh") or "")
        attach_accessories(self.arm, prof, lambda *a, **k: None)   # ears/hair/tail follow the rig
        self.last, self.ms, self.error, self.shown = -1, None, None, 0
        self.cloth, self.cloth_ms = None, None
        if garment:                            # clothes + cloth layer (blender/mocap_cloth.py)
            cloth = _cloth_module()
            cloth.live_start(self.arm, prof, garment, fps=fps, log=log)
            self.cloth = cloth
        self.saved = []
        for idb in (self.arm, getattr(getattr(self.face_obj, "data", None), "shape_keys", None)):
            ad = getattr(idb, "animation_data", None) if idb is not None else None
            if ad is not None and ad.action is not None:
                self.saved.append((ad, ad.action))
                ad.action = None

    def _get(self, path, timeout=0.3):
        import urllib.request
        return urllib.request.urlopen(self.url + path, timeout=timeout)

    def tick(self):
        """Show the newest solved frame if there is one. Returns True if it did."""
        import io as _io
        import time as _time
        try:
            r = self._get(f"/window.npz?after={self.last}")
            if r.status == 204:
                return False
            take = dict(np.load(_io.BytesIO(r.read()), allow_pickle=False))
        except Exception as e:                 # server not up yet / restarted: keep trying
            self.error = f"{type(e).__name__}: {e}"
            return False
        self.error = None
        t0 = _time.perf_counter()
        n, min_frames = int(take["n"]), 8
        if n < min_frames:                     # pad with the first frame (the past), never later ones
            take = _take_rows(take, np.r_[np.zeros(min_frames - n, int), np.arange(n)])
        arm = self.arm
        for pb in arm.pose.bones:              # retarget against the true rest pose
            pb.matrix_basis = Matrix.Identity(4)
        local, loc = retarget(self.rig, take, self.prof, lambda *a, **k: None)
        for b, arr in local.items():
            pb = arm.pose.bones[b]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = [float(v) for v in arr[-1]]
        arm.pose.bones[self.rig.bm["hips"]].location = [float(v) for v in loc[-1]]
        if self.face_obj is not None and self.face_obj.data.shape_keys is not None:
            kb = self.face_obj.data.shape_keys.key_blocks
            for sk, v in face_curves(take, self.prof, self.face_obj, lambda *a, **k: None).items():
                kb[sk].value = float(v[-1])
        if self.cloth is not None:             # after the pose: cloth follows this frame's body
            self.cloth_ms = self.cloth.live_tick(self.arm)["total"]
        self.ms = (_time.perf_counter() - t0) * 1e3
        self.last = int(take["frame_seq"])
        self.shown += 1
        try:
            self._get(f"/avatar?frame={self.last}&ms={self.ms:.1f}", timeout=0.2).read()
        except Exception:
            pass
        return True

    def status(self):
        if self.error:
            return f"waiting for {self.url} ({self.error[:60]})"
        if self.ms is None:
            return "waiting for the first solved frame"
        cloth = f" (cloth {self.cloth_ms:.0f})" if self.cloth_ms is not None else ""
        return f"frame {self.last} · retarget {self.ms:.0f} ms{cloth} · {self.shown} shown"

    def stop(self):
        if self.cloth is not None:
            self.cloth.live_stop()
        for ad, act in self.saved:
            ad.action = act
        self.saved = []


_LIVE = {"link": None}


def _cloth_module():
    """blender/mocap_cloth.py, next to this file (run from the repo) or in the tool
    folder's blender/ (installed add-on)."""
    try:
        import mocap_cloth
        return mocap_cloth
    except ImportError:
        pass
    cands = [os.path.dirname(os.path.abspath(__file__))]
    try:
        cands.append(os.path.join(bpy.path.abspath(bpy.context.scene.vrc_mocap.tool_dir), "blender"))
    except Exception:
        pass
    for d in cands:
        if os.path.exists(os.path.join(d, "mocap_cloth.py")):
            sys.path.insert(0, d)
            import mocap_cloth
            return mocap_cloth
    raise RuntimeError("mocap_cloth.py not found: set the Mocap folder")


class MOCAP_OT_live(bpy.types.Operator):
    bl_idname = "mocap.live_start"
    bl_label = "Start Live"
    bl_description = "Follow `python -m mocap.live` and pose the avatar from it live (no keyframes)"
    _timer = None

    def modal(self, context, event):
        link = _LIVE["link"]
        if link is None:
            context.window_manager.event_timer_remove(self._timer)
            return {"CANCELLED"}
        if event.type == "TIMER":
            if link.tick():
                for area in context.screen.areas:
                    if area.type in ("VIEW_3D", "PROPERTIES"):
                        area.tag_redraw()
            context.scene.vrc_mocap.live_status = link.status()
        return {"PASS_THROUGH"}

    def execute(self, context):
        p = context.scene.vrc_mocap
        if _LIVE["link"] is not None:
            self.report({"INFO"}, "Live is already running")
            return {"CANCELLED"}
        try:
            prof = load_profile(bpy.path.abspath(p.profile)) if p.profile else auto_profile()
            _LIVE["link"] = LiveLink(p.live_url, prof, garment=bpy.path.abspath(p.garment) if p.garment else None)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.03, window=context.window)
        wm.modal_handler_add(self)
        p.live_status = "starting"
        return {"RUNNING_MODAL"}


class MOCAP_OT_live_stop(bpy.types.Operator):
    bl_idname = "mocap.live_stop"
    bl_label = "Stop Live"
    bl_description = "Stop following the live server and restore the avatar's animation"

    def execute(self, context):
        if _LIVE["link"] is not None:
            _LIVE["link"].stop()
            _LIVE["link"] = None
        context.scene.vrc_mocap.live_status = "stopped"
        return {"FINISHED"}


CLASSES = (MOCAP_Props, MOCAP_OT_apply, MOCAP_OT_profile, MOCAP_OT_process_video, MOCAP_OT_live,
           MOCAP_OT_live_stop, MOCAP_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.vrc_mocap = bpy.props.PointerProperty(type=MOCAP_Props)


def export_motion(arm, prof, path):
    """Write the avatar's evaluated motion for the overnight judge: per frame, world-space
    head/tail of every profile bone (after IK, foot lock and contacts), plus the head
    sphere carried by the head bone. Units are metres in avatar space."""
    rig = Rig(arm, prof)
    sc = bpy.context.scene
    names = [(c, b) for c, b in rig.bm.items() if b in arm.pose.bones]
    hb = rig.bm.get("head")
    hc_local = (arm.data.bones[hb].matrix_local.inverted() @ rig.head_center) if hb else None
    frames = range(sc.frame_start, sc.frame_end + 1)
    heads = np.zeros((len(frames), len(names), 3), np.float32)
    tails = np.zeros_like(heads)
    xaxes = np.zeros_like(heads)      # each bone's local X: its roll about head->tail
    hcen = np.zeros((len(frames), 3), np.float32)
    mw = arm.matrix_world
    m3 = mw.to_3x3()
    for k, f in enumerate(frames):
        sc.frame_set(f)
        for j, (_c, b) in enumerate(names):
            pb = arm.pose.bones[b]
            heads[k, j] = mw @ pb.head
            tails[k, j] = mw @ pb.tail
            xaxes[k, j] = (m3 @ pb.matrix.to_3x3().col[0]).normalized()
        if hb:
            hcen[k] = mw @ (arm.pose.bones[hb].matrix @ hc_local)
    np.savez_compressed(path, names=np.array([c for c, _ in names]), heads=heads, tails=tails, xaxes=xaxes,
                        head_center=hcen, head_radius=float(rig.head_radius * mw.to_scale().x))
    print(f"[export] {len(frames)} frames, {len(names)} bones -> {path}")


def unregister():
    del bpy.types.Scene.vrc_mocap
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


# ============================================================================ CLI
def _cli(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="vrc_mocap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--take", required=True)
    a.add_argument("--profile")
    a.add_argument("--save")
    a.add_argument("--preview")
    a.add_argument("--preview-engine", default="BLENDER_WORKBENCH")
    a.add_argument("--preview-size", default="540x960")
    a.add_argument("--preview-shot", default="body", choices=["body", "face"])
    a.add_argument("--frame-start", type=int, default=1)
    a.add_argument("--export", help="write evaluated avatar motion (.npz) for the tuner")
    a.add_argument("--causal-window", type=float, default=0.0,
                   help="retarget each frame from only the last N seconds (live, zero lag); 0 = whole take")
    lv = sub.add_parser("live", help="follow a mocap.live server headless (testing): log each frame shown")
    lv.add_argument("--url", default="http://127.0.0.1:8770")
    lv.add_argument("--profile")
    lv.add_argument("--seconds", type=float, default=20)
    lv.add_argument("--garment", help=".garment.json: dress the avatar, cloth layer on")
    lv.add_argument("--render", help="render a still of the avatar at the end (PNG)")
    lv.add_argument("--render-engine", default="BLENDER_WORKBENCH", help="e.g. BLENDER_EEVEE to see the textures")
    pr = sub.add_parser("profile")
    pr.add_argument("--out", required=True)
    sub.add_parser("report")
    args = ap.parse_args(argv)
    if args.cmd == "report":
        motion_report()
        return
    if args.cmd == "live":
        import time as _time
        prof = load_profile(args.profile) if args.profile else auto_profile()
        link = LiveLink(args.url, prof, garment=args.garment)
        t_end = _time.time() + args.seconds
        while _time.time() < t_end:
            if link.tick():
                print(f"[live] {link.status()}", flush=True)
            else:
                _time.sleep(0.01)
        if args.render:
            sc = bpy.context.scene
            sc.frame_start = sc.frame_end = 1
            setup_preview(link.arm, prof, os.path.abspath(args.render), (540, 960), args.render_engine)
            if hasattr(sc.render.image_settings, "media_type"):     # Blender 4.5+: video vs image output
                sc.render.image_settings.media_type = "IMAGE"
            sc.render.image_settings.file_format = "PNG"
            sc.render.filepath = os.path.abspath(args.render)
            bpy.ops.render.render(write_still=True)
            print(f"[live] rendered {args.render}")
        link.stop()
        return
    if args.cmd == "profile":
        prof = auto_profile()
        with open(args.out, "w") as f:
            json.dump(prof, f, indent=2, ensure_ascii=False)
        print(f"[profile] wrote {args.out}: {len(prof['bones'])} bones, {len(prof['fingers'])} fingers, "
              f"{len(prof['shape_keys'])} shape keys, attach={len(prof['attach'])}")
        return
    prof = load_profile(args.profile) if args.profile else auto_profile()
    arm = apply_take(args.take, prof, args.frame_start, causal_window=args.causal_window)
    if args.export:
        export_motion(arm, prof, os.path.abspath(args.export))
    if args.save:
        bpy.context.preferences.filepaths.save_version = 0   # no .blend1 backups of outputs
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.save), copy=True)
        print(f"[apply] saved {args.save}")
    if args.preview:
        w, h = (int(x) for x in args.preview_size.split("x"))
        setup_preview(arm, prof, os.path.abspath(args.preview), (w, h), args.preview_engine, args.preview_shot)
        bpy.ops.render.render(animation=True)
        print(f"[apply] preview rendered: {args.preview}")


if __name__ == "__main__":
    if "--" in sys.argv:
        _cli(sys.argv[sys.argv.index("--") + 1:])
    else:
        register()
