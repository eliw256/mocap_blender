"""Clothes for the avatar: built from what the video shows, moved by a cloth layer.

Input:  a garment spec (.garment.json from `python -m mocap.garment`) + the avatar.
Output: garment meshes on the avatar that follow the body every frame, offline
        (baked to a point cache) or live (alongside the Start Live link).

    blender -b avatar.blend --python blender/mocap_cloth.py -- bake \
        --garment takes/clip.garment.json --take takes/clip.take.npz \
        --profile profiles/skip4d_chibi.json --save out/clip_cloth.blend --metrics m.json

How the clothes are made
------------------------
The spec says, in body terms, what the person wears: sleeves to 0.3 of the way down
the arm, pants to the ankle, a skirt or not, two colours. The avatar's own skin
already has those landmarks: every vertex is weighted to bones, so we know which
vertices are upper arm, forearm, thigh... and how far down the limb each one sits.
A top is the torso + the arm vertices up to the sleeve length, lifted off the skin
along the normals; pants the same on the legs. A skirt can't be cut from the body
(it spans the legs), so it is a tube built around the hips, wide enough to clear
the thighs at every height. Any avatar with a standard profile works; no garment
assets ship with the tool.

The cloth layer
---------------
Every garment vertex has a *target*: where plain skinning (the same linear blend
skinning Blender's Armature modifier does) would put it. Tight clothes stay near
their target; loose parts (a skirt, the hem of a top) swing free inside a
per-vertex radius. Between targets a small position-based solver runs:
Verlet integration with gravity, edge-length constraints, push-out from capsules
around the body's bones, and the radius clamp to the target. The clamp is what
makes it safe live: whatever the tracker does, no vertex can ever be further than
its radius from where the skin says it belongs, so it can't explode or drift.

Everything in the numpy core below runs outside Blender too (tests, the NeDO
comparison in `mocap/cloth_eval.py`).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])       # Blender is Z-up


# ============================================================================ numpy core
def edges_of(faces):
    """Unique undirected edges of a triangle list, and bending pairs (the two
    vertices opposite each interior edge)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    opp = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    key = np.sort(e, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, opp = key[order], opp[order]
    same = np.all(key[1:] == key[:-1], 1)
    bend = np.stack([opp[:-1][same], opp[1:][same]], 1)
    uniq = np.unique(key, axis=0)
    return uniq, bend


def lbs(rest_h, weights_idx, weights_w, mats):
    """Linear blend skinning. rest_h (V,4) homogeneous rest positions; weights as
    (V,K) bone index + weight (normalised); mats (B,4,4) rest->posed per bone."""
    M = np.einsum("vk,vkij->vij", weights_w, mats[weights_idx])
    return np.einsum("vij,vj->vi", M, rest_h)[:, :3]


def capsule_push(x, a, b, r):
    """Push points out of capsules (a, b, r): returns the corrected points and how
    many were inside (deeper than 1 mm) before the push."""
    ab = b - a                                        # (C,3)
    denom = np.maximum((ab * ab).sum(1), 1e-12)
    t = np.clip(np.einsum("vcj,cj->vc", x[:, None, :] - a[None], ab) / denom, 0, 1)
    p = a[None] + t[..., None] * ab[None]             # (V,C,3) closest points
    d = x[:, None, :] - p
    dist = np.linalg.norm(d, axis=2)
    pen = r[None] - dist                              # > 0: inside
    deep = pen.max(1)
    inside = pen > 0
    if not inside.any():
        return x, int((deep > 1e-3).sum())
    c = np.argmax(pen, 1)                             # the deepest capsule per point
    rows = np.flatnonzero(inside[np.arange(len(x)), c])
    dd = d[rows, c[rows]]
    nn = dd / np.maximum(dist[rows, c[rows]], 1e-9)[:, None]
    x = x.copy()
    x[rows] = p[rows, c[rows]] + nn * r[c[rows]][:, None]
    return x, int((deep > 1e-3).sum())


class ClothSim:
    """Position-based cloth that follows a skinned target.

    pin (V,) 1 = glued to the target, 0 = free; radius (V,) how far a vertex may
    stray from its target (the safety clamp); fps the frame rate of targets.
    Substeps are chosen so each is at most 1/60 s, whatever the frame rate."""

    def __init__(self, rest, faces, pin, radius, fps, substeps=None, iters=3,
                 damping=0.985, bend=0.3, gravity=GRAVITY, max_h=1 / 60):
        self.faces = np.asarray(faces, np.int64)
        self.edges, self.bend_pairs = edges_of(self.faces)
        self.L0 = np.linalg.norm(rest[self.edges[:, 1]] - rest[self.edges[:, 0]], axis=1)
        pairs = np.concatenate([self.edges, self.bend_pairs])
        self.pi, self.pj = pairs[:, 0], pairs[:, 1]
        self.P0 = np.linalg.norm(rest[self.pj] - rest[self.pi], axis=1)
        self.k = np.r_[np.ones(len(self.edges)), np.full(len(self.bend_pairs), bend)]
        self.pin = np.clip(np.asarray(pin, float), 0, 1)
        self.radius = np.asarray(radius, float)
        self.n = len(rest)
        inv_m = np.maximum(1.0 - self.pin, 0.0) + 1e-4
        wi, wj = inv_m[self.pi], inv_m[self.pj]
        cnt = np.maximum(np.bincount(self.pi, minlength=self.n) + np.bincount(self.pj, minlength=self.n), 1)
        relax = 1.6                                        # over-relaxed Jacobi
        ci = self.k * wi / (wi + wj) * relax / cnt[self.pi]
        cj = self.k * wj / (wi + wj) * relax / cnt[self.pj]
        # one bincount over the flattened (V*3) array does all the scatter-adds
        ax = np.arange(3)
        self.sc_idx = np.concatenate([(self.pi[:, None] * 3 + ax).ravel(), (self.pj[:, None] * 3 + ax).ravel()])
        self.sc_w = np.concatenate([np.repeat(ci, 3), -np.repeat(cj, 3)])
        self.substeps = substeps or max(1, int(np.ceil(1.0 / fps / max_h - 1e-3)))
        self.h = 1.0 / fps / self.substeps
        self.iters, self.damping = iters, damping
        self.g = np.asarray(gravity, float)
        self.grav = self.g * self.h * self.h * (1.0 - self.pin)[:, None]
        self.pull = (self.pin ** 2)[:, None] * 0.5
        # Tethers (long-range attachments): a loose vertex may never be further from
        # its nearest glued vertex than at rest. Cheap, and it is what stops a long
        # hanging skirt from stretching under gravity with only a few iterations.
        glued = np.flatnonzero(self.pin >= 0.99)
        loose = np.flatnonzero(self.pin < 0.99)
        self.t_v = self.t_a = self.t_d = np.empty(0, np.int64)
        if len(glued) and len(loose):
            d = np.linalg.norm(rest[loose, None] - rest[glued][None], axis=2)
            k = np.argmin(d, 1)
            self.t_v, self.t_a, self.t_d = loose, glued[k], d[np.arange(len(loose)), k] * 1.02
        self.x = self.xp = self.target = None
        self.caps = None
        self.stats = {}

    def _tether(self, x):
        if not len(self.t_v):
            return x
        d = x[self.t_v] - x[self.t_a]
        L = np.sqrt(np.einsum("ij,ij->i", d, d)) + 1e-12
        over = L > self.t_d
        if over.any():
            v = self.t_v[over]
            x[v] = x[self.t_a[over]] + d[over] * (self.t_d[over] / L[over])[:, None]
        return x

    def reset(self, target, caps=None):
        self.x = target.copy()
        self.xp = target.copy()
        self.target = target.copy()
        self.caps = caps

    def _project(self, x):
        d = x[self.pj] - x[self.pi]
        L = np.sqrt(np.einsum("ij,ij->i", d, d)) + 1e-12
        c = (d * ((L - self.P0) / L)[:, None]).ravel()
        x += np.bincount(self.sc_idx, np.concatenate([c, c]) * self.sc_w, self.n * 3).reshape(-1, 3)
        return x

    def step(self, target, caps=None):
        """Advance one frame to a new skinned target (V,3) and body capsules
        (a (C,3), b (C,3), r (C,)). Returns the cloth positions (V,3)."""
        t0 = time.perf_counter()
        if self.x is None:
            self.reset(target, caps)
            return self.x
        prev_t, prev_c = self.target, self.caps if self.caps is not None else caps
        pen = 0
        for s in range(1, self.substeps + 1):
            u = s / self.substeps
            tgt = prev_t + (target - prev_t) * u
            x = self.x + (self.x - self.xp) * self.damping + self.grav
            self.xp = self.x
            x += (tgt - x) * self.pull                               # soft pull home
            for _ in range(self.iters):
                x = self._project(x)
                x = self._tether(x)
            if caps is not None:
                cap = tuple(pc + (cc - pc) * u for pc, cc in zip(prev_c, caps))
                x, pen = capsule_push(x, *cap)
            off = x - tgt                                             # the safety clamp
            dist = np.sqrt(np.einsum("ij,ij->i", off, off))
            far = dist > self.radius
            if far.any():
                x[far] = tgt[far] + off[far] * (self.radius[far] / dist[far])[:, None]
            self.x = x
        self.target, self.caps = target, caps
        self.stats = {"ms": (time.perf_counter() - t0) * 1e3, "inside_before_push": pen}
        return self.x


def cloth_metrics(x, faces, edges, L0, target, pin, caps=None):
    """Numbers for one frame: stretch (edge length / rest), how far loose parts move
    off the skin (secondary motion), points left inside the body."""
    L = np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1)
    ratio = L / np.maximum(L0, 1e-9)
    loose = pin < 0.5
    out = {"stretch_p99": float(np.quantile(ratio, 0.99)), "stretch_max": float(ratio.max()),
           "swing_mm": float(np.linalg.norm(x - target, axis=1)[loose].mean() * 1e3) if loose.any() else 0.0}
    if caps is not None:
        _, inside = capsule_push(x, *caps)
        out["inside_frac"] = inside / len(x)
    return out


def write_pc2(path, frames, fps=30.0):
    """Point cache (.pc2) for Blender's Mesh Cache modifier. frames (N,V,3), object space."""
    frames = np.asarray(frames, np.float32)
    n, v = frames.shape[:2]
    import struct
    with open(path, "wb") as f:
        f.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, v, 0.0, 1.0, n))
        f.write(frames.tobytes())


# ============================================================================ Blender side
def _bpy():
    import bpy
    return bpy


def body_regions(body, arm, prof):
    """Per vertex of the body mesh: dominant region name, and skin weights (V,K)."""
    canon = {v: k for k, v in prof["bones"].items()}
    gname = {g.index: g.name for g in body.vertex_groups}
    deform = {b.name for b in arm.data.bones if b.use_deform}
    bone_names = [b.name for b in arm.data.bones]
    bidx = {n: i for i, n in enumerate(bone_names)}
    V, K = len(body.data.vertices), 4
    wi = np.zeros((V, K), np.int64)
    ww = np.zeros((V, K))
    region = np.empty(V, object)
    for v in body.data.vertices:
        gs = [(g.weight, gname[g.group]) for g in v.groups if gname.get(g.group) in deform and g.weight > 0]
        gs.sort(reverse=True)
        gs = gs[:K]
        tot = sum(w for w, _ in gs) or 1.0
        for k, (w, n) in enumerate(gs):
            wi[v.index, k], ww[v.index, k] = bidx[n], w / tot
        region[v.index] = _region_of(gs[0][1] if gs else "", canon)
    return region, wi, ww, bone_names


def _region_of(name, canon):
    c = canon.get(name)
    n = name.lower()
    if c is None:
        side = "_l" if n.endswith(".l") or ".l." in n else "_r" if n.endswith(".r") or ".r." in n else ""
        if any(k in n for k in ("breast", "belly", "hoodie")):
            c = "chest"
        elif any(k in n for k in ("pelvis", "butt")):
            c = "hips"
        elif any(k in n for k in ("f_", "thumb")):
            c = "hand" + side
        elif any(k in n for k in ("heel", "toe")):
            c = "foot" + side
        else:
            c = "head"
    if c in ("neck", "head", "jaw", "eye_l", "eye_r"):
        return "head"
    if c.startswith("toe"):
        return "foot" + c[-2:]
    return c


def _chain_t(P, a, b, c):
    """Parameter along the polyline a->b->c for points P: 0 at a, 0.5 at b, 1 at c
    (negative before a). Projection onto whichever segment is closer."""
    def proj(p0, p1):
        d = p1 - p0
        t = (P - p0) @ d / max(d @ d, 1e-12)
        q = p0 + np.clip(t, 0, 1)[:, None] * d
        return t, np.linalg.norm(P - q, axis=1)
    t1, d1 = proj(a, b)
    t2, d2 = proj(b, c)
    first = (d1 <= d2) | (t2 < 0)
    return np.where(first, np.minimum(t1, 1) * 0.5, 0.5 + np.clip(t2, 0, None) * 0.5)


def rest_body(body):
    """Body vertices at rest with the current shape-key mix (the avatar's look),
    world space, plus vertex normals."""
    bpy = _bpy()
    mods = [(m, m.show_viewport) for m in body.modifiers]
    for m, _ in mods:
        m.show_viewport = False
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    V = len(me.vertices)
    co = np.empty(V * 3)
    me.vertices.foreach_get("co", co)
    nr = np.empty(V * 3)
    me.vertices.foreach_get("normal", nr)
    ev.to_mesh_clear()
    for m, s in mods:
        m.show_viewport = s
    M = np.array(body.matrix_world)
    co = co.reshape(V, 3) @ M[:3, :3].T + M[:3, 3]
    nr = nr.reshape(V, 3) @ M[:3, :3].T
    nr /= np.maximum(np.linalg.norm(nr, axis=1), 1e-9)[:, None]
    return co, nr


def _bone_world(arm, name, attr="head_local"):
    return np.array(arm.matrix_world @ getattr(arm.data.bones[name], attr))


def build_garments(spec, prof, arm=None, body=None, log=print):
    """Make the garment objects from a spec. Returns a list of Garment records
    (one per mesh) holding what the cloth layer needs."""
    bpy = _bpy()
    arm = arm or bpy.data.objects[prof["armature"]]
    body = body or bpy.data.objects[prof.get("body_mesh") or prof.get("face_mesh") or "Body"]
    region, wi, ww, bone_names = body_regions(body, arm, prof)
    co, nr = rest_body(body)
    bm = prof["bones"]
    H = co[:, 2].max() - co[:, 2].min()
    J = {k: _bone_world(arm, v) for k, v in bm.items()}
    hips_z, waist_z = J["hips"][2], J["spine"][2]
    chest_z = J["chest"][2]
    top, bot = spec["top"], spec["bottom"]
    is_skirt = bot["kind"] == "skirt" or spec.get("dress")

    # arm / leg parameter of every vertex
    t = np.full(len(co), np.nan)
    for s in ("_l", "_r"):
        arm_reg = np.isin(region, [f"shoulder{s}", f"upper_arm{s}", f"forearm{s}", f"hand{s}"])
        t[arm_reg] = _chain_t(co[arm_reg], J[f"upper_arm{s}"], J[f"forearm{s}"], J[f"hand{s}"])
        t[region == f"hand{s}"] = 2.0
        leg_reg = np.isin(region, [f"thigh{s}", f"shin{s}", f"foot{s}"])
        t[leg_reg] = _chain_t(co[leg_reg], J[f"thigh{s}"], J[f"shin{s}"], J[f"foot{s}"])
        t[region == f"foot{s}"] = 2.0
    is_arm = np.zeros(len(co), bool)
    is_leg = np.zeros(len(co), bool)
    for s in ("_l", "_r"):
        is_arm |= np.isin(region, [f"shoulder{s}", f"upper_arm{s}", f"forearm{s}", f"hand{s}"])
        is_leg |= np.isin(region, [f"thigh{s}", f"shin{s}", f"foot{s}"])
    torso = np.isin(region, ["spine", "chest", "hips"])

    hem_z = chest_z + (hips_z - 0.02 * H - chest_z) * float(top.get("hem", 1.0))
    sel_top = (torso & (co[:, 2] >= hem_z)) | (is_arm & (t <= max(float(top["sleeve"]), 0.0) + 1e-6))
    garments = []
    top_name = "dress" if spec.get("dress") else "top"
    garments.append(_shell(f"mocap_{top_name}", co, nr, body, sel_top, wi, ww, bone_names, arm,
                           offset=0.012 * H, rgb=top["rgb"], hem_band=0.06 * H))
    if is_skirt:
        L = float(bot.get("length", 0.5))
        z_bot = _lerp_chain_z(J, L)
        garments.append(_skirt("mocap_skirt", co, region, arm, bone_names, bm, waist_z - 0.02 * H, z_bot,
                               rgb=(top if spec.get("dress") else bot)["rgb"], H=H))
    else:
        sel_bot = (torso & (co[:, 2] < waist_z)) | (is_leg & (t <= float(bot["length"]) + 1e-6))
        garments.append(_shell("mocap_bottom", co, nr, body, sel_bot, wi, ww, bone_names, arm,
                               offset=0.008 * H, rgb=bot["rgb"], hem_band=0.05 * H))
    caps = body_capsules(co, region, arm, bm, bone_names)
    covered = set(region[sel_top].tolist())
    if not is_skirt:
        covered |= set(region[sel_bot].tolist())
    hide_covered_parts(arm, body, prof, covered, log)
    for g in garments:
        g["caps"] = caps
        log(f"[cloth] {g['name']}: {len(g['rest'])} verts, {len(g['faces'])} tris, "
            f"{int((g['pin'] < 0.5).sum())} loose")
    return garments


def hide_covered_parts(arm, body, prof, covered, log=print):
    """Accessory meshes skinned to the rig (fur tufts, chest fluff) would poke
    through the clothes: hide those whose vertices mostly belong to covered regions.
    The originals are only hidden, never deleted (show_covered_parts undoes it)."""
    bpy = _bpy()
    canon = {v: k for k, v in prof["bones"].items()}
    hidden = []
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob == body or ob.name.startswith("mocap_") or ob.hide_render:
            continue
        if not any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers):
            continue
        gname = {g.index: g.name for g in ob.vertex_groups}
        regs = []
        for v in ob.data.vertices:
            gs = max(((g.weight, gname.get(g.group, "")) for g in v.groups), default=(0, ""))
            regs.append(_region_of(gs[1], canon))
        if regs and np.mean([r in covered for r in regs]) > 0.6:
            ob["mocap_hidden_by_cloth"] = True
            ob.hide_render = True
            ob.hide_viewport = True
            hidden.append(ob.name)
    if hidden:
        log(f"[cloth] hidden under the clothes: {', '.join(hidden)}")
    return hidden


def show_covered_parts():
    bpy = _bpy()
    for ob in bpy.data.objects:
        if ob.get("mocap_hidden_by_cloth"):
            ob.hide_render = ob.hide_viewport = False
            del ob["mocap_hidden_by_cloth"]


def _lerp_chain_z(J, L):
    a, b, c = J["thigh_l"][2], J["shin_l"][2], J["foot_l"][2]
    return a + (b - a) * (2 * L) if L <= 0.5 else b + (c - b) * (2 * L - 1)


def _material(name, rgb):
    bpy = _bpy()
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    lin = [((c / 255.0 + 0.055) / 1.055) ** 2.4 for c in rgb]
    m.diffuse_color = (*lin, 1.0)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85
    return m


def _new_object(name, verts, faces, rgb):
    bpy = _bpy()
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    me.materials.append(_material(name, rgb))
    ob["mocap_garment"] = True
    return ob


def _shell(name, co, nr, body, sel, wi, ww, bone_names, arm, offset, rgb, hem_band):
    """A garment cut from the body: the polygons whose vertices are all selected,
    pushed out along the normals. Loose band near open edges (hems, cuffs)."""
    polys = []
    for p in body.data.polygons:
        vs = list(p.vertices)
        if all(sel[v] for v in vs):
            polys.append(vs)
    tris = []
    for vs in polys:
        tris += [[vs[0], vs[k], vs[k + 1]] for k in range(1, len(vs) - 1)]
    tris = np.array(tris, np.int64)
    used = np.unique(tris)
    remap = -np.ones(len(co), np.int64)
    remap[used] = np.arange(len(used))
    faces = remap[tris]
    rest = co[used] + nr[used] * offset
    # distance (along the surface, roughly) to the open border -> hem band
    e, _ = edges_of(faces)
    key = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    uk, cnt = np.unique(key, axis=0, return_counts=True)
    border = np.unique(uk[cnt == 1])
    dist = np.full(len(rest), np.inf)
    if len(border):
        # Dijkstra-free approximation: Euclidean distance to the nearest border vertex
        bp = rest[border]
        for k in range(0, len(rest), 2048):
            dist[k:k + 2048] = np.min(np.linalg.norm(rest[k:k + 2048, None] - bp[None], axis=2), 1)
    loose = np.clip(1.0 - dist / hem_band, 0, 1)      # 1 at the hem, 0 a band inside
    pin = 1.0 - 0.85 * loose
    radius = 0.002 + 0.6 * hem_band * loose
    ob = _new_object(name, rest, faces, rgb)
    return {"name": name, "object": ob, "rest": rest, "faces": faces, "pin": pin, "radius": radius,
            "wi": wi[used], "ww": ww[used], "bone_names": bone_names}


def _skirt(name, co, region, arm, bone_names, bm, z_top, z_bot, rgb, H, n_around=40):
    """A tube around the hips from z_top down to z_bot, as wide as the body needs at
    each height plus a flare. Rigid with the hips at the waistband; free below."""
    sel = np.isin(region, ["hips", "spine", "thigh_l", "thigh_r", "shin_l", "shin_r"])
    P = co[sel]
    hips = bm["hips"]
    c = _bone_world(arm, hips)[:2]
    row_h = 0.015 * H
    n_rows = max(3, int(np.ceil((z_top - z_bot) / row_h)) + 1)
    zs = np.linspace(z_top, z_bot, n_rows)
    ang = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    rel = P[:, :2] - c
    pa = np.arctan2(rel[:, 1], rel[:, 0])
    pr = np.linalg.norm(rel, axis=1)
    bins = ((pa % (2 * np.pi)) / (2 * np.pi) * n_around).astype(int) % n_around
    radii = np.zeros((n_rows, n_around))
    for i, z in enumerate(zs):
        near = np.abs(P[:, 2] - z) < row_h
        r = np.zeros(n_around)
        if near.any():
            np.maximum.at(r, bins[near], pr[near])
        r = np.maximum(r, np.roll(r, 1))
        r = np.maximum(r, np.roll(r, -1))
        radii[i] = r
    radii = np.maximum.accumulate(radii, axis=0)            # never narrower going down
    drop = (z_top - zs)[:, None]
    radii = radii + 0.012 * H + 0.25 * drop                 # clearance + flare
    for i in range(1, n_rows):                               # smooth around the ring
        radii[i] = np.convolve(np.r_[radii[i, -2:], radii[i], radii[i, :2]], np.ones(5) / 5, "valid")
    verts = np.stack([c[0] + radii * np.cos(ang), c[1] + radii * np.sin(ang),
                      np.repeat(zs[:, None], n_around, 1)], -1).reshape(-1, 3)
    faces = []
    for i in range(n_rows - 1):
        for j in range(n_around):
            a, b = i * n_around + j, i * n_around + (j + 1) % n_around
            faces += [[a, a + n_around, b], [b, a + n_around, b + n_around]]
    faces = np.array(faces, np.int64)
    row = np.repeat(np.arange(n_rows), n_around)
    pin = np.clip(1.0 - row / 2.5, 0, 1)                     # waistband rows glued
    radius = 0.003 + (z_top - verts[:, 2]) * 1.2              # the longer, the further it swings
    hi = bone_names.index(hips)
    wi = np.full((len(verts), 4), hi, np.int64)
    ww = np.zeros((len(verts), 4))
    ww[:, 0] = 1.0
    ob = _new_object(name, verts, faces, rgb)
    return {"name": name, "object": ob, "rest": verts, "faces": faces, "pin": pin, "radius": radius,
            "wi": wi, "ww": ww, "bone_names": bone_names}


def body_capsules(co, region, arm, bm, bone_names):
    """Capsules around the bones the clothes can hit, sized from the body vertices
    that belong to each (75th percentile distance to the bone)."""
    caps = []
    for reg in ("hips", "spine", "chest", "thigh_l", "thigh_r", "shin_l", "shin_r",
                "upper_arm_l", "upper_arm_r", "forearm_l", "forearm_r"):
        if reg not in bm:
            continue
        b = arm.data.bones[bm[reg]]
        a_, b_ = _bone_world(arm, bm[reg]), _bone_world(arm, bm[reg], "tail_local")
        P = co[region == reg]
        if len(P) < 8:
            continue
        d = b_ - a_
        t = np.clip((P - a_) @ d / max(d @ d, 1e-12), 0, 1)
        dist = np.linalg.norm(P - (a_ + t[:, None] * d), axis=1)
        # Torso cross-sections are flat ellipses: a round capsule as wide as the
        # body would stick out of the chest, so use the thin direction there.
        r = np.quantile(dist, 0.15 if reg in ("hips", "spine", "chest") else 0.8)
        caps.append((bone_names.index(b.name), a_, b_, r))
    return caps


def pose_matrices(arm, bone_names, fk=False):
    """(B,4,4) world rest->posed matrices for skinning. fk=True computes them from
    the bones' own channels (no depsgraph update: the live path)."""
    A = np.array(arm.matrix_world)
    Ai = np.linalg.inv(A)
    out = np.empty((len(bone_names), 4, 4))
    if not fk:
        for i, n in enumerate(bone_names):
            pb = arm.pose.bones[n]
            out[i] = A @ np.array(pb.matrix) @ np.linalg.inv(np.array(pb.bone.matrix_local)) @ Ai
        return out
    cache = {}

    def posed(b):
        m = cache.get(b.name)
        if m is not None:
            return m
        pb = arm.pose.bones[b.name]
        rest = np.array(b.matrix_local)
        basis = np.array(pb.matrix_basis)
        if b.parent is None:
            m = rest @ basis
        else:
            m = posed(b.parent) @ (np.linalg.inv(np.array(b.parent.matrix_local)) @ rest) @ basis
        cache[b.name] = m
        return m
    for i, n in enumerate(bone_names):
        b = arm.data.bones[n]
        out[i] = A @ posed(b) @ np.linalg.inv(np.array(b.matrix_local)) @ Ai
    return out


class ClothLayer:
    """Garments + one ClothSim each, stepped from the armature's current pose."""

    def __init__(self, garments, fps, substeps=None, iters=3):
        self.g = garments
        for g in garments:
            g["rest_h"] = np.c_[g["rest"], np.ones(len(g["rest"]))]
            # Simulate only what can move: loose vertices and a ring of glued ones
            # around them (which anchor the loose part). The rest just takes the
            # skinned position.
            act = g["pin"] < 0.99
            f = g["faces"]
            ring = np.zeros(len(act), bool)
            ring[f[act[f].any(1)].ravel()] = True
            act |= ring
            idx = np.flatnonzero(act)
            remap = -np.ones(len(act), np.int64)
            remap[idx] = np.arange(len(idx))
            sub_f = remap[f[act[f].all(1)]]
            g["active"] = idx
            g["sim"] = ClothSim(g["rest"][idx], sub_f, g["pin"][idx], g["radius"][idx], fps, substeps, iters)
        caps = garments[0]["caps"]
        self.cap_idx = np.array([c[0] for c in caps])
        self.cap_a = np.array([np.r_[c[1], 1.0] for c in caps])
        self.cap_b = np.array([np.r_[c[2], 1.0] for c in caps])
        self.cap_r = np.array([c[3] for c in caps]) * 0.95
        self.ms = {}

    def capsules(self, mats):
        M = mats[self.cap_idx]
        return (np.einsum("cij,cj->ci", M, self.cap_a)[:, :3],
                np.einsum("cij,cj->ci", M, self.cap_b)[:, :3], self.cap_r)

    def step(self, mats):
        t0 = time.perf_counter()
        caps = self.capsules(mats)
        out = []
        for g in self.g:
            tgt = lbs(g["rest_h"], g["wi"], g["ww"], mats)
            g["target"] = tgt
            x = tgt.copy()
            x[g["active"]] = g["sim"].step(tgt[g["active"]], caps)
            out.append(x)
        self.ms["sim"] = (time.perf_counter() - t0) * 1e3
        self.caps = caps
        return out

    def write(self, positions):
        """Show positions on the garment objects (world space; objects have identity
        transforms and no modifiers)."""
        for g, x in zip(self.g, positions):
            me = g["object"].data
            me.vertices.foreach_set("co", x.astype(np.float32).ravel())
            me.update()


def bake(garments, scene, arm, fps, frame_start, frame_end, out_dir, substeps=None, iters=3, every=1, log=print):
    """Simulate a keyframed take frame by frame; write a .pc2 per garment and hook
    it up with a Mesh Cache modifier. Returns per-frame metrics."""
    layer = ClothLayer(garments, fps / every, substeps, iters)
    frames = [[] for _ in garments]
    rows = []
    bone_names = garments[0]["bone_names"]
    for f in range(frame_start, frame_end + 1, every):     # every=3: a 10 fps camera
        scene.frame_set(f)
        mats = pose_matrices(arm, bone_names)
        pos = layer.step(mats)
        for k, (g, x) in enumerate(zip(garments, pos)):
            frames[k].append(x.copy())
        row = {"frame": f, "ms": layer.ms["sim"]}
        for g, x in zip(garments, pos):
            if "edges" not in g:
                g["edges"], _ = edges_of(g["faces"])
                g["L0"] = np.linalg.norm(g["rest"][g["edges"][:, 1]] - g["rest"][g["edges"][:, 0]], axis=1)
            m = cloth_metrics(x, g["faces"], g["edges"], g["L0"], g["target"], g["pin"], layer.caps)
            row[g["name"]] = m
            sk = cloth_metrics(g["target"], g["faces"], g["edges"], g["L0"], g["target"], g["pin"], layer.caps)
            row[g["name"] + "_skin"] = sk           # plain skinning, no cloth layer
        rows.append(row)
    bpy = _bpy()
    os.makedirs(out_dir, exist_ok=True)
    for g, fr in zip(garments, frames):
        path = os.path.join(out_dir, g["name"] + ".pc2")
        fr = np.array(fr)
        if every > 1:                                 # hold each simulated frame
            fr = np.repeat(fr, every, 0)[:frame_end - frame_start + 1]
        write_pc2(path, fr, fps)
        ob = g["object"]
        mod = ob.modifiers.get("mocap_cloth") or ob.modifiers.new("mocap_cloth", "MESH_CACHE")
        mod.cache_format = "PC2"
        mod.filepath = bpy.path.relpath(path) if bpy.data.filepath else path
        mod.frame_start = frame_start
        mod.forward_axis, mod.up_axis = "POS_Y", "POS_Z"
        g["frames"] = np.array(fr)
    log(f"[cloth] baked {len(rows)} frames, sim {np.median([r['ms'] for r in rows]):.1f} ms/frame (median)")
    return rows


def summarise(rows, garments):
    out = {"frames": len(rows), "sim_ms_p50": float(np.median([r["ms"] for r in rows])),
           "sim_ms_p95": float(np.quantile([r["ms"] for r in rows], 0.95))}
    for g in garments:
        for key in (g["name"], g["name"] + "_skin"):
            ms = [r[key] for r in rows[1:]]
            out[key] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            out[key]["stretch_max"] = float(np.max([m["stretch_max"] for m in ms]))
        out[g["name"]]["verts"] = len(g["rest"])
    return out


# ============================================================================ live hook
_LIVE = {"layer": None}


def live_start(arm, prof, spec_path, fps=10.0, substeps=3, log=print):
    """Live default: 3 substeps (1/30 s at 10 fps), half the cost of the offline 1/60 s
    for a little more stretch (see the card's sweep)."""
    spec = json.load(open(spec_path))
    gs = build_garments(spec, prof, arm, log=log)
    _LIVE["layer"] = ClothLayer(gs, fps, substeps)
    return _LIVE["layer"]


def live_stop():
    """Stop the cloth layer; the garments stay, the hidden accessories come back."""
    _LIVE["layer"] = None
    show_covered_parts()
    bpy = _bpy()
    for ob in list(bpy.data.objects):
        if ob.name.startswith("mocap_") and ob.type == "MESH" and ob.get("mocap_garment"):
            bpy.data.objects.remove(ob, do_unlink=True)


def live_tick(arm):
    """Call after the live link has posed the bones. Uses FK from the channels, so
    no depsgraph update is needed before it."""
    layer = _LIVE["layer"]
    if layer is None:
        return None
    t0 = time.perf_counter()
    mats = pose_matrices(arm, layer.g[0]["bone_names"], fk=True)
    layer.write(layer.step(mats))
    layer.ms["total"] = (time.perf_counter() - t0) * 1e3
    return layer.ms


# ============================================================================ NeDO training data
YUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)   # Blender -> NeDO axes


def training_specs():
    """A spread of garments for training: every kind the reader can output, at
    several lengths. Each garment becomes its own training item."""
    tops = [("tank", 0.0, 1.0), ("tshirt", 0.25, 1.0), ("tshirt", 0.45, 1.0), ("longsleeve", 0.85, 1.0),
            ("longsleeve", 1.0, 1.0), ("tshirt", 0.3, 0.45)]
    bottoms = [("shorts", 0.2), ("shorts", 0.38), ("pants", 0.8), ("pants", 1.0),
               ("skirt", 0.25), ("skirt", 0.45), ("skirt", 0.7)]
    specs = []
    for i in range(max(len(tops), len(bottoms))):
        t, b = tops[i % len(tops)], bottoms[i % len(bottoms)]
        specs.append({"top": {"kind": t[0], "sleeve": t[1], "hem": t[2], "rgb": [200, 200, 200]},
                      "bottom": {"kind": b[0], "length": b[1], "rgb": [60, 60, 70]}, "dress": False})
    specs.append({"top": {"kind": "tank", "sleeve": 0.0, "hem": 1.0, "rgb": [200, 60, 60]},
                  "bottom": {"kind": "skirt", "length": 0.55, "rgb": [200, 60, 60]}, "dress": True})
    return specs


def export_nedo_training(out_dir, prof, takes, log=print):
    """Everything NeDO's trainer needs, for this avatar: the body (rest, skin
    weights, triangles), every take's motion as per-frame bone matrices (small; the
    trainer skins on the GPU), and a set of garments with skin weights and pins."""
    bpy = _bpy()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import vrc_mocap as vm
    arm = bpy.data.objects[prof["armature"]]
    body = bpy.data.objects[prof.get("body_mesh") or prof.get("face_mesh") or "Body"]
    os.makedirs(os.path.join(out_dir, "motions"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "garments"), exist_ok=True)
    for pb in arm.pose.bones:
        pb.matrix_basis = vm.Matrix.Identity(4)
    region, wi, ww, bone_names = body_regions(body, arm, prof)
    co, _ = rest_body(body)
    tris = []
    for p in body.data.polygons:
        vs = list(p.vertices)
        tris += [[vs[0], vs[k], vs[k + 1]] for k in range(1, len(vs) - 1)]
    tris = np.array(tris, np.int64)
    hands = np.isin(region, ["hand_l", "hand_r"])
    to_y = lambda P: P @ YUP[:3, :3].T
    np.savez(os.path.join(out_dir, "body.npz"), rest=to_y(co).astype(np.float32), wi=wi, ww=ww.astype(np.float32),
             triangles=tris, triangles_without_hands=tris[~hands[tris].any(1)], bones=np.array(bone_names))
    # garments, built at rest
    seen = set()
    for spec in training_specs():
        for g in build_garments(spec, prof, arm, body, log=lambda *a: None):
            kind = spec["bottom"]["kind"] if g["name"] != "mocap_top" else spec["top"]["kind"]
            length = spec["bottom"]["length"] if g["name"] != "mocap_top" else (spec["top"]["sleeve"], spec["top"]["hem"])
            key = f"{g['name']}_{kind}_{length}"
            if key in seen:
                continue
            seen.add(key)
            name = f"g{len(seen):02d}_{g['name'].replace('mocap_', '')}_{kind}"
            np.savez(os.path.join(out_dir, "garments", name + ".npz"), rest=to_y(g["rest"]).astype(np.float32),
                     faces=g["faces"], wi=g["wi"], ww=g["ww"].astype(np.float32), pinned=g["pin"] >= 0.99
                     if "skirt" in g["name"] else np.zeros(len(g["rest"]), bool))
    show_covered_parts()
    for ob in list(bpy.data.objects):
        if ob.get("mocap_garment"):
            bpy.data.objects.remove(ob, do_unlink=True)
    log(f"[nedo-data] {len(seen)} garments")
    # motions
    sc = bpy.context.scene
    Yi = np.linalg.inv(YUP)
    for take in takes:
        name = os.path.basename(take).split(".")[0]
        vm.apply_take(take, prof, 1, log=lambda *a: None)
        mats = []
        for f in range(sc.frame_start, sc.frame_end + 1):
            sc.frame_set(f)
            mats.append(YUP @ pose_matrices(arm, bone_names) @ Yi)
        mats = np.array(mats, np.float32)
        np.savez(os.path.join(out_dir, "motions", name + ".npz"), mats=mats,
                 fps=float(sc.render.fps / sc.render.fps_base))
        log(f"[nedo-data] {name}: {len(mats)} frames")


# ============================================================================ CLI
def _cli(argv):
    import argparse
    bpy = _bpy()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import vrc_mocap as vm
    ap = argparse.ArgumentParser(prog="mocap_cloth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bake")
    b.add_argument("--garment", required=True)
    b.add_argument("--take")
    b.add_argument("--profile", required=True)
    b.add_argument("--save")
    b.add_argument("--metrics")
    b.add_argument("--substeps", type=int, default=0, help="0 = steps of at most 1/60 s")
    b.add_argument("--iters", type=int, default=3)
    b.add_argument("--frames", type=int, default=0, help="only the first N frames")
    b.add_argument("--every", type=int, default=1, help="simulate every Nth frame (3: 10 fps, as live)")
    b.add_argument("--nedo-export", help="also write the body + garment sequence for NeDO here")
    b.add_argument("--fk-check", action="store_true", help="compare live FK skinning with Blender's")
    nd = sub.add_parser("nedo-data", help="training data for NeDO on this avatar")
    nd.add_argument("--profile", required=True)
    nd.add_argument("--out", required=True)
    nd.add_argument("takes", nargs="+")
    args = ap.parse_args(argv)
    prof = vm.load_profile(args.profile)
    if args.cmd == "nedo-data":
        export_nedo_training(args.out, prof, args.takes)
        return
    spec = json.load(open(args.garment))
    arm = bpy.data.objects[prof["armature"]]
    sc = bpy.context.scene
    if args.take:
        vm.apply_take(args.take, prof, 1)
    garments = build_garments(spec, prof, arm)
    fps = sc.render.fps / sc.render.fps_base
    end = sc.frame_end if not args.frames else min(sc.frame_end, sc.frame_start + args.frames - 1)
    if args.fk_check:
        sc.frame_set(sc.frame_start + 10)
        a = pose_matrices(arm, garments[0]["bone_names"])
        f = pose_matrices(arm, garments[0]["bone_names"], fk=True)
        print(f"[cloth] FK vs depsgraph pose matrices: max abs diff {np.abs(a - f).max():.2e}")
    rows = bake(garments, sc, arm, fps, sc.frame_start, end,
                os.path.splitext(os.path.abspath(args.save or "out/cloth"))[0] + "_cache",
                args.substeps or None, args.iters, args.every)
    summary = summarise(rows, garments)
    summary.update({"fps": fps / args.every, "substeps": garments[0]["sim"].substeps, "iters": args.iters})
    print(json.dumps(summary, indent=1))
    if args.metrics:
        json.dump(summary, open(args.metrics, "w"), indent=1)
    if args.nedo_export:
        export_nedo(args.nedo_export, garments, prof, arm, sc, sc.frame_start, end, fps)
    if args.save:
        bpy.context.preferences.filepaths.save_version = 0
        sc.frame_set(sc.frame_start)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.save), copy=True)
        print(f"[cloth] saved {args.save}")


def export_nedo(out_dir, garments, prof, arm, sc, f0, f1, fps):
    """Body (skinned Body mesh, every frame) + garments (rest, initial) in the
    layout NeDO's Scene.from_dir reads. Coordinates: NeDO is Y-up, so (x, z, -y)."""
    bpy = _bpy()
    body = bpy.data.objects[prof.get("body_mesh") or prof.get("face_mesh") or "Body"]
    region, wi, ww, bone_names = body_regions(body, arm, prof)
    co, _ = rest_body(body)
    rest_h = np.c_[co, np.ones(len(co))]
    tris = []
    for p in body.data.polygons:
        vs = list(p.vertices)
        tris += [[vs[0], vs[k], vs[k + 1]] for k in range(1, len(vs) - 1)]
    tris = np.array(tris, np.int64)
    hands = np.isin(region, ["hand_l", "hand_r"])
    tris_nh = tris[~hands[tris].any(1)]
    yup = lambda p: np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)
    verts = []
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        verts.append(lbs(rest_h, wi, ww, pose_matrices(arm, bone_names)))
    verts = yup(np.array(verts, np.float32))
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "body.npz"), vertices=verts, body_triangles=tris,
             body_triangles_without_hands=tris_nh, timestamps=np.arange(len(verts)) / fps)
    # garments: initial = the skinned frame-0 target; rest = the built rest shape
    sc.frame_set(f0)
    mats = pose_matrices(arm, bone_names)
    rest, init, faces, comp, att_v, att_b, att_bary, att_off = [], [], [], [], [], [], [], []
    base = 0
    tri_c = co[tris].mean(1)
    for k, g in enumerate(garments):
        r = g["rest"]
        x0 = lbs(np.c_[r, np.ones(len(r))], g["wi"], g["ww"], mats)
        rest.append(r)
        init.append(x0)
        faces.append(g["faces"] + base)
        comp.append(np.full(len(r), k))
        glued = np.flatnonzero(g["pin"] >= 0.99)
        if g["name"] == "mocap_skirt" and len(glued):        # waistband: attach to the body
            near = np.argmin(np.linalg.norm(r[glued, None] - tri_c[None], axis=2), 1)
            att_v.append(glued + base)
            att_b.append(tris[near])
            att_bary.append(np.full((len(glued), 3), 1 / 3))
            att_off.append(np.zeros((len(glued), 3)))
        base += len(r)
    g = {"rest": yup(np.concatenate(rest)).astype(np.float32),
         "cloth_positions": yup(np.concatenate(init)).astype(np.float32),
         "cloth_velocities": np.zeros((base, 3), np.float32),
         "triangles": np.concatenate(faces), "component_id": np.concatenate(comp)}
    if att_v:
        g.update(cloth_vertex_ids=np.concatenate(att_v), body_vertex_ids=np.concatenate(att_b),
                 barycentric=np.concatenate(att_bary).astype(np.float32),
                 local_offset=np.concatenate(att_off).astype(np.float32))
    np.savez(os.path.join(out_dir, "garment.npz"), **g)
    # our own sim on the same frames, for the comparison
    np.savez(os.path.join(out_dir, "pbd.npz"), positions=yup(np.concatenate([gg["frames"] for gg in garments], 1)),
             targets_rest=g["rest"], pin=np.concatenate([gg["pin"] for gg in garments]))
    print(f"[cloth] NeDO scene -> {out_dir}: body {verts.shape}, cloth {base} verts")


if __name__ == "__main__":
    if "--" in sys.argv:
        _cli(sys.argv[sys.argv.index("--") + 1:])
