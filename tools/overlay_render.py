"""Blender: the chibi over a clip from the clip's own camera, placed by mocap/mask/overlay.py (M1b).

  blender -b skip4D_Chibi_Live.blend --python tools/overlay_render.py -- TAKE OVERLAY_JSON OUTDIR REPO STEP SCALE ANCHOR [probe]

SCALE: leg (avatar legs = the person's legs, as M1) | chain (ankle-to-head length along the body = the person's).
ANCHOR: hips (avatar hips on the person's hips) | mid (the middle of the avatar's ankles-to-head on the person's).
The camera sits at the origin with the clip's pitch; each frame the armature is moved so the anchor lands on the
person's (camera-space placement, no world smoothing or re-grounding). Writes OUTDIR/f_####.png (RGBA, frame
numbers 1-based), or OUTDIR/probe.json with the avatar's joints in the image when 'probe' is given."""
import importlib.util
import json
import math
import os
import sys

import bpy
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
take, ojson, out, root, step, scale_mode, anchor = a[:7]
probe = len(a) > 7 and a[7] == "probe"
step = int(step)
sp = importlib.util.spec_from_file_location("vrc_m1b", os.path.join(root, "blender", "vrc_mocap.py"))
vm = importlib.util.module_from_spec(sp)
sys.modules["vrc_m1b"] = vm
sp.loader.exec_module(vm)
prof = vm.load_profile(os.path.join(root, "profiles", "skip4d_chibi.json"))
oj = json.load(open(ojson))
arm = vm.apply_take(take, prof, 1, causal_window=0.0)
sc = bpy.context.scene
B = prof["bones"]
bones = arm.data.bones


def rest(name):
    return arm.matrix_world @ bones[B[name]].head_local


leg = ((rest("thigh_l") - rest("shin_l")).length + (rest("shin_l") - rest("foot_l")).length)
hipmid = (rest("thigh_l") + rest("thigh_r")) / 2
headc = (arm.matrix_world @ bones[B["head"]].head_local + arm.matrix_world @ bones[B["head"]].tail_local) / 2
chain = leg + (rest("neck") - hipmid).length + (headc - rest("neck")).length
s = (oj["human_leg_len"] / max(leg, 1e-3)) if scale_mode == "leg" else (oj["body_chain"] / max(chain, 1e-3))
arm.scale = tuple(v * s for v in arm.scale)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
for o in sc.objects:
    ev = o.evaluated_get(dg)
    if o.type == "MESH" and (ev.hide_viewport or not o.visible_get()):
        o.hide_render = True
pb = arm.pose.bones
n = oj["frames"]


def world(name, tail=False):
    b = pb[B[name]]
    return arm.matrix_world @ (b.tail if tail else b.head)


def anchor_now(i):
    if anchor == "hips" or not oj.get("feet_in", [True] * n)[i]:      # feet out of frame: their place is a guess
        return world("hips")
    hc = (world("head") + world("head", True)) / 2
    ank = (world("foot_l") + world("foot_r")) / 2
    return (hc + ank) / 2


# where the armature has to be each frame for the anchor to land on the person (pose does not depend on it)
base = arm.location.copy()
raw = []
for f in range(1, n + 1):
    sc.frame_set(f)
    i = f - 1
    use_hips = anchor == "hips" or not oj.get("feet_in", [True] * n)[i]
    tgt = Vector(oj["hips"][i]) if use_hips else (Vector(oj["head"][i]) + Vector(oj["ankles"][i])) / 2
    raw.append(arm.location + (tgt - anchor_now(i)))
    arm.location = raw[-1]
# causal One-Euro on that position (past frames only): steady when still, follows fast moves; restarts when the
# avatar reappears (no glide in)
mc, beta = float(os.environ.get("OVL_MINCUT", "1.5")), float(os.environ.get("OVL_BETA", "0.7"))
show = oj["show"]


def _alpha(cut, fps=30.0):
    return 1.0 / (1.0 + fps / (2 * math.pi * cut))


x = dx = None
for f in range(1, n + 1):
    v = raw[f - 1]
    if mc <= 0:
        loc = v
    elif x is None or not show[f - 2] or not show[f - 1]:
        x, dx, loc = v.copy(), Vector((0, 0, 0)), v
    else:
        d = (v - x) * 30.0
        dx = dx + _alpha(1.0) * (d - dx)
        x = x + _alpha(mc + beta * dx.length) * (v - x)
        loc = x
    arm.location = loc
    arm.keyframe_insert("location", frame=f)
cam_d = bpy.data.cameras.new("ClipCam")
cam_d.sensor_fit, cam_d.sensor_width = "HORIZONTAL", 36.0
cam_d.lens = oj["f_px"] * 36.0 / oj["W"]
cam = bpy.data.objects.new("ClipCam", cam_d)
sc.collection.objects.link(cam)
cam.location = (0, 0, 0)
cam.rotation_euler = (math.radians(90.0 - oj["pitch_deg"]), 0, 0)
sc.camera = cam
engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = oj["W"], oj["H"], 100
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
try:
    sc.eevee.taa_render_samples = 4
except Exception:
    pass
ld = bpy.data.lights.new("Key", "SUN")
ld.energy = 3.0
lo = bpy.data.objects.new("Key", ld)
lo.rotation_euler = (math.radians(50), 0, math.radians(-30))
sc.collection.objects.link(lo)
if sc.world is None:
    sc.world = bpy.data.worlds.new("W")
sc.world.use_nodes = True
bg = sc.world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.6, 0.6, 0.62, 1)
    bg.inputs[1].default_value = 0.8
sc.frame_start, sc.frame_end, sc.frame_step = 1, n, step
print("[m1b render] scale", scale_mode, round(s, 3), "anchor", anchor, "lens mm", round(cam_d.lens, 1), "frames", n)
if probe:
    from bpy_extras.object_utils import world_to_camera_view
    names = ("hips", "head", "neck", "foot_l", "foot_r", "hand_l", "hand_r", "upper_arm_l", "upper_arm_r")
    res = {"frames": [], "names": list(names) + ["head_tail"], "show": oj["show"]}
    for f in range(1, n + 1):
        sc.frame_set(f)
        pts = [world(k) for k in names] + [world("head", True)]
        res["frames"].append([[q.x * oj["W"], (1 - q.y) * oj["H"], q.z] for q in (world_to_camera_view(sc, cam, p) for p in pts)])
    json.dump(res, open(os.path.join(out, "probe.json"), "w"))
    print("[m1b render] probe written")
else:
    sc.render.filepath = os.path.join(out, "f_")
    bpy.ops.render.render(animation=True)
