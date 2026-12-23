"""Blender: the chibi avatar's alpha from the clip's camera, every 3rd frame, for M1 (erase vs costume).

  blender -b skip4D_Chibi_Live.blend --python tools/mask_m1_render.py -- TAKE CAMJSON OUTDIR REPO [STEP]

TAKE / CAMJSON come from tools/mask_m1_lean.py. The camera sits where the avatar's hips are at the person's first
visible frame, minus the person's hips relative to the camera (levelled), with the placement's focal length; the
avatar is scaled to the person's leg length (the weasel-overlay pipeline). Writes OUTDIR/f_####.png (RGBA, frame
numbers 1-based: take frame i is f_{i+1})."""
import importlib.util
import json
import math
import os
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
take, camjson, out, root = args[:4]
step = int(args[4]) if len(args) > 4 else 3
sp = importlib.util.spec_from_file_location("vrc_m1", os.path.join(root, "blender", "vrc_mocap.py"))
vm = importlib.util.module_from_spec(sp)
sys.modules["vrc_m1"] = vm
sp.loader.exec_module(vm)
prof = vm.load_profile(os.path.join(root, "profiles", "skip4d_chibi.json"))
cj = json.load(open(camjson))
arm = vm.apply_take(take, prof, 1, causal_window=0.0)
sc = bpy.context.scene
B = prof["bones"]
th, ft = arm.data.bones[B["thigh_l"]], arm.data.bones[B["foot_l"]]
avatar_leg = (arm.matrix_world @ th.head_local - arm.matrix_world @ ft.head_local).length
s = cj["human_leg_len"] / max(avatar_leg, 1e-3)
arm.scale = tuple(v * s for v in arm.scale)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
for o in sc.objects:
    ev = o.evaluated_get(dg)
    if o.type == "MESH" and (ev.hide_viewport or not o.visible_get()):
        o.hide_render = True
sc.frame_set(cj["first"] + 1)
H0 = arm.matrix_world @ arm.pose.bones[B["hips"]].head
cam_d = bpy.data.cameras.new("ClipCam")
cam_d.sensor_fit, cam_d.sensor_width = "HORIZONTAL", 36.0
cam_d.lens = cj["f_px"] * 36.0 / cj["W"]
cam = bpy.data.objects.new("ClipCam", cam_d)
sc.collection.objects.link(cam)
cam.location = H0 - Vector(cj["P0"])
cam.rotation_euler = (math.radians(90.0 - cj["pitch_deg"]), 0, 0)
sc.camera = cam
engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = cj["W"], cj["H"], 100
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
try:
    sc.eevee.taa_render_samples = 4
except Exception:
    pass
# light and world as the weasel overlay had them (colour only matters for the side-by-side; alpha is the same)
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
sc.frame_start, sc.frame_end, sc.frame_step = 1, cj["frames"], step
sc.render.filepath = os.path.join(out, "f_")
print("[m1 render] scale", round(s, 3), "lens mm", round(cam_d.lens, 1), "frames", cj["frames"], "step", step)
bpy.ops.render.render(animation=True)
