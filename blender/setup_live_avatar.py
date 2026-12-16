"""Build a ready-to-drive copy of the avatar: textured, set up for the live link.

  blender -b skip4D_Chibi_Base_MAMMAL_V1.2.1.blend --python blender/setup_live_avatar.py -- \\
      --out skip4D_Chibi_Live.blend

What it does (the source .blend is never modified; the result is a new file):
  * textures from blender/*.png, packed into the file (it stays self-contained):
      Chibi          -> Chibi_Base_color.png    (body; replaces an image packed from the
                                                 author's machine that doesn't load here)
      Cheeks n Hair  -> CheeksnHair_Master.png  (colour + alpha; the material was untextured)
      Ears n Tails   -> EarsnTails_MAMMAL.png   (colour + alpha; the material was untextured)
  * the Mocap panel's settings filled in: profile (profiles/skip4d_chibi.json), the live
    server (http://127.0.0.1:8770) and the mocap folder
  * separate ears/hair/tail armatures attached to the rig (as the live link does)
  * the rig in its rest pose, no action; 3D views in Material Preview so the textures show

Then: install blender/vrc_mocap.py as an add-on (once), open the new file, run
`python -m mocap.live`, start a session on its page, and press Start Live in the Mocap tab.
"""
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEXTURES = {"Chibi": ("Chibi_Base_color.png", False),
            "Cheeks n Hair": ("CheeksnHair_Master.png", True),
            "Ears n Tails": ("EarsnTails_MAMMAL.png", True)}


def texture_material(mat, path, use_alpha):
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
    if tex is None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (bsdf.location.x - 400, bsdf.location.y)
    img = bpy.data.images.load(path, check_existing=True)
    img.pack()
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if use_alpha:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    print(f"[setup] {mat.name}: {os.path.basename(path)}{' (+alpha)' if use_alpha else ''}")


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "skip4D_Chibi_Live.blend"))
    ap.add_argument("--profile", default=os.path.join(ROOT, "profiles", "skip4d_chibi.json"))
    ap.add_argument("--url", default="http://127.0.0.1:8770")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    if os.path.abspath(bpy.data.filepath) == out:
        sys.exit("refusing to overwrite the source .blend")

    for name, (fname, alpha) in TEXTURES.items():
        mat = bpy.data.materials.get(name)
        if mat is None:
            print(f"[setup] material {name!r} not found; skipped")
            continue
        texture_material(mat, os.path.join(HERE, fname), alpha)
    for img in list(bpy.data.images):           # images nothing uses any more
        if img.users == 0:
            bpy.data.images.remove(img)

    sys.path.insert(0, HERE)
    import vrc_mocap
    vrc_mocap.register()
    prof = vrc_mocap.load_profile(a.profile)
    arm = bpy.data.objects.get(prof.get("armature") or "") or vrc_mocap.find_armature()
    if arm.animation_data is not None:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis.identity()
    vrc_mocap.attach_accessories(arm, prof)
    for sc in bpy.data.scenes:
        p = sc.vrc_mocap
        p.profile, p.live_url, p.tool_dir, p.live_status = os.path.abspath(a.profile), a.url, ROOT, ""

    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
    bpy.context.view_layer.objects.active = arm

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    print(f"[setup] saved {out}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
