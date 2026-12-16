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
  * the rig in its rest pose, no action
  * everything unused removed: the customization menu (UI rig, sliders, UI assets) and the
    variants it hides (other ears, tails, hairstyles, cheeks, outfits) with their armatures,
    the camera, shape keys that are zero and not driven by the mocap profile, and then all
    orphaned meshes, materials, images and actions. Drivers on what stays are frozen at
    their current value first (they all read the menu), so the look doesn't change.
    Other add-ons' leftover scene settings are dropped.
  * Blender's default UI layout: the avatar is brought into a factory-settings file,
    with the 3D view in Material Preview, framed on the avatar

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

    clean(prof, arm)
    bpy.context.preferences.filepaths.save_version = 0
    tmp = out + ".tmp.blend"
    bpy.ops.wm.save_as_mainfile(filepath=tmp, compress=True)
    try:
        fresh_ui(tmp, out, a, prof)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"[setup] saved {out}")


def _keep_set(arm):
    """What the live avatar needs: the rig, every mesh that shows, and what they hang on."""
    menu = bpy.data.collections.get("CUSTOMIZATION MENU")
    menu_objs = set(menu.all_objects) if menu else set()
    keep = {arm} | {o for o in bpy.context.scene.objects
                    if o.type == "MESH" and o.visible_get() and o not in menu_objs}
    todo = list(keep)
    while todo:
        o = todo.pop()
        deps = [o.parent] + [getattr(m, "object", None) for m in getattr(o, "modifiers", [])]
        deps += [getattr(c, "target", None) for c in o.constraints]
        for d in deps:
            if d is not None and isinstance(d, bpy.types.Object) and d not in keep and d not in menu_objs:
                keep.add(d)
                todo.append(d)
    return keep


def clean(prof, arm):
    dg = bpy.context.evaluated_depsgraph_get()
    keep = _keep_set(arm)
    # freeze the drivers on what stays (they read the customization menu, which goes)
    frozen = 0
    for o in keep:
        for idb in (o, o.data, getattr(getattr(o, "data", None), "shape_keys", None)):
            ad = getattr(idb, "animation_data", None) if idb is not None else None
            if ad is None:
                continue
            for fc in list(ad.drivers):
                try:
                    v = idb.evaluated_get(dg).path_resolve(fc.data_path)
                    v = v[fc.array_index] if hasattr(v, "__len__") and not isinstance(v, str) else v
                    tgt_path, _, attr = fc.data_path.rpartition(".")
                    owner = idb.path_resolve(tgt_path) if tgt_path else idb
                    if hasattr(getattr(owner, attr), "__len__"):
                        getattr(owner, attr)[fc.array_index] = v
                    else:
                        setattr(owner, attr, v)
                except Exception as e:
                    print(f"[setup] could not freeze {idb.name}.{fc.data_path}: {e}")
                ad.drivers.remove(fc)
                frozen += 1
    for o in keep:                                  # what stays shows (hiding drivers are gone)
        o.hide_viewport = o.hide_render = False
        o.hide_set(False)
    gone = [o for o in bpy.data.objects if o not in keep]
    for o in gone:
        bpy.data.objects.remove(o, do_unlink=True)
    # shape keys nobody uses: zero now and not driven by the mocap profile
    driven = set(prof.get("shape_keys", {}))
    dropped = 0
    for o in keep:
        sk = getattr(o.data, "shape_keys", None) if o.type == "MESH" else None
        if sk is None:
            continue
        refs = {kb.relative_key.name for kb in sk.key_blocks}
        for kb in list(sk.key_blocks)[1:]:
            if kb.value == 0 and kb.name not in driven and kb.name not in refs:
                o.shape_key_remove(kb)
                dropped += 1
    # empty collections, then orphaned data of every kind
    for c in list(bpy.data.collections):
        if not c.all_objects:
            bpy.data.collections.remove(c)
    for sc in bpy.data.scenes:                      # other add-ons' leftovers on the scene
        for k in list(sc.keys()):
            if k not in ("vrc_mocap", "cycles"):
                del sc[k]
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    print(f"[setup] kept {len(keep)} objects ({', '.join(sorted(o.name for o in keep if o.type == 'MESH'))}); "
          f"removed {len(gone)} objects, {dropped} unused shape keys; froze {frozen} drivers")


def fresh_ui(src, out, a, prof):
    """Blender's default layout: start from factory settings and bring the avatar in."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(src, link=False) as (data_from, data_to):
        data_to.collections = list(data_from.collections)
    sc = bpy.context.scene
    children = {ch for c in bpy.data.collections for ch in c.children}
    for c in bpy.data.collections:
        if c not in children:
            sc.collection.children.link(c)
    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    for img in bpy.data.images:                     # e.g. "Chibi_Base_color.png.001" -> its file name
        if img.filepath:
            img.name = os.path.basename(img.filepath)
    sys.path.insert(0, HERE)
    import vrc_mocap
    try:
        vrc_mocap.register()
    except ValueError:                              # still registered from before the reset
        pass
    p = sc.vrc_mocap
    p.profile, p.live_url, p.tool_dir = os.path.abspath(a.profile), a.url, ROOT
    arm = bpy.data.objects.get(prof.get("armature") or "") or vrc_mocap.find_armature()
    head = arm.matrix_world @ arm.data.bones[prof["bones"]["head"]].head_local
    from mathutils import Quaternion, Vector
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    r3d = space.region_3d
                    r3d.view_location = Vector((0.0, 0.0, head.z * 0.55))   # the avatar, centred
                    r3d.view_distance = max(1.5, head.z * 2.6)
                    r3d.view_rotation = Quaternion((0.78, 0.62, 0.0, 0.0)).normalized()  # front, slightly above
    bpy.context.view_layer.objects.active = arm
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
