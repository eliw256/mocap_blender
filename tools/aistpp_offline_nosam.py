"""Offline solver without SAM 3D Body on the AIST++ clips (for mocap.distill.aistpp eval): out/aistpp/work/<clip>_offline_nosam.take.npz."""
import concurrent.futures as cf, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
OUT = "/home/eli/Documents/mocap_blender/out/aistpp/work"

def one(clip):
    from mocap import stream, params
    from mocap.solve import solve_arrays
    p = os.path.join(OUT, f"{clip}_offline_nosam.take.npz")
    if os.path.exists(p):
        return clip
    params.load({})
    trk, _ = stream.load_clip(clip)
    t = solve_arrays(trk, None, log=lambda *a, **k: None, audio=False)
    t.pop("_vis_info", None)
    np.savez(p, joints=t["joints"], camera_pitch_deg=t["camera_pitch_deg"])
    return clip

clips = sorted(json.load(open(os.path.join(OUT, "align.json"))))
with cf.ProcessPoolExecutor(6) as ex:
    for c in ex.map(one, clips):
        print(c, flush=True)
