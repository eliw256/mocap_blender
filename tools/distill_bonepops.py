"""Per-bone judge pops over the stream_eval clips: python bonepops.py TAG [TAG ...] (e.g. student head_dec19_base_L1 pipeline)."""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mocap.judge import LIMB_BONES, _unit

W = "/home/eli/Documents/mocap_blender/out/distill/stream_eval"
tags = sys.argv[1:]
clips = sorted({os.path.basename(p)[:-len("_pipeline.motion.npz")] for p in glob.glob(W + "/*_pipeline.motion.npz")})
clips = [c for c in clips if all(os.path.exists(f"{W}/{c}_{t}.motion.npz") for t in tags)]
res = {t: {b: [] for b in LIMB_BONES} for t in tags}
for c in clips:
    for t in tags:
        m = np.load(f"{W}/{c}_{t}.motion.npz", allow_pickle=True)
        names = list(m["names"])
        fps = float(m["fps"]) if "fps" in m.files else 30.0
        k30 = 30.0 / fps
        H, T = m["heads"].astype(np.float64), m["tails"].astype(np.float64)
        for b in LIMB_BONES:
            if b not in names:
                continue
            i = names.index(b)
            d = _unit(T[:, i] - H[:, i])
            ang = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))) / k30
            pop = np.maximum(np.abs(np.diff(ang)) - 6.0, 0)
            res[t][b].append(pop.mean() * fps / 30)
print(f"{len(clips)} clips")
print("bone".ljust(13) + "".join(t[-18:].rjust(20) for t in tags))
for b in LIMB_BONES:
    print(b.ljust(13) + "".join(f"{np.mean(res[t][b]):20.3f}" for t in tags))
print("total".ljust(13) + "".join(f"{sum(np.mean(res[t][b]) for b in LIMB_BONES):20.3f}" for t in tags))
