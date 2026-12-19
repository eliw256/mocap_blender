"""Causal One-Euro filter on hand_quat of the head's takes -> Blender -> per-clip judge pops.
python handfilt.py SRC_TAG fcmin beta"""
import concurrent.futures as cf, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mocap import stream, judge
from mocap.filters import slerp

W = "/home/eli/Documents/mocap_blender/out/distill/stream_eval"
src, fcmin, beta = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
tag = f"{src}_hf{fcmin:g}_{beta:g}"


def one_euro_quat(q, fps, fcmin, beta):
    out = q.copy()
    dq_s = 0.0
    for t in range(1, len(q)):
        prev = out[t - 1]
        qt = q[t] if np.dot(q[t], prev) >= 0 else -q[t]
        speed = 2 * np.arccos(np.clip(abs(np.dot(qt, prev)), -1, 1)) * fps          # rad/s, raw vs filtered
        a_d = 1 / (1 + fps / (2 * np.pi * 1.0))
        dq_s = dq_s + a_d * (speed - dq_s)
        fc = fcmin + beta * dq_s
        a = 1 / (1 + fps / (2 * np.pi * fc))
        out[t] = slerp(prev[None], qt[None], np.array([a]))[0]
        out[t] /= np.linalg.norm(out[t])
    return out


def one(clip):
    t = dict(np.load(f"{W}/{clip}_{src}.take.npz", allow_pickle=True))
    fps = float(t["fps"])
    hq = t["hand_quat"].astype(np.float64)
    for s in range(2):
        hq[:, s] = one_euro_quat(hq[:, s], fps, fcmin, beta)
    t["hand_quat"] = hq.astype(np.float32)
    m = stream.blender_motion(t, W, f"{clip}_{tag}")
    return judge.appeal_metrics(m, fps, t)[0]["pops"]


clips = sorted(os.path.basename(p)[:-len(f"_{src}.take.npz")] for p in glob.glob(f"{W}/*_{src}.take.npz"))
with cf.ThreadPoolExecutor(4) as ex:
    pops = list(ex.map(one, clips))
print(tag, len(clips), "clips, pops", round(float(np.mean(pops)), 3))
