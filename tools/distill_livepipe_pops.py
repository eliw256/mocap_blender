"""Live causal pipeline (incremental solver, all frames, past only) on the stream_eval clips -> motion + pops."""
import concurrent.futures as cf, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = "/home/eli/Documents/mocap_blender/out/distill/stream_eval"

def one(clip):
    from mocap import stream, judge, params
    from mocap.incremental import IncrementalSolver
    params.load({})
    trk, _ = stream.load_clip(clip)
    take, times, first = stream.replay(IncrementalSolver(window=3.0), trk, None, float(trk["fps"]))
    m = stream.blender_motion(take, W, f"{clip}_livepipe")
    return clip, judge.appeal_metrics(m, float(take["fps"]), take)[0]["pops"], float(np.median(times)) * 1e3

clips = sorted(os.path.basename(p)[:-len("_pipeline.motion.npz")] for p in glob.glob(W + "/*_pipeline.motion.npz"))
with cf.ProcessPoolExecutor(4) as ex:
    res = list(ex.map(one, clips))
for r in res: print(r)
print("livepipe pops mean", round(float(np.mean([r[1] for r in res])), 3), "clips", len(res))
