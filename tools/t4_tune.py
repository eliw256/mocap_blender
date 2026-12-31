"""T4 tuning on the BEDLAM TUNING half only: replay cached BoT-SORT boxes / ids / colours through T2's logic
(follow the track id + unambiguous re-attach) and through mocap.multi.Gatekeeper over a small grid; objective = box
identity failures at T1's check frame (an avatar's box on the other person, or both avatars' boxes on one person).

  T1_DATA=bedlam .venv-trt/bin/python tools/t4_tune.py      -> out/two_person/bedlam/t4_tune.json"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.two_person_t1 as T  # noqa: E402
from mocap.multi import Gatekeeper, reattach  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def iou(bb, g):
    ix = max(0, min(bb[2], g[2]) - max(bb[0], g[0])) * max(0, min(bb[3], g[3]) - max(bb[1], g[1]))
    u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
    return ix / u if u > 0 else 0.0


def replay(name, info, mode, params):
    z = np.load(os.path.join(T.OUT, "t4_cache", name + ".npz"))
    off, ids, boxes, hists = z["off"], z["ids"], z["boxes"], z["hists"]
    bodies = sorted(info["kp2d"])
    n = len(off) - 1
    track = {b: np.full((n, 4), np.nan) for b in bodies}
    gk = Gatekeeper(T.FPS, **params) if mode == "T4" else None
    tid = {b: None for b in bodies}
    lastc = {}
    for f in range(n):
        B, I, Hh = boxes[off[f]:off[f + 1]], ids[off[f]:off[f + 1]], hists[off[f]:off[f + 1]]
        started = set(gk.av) if gk else {b for b in bodies if tid[b] is not None}
        taken = set()
        for b in bodies:                                            # hand assignment on the first visible frame
            if b in started:
                continue
            g = T.gt_box(info["kp2d"][b][f])
            if g is None:
                continue
            best, bi = None, 0.3
            for j, bb in enumerate(B):
                if j in taken or I[j] < 0:
                    continue
                v = iou(bb, g)
                if v > bi:
                    best, bi = j, v
            if best is not None:
                taken.add(best)
                if gk:
                    gk.add(b, int(I[best]))
                else:
                    tid[b] = int(I[best])
        if gk:
            got = gk.step(B, I, Hh)
            for b, j in got.items():
                track[b][f] = B[j]
            continue
        present = set(int(t) for t in I)
        for b in bodies:                                            # T2: follow the id, unambiguous re-attach
            if tid[b] is None:
                continue
            hit = np.flatnonzero(I == tid[b])
            if not len(hit):
                claimed = {tid[o] for o in bodies if tid[o] is not None}
                lost = [o for o in bodies if tid[o] is not None and tid[o] not in present]
                free = {int(k): bb for k, bb in zip(I, B) if k not in claimed and k >= 0}
                cur = [B[np.flatnonzero(I == tid[o])[0]] for o in bodies if o != b and tid[o] is not None and (I == tid[o]).any()]
                new = reattach(lost, free, {o: lastc[o] for o in lost if o in lastc}, cur)
                if b in new:
                    tid[b] = new[b]
                    hit = np.flatnonzero(I == tid[b])
            if len(hit):
                track[b][f] = B[hit[0]]
                lastc[b] = (B[hit[0]][:2] + B[hit[0]][2:]) / 2
    return track, (gk.stats if gk else {})


def score(seqs, mode, params, info_all, ev):
    fails, stats = 0, {}
    by = {}
    for e in ev:
        by.setdefault(e["name"], []).append(e)
    for name in seqs:
        info = info_all[name]
        track, st = replay(name, info, mode, params)
        for k, v in st.items():
            stats[k] = stats.get(k, 0) + v
        bodies = sorted(info["kp2d"])
        for e in by.get(name, []):
            fc = min(info["frames"] - 1, e["end"] + T.WIN)
            bp = {x: T._box_person(track[x][fc], info, fc, bodies) for x in (e["a"], e["b"])}
            a, b = e["a"], e["b"]
            if bp[a] == b or bp[b] == a or (bp[a] is not None and bp[a] == bp[b]):
                fails += 1
    return fails, stats


def main():
    split = json.load(open(os.path.join(HERE, "reviews", "mask", "t4_split.json")))
    ev = json.load(open(os.path.join(T.OUT, "events.json")))
    info_all = {v["name"]: v for v in T.all_seqs().values()}
    seqs = split["tune"]
    res = {"T2": score(seqs, "T2", {}, info_all, ev)[0], "T4": []}
    print("T2 (tuning half):", res["T2"], flush=True)
    grid = list(itertools.product([5, 10], [0.05, 0.1], [0.25, 0.35], [0.1, 0.2], [3, 15]))
    for K, m, r, tc, la in grid:
        p = {"K": K, "margin": m, "ret": r, "too_close": tc, "learn_after": la}
        f, st = score(seqs, "T4", p, info_all, ev)
        res["T4"].append({"params": p, "fails": f, "stats": st})
        print(p, f, st, flush=True)
    best = min(res["T4"], key=lambda x: (x["fails"], abs(x["params"]["K"] - 10), x["params"]["margin"], -x["params"]["learn_after"]))
    res["chosen"] = best
    json.dump(res, open(os.path.join(T.OUT, "t4_tune.json"), "w"), indent=1)
    print("chosen", best)


if __name__ == "__main__":
    main()
