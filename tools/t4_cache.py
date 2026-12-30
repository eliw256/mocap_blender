"""T4 tuning cache: BoT-SORT person boxes, track ids and torso colour histograms per frame, for the BEDLAM TUNING
half only (reviews/mask/t4_split.json). Same tracker settings as the arms, reset per sequence.

  T1_DATA=bedlam .venv-trt/bin/python tools/t4_cache.py      -> out/two_person/bedlam/t4_cache/<seq>.npz"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.two_person_t1 as T  # noqa: E402
from mocap.multi import Matcher  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    T._no_lap()
    from ultralytics import YOLO
    split = json.load(open(os.path.join(HERE, "reviews", "mask", "t4_split.json")))
    d = os.path.join(T.OUT, "t4_cache")
    os.makedirs(d, exist_ok=True)
    y = YOLO(os.path.join(T.REPO, "out", "mask", "models", "yolo11s-seg.pt"))
    for name in split["tune"]:
        p = os.path.join(d, name + ".npz")
        if os.path.exists(p):
            continue
        if getattr(y, "predictor", None) is not None:
            for trk in getattr(y.predictor, "trackers", []) or []:
                trk.reset()
        ids, boxes, hists = [], [], []
        for f, fr in enumerate(T.frames(name)):
            r = y.track(np.ascontiguousarray(fr[..., ::-1]), persist=True, tracker="botsort.yaml", classes=[0],
                        conf=0.25, verbose=False, retina_masks=False)[0]
            n = 0 if r.boxes is None else len(r.boxes)
            i_ = r.boxes.id.cpu().numpy().astype(int) if n and r.boxes.id is not None else np.full(n, -1)
            b_ = r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4))
            h_ = [Matcher.torso_hist(fr, b) for b in b_]
            ids.append(i_)
            boxes.append(b_)
            hists.append(np.stack([h if h is not None else np.full(128, np.nan) for h in h_]) if n else np.zeros((0, 128)))
        off = np.cumsum([0] + [len(i) for i in ids])
        np.savez_compressed(p, off=off, ids=np.concatenate(ids) if ids else np.zeros(0, int),
                            boxes=np.concatenate(boxes) if boxes else np.zeros((0, 4)),
                            hists=np.concatenate(hists).astype(np.float32) if hists else np.zeros((0, 128), np.float32))
        print(name, len(ids), "frames", flush=True)


if __name__ == "__main__":
    main()
