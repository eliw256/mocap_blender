"""T1 page: the worst crossings as coloured skeletons (truth A green, truth B blue, track A orange, track B magenta),
plus the tracks' masks on the pasted clips. Writes out/two_person/viz/*.mp4 (private page only; never committed).

  T1_DATA=bedlam|pasted|h4d .venv-trt/bin/python tools/two_person_viz.py ARM KIND   (KIND: pose | identity | mask)"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.two_person_t1 as T  # noqa: E402

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28), (0, 11), (0, 12)]
COL = {"gtA": (60, 200, 60), "gtB": (230, 140, 40), "trA": (0, 140, 255), "trB": (220, 60, 220)}   # BGR


def draw(img, p, col, th):
    for a, b in BONES:
        if np.isfinite(p[a]).all() and np.isfinite(p[b]).all():
            cv2.line(img, tuple(np.round(p[a]).astype(int)), tuple(np.round(p[b]).astype(int)), col, th, cv2.LINE_AA)


def pick(arm, kind):
    rows = json.load(open(os.path.join(T.OUT, f"score_rows_{arm}.json")))
    key = {"pose": "pose_fail", "identity": "id_fail", "mask": "pose_fail"}[kind]
    cand = [r for r in rows if r[key]] or rows
    return max(cand, key=lambda r: r["end"] - r["start"])


def render(arm, kind):
    r = pick(arm, kind)
    S = {v["name"]: v for v in T.all_seqs().values()}
    info = S[r["name"]]
    z = np.load(os.path.join(T.OUT, "arms", arm, r["name"] + ".npz"))
    a, b = r["a"], r["b"]
    f0, f1 = max(0, r["start"] - 20), min(info["frames"] - 1, r["end"] + 30)
    yolo = None
    if kind == "mask":
        from mocap.mask import seg as SG
        yolo = SG.YoloPerson()
    od = os.path.join(T.REPO, "out", "two_person", "viz", f"{T.DATA}_{arm}_{kind}")
    os.makedirs(od, exist_ok=True)
    for f, fr in enumerate(T.frames(r["name"])):
        if f < f0:
            continue
        if f > f1:
            break
        img = fr[..., ::-1].copy()
        if yolo is not None:
            for bb, col in ((a, COL["trA"]), (b, COL["trB"])):
                u = z[f"uv_{bb}"][f]
                if np.isfinite(u[0, 0]):
                    person, held = yolo(fr, u)
                    m = np.maximum(person, held) > 127
                    img[m] = (img[m] * 0.55 + np.array(col) * 0.45).astype(np.uint8)
        draw(img, info["kp2d"][a][f], COL["gtA"], 2)
        draw(img, info["kp2d"][b][f], COL["gtB"], 2)
        for bb, col in ((a, COL["trA"]), (b, COL["trB"])):
            u = z[f"uv_{bb}"][f]
            if np.isfinite(u[0, 0]):
                draw(img, u, col, 4)
        ov = r["start"] <= f <= r["end"]
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (25, 24, 21), -1)
        cv2.putText(img, f"{T.DATA} | {arm} | {r['name']} | frame {f}" + ("  OVERLAP" if ov else ""), (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(od, f"{f:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    mp4 = od + ".mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "15", "-pattern_type", "glob", "-i", od + "/*.jpg",
                    "-vf", "scale=960:-2,format=yuv420p", "-c:v", "libx264", "-crf", "26", "-movflags", "+faststart", mp4],
                   check=True)
    print(mp4, r)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
