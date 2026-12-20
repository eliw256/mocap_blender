"""Training data for the causal temporal head (D4): the frozen student's per-frame outputs over
continuous BEDLAM stretches, with the ground truth.

  .venv-trt/bin/python -m mocap.distill.temporal_data CKPT --split train --frames 700000
  .venv-trt/bin/python -m mocap.distill.temporal_data CKPT --split val --frames 60000

A track is one body in one sequence: its longest run of valid consecutive frames (64 to 300). Crops
use the ground-truth box with tracker-like jitter (a slow drift plus per-frame noise on centre and
size): the student is 40.7 mm on its training scenes but 53.3 mm on held-out ones, so clean boxes on
training scenes would teach the head to trust its input too much. Per frame we store the student's
3D (hip-relative) and 2D points, its 768-d head token and DINOv2's pooled CLS token (fp16), the box (normalised by image size) and
the ground-truth 3D. Shards: out/distill/temporal/<split>/shard_NNN.npz (flat arrays + track offsets).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

from . import bedlam as B
from . import smoke as S
from . import train as T

OUT = os.environ.get("MOCAP_TEMPORAL_DATA", "/home/eli/Documents/mocap_blender/out/distill/temporal")


def tracks_for(scene, min_len=64, max_len=300):
    """[(seq, rows)] per body: the longest run of valid, consecutive frames."""
    L = B.labels_mm(os.path.join(T.SCENES_DIR, scene))
    seq, body, frame, valid = (np.asarray(L[k]) for k in ("seq", "body", "frame", "valid"))
    key = seq.astype(np.int64) * 100 + body
    order = np.lexsort((frame, key))
    starts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, len(order)]
    out = []
    for s0, s1 in zip(starts[:-1], starts[1:]):
        rows = order[s0:s1]
        ok = valid[rows] & (np.r_[1, np.diff(frame[rows])] == 1)
        best, cur = (0, 0), 0
        for i, o in enumerate(ok):
            cur = cur + 1 if o else 0
            if cur > best[1] - best[0]:
                best = (i - cur + 1, i + 1)
        if best[1] - best[0] >= min_len:
            out.append((int(seq[rows[0]]), rows[best[0]:min(best[1], best[0] + max_len)]))
    return out


def jitter(n, rng):
    """Box jitter like a tracker's: AR(1) drift + white noise. Returns (n, 2) centre offset and
    (n,) scale factor, as fractions of the box side."""
    def ar(std, rho=0.95):
        x = np.zeros(n)
        e = rng.normal(0, std * np.sqrt(1 - rho ** 2), n)
        x[0] = rng.normal(0, std)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + e[i]
        return x
    off = np.stack([ar(0.03) + rng.normal(0, 0.015, n), ar(0.03) + rng.normal(0, 0.015, n)], 1)
    scale = 1 + ar(0.04) + rng.normal(0, 0.015, n)
    return off, scale


class Seqs(torch.utils.data.IterableDataset):
    """Worker w streams sequences w, w+W, ...: decodes each clip once, front to back, cropping
    every track's frame as it passes, and yields ("chunk", key, crops, box, gt, frames) every 32
    crops of a track and ("end", key, ...) when the track is complete. No frame is kept after its
    crops are cut (keeping a clip's frames cost ~830 MB per worker)."""

    def __init__(self, jobs, seed, chunk=32):
        self.jobs, self.seed, self.chunk = jobs, seed, chunk

    def __iter__(self):
        cv2.setNumThreads(1)
        wi = torch.utils.data.get_worker_info()
        w, W = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = np.random.default_rng(self.seed + w)
        Ls = {}
        for j in range(w, len(self.jobs), W):
            scene, si, tracks = self.jobs[j]
            if scene not in Ls:
                Ls[scene] = B.labels_mm(os.path.join(T.SCENES_DIR, scene))
            L = Ls[scene]
            at = {}                                     # frame -> [(track, position in track)]
            for t, rows in enumerate(tracks):
                for k, r in enumerate(rows):
                    at.setdefault(int(L["frame"][r]), []).append((t, k))
            jit = [jitter(len(rows), rng) for rows in tracks]
            pend = [{"crops": [], "box": [], "gt": [], "frames": []} for _ in tracks]
            left = [len(rows) for rows in tracks]
            path = os.path.join(T.SCENES_DIR, scene, "mp4", str(L["seq_names"][si]) + ".mp4")
            cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            last, i = max(at), 0
            while i <= last:
                ok, img = cap.read()
                if not ok:
                    break
                for t, k in at.get(i, ()):
                    r = tracks[t][k]
                    img_rgb = img[..., ::-1]
                    side = float(L["scale"][r]) * 200 * jit[t][1][k]
                    c = np.asarray(L["center"][r], np.float64) + jit[t][0][k] * side
                    H, Wd = img.shape[:2]
                    P = np.asarray(L["kp3d"][r], np.float32)
                    q = pend[t]
                    q["crops"].append(B.crop_square(np.ascontiguousarray(img_rgb), c, side, S.RES))
                    q["box"].append([c[0] / Wd, c[1] / H, side / max(Wd, H)])
                    q["gt"].append(P - (P[S.L_HIP] + P[S.R_HIP]) / 2)
                    q["frames"].append(i)
                    left[t] -= 1
                    if len(q["crops"]) == self.chunk or left[t] == 0:
                        yield ("chunk", f"{j}:{t}", np.stack(q["crops"]), np.asarray(q["box"], np.float32),
                               np.stack(q["gt"]), np.asarray(q["frames"]), f"{scene}/{si}")
                        pend[t] = {"crops": [], "box": [], "gt": [], "frames": []}
                    if left[t] == 0:
                        yield ("end", f"{j}:{t}", None, None, None, None, f"{scene}/{si}")
                i += 1
            cap.release()
            for t in range(len(tracks)):                # a clip shorter than its labels: close the track
                if left[t] > 0:
                    q = pend[t]
                    if q["crops"]:
                        yield ("chunk", f"{j}:{t}", np.stack(q["crops"]), np.asarray(q["box"], np.float32),
                               np.stack(q["gt"]), np.asarray(q["frames"]), f"{scene}/{si}")
                    yield ("end", f"{j}:{t}", None, None, None, None, f"{scene}/{si}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--frames", type=int, default=700000, help="target body-frames (whole tracks)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", type=int, default=60000, help="body-frames per shard")
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    out_dir = os.path.join(OUT, a.split)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(7 if a.split == "train" else 8)
    # tracks from every scene of the split, sampled at random up to the frame budget
    all_tr = [(s, si, rows) for s in T.scenes(a.split) for si, rows in tracks_for(s)]
    pick, total = [], 0
    for i in rng.permutation(len(all_tr)):
        if total >= a.frames:
            break
        pick.append(all_tr[i])
        total += len(all_tr[i][2])
    by_seq = {}
    for s, si, rows in pick:
        by_seq.setdefault((s, si), []).append(rows)
    jobs = [(s, si, trs) for (s, si), trs in by_seq.items()]
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]
    print(f"[temporal_data] {a.split}: {len(pick)} tracks, {total} body-frames, {len(jobs)} sequences", flush=True)
    m = S.Student("dinov2_vitb14", dropout=0.1).cuda().eval()
    m.load_state_dict(torch.load(a.ckpt, map_location="cuda")["model"])
    def step(x):
        if x.shape[-1] != m.side:
            x = torch.nn.functional.interpolate(x, size=(m.side, m.side), mode="bilinear", align_corners=False)
        ff = m.bb.forward_features(x)
        h = m.dec(m.query.expand(x.shape[0], -1, -1), m.proj(ff["x_norm_patchtokens"]) + m.pos)[:, 0]
        y = m.out(h).view(-1, m.n, 5)
        return y, h, ff["x_norm_clstoken"]
    step_c = torch.compile(step)

    @torch.no_grad()
    def run(crops):
        s3, s2, tok, cls = [], [], [], []
        for i in range(0, len(crops), 32):
            x = S.to_input(crops[i:i + 32])
            with torch.autocast("cuda", dtype=torch.float16):
                y, h, c = (step_c if len(x) == 32 else step)(x)      # compiled for full batches
            s3.append(y[..., :3].float().cpu().numpy())
            s2.append(y[..., 3:].float().cpu().numpy())
            tok.append(h.half().cpu().numpy())
            cls.append(c.half().cpu().numpy())
        return np.concatenate(s3), np.concatenate(s2), np.concatenate(tok), np.concatenate(cls)

    dl = torch.utils.data.DataLoader(Seqs(jobs, 11 if a.split == "train" else 12), batch_size=None,
                                     num_workers=a.workers, multiprocessing_context="spawn", prefetch_factor=2)
    buf = {k: [] for k in ("s3", "s2", "tok", "cls", "box", "gt", "frame", "track")}
    lens, n_done, shard, t0 = [], 0, 0, time.time()

    def flush():
        nonlocal shard, lens
        if not lens:
            return
        arr = {k: np.concatenate(v) for k, v in buf.items() if k != "track"}
        np.savez(os.path.join(out_dir, f"shard_{shard:03d}.npz"), off=np.r_[0, np.cumsum(lens)],
                 track=np.array(buf["track"]), **arr)
        shard += 1
        for v in buf.values():
            v.clear()
        lens = []
    acc = {}
    for kind, key, crops, box, gt, frames, name in dl:
        if kind == "chunk":
            s3, s2, tok, cls = run(crops)
            a_ = acc.setdefault(key, {k: [] for k in ("s3", "s2", "tok", "cls", "box", "gt", "frame")})
            for k, v in (("s3", s3), ("s2", s2), ("tok", tok), ("cls", cls), ("box", box), ("gt", gt), ("frame", frames)):
                a_[k].append(v)
            n_done += len(crops)
            continue
        a_ = acc.pop(key, None)
        if not a_:
            continue
        for k in a_:
            buf[k].append(np.concatenate(a_[k]))
        buf["track"].append(name)
        lens.append(len(buf["s3"][-1]))
        if sum(lens) >= a.shard:
            flush()
            el = time.time() - t0
            print(f"[temporal_data] {n_done}/{total} body-frames, {n_done / el:.0f}/s, "
                  f"eta {(total - n_done) / max(n_done / el, 1e-9) / 60:.0f} min", flush=True)
    flush()
    print(f"[temporal_data] done: {n_done} body-frames in {(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
