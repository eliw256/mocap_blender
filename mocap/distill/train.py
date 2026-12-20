"""Train the distilled student on BEDLAM v1 MP4s (body + hands as the take's 75 keypoints).

  .venv-trt/bin/python -m mocap.distill.train --name dec17_short --steps 36000
  .venv-trt/bin/python -m mocap.distill.train --name dec17_short --resume       # continue from last.pt

Student: DINOv2 ViT-B/14 (pretrained) at 378 px + single-pass head (smoke.Student). Three whole
scenes are held out for validation (a close-up, an orbiting camera, a static camera); BEDLAM reuses
body identities across scenes, so this measures new scenes, cameras and motions, not unseen people.
Run folder: out/distill/runs/<name>/ (log.jsonl, last.pt, best.pt). SIGTERM saves last.pt and exits.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import signal
import sys
import time

import cv2
import numpy as np
import torch

from . import bedlam as B
from . import smoke as S

SCENES_DIR = os.path.join(B.ROOT, "scenes")
VAL_SCENES = ["20221019_1_250_highbmihand_closeup_suburb_c", "20221015_3_250_batch01hand_orbit_archVizUI3_time19",
              "20221022_3_250_batch01handhair_static_bigOffice"]
RUNS = "/home/eli/Documents/mocap_blender/out/distill/runs"
RES = S.RES
# horizontal flip: mirror x and swap left/right points (BlazePose pairs, then the two hands)
_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(a, a + 1) for a in range(11, 33, 2)]
FLIP = np.arange(B.N_KP)
for a, b in _PAIRS:
    FLIP[a], FLIP[b] = b, a
FLIP[33:54], FLIP[54:75] = np.arange(54, 75), np.arange(33, 54)
BODY, HANDS = slice(0, 33), slice(33, 75)


def scenes(split):
    all_ = sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(os.path.join(SCENES_DIR, "*/"))
                  if os.path.exists(os.path.join(p, "labels.npz")))
    return [s for s in all_ if (s in VAL_SCENES) == (split == "val")]


def sample(img, L, r, rng, aug):
    """One crop + targets + per-point loss weights (a scene's `mask`, else all 1). aug: jitter the box, flip, colour."""
    c, side = L["center"][r].astype(np.float64), float(L["scale"][r]) * 200
    if aug:
        side *= rng.uniform(0.85, 1.2)
        c = c + rng.uniform(-0.1, 0.1, 2) * side
    crop = B.crop_square(img, c, side, RES)
    P = L["kp3d"][r].astype(np.float32)
    rel = P - (P[S.L_HIP] + P[S.R_HIP]) / 2
    uv = ((L["kp2d"][r] - c) / (side / 2)).astype(np.float32)
    w = np.asarray(L["mask"], np.float32) if "mask" in L else np.ones(B.N_KP, np.float32)
    if aug:
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
            rel, uv = rel[FLIP] * np.array([-1, 1, 1], np.float32), uv[FLIP] * np.array([-1, 1], np.float32)
            w = w[FLIP]
        f = crop.astype(np.float32)
        f = (f - f.mean()) * rng.uniform(0.7, 1.3) + f.mean() * rng.uniform(0.7, 1.3)      # contrast, brightness
        g = f.mean(-1, keepdims=True)
        f = g + (f - g) * rng.uniform(0.6, 1.4)                                           # saturation
        if rng.random() < 0.2:
            k = int(rng.choice([3, 5]))
            f = cv2.GaussianBlur(f, (k, k), 0)
        crop = np.clip(f, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(crop), rel, uv, w


class TrainStream(torch.utils.data.IterableDataset):
    """Each worker: decode a random clip, take up to k body-frames from it, push them through a
    shuffle buffer so a batch mixes many clips."""

    def __init__(self, k=16, buffer=384, seed=0, extra=(), extra_weight=0.0):
        self.k, self.buffer, self.seed = k, buffer, seed
        self.extra, self.extra_weight = list(extra), extra_weight     # real-video scenes (e.g. AIST++), by share of clips

    def __iter__(self):
        cv2.setNumThreads(1)
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + 1000 * (wi.id if wi else 0) + int(time.time()))
        paths = [os.path.join(SCENES_DIR, n) for n in scenes("train")]
        Ls = [B.labels_mm(p) for p in paths]                                  # shared, memory-mapped
        w = np.array([len(L["vrows"]) for L in Ls], float)
        w /= w.sum()
        xLs = [B.labels_mm(p) for p in self.extra]
        xw = np.array([len(L["vrows"]) for L in xLs], float)
        xw = xw / xw.sum() if len(xw) else xw
        buf = []
        while True:
            if xLs and rng.random() < self.extra_weight:
                j = rng.choice(len(xLs), p=xw)
                L, sc = xLs[j], self.extra[j]
            else:
                j = rng.choice(len(paths), p=w)
                L, sc = Ls[j], paths[j]
            i = int(np.searchsorted(L["voff"], rng.integers(len(L["vrows"])), side="right")) - 1   # a sequence, by valid rows
            same = np.asarray(L["vrows"][L["voff"][i]:L["voff"][i + 1]])
            rows = np.sort(rng.choice(same, min(self.k, len(same)), replace=False))
            r0 = rows[0]
            frames = B.read_clip(sc, str(L["seq_names"][int(L["seq"][r0])]), bool(L["rotate"]),
                                 keep=np.asarray(L["frame"][rows]), threads=1)
            for r in rows:
                buf.append(sample(frames[int(L["frame"][r])], L, r, rng, aug=True))
            while len(buf) > self.buffer:
                yield buf.pop(int(rng.integers(len(buf))))


def build_pass(path, stride, k, seed=0):
    """One pass: in every training sequence, the valid rows on every `stride`-th frame, shuffled
    and cut into items of up to k rows (one clip decode each); items shuffled across all scenes.
    Saved flat: item_scene, item_off into rows (item j = rows[item_off[j]:item_off[j+1]])."""
    if os.path.exists(path):
        return np.load(path)
    scene_ix, chunks = [], []
    for si, n in enumerate(scenes("train")):
        L = B.labels_mm(os.path.join(SCENES_DIR, n))
        vr, vo, fr = np.asarray(L["vrows"]), np.asarray(L["voff"]), np.asarray(L["frame"])
        rng = np.random.default_rng(seed + si)
        for i in range(len(vo) - 1):
            rows = vr[vo[i]:vo[i + 1]]
            rows = rows[fr[rows] % stride == 0]
            rng.shuffle(rows)
            for c in range(0, len(rows), k):
                scene_ix.append(si)
                chunks.append(rows[c:c + k])
    order = np.random.default_rng(seed).permutation(len(chunks))
    chunks = [chunks[j] for j in order]
    np.savez(path, item_scene=np.array(scene_ix, np.int16)[order], rows=np.concatenate(chunks),
             item_off=np.r_[0, np.cumsum([len(c) for c in chunks])], scenes=np.array(scenes("train")))
    return np.load(path)


class PassStream(torch.utils.data.IterableDataset):
    """Exactly one pass over build_pass's items; worker w takes items w, w+W, ... (after
    skipping `skip` items in total, for --resume). Ends when the pass is done."""

    def __init__(self, path, skip=0, buffer=192):
        self.path, self.skip, self.buffer = path, skip, buffer

    def __iter__(self):
        cv2.setNumThreads(1)
        wi = torch.utils.data.get_worker_info()
        w, W = (wi.id, wi.num_workers) if wi else (0, 1)
        z = np.load(self.path)
        names, isc, rows, off = list(z["scenes"]), z["item_scene"], z["rows"], z["item_off"]
        Ls = [B.labels_mm(os.path.join(SCENES_DIR, str(n))) for n in names]
        rng = np.random.default_rng(1000 + w)
        buf = []
        for j in range(w + W * (self.skip // W), len(isc), W):
            L, sc = Ls[int(isc[j])], os.path.join(SCENES_DIR, str(names[int(isc[j])]))
            rs = np.sort(rows[off[j]:off[j + 1]])
            frames = B.read_clip(sc, str(L["seq_names"][int(L["seq"][rs[0]])]), bool(L["rotate"]),
                                 keep=np.asarray(L["frame"][rs]), threads=1)
            for r in rs:
                buf.append(sample(frames[int(L["frame"][r])], L, r, rng, aug=True))
            while len(buf) > self.buffer:
                yield buf.pop(int(rng.integers(len(buf))))
        rng.shuffle(buf)
        yield from buf


def collate(items):
    x, y3, y2, w = zip(*items)
    return (torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(y3)), torch.from_numpy(np.stack(y2)),
            torch.from_numpy(np.stack(w)))


def val_set(n_per_scene, path):
    """Fixed validation crops (no augmentation), cached once."""
    if os.path.exists(path):
        z = np.load(path)
        return z["x"], z["y3"], z["y2"]
    rng = np.random.default_rng(123)
    xs, y3s, y2s = [], [], []
    for n in scenes("val"):
        L = S.load_labels(os.path.join(SCENES_DIR, n))
        rows = np.sort(rng.choice(np.flatnonzero(L["valid"]), n_per_scene, replace=False))
        by_seq = {}
        for r in rows:
            by_seq.setdefault(int(L["seq"][r]), []).append(r)
        for si, rs in by_seq.items():
            frames = B.read_clip(os.path.join(SCENES_DIR, n), str(L["seq_names"][si]), bool(L["rotate"]),
                                 last=max(int(L["frame"][r]) for r in rs))
            for r in rs:
                x, a, b, _ = sample(frames[int(L["frame"][r])], L, r, rng, aug=False)
                xs.append(x)
                y3s.append(a)
                y2s.append(b)
    x, y3, y2 = np.stack(xs), np.stack(y3s), np.stack(y2s)
    np.savez(path, x=x, y3=y3, y2=y2)
    return x, y3, y2


@torch.no_grad()
def evaluate(m, val, bs=24):
    m.eval()
    X, Y3, Y2 = val
    P3, P2 = [], []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            p3, p2 = m(S.to_input(X[i:i + bs]))
        P3.append(p3.float().cpu())
        P2.append(p2.float().cpu())
    m.train()
    p3, p2, y3, y2 = torch.cat(P3), torch.cat(P2), torch.from_numpy(Y3), torch.from_numpy(Y2)
    e3 = (p3 - y3).norm(dim=-1) * 1000                   # mm, hip-relative
    e2 = (p2 - y2).norm(dim=-1) * RES / 2                # px at 384
    # hands relative to their own wrist: finger pose, not where the arm put the hand
    hl = lambda p, w: p[:, HANDS] - torch.cat([p[:, w[0]:w[0] + 1].expand(-1, 21, -1), p[:, w[1]:w[1] + 1].expand(-1, 21, -1)], 1)
    eh = (hl(p3, (33, 54)) - hl(y3, (33, 54))).norm(dim=-1) * 1000
    return {"mpjpe_body_mm": round(float(e3[:, BODY].mean()), 1), "mpjpe_hands_mm": round(float(e3[:, HANDS].mean()), 1),
            "hand_local_mm": round(float(eh.mean()), 1), "err2d_body_px": round(float(e2[:, BODY].mean()), 2),
            "err2d_hands_px": round(float(e2[:, HANDS].mean()), 2), "n": len(X)}


def lr_at(step, total, warm, base):
    if step < warm:
        return base * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=36000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bb-lr-mult", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--buffer", type=int, default=192, help="per-worker shuffle buffer (crops)")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-per-scene", type=int, default=700)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", help="start from this checkpoint's model weights (fresh optimiser and schedule)")
    ap.add_argument("--one-pass", type=int, metavar="STRIDE", default=0,
                    help="one pass over every STRIDE-th frame of every training sequence (sets --steps)")
    ap.add_argument("--k", type=int, default=16, help="crops per decoded clip")
    ap.add_argument("--freeze-blocks", type=int, default=0,
                    help="freeze the patch embedding and the first N backbone blocks (2070, batch 12: 6 -> 1.4x)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model for training steps")
    ap.add_argument("--extra-scenes", default="", help="comma-separated extra scene dirs (real video, e.g. AIST++)")
    ap.add_argument("--extra-weight", type=float, default=0.5, help="share of decoded clips from --extra-scenes")
    a = ap.parse_args(argv)
    run = os.path.join(RUNS, a.name)
    os.makedirs(run, exist_ok=True)
    log = open(os.path.join(run, "log.jsonl"), "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    cv2.setNumThreads(1)
    torch.manual_seed(0)
    m = S.Student("dinov2_vitb14", dropout=0.1).cuda().train()
    if a.init and not a.resume:
        m.load_state_dict(torch.load(a.init, map_location="cuda")["model"])
    pass_path = None
    if a.one_pass:
        for n in scenes("train"):
            B.labels_mm(os.path.join(SCENES_DIR, n))
        pass_path = os.path.join(run, "pass_items.npz")
        z = build_pass(pass_path, a.one_pass, a.k)
        a.steps = int(len(z["rows"]) // a.batch)
        n_items = len(z["item_scene"])
    if a.freeze_blocks:
        frozen = list(m.bb.patch_embed.parameters()) + [m.bb.pos_embed, m.bb.cls_token]
        frozen += [q for b in m.bb.blocks[:a.freeze_blocks] for q in b.parameters()]
        for extra in ("register_tokens", "mask_token"):
            if getattr(m.bb, extra, None) is not None:
                frozen.append(getattr(m.bb, extra))
        for q in frozen:
            q.requires_grad_(False)
    fwd = torch.compile(m) if a.compile else m       # checkpoints and validation use m itself
    head = [p for n, p in m.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": head, "lr": a.lr, "base": a.lr},
                             {"params": [q for q in m.bb.parameters() if q.requires_grad], "lr": a.lr * a.bb_lr_mult,
                              "base": a.lr * a.bb_lr_mult}],
                            weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    step, best = 0, float("inf")
    if a.resume and os.path.exists(os.path.join(run, "last.pt")):
        ck = torch.load(os.path.join(run, "last.pt"), map_location="cuda")
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck.get("best", best)
        write({"event": "resumed", "step": step})

    def save(name):
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "best": best, "args": vars(a)}, os.path.join(run, name + ".tmp"))
        os.replace(os.path.join(run, name + ".tmp"), os.path.join(run, name))

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    for n in scenes("train"):                          # memory-mapped labels, once, before the workers
        B.labels_mm(os.path.join(SCENES_DIR, n))
    val = val_set(a.val_per_scene, os.path.join(RUNS, f"val_cache_{a.val_per_scene}.npz"))
    if pass_path:
        write({"event": "one_pass", "stride": a.one_pass, "items": int(n_items), "crops": int(len(z["rows"])),
               "steps": a.steps, "init": a.init})
    write({"event": "start", "step": step, "train_scenes": len(scenes("train")), "val_scenes": scenes("val"),
           "val_crops": len(val[0]), "args": vars(a)})
    # spawn, not fork: the parent has run OpenCV/FFmpeg decode threads (validation set) and CUDA, and
    # forked workers inherited a held lock and slept forever (dec17_short, first launch)
    extra = [p for p in a.extra_scenes.split(",") if p]
    for p in extra:
        B.labels_mm(p)
    ds = TrainStream(buffer=a.buffer, extra=extra, extra_weight=a.extra_weight) if not pass_path else \
        PassStream(pass_path, skip=int(step * a.batch / max(1, len(z["rows"]) / n_items)), buffer=a.buffer)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers,
                                     collate_fn=collate, prefetch_factor=2, persistent_workers=True,
                                     multiprocessing_context="spawn")
    it = iter(dl)
    t0, seen, acc, n_acc, wait = time.time(), 0, 0.0, 0, 0.0
    while step < a.steps and not stop["now"]:
        tw = time.time()
        try:
            x, y3, y2, wk = next(it)
        except StopIteration:                          # --one-pass: every item used
            break
        wait += time.time() - tw
        y3, y2 = y3.cuda(non_blocking=True), y2.cuda(non_blocking=True)
        wk = wk.cuda(non_blocking=True)[..., None]          # (B, 75, 1) per-point loss weights
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.warmup, g["base"])
        with torch.autocast("cuda", dtype=torch.float16):
            p3, p2 = fwd(S.to_input(x))
            loss = ((p3.float() - y3).abs() * wk).sum() / (wk.sum() * 3) + \
                ((p2.float() - y2).abs() * wk).sum() / (wk.sum() * 2)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        seen += len(x)
        acc += float(loss)
        n_acc += 1
        if step % 200 == 0:
            el = time.time() - t0
            write({"step": step, "loss": round(acc / n_acc, 4), "lr": round(opt.param_groups[0]["lr"], 7),
                   "crops_per_s": round(seen / el, 1), "loader_wait_frac": round(wait / el, 3),
                   "hours": round(el / 3600, 2)})
            acc, n_acc = 0.0, 0
        if step % a.val_every == 0 or step == a.steps:
            v = evaluate(m, val)
            if v["mpjpe_body_mm"] < best:
                best = v["mpjpe_body_mm"]
                save("best.pt")
            save("last.pt")
            write({"step": step, "val": v, "best_body_mm": best})
    save("last.pt")
    write({"event": "stopped" if stop["now"] else "done", "step": step, "best_body_mm": best})


if __name__ == "__main__":
    sys.exit(main())
