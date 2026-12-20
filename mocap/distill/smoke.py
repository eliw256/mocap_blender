"""D1 smoke test for the distilled student on BEDLAM MP4s: can the pipeline learn, and does the
loader keep up with a training step on the 2070? Not a training run.

  .venv-trt/bin/python -m mocap.distill.smoke overfit      # 200 crops, ViT-B/16 @384 + head
  .venv-trt/bin/python -m mocap.distill.smoke throughput   # training step vs. clip-decoding loader
Results: reviews/distill/smoke_<cmd>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from . import bedlam as B

SCENES = [os.path.join(B.ROOT, "scenes", s) for s in
          ("20221013_3_250_batch01hand_static_bigOffice", "20221011_1_250_batch01hand_closeup_suburb_a")]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reviews", "distill")
RES = 384
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
L_HIP, R_HIP = 23, 24


def load_labels(scene):
    """labels.npz fully in memory: NpzFile decompresses a whole array on every access."""
    with np.load(os.path.join(scene, "labels.npz")) as z:
        return {k: z[k] for k in z.files}


def targets(L, rows):
    """kp3d relative to the hip midpoint (m), kp2d in crop coordinates scaled to [-1, 1]."""
    P = L["kp3d"][rows].astype(np.float32)
    rel = P - (P[:, L_HIP] + P[:, R_HIP])[:, None] / 2
    side = L["scale"][rows] * 200
    uv = (L["kp2d"][rows] - L["center"][rows][:, None]) / (side[:, None, None] / 2)
    return rel, uv.astype(np.float32)


def crops_for(scene, L, rows, threads=0):
    """Decode each needed clip once; crop every requested body-frame from it."""
    out = np.zeros((len(rows), RES, RES, 3), np.uint8)
    by_seq = {}
    for k, r in enumerate(rows):
        by_seq.setdefault(int(L["seq"][r]), []).append((k, r))
    for si, items in by_seq.items():
        frames = B.read_clip(scene, str(L["seq_names"][si]), bool(L["rotate"]),
                             last=max(int(L["frame"][r]) for _, r in items), threads=threads)
        for k, r in items:
            out[k] = B.crop_square(frames[int(L["frame"][r])], L["center"][r], L["scale"][r] * 200, RES)
    return out


class Student(torch.nn.Module):
    """A ViT-B backbone + a single-pass HMR 2.0-style head that regresses the 75 points' 3D
    (hip-relative) and 2D (crop) coordinates.
      dinov2_vitb14: pretrained (Apache 2.0, torch.hub), input resized to 378 px (27x27 tokens)
      dinov3_vitb16: random init (its weights need Meta's licence form), 384 px (24x24 tokens)"""

    def __init__(self, backbone="dinov2_vitb14", n_kp=B.N_KP, dim=768, layers=6, dropout=0.0):
        super().__init__()
        self.v2 = backbone.startswith("dinov2")
        if self.v2:
            self.bb = torch.hub.load("facebookresearch/dinov2", backbone, pretrained=True)
            self.side, patch = 378, 14
        else:
            self.bb = torch.hub.load("facebookresearch/dinov3", backbone, source="github", pretrained=False)
            self.side, patch = RES, 16
        self.proj = torch.nn.Linear(self.bb.embed_dim, dim)
        # where each image token came from: the head's attention sees an unordered set otherwise
        self.pos = torch.nn.Parameter(torch.randn(1, (self.side // patch) ** 2, dim) * 0.02)
        self.query = torch.nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = torch.nn.TransformerDecoderLayer(dim, 8, dim_feedforward=dim * 2, batch_first=True, norm_first=True,
                                                 dropout=dropout)
        # final LayerNorm: without it the pre-norm decoder's output is unnormalised, and on frozen
        # DINOv2 features it fitted 16 crops to 0.11 vs. 0.045 with it (500 steps)
        self.dec = torch.nn.TransformerDecoder(layer, layers, norm=torch.nn.LayerNorm(dim))
        self.out = torch.nn.Linear(dim, n_kp * 5)
        self.n = n_kp

    def forward(self, x):
        if x.shape[-1] != self.side:
            x = torch.nn.functional.interpolate(x, size=(self.side, self.side), mode="bilinear", align_corners=False)
        if self.v2:
            tok = self.bb.forward_features(x)["x_norm_patchtokens"]
        else:
            tok = self.bb.get_intermediate_layers(x, n=1, reshape=True, norm=True)[-1].flatten(2).transpose(1, 2)
        mem = self.proj(tok) + self.pos
        y = self.out(self.dec(self.query.expand(x.shape[0], -1, -1), mem))[:, 0].view(-1, self.n, 5)
        return y[..., :3], y[..., 3:]


def to_input(u8):
    x = torch.as_tensor(u8).cuda(non_blocking=True).permute(0, 3, 1, 2).float()
    return (x - MEAN.cuda()) / STD.cuda()


def save(name, d):
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(os.path.join(OUT, f"smoke_{name}.json"), "w"), indent=1)
    print(json.dumps(d, indent=1))


def cmd_overfit(a):
    rng = np.random.default_rng(0)
    imgs, t3, t2 = [], [], []
    for sc in SCENES:                                  # 100 from each scene type
        L = load_labels(sc)
        rows = np.sort(rng.choice(np.flatnonzero(L["valid"]), a.n // 2, replace=False))
        imgs.append(crops_for(sc, L, rows))
        r3, r2 = targets(L, rows)
        t3.append(r3)
        t2.append(r2)
    X, Y3, Y2 = np.concatenate(imgs), torch.tensor(np.concatenate(t3)).cuda(), torch.tensor(np.concatenate(t2)).cuda()
    torch.manual_seed(0)
    m = Student(a.backbone).cuda().train()
    # pretrained backbone at a tenth of the head's rate: at the same 1e-4 it lost its features and
    # 200 crops stalled at loss 0.4; at 1e-5 16 crops fit to 0.046 in 300 steps
    opt = torch.optim.AdamW([{"params": [p for n, p in m.named_parameters() if not n.startswith("bb.")], "lr": a.lr},
                             {"params": m.bb.parameters(), "lr": a.lr * a.bb_lr_mult}], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    hist, t0 = [], time.time()
    for step in range(a.steps):
        idx = rng.choice(len(X), a.batch, replace=False)
        with torch.autocast("cuda", dtype=torch.float16):
            p3, p2 = m(to_input(X[idx]))
            loss = (p3.float() - Y3[idx]).abs().mean() + (p2.float() - Y2[idx]).abs().mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0 or step == a.steps - 1:
            hist.append([step, round(float(loss), 4)])
            print(step, float(loss), flush=True)
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        p3s, p2s = zip(*[m(to_input(X[i:i + 32])) for i in range(0, len(X), 32)])
    p3, p2 = torch.cat(p3s).float(), torch.cat(p2s).float()
    mpjpe = float((p3 - Y3).norm(dim=-1).mean()) * 1000
    px = float(((p2 - Y2) * RES / 2).norm(dim=-1).mean())
    save("overfit", {"backbone": a.backbone, "bb_lr_mult": a.bb_lr_mult, "crops": len(X), "steps": a.steps, "batch": a.batch, "lr": a.lr, "minutes": round((time.time() - t0) / 60, 1),
                     "loss_curve": hist, "train_mpjpe_mm": round(mpjpe, 1), "train_2d_err_px_at_384": round(px, 2),
                     "note": "fit on the training crops only: proves the pipeline learns, not generalisation"})


class ClipLoader(torch.utils.data.IterableDataset):
    """Each item: one clip decoded whole, k random valid body-frames cropped from it."""

    def __init__(self, k=8, seed=0):
        self.k, self.seed = k, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0))
        import cv2
        cv2.setNumThreads(1)                           # one decode thread per worker process
        Ls = [load_labels(sc) for sc in SCENES]
        valid = [np.flatnonzero(L["valid"]) for L in Ls]
        while True:
            j = rng.integers(len(SCENES))
            L, sc = Ls[j], SCENES[j]
            r0 = rng.choice(valid[j])
            same = valid[j][L["seq"][valid[j]] == L["seq"][r0]]
            rows = rng.choice(same, min(self.k, len(same)), replace=False)
            img = crops_for(sc, L, rows, threads=1)
            t3, t2 = targets(L, rows)
            yield torch.from_numpy(img), torch.from_numpy(t3), torch.from_numpy(t2)


def cmd_throughput(a):
    res = {"res": RES}
    # 1) training step, ViT-B/16 @384 + head, FP16 autocast
    m = Student(a.backbone).cuda().train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    for bs in a.batches:
        try:
            x = torch.randint(0, 255, (bs, RES, RES, 3), dtype=torch.uint8).numpy()
            y3, y2 = torch.zeros(bs, B.N_KP, 3).cuda(), torch.zeros(bs, B.N_KP, 2).cuda()
            ts = []
            for i in range(25):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    p3, p2 = m(to_input(x))
                    loss = (p3.float() - y3).abs().mean() + (p2.float() - y2).abs().mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            st = float(np.median(ts[5:]))
            res[f"train_step_bs{bs}"] = {"ms": round(st * 1e3, 1), "crops_per_s": round(bs / st, 1),
                                         "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            print(bs, res[f"train_step_bs{bs}"], flush=True)
        except torch.OutOfMemoryError:
            res[f"train_step_bs{bs}"] = "out of memory (8 GB)"
            print(bs, "OOM", flush=True)
        torch.cuda.empty_cache()
    del m, opt
    torch.cuda.empty_cache()
    # 2) loader alone: clip-decoding workers, crops per second
    for w in a.workers:
        dl = torch.utils.data.DataLoader(ClipLoader(k=a.k), batch_size=None, num_workers=w, prefetch_factor=4 if w else None)
        it = iter(dl)
        for _ in range(w * 2 + 2):
            next(it)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < a.seconds:
            n += len(next(it)[0])
        res[f"loader_{w}_workers"] = {"crops_per_s": round(n / (time.perf_counter() - t0), 1), "crops_per_clip": a.k}
        print(w, res[f"loader_{w}_workers"], flush=True)
        del it, dl
    save("throughput", res)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overfit")
    o.add_argument("--n", type=int, default=200)
    o.add_argument("--steps", type=int, default=600)
    o.add_argument("--batch", type=int, default=16)
    o.add_argument("--lr", type=float, default=1e-4)
    o.add_argument("--backbone", default="dinov2_vitb14", choices=["dinov2_vitb14", "dinov3_vitb16"])
    o.add_argument("--bb-lr-mult", type=float, default=0.1)
    t = sub.add_parser("throughput")
    t.add_argument("--batches", type=int, nargs="+", default=[16, 32])
    t.add_argument("--workers", type=int, nargs="+", default=[2, 4, 8])
    t.add_argument("--k", type=int, default=32)
    t.add_argument("--seconds", type=float, default=20)
    t.add_argument("--backbone", default="dinov2_vitb14", choices=["dinov2_vitb14", "dinov3_vitb16"])
    a = ap.parse_args(argv)
    {"overfit": cmd_overfit, "throughput": cmd_throughput}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
