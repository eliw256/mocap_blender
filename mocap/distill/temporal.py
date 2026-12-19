"""D4: a causal temporal head over the frozen student's per-frame outputs.

  .venv-trt/bin/python -m mocap.distill.temporal train --name t1 --lookahead 1
  .venv-trt/bin/python -m mocap.distill.temporal eval out/distill/temporal/runs/t1/best.pt

For output frame t the head sees frames t-30 .. t+L (1 s of history at 30 fps plus L frames of
lookahead; live delay L/30 s): per frame the student's 3D (hip-relative) and 2D points, its 768-d
head token, the crop box and the box's change from the previous frame. A small transformer over
that window predicts a correction to the student's 3D at frame t (zero-initialised: an untrained
head passes the student through). It never reads its own earlier outputs, so there is no feedback
loop for errors to grow in: the 'train on your own predictions' point is met by training on the
frozen student's real outputs (data from mocap.distill.temporal_data).

Loss on 16 consecutive output frames per sample: position + velocity + acceleration (L1, metres),
so jitter costs directly. Before a track starts, history is its first frame repeated (as live).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

DATA = "/home/eli/Documents/mocap_blender/out/distill/temporal"
RUNS = os.path.join(DATA, "runs")
HIST, N_KP, TOK = 30, 75, 768


def load_split(split):
    """All shards of a split in memory: flat per-frame arrays + track offsets."""
    zs = [np.load(p) for p in sorted(glob.glob(os.path.join(DATA, split, "shard_*.npz")))]
    out, base = {k: [] for k in ("s3", "s2", "tok", "box", "gt")}, 0
    offs = []
    for z in zs:
        for k in out:
            out[k].append(z[k])
        offs.append(z["off"][:-1] + base)
        base += int(z["off"][-1])
    d = {k: np.concatenate(v) for k, v in out.items()}
    d["start"] = np.concatenate(offs)
    d["end"] = np.r_[d["start"][1:], base]
    return d


def features(s3, s2, tok, box):
    """(n, F) per-frame input; box change vs. the previous frame (0 for the first)."""
    dbox = np.diff(box, axis=0, prepend=box[:1])
    return s3.reshape(len(s3), -1), s2.reshape(len(s2), -1), tok, np.concatenate([box, dbox], 1)


class Head(nn.Module):
    def __init__(self, lookahead=1, dim=256, layers=4, heads=4, tok_drop=0.1):
        super().__init__()
        self.L = lookahead
        self.win = HIST + 1 + lookahead
        self.inp_pose = nn.Linear(N_KP * 5 + 6, dim)
        self.tok_norm = nn.LayerNorm(TOK)
        self.inp_tok = nn.Linear(TOK, dim)
        self.tok_drop = nn.Dropout(tok_drop)
        self.pos = nn.Parameter(torch.randn(1, self.win, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dim))
        self.out = nn.Linear(dim, N_KP * 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, s3, s2, tok, bx):
        """windows: s3 (B, win, 75, 3), s2 (B, win, 75, 2), tok (B, win, 768), bx (B, win, 6).
        Returns the corrected 3D of the window's target frame (index HIST): (B, 75, 3)."""
        B_, W = s3.shape[:2]
        x = self.inp_pose(torch.cat([s3.reshape(B_, W, -1), s2.reshape(B_, W, -1), bx], -1))
        x = x + self.inp_tok(self.tok_drop(self.tok_norm(tok)))
        h = self.enc(x + self.pos)[:, HIST]
        return s3[:, HIST] + self.out(h).view(B_, N_KP, 3)


def window_index(start, end, t, L):
    """Frame indices for target t's window, clamped to the track (repeat first / last frame)."""
    return np.clip(np.arange(t - HIST, t + L + 1), start, end - 1)


class Batches:
    """Random (track, 16 consecutive targets) samples -> windows, on the GPU."""

    def __init__(self, d, L, rng, n_out=16):
        self.d, self.L, self.rng, self.n_out = d, L, rng, n_out
        lens = d["end"] - d["start"]
        self.ok = np.flatnonzero(lens >= n_out)
        self.p = lens[self.ok] / lens[self.ok].sum()
        self.t = {k: torch.from_numpy(v) for k, v in d.items() if k in ("s3", "s2", "tok", "box", "gt")}
        dbox = np.diff(d["box"], axis=0, prepend=d["box"][:1])
        dbox[d["start"]] = 0
        self.t["bx"] = torch.from_numpy(np.concatenate([d["box"], dbox], 1))

    def sample(self, n_tracks, noise=0.0):
        tr = self.rng.choice(self.ok, n_tracks, p=self.p)
        idx = []
        for i in tr:
            s, e = self.d["start"][i], self.d["end"][i]
            t0 = self.rng.integers(s, e - self.n_out + 1)
            idx += [window_index(s, e, t, self.L) for t in range(t0, t0 + self.n_out)]
        idx = torch.from_numpy(np.stack(idx))                       # (n_tracks*n_out, win)
        g = lambda k: self.t[k][idx].cuda(non_blocking=True).float()
        s3 = g("s3")
        if noise:
            s3 = s3 + torch.randn_like(s3) * noise
        tgt = self.t["gt"][idx[:, HIST]].cuda().float()
        return s3, g("s2"), g("tok"), g("bx"), tgt


def seq_loss(pred, gt, n_out):
    p, g = pred.view(-1, n_out, N_KP, 3), gt.view(-1, n_out, N_KP, 3)
    pos = (p - g).abs().mean()
    vel = (p.diff(dim=1) - g.diff(dim=1)).abs().mean()
    acc = (p.diff(n=2, dim=1) - g.diff(n=2, dim=1)).abs().mean()
    return pos + 2 * vel + 2 * acc, (float(pos), float(vel), float(acc))


@torch.no_grad()
def apply_track(head, s3, s2, tok, box, bs=512):
    """Run the head over one whole track (numpy in, numpy out), causally with its lookahead."""
    n = len(s3)
    dbox = np.diff(box, axis=0, prepend=box[:1])
    T = {k: torch.from_numpy(np.ascontiguousarray(v)).cuda().float()
         for k, v in (("s3", s3), ("s2", s2), ("tok", tok), ("bx", np.concatenate([box, dbox], 1)))}
    out = []
    for i in range(0, n, bs):
        idx = torch.from_numpy(np.stack([window_index(0, n, t, head.L) for t in range(i, min(n, i + bs))])).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(head(T["s3"][idx], T["s2"][idx], T["tok"][idx], T["bx"][idx]).float().cpu().numpy())
    return np.concatenate(out)


def evaluate(head, d, max_tracks=400):
    """Per-frame error, acceleration, limb change on whole held-out tracks: student vs. head vs. GT."""
    head.eval()
    m = {k: [] for k in ("err_s", "err_h", "acc_s", "acc_h", "acc_g", "aerr_s", "aerr_h")}
    for i in range(min(max_tracks, len(d["start"]))):
        s, e = d["start"][i], d["end"][i]
        s3, gt = d["s3"][s:e], d["gt"][s:e]
        h3 = apply_track(head, s3, d["s2"][s:e], d["tok"][s:e].astype(np.float32), d["box"][s:e])
        for k, p in (("s", s3), ("h", h3)):
            m["err_" + k].append(np.linalg.norm(p - gt, axis=-1)[:, :33].mean(1))
            a = np.diff(p[:, :33], 2, axis=0)
            m["acc_" + k].append(np.linalg.norm(a, axis=-1).mean(1))
            m["aerr_" + k].append(np.linalg.norm(a - np.diff(gt[:, :33], 2, axis=0), axis=-1).mean(1))
        m["acc_g"].append(np.linalg.norm(np.diff(gt[:, :33], 2, axis=0), axis=-1).mean(1))
    head.train()
    r = {k: round(float(np.concatenate(v).mean()) * 1000, 2) for k, v in m.items()}
    return {"body_mm_student": r["err_s"], "body_mm_head": r["err_h"], "accel_student": r["acc_s"],
            "accel_head": r["acc_h"], "accel_gt": r["acc_g"], "accel_err_student": r["aerr_s"],
            "accel_err_head": r["aerr_h"]}


def train(a):
    run = os.path.join(RUNS, a.name)
    os.makedirs(run, exist_ok=True)
    log = open(os.path.join(run, "log.jsonl"), "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    tr, va = load_split(a.train_split), load_split("val")
    write({"event": "start", "train_frames": int(len(tr["s3"])), "train_tracks": int(len(tr["start"])),
           "val_frames": int(len(va["s3"])), "args": vars(a)})
    head = Head(a.lookahead).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    bt = Batches(tr, a.lookahead, rng)
    best, t0 = float("inf"), time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        s3, s2, tok, bx, tgt = bt.sample(a.tracks, noise=a.noise)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = head(s3, s2, tok, bx)
        loss, parts = seq_loss(pred.float(), tgt, bt.n_out)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 200 == 0:
            write({"step": step, "loss": round(float(loss), 5), "pos_vel_acc_m": [round(p, 5) for p in parts],
                   "lr": round(lr, 7), "minutes": round((time.time() - t0) / 60, 1)})
        if step % a.val_every == 0 or step == a.steps:
            v = evaluate(head, va)
            # a head that smooths away accuracy is no good: rank by error + acceleration error
            score = v["body_mm_head"] + v["accel_err_head"]
            if score < best:
                best = score
                torch.save({"model": head.state_dict(), "lookahead": a.lookahead, "step": step}, os.path.join(run, "best.pt"))
            torch.save({"model": head.state_dict(), "lookahead": a.lookahead, "step": step}, os.path.join(run, "last.pt"))
            write({"step": step, "val": v, "score": round(score, 2), "best": round(best, 2)})
    write({"event": "done"})


def load_head(path):
    ck = torch.load(path, map_location="cuda")
    h = Head(ck["lookahead"]).cuda()
    h.load_state_dict(ck["model"])
    return h.eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--lookahead", type=int, default=1)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--tracks", type=int, default=48, help="tracks per batch (x16 consecutive targets)")
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--noise", type=float, default=0.01, help="std (m) of noise added to the student's 3D input")
    t.add_argument("--val-every", type=int, default=2000)
    t.add_argument("--train-split", default="train", help="(code tests only: val)")
    e = sub.add_parser("eval")
    e.add_argument("ckpt")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a)
    else:
        print(json.dumps(evaluate(load_head(a.ckpt), load_split("val"))))


if __name__ == "__main__":
    sys.exit(main())
