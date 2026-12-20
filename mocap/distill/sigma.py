"""D4 step 1: per-joint confidence for the frozen student, as a calibrated error size sigma.

  .venv-trt/bin/python -m mocap.distill.sigma train --name s1
  .venv-trt/bin/python -m mocap.distill.sigma check out/distill/temporal/sigma/s1.pt

A small MLP on the student's head token (the 768-d decoder output its keypoints are read from)
predicts sigma (metres) for each of the 75 points. Trained with the negative log-likelihood of
the actual 3D error e = |student - ground truth| under an exponential distribution, e/sigma +
log(sigma), so sigma must match the error the student really makes: a small sigma on a wrong
frame and a large one on a right frame both cost. Data: the student's real outputs on continuous
training tracks with tracker-like box jitter (mocap.distill.temporal_data). Calibration is checked
on held-out tracks: E[e/sigma] = 1 for a calibrated scale; error should rise with sigma bin by bin.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch import nn

from .temporal import DATA, load_split

OUT = os.path.join(DATA, "sigma")
N_KP, TOK = 75, 768


class SigmaHead(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(TOK), nn.Linear(TOK, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(),
                                 nn.Linear(dim, N_KP))

    def forward(self, tok):
        return nn.functional.softplus(self.net(tok)) + 1e-3          # metres, > 1 mm


def errors(d):
    return np.linalg.norm(d["s3"] - d["gt"], axis=-1).astype(np.float32)   # (n, 75) metres


@torch.no_grad()
def apply(head, tok, bs=8192):
    out = []
    for i in range(0, len(tok), bs):
        out.append(head(torch.from_numpy(np.asarray(tok[i:i + bs], np.float32)).cuda()).cpu().numpy())
    return np.concatenate(out)


def calibration(sig, err):
    """Summary + table: actual mean error per predicted-sigma decile, body (0-32) and hands."""
    from scipy.stats import spearmanr
    rep = {}
    for name, sl in (("body", slice(0, 33)), ("hands", slice(33, 75))):
        s, e = sig[:, sl].ravel(), err[:, sl].ravel()
        q = np.quantile(s, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, s, side="right") - 1, 0, 9)
        rep[name] = {"mean_e_over_sigma": round(float((e / s).mean()), 3),
                     "spearman_sigma_vs_error": round(float(spearmanr(s[::7], e[::7])[0]), 3),
                     "deciles_mm": [[round(float(s[b == k].mean()) * 1000, 1), round(float(e[b == k].mean()) * 1000, 1)]
                                    for k in range(10)]}
    return rep


def train(a):
    os.makedirs(OUT, exist_ok=True)
    tr, va = load_split(a.train_split), load_split("val")
    Xt, Et = torch.from_numpy(tr["tok"]), torch.from_numpy(errors(tr))
    torch.manual_seed(0)
    h = SigmaHead().cuda()
    opt = torch.optim.AdamW(h.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    for step in range(1, a.steps + 1):
        idx = torch.from_numpy(rng.integers(0, len(Xt), a.batch))
        x, e = Xt[idx].cuda().float(), Et[idx].cuda()
        s = h(x)
        loss = (e / s + torch.log(s)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = a.lr * 0.5 * (1 + np.cos(np.pi * step / a.steps))
        if step % 1000 == 0:
            print(json.dumps({"step": step, "nll": round(float(loss), 4)}), flush=True)
    path = os.path.join(OUT, a.name + ".pt")
    torch.save({"model": h.state_dict()}, path)
    h.eval()
    rep = {"train": calibration(apply(h, tr["tok"][::5]), errors(tr)[::5]), "val": calibration(apply(h, va["tok"]), errors(va))}
    json.dump(rep, open(path.replace(".pt", "_calibration.json"), "w"), indent=1)
    print(json.dumps({k: {p: {q: v for q, v in r.items() if q != "deciles_mm"} for p, r in x.items()} for k, x in rep.items()}))
    print("val body deciles [predicted sigma mm, actual error mm]:", rep["val"]["body"]["deciles_mm"])


def load_sigma(path):
    h = SigmaHead().cuda()
    h.load_state_dict(torch.load(path, map_location="cuda")["model"])
    return h.eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--steps", type=int, default=15000)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--train-split", default="train", help="(code tests only: val)")
    c = sub.add_parser("check")
    c.add_argument("ckpt")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a)
    else:
        h, va = load_sigma(a.ckpt), load_split("val")
        print(json.dumps(calibration(apply(h, va["tok"]), errors(va))))


if __name__ == "__main__":
    sys.exit(main())
