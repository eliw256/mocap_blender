"""Train SAM-lite (mocap/sam_lite.py) on the cached SAM 3D Body takes.

  .venv-sam3d/bin/python -m mocap.sam_lite_train

Cross-validation is grouped by performer (AIST dancer code; every other clip is its own
group), so a clip is only ever scored by a model that never saw that person. The
out-of-fold predictions are written as takes/<clip>.samlite_cv.npz for the stream
harness (--sam3d lite_cv); the final model, trained on every clip, goes to
models_lite/sam_lite.npz for live use (--sam3d lite).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from .sam_lite import MODEL, N_KP, ROOT, features, predict_sam, targets

TAKES = os.path.join(ROOT, "takes")


def group_of(clip):
    return clip.split("_")[1] if clip.startswith("aist") else clip


def load_all():
    data = {}
    for f in sorted(os.listdir(TAKES)):
        if f.endswith(".sam3d.npz"):
            c = f[:-10]
            trk = dict(np.load(os.path.join(TAKES, c + ".track.npz")))
            sam = dict(np.load(os.path.join(TAKES, f)))
            X = features(trk)
            Y, v = targets(sam)
            n = min(len(X), len(Y))
            ok = v[:n] & np.isfinite(Y[:n]).all(1) & (X[:n, -5] < 0.5) & (X[:n, -4] < 0.5)
            data[c] = (trk, X[:n], Y[:n], ok)
    return data


def bone_pairs():
    # limbs and torso in SAM 3D Body's 70 keypoints (MHR70): shoulders 5/6, elbows 7/8,
    # wrists 62/41, hips 9/10, knees 11/12, ankles 13/14
    return [(5, 7), (7, 62), (6, 8), (8, 41), (9, 11), (11, 13), (10, 12), (12, 14), (5, 6), (9, 10), (5, 9), (6, 10)]


def train(X, Y, epochs, hidden, dev, seed=0, log=print):
    torch.manual_seed(seed)
    x_mu, x_sd = X.mean(0), X.std(0) + 1e-3
    y_mu, y_sd = Y.mean(0), Y.std(0) + 1e-3
    Xt = torch.tensor((X - x_mu) / x_sd, device=dev)
    Yt = torch.tensor((Y - y_mu) / y_sd, device=dev)
    ysd = torch.tensor(y_sd, device=dev).view(1, N_KP, 3)
    layers, d = [], X.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(0.1)]
        d = h
    layers.append(torch.nn.Linear(d, Y.shape[1]))
    net = torch.nn.Sequential(*layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(X) + 255) // 256))
    pairs = bone_pairs()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            xb = Xt[b] + 0.02 * torch.randn_like(Xt[b])           # tracker noise
            out = net(xb)
            loss = ((out - Yt[b]) ** 2).mean()
            # bone directions matter most to the solver: penalise them explicitly
            P = (out.view(-1, N_KP, 3) * ysd)
            T = (Yt[b].view(-1, N_KP, 3) * ysd)
            for a, c in pairs:
                loss = loss + 0.5 * (1 - torch.nn.functional.cosine_similarity(P[:, c] - P[:, a], T[:, c] - T[:, a], dim=1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    m = {"x_mu": x_mu, "x_sd": x_sd, "y_mu": y_mu, "y_sd": y_sd}
    lin = [l for l in net if isinstance(l, torch.nn.Linear)]
    for i, l in enumerate(lin):
        m[f"W{i}"] = l.weight.detach().cpu().numpy().T.astype(np.float32)
        m[f"b{i}"] = l.bias.detach().cpu().numpy().astype(np.float32)
    return m


def bone_err_deg(P, T):
    P, T = P.reshape(-1, N_KP, 3), T.reshape(-1, N_KP, 3)
    e = []
    for a, c in bone_pairs()[:8]:
        u, v = P[:, c] - P[:, a], T[:, c] - T[:, a]
        cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
        e.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return float(np.mean(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, nargs="+", default=[1024, 1024, 512])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-final", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from .sam_lite import mlp
    data = load_all()
    groups = sorted({group_of(c) for c in data})
    rng = np.random.default_rng(0)
    rng.shuffle(groups)
    fold_of = {g: i % a.folds for i, g in enumerate(groups)}
    print(f"{len(data)} clips, {sum(d[3].sum() for d in data.values())} frames, {len(groups)} performers, {a.folds} folds")
    errs = {}
    for k in range(a.folds):
        t0 = time.time()
        tr = [c for c in data if fold_of[group_of(c)] != k]
        te = [c for c in data if fold_of[group_of(c)] == k]
        X = np.concatenate([data[c][1][data[c][3]] for c in tr])
        Y = np.concatenate([data[c][2][data[c][3]] for c in tr])
        m = train(X, Y, a.epochs, a.hidden, dev)
        for c in te:
            trk, Xc, Yc, ok = data[c]
            errs[c] = bone_err_deg(mlp(Xc[ok], m), Yc[ok])
            np.savez_compressed(os.path.join(TAKES, f"{c}.samlite_cv.npz"), **predict_sam(trk, m))
        print(f"fold {k}: held out {', '.join(sorted({group_of(c) for c in te}))}: limb error vs SAM "
              f"{np.mean([errs[c] for c in te]):.1f} deg ({time.time() - t0:.0f} s)", flush=True)
    print(f"cross-validated limb direction error vs SAM 3D Body: {np.mean(list(errs.values())):.1f} deg")
    if not a.no_final:
        X = np.concatenate([d[1][d[3]] for d in data.values()])
        Y = np.concatenate([d[2][d[3]] for d in data.values()])
        m = train(X, Y, a.epochs, a.hidden, dev)
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        np.savez_compressed(MODEL, **m)
        print(f"final model -> {MODEL}")


if __name__ == "__main__":
    main()
