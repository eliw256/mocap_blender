"""Fine-tune NeDO (learned cloth solver, github.com/zhojyu/nedo) on this avatar.

NeDO trains without reference simulations: its loss is the physical energy after
each learned step, so all it needs is garments and body motion. Its own trainer
reads SMPL humans; this swaps in the chibi avatar (body, skin weights, our 27
training takes, garments from blender/mocap_cloth.py) and starts from the
released checkpoint. Run with NeDO's environment:

    .venv-nedo/bin/python -m mocap.nedo_chibi train --data out/nedo_chibi --out out/nedo_train
    .venv-nedo/bin/python -m mocap.nedo_chibi eval --weights out/nedo_train/weights_XXXXXX.pt

Data comes from:
    blender -b avatar.blend --python blender/mocap_cloth.py -- nedo-data \
        --profile profiles/skip4d_chibi.json --out out/nedo_chibi takes/*.take.npz

The KR performer's takes are held out of training; eval runs on one of them
(scenes from `mocap_cloth.py bake --nedo-export`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEDO = Path(os.environ.get("NEDO_ROOT", Path("/home/eli/Documents/mocap_blender/third_party/nedo_src/nedo")))
if not NEDO.exists():
    NEDO = ROOT / "third_party" / "nedo_src" / "nedo"
sys.path.insert(0, str(NEDO))

import torch  # noqa: E402
import yaml  # noqa: E402

DATA = {"root": None}


class ChibiDataset:
    """Drop-in for nedo.train.dataset.GarmentDataset on the avatar."""

    def __init__(self, config, *, device=None):
        root = Path(DATA["root"])
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.device = dev
        b = np.load(root / "body.npz")
        self.body_rest = torch.tensor(np.c_[b["rest"], np.ones(len(b["rest"]))], dtype=torch.float32, device=dev)
        self.body_wi = torch.tensor(b["wi"], device=dev)
        self.body_ww = torch.tensor(b["ww"], dtype=torch.float32, device=dev)
        self.body_faces = torch.tensor(b["triangles"], device=dev)
        self.garments = {}
        for p in sorted((root / "garments").glob("*.npz")):
            g = np.load(p)
            pinned = torch.tensor(g["pinned"], device=dev)
            self.garments[p.stem] = {
                "rest": torch.tensor(g["rest"], dtype=torch.float32, device=dev),
                "rest_h": torch.tensor(np.c_[g["rest"], np.ones(len(g["rest"]))], dtype=torch.float32, device=dev),
                "faces": torch.tensor(g["faces"], device=dev),
                "wi": torch.tensor(g["wi"], device=dev),
                "ww": torch.tensor(g["ww"], dtype=torch.float32, device=dev),
                "pinned": pinned, "pin_idx": pinned.nonzero().flatten() if bool(pinned.any()) else None}
        self.names = list(self.garments)
        self.paths = sorted((root / "motions").glob("*.npz"))
        self.motions = [torch.tensor(np.load(p)["mats"], dtype=torch.float32) for p in self.paths]
        self.queue = []

    def __len__(self):
        return len(self.paths)

    @staticmethod
    def _skin(rest_h, wi, ww, mats):
        """mats (T,B,4,4) -> (T,V,3)"""
        M = (ww[None, :, :, None, None] * mats[:, wi]).sum(2)          # (T,V,4,4)
        return torch.einsum("tvij,vj->tvi", M, rest_h)[..., :3]

    def sample(self, generator, *, steps, factor):
        from nedo.train.dataset import Sequence
        if not self.queue:
            self.queue = torch.randperm(len(self.paths), generator=generator).tolist()
        mats = self.motions[self.queue.pop()]
        name = self.names[int(torch.randint(len(self.names), (), generator=generator))]
        g = self.garments[name]
        steps = min(steps, (len(mats) - 1) * factor)
        intervals = math.ceil(steps / factor)
        maximum = len(mats) - 1 - intervals
        start = 0 if maximum <= 0 else int(torch.randint(maximum, (), generator=generator))
        win = mats[start:start + intervals + 1].to(self.device)
        if factor > 1:                                   # linear in time between 30 fps frames
            u = torch.arange(factor, device=self.device, dtype=torch.float32) / factor
            a, b = win[:-1, None], win[1:, None]
            win = torch.cat([(a + (b - a) * u[None, :, None, None, None]).flatten(0, 1), win[-1:]])
        win = win[:steps + 1]
        body = self._skin(self.body_rest, self.body_wi, self.body_ww, win)
        cloth = self._skin(g["rest_h"], g["wi"], g["ww"], win[:1])[0]
        pins = None
        if g["pin_idx"] is not None:
            idx = g["pin_idx"]
            pins = self._skin(g["rest_h"][idx], g["wi"][idx], g["ww"][idx], win)
            pins[0] = cloth[idx]
        return Sequence(g["rest"], g["faces"], cloth, body, self.body_faces, g["pinned"], pins,
                        1 / (30 * factor), name)


def write_config(path, steps, lr):
    cfg = {
        "base_config": str(NEDO / "config.yaml"),
        "seed": 317,
        "solver": {"dat": False, "vt_buffer_size": 256, "ee_buffer_size": 512,
                   "reuse_contacts": False, "initialization": "inertial"},
        "train": {
            "steps": steps, "pool_size": 12, "batch_size": 8,
            # 1/300 s as NeDO was trained, plus 1/90 and 1/30 s: live at 10 fps needs big steps
            "dt_subdivisions": [1, 3, 10],
            "iteration_budgets": [5, 10, 20],
            "optimizer": "muon", "weight_decay": 1.0e-6,
            "lr_schedule": [{"step": 0, "rate": lr, "interpolation": "linear"},
                            {"step": steps, "rate": 1.0e-7, "interpolation": "cosine"}],
            "horizons": [1, 2, 4, 8, 16, 32, 64, 128],
            "horizon_caps": {32: 2, 64: 2, 128: 2},
            "horizon_unlock_steps": 2000, "horizon_max_active": 6,
            "contact_scale_start": 1.0, "contact_ramp_steps": 0,   # fine-tuning: full contact from the start
            "cloth_contact_prob": 1.0,
            "max_edge_ratio": 4.0, "max_bad_edge_fraction": 0.05,
            "log_every": 200, "save_every": 10000,
        },
    }
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def train(args):
    import nedo.train.pool as pool
    import nedo.train.runner as runner
    from nedo.config import load_checkpoint
    from nedo.nn.network import LearnedOptimizer
    from nedo.train import load_train_config
    DATA["root"] = str(Path(args.data).resolve())
    pool.GarmentDataset = ChibiDataset
    init = load_checkpoint(args.init) if (args.init and not args.resume) else None

    class FromCheckpoint(LearnedOptimizer):        # start from the released weights
        def __init__(self, **kw):
            super().__init__(**kw)
            if init is not None:
                self.load_state_dict(init["network"])
    runner.LearnedOptimizer = FromCheckpoint
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = write_config(out / "train.yaml", args.steps, args.lr)
    resume = Path(args.resume) if args.resume else None
    if resume is None and (out / "checkpoint.pt").exists():
        resume = out / "checkpoint.pt"                 # restarted overnight job: pick up where it was
    runner.train(load_train_config(cfg), out, resume=resume, steps=args.steps)


def evaluate(args):
    """Run the (new) weights on the held-out scenes at 1/300, 1/100 and 1/30 s steps;
    same measures as reviews/cloth/nedo_vs_pbd.json."""
    import infer
    sys.path.insert(0, str(ROOT / "blender"))
    from mocap_cloth import edges_of
    scenes = Path(args.scenes)
    results = {"weights": str(args.weights)}
    for spec in ("g_aist2_KR_sFM_c01", "skirt_test"):
        scene = scenes / f"nedo_{spec}"
        g = np.load(scene / "garment.npz")
        e, _ = edges_of(g["triangles"])
        L0 = np.linalg.norm(g["rest"][e[:, 1]] - g["rest"][e[:, 0]], axis=1)
        for dt in (1 / 300, 1 / 100, 1 / 30):
            tag = f"{spec}_dt{round(1 / dt)}"
            out = Path(args.out) / tag
            cfg = Path(args.out) / f"{tag}.yaml"
            Path(args.out).mkdir(parents=True, exist_ok=True)
            cfg.write_text(yaml.safe_dump({
                "base_config": str(NEDO / "config.yaml"), "sequence": str(scene),
                "physics": {"dt": dt}, "solver": {"iterations": 5}, "attachment_stiffness": 1000.0,
                "save_stride": max(1, round(1 / 30 / dt)), "check_stride": max(1, round(0.1 / dt))}))
            if out.exists():
                import shutil
                shutil.rmtree(out)
            row = {"dt": dt}
            try:
                infer.run_rollout(cfg, Path(args.weights), out)
                rows = [json.loads(line) for line in open(out / "metrics.jsonl")]
                t = np.array([r["seconds"] for r in rows])
                st = np.array([r["step"] for r in rows])
                k = len(rows) // 3
                ms_step = (t[-1] - t[k]) / max(st[-1] - st[k], 1) * 1e3
                P = np.load(out / "rollout.npz")["positions"][1:]
                r = np.linalg.norm(P[:, e[:, 1]] - P[:, e[:, 0]], axis=2) / L0
                row.update(ms_per_10fps_frame=ms_step * round(0.1 / dt), stretch_p99=float(np.quantile(r, .99, 1).mean()),
                           stretch_max=float(r.max()),
                           body_depth_mm_peak=float(max(x.get("body_max_depth_mm", 0) for x in rows[1:])))
            except Exception as ex:                    # a blow-up is a result too
                row["failed"] = f"{type(ex).__name__}: {ex}"[:300]
            results[tag] = row
            print(tag, json.dumps(row), flush=True)
    Path(args.report).write_text(json.dumps(results, indent=1))
    print(f"[nedo] report -> {args.report}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=200000)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--init", default=str(NEDO / "checkpoints" / "2026-12-05.pt"))
    t.add_argument("--resume")
    e = sub.add_parser("eval")
    e.add_argument("--weights", required=True)
    e.add_argument("--scenes", required=True, help="folder with nedo_<spec>/ scenes from --nedo-export")
    e.add_argument("--out", required=True)
    e.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    {"train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
