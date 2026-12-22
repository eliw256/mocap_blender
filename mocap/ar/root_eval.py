"""S3 / AR1 first build: the root solve (mocap/placement.py) vs. SAM 3D Body on the 30 real clips. Offline, CPU.

  .venv/bin/python -m mocap.ar.root_eval

Inputs: S1's self-tracked outputs (out/distill/selftrack/v05s/<clip>.npz: head-L0 3D `rel`, the student's 2D `uv`
in image px) and takes/<clip>.sam3d.npz (SAM 3D Body: kp3d + cam_t in camera space, kp2d, focal). Reference depth =
SAM's hip (kp3d hip midpoint + cam_t), with SAM's focal. Questions (reviews/ar/ar1_root_eval_plan.md):
  overlay px    the placed 3D projected with K vs. SAM's 2D and MediaPipe's 2D (12 limb joints)
  focal         K's focal x 0.8 .. 1.2 (an uncalibrated camera): depth error and overlay px
  scale         per-person scale: none / known (SAM's limb lengths, i.e. a height entered once) / adult prior
  distance      depth error by SAM depth bin
  floor         foot height spread while a foot is in contact (placement's floor and contacts)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

from ..placement import Placement, mp_to_blender
from ..solve import _SAM2MP

REPO = "/home/eli/Documents/mocap_blender"
SELF = os.path.join(REPO, "out", "distill", "selftrack", "v05s")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reviews", "ar",
                   "root_eval")
LIMB12 = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
LEG = [(23, 25), (25, 27), (24, 26), (26, 28)]
ARM = [(11, 13), (13, 15), (12, 14), (14, 16)]
MP2SAM = {m: s for s, m in _SAM2MP.items()}
ADULT_LIMBS_M = 0.425 + 0.42 + 0.30 + 0.26   # thigh + shin + upper arm + forearm, a rough adult average (prior)


def project(Q, f, c):
    z = np.maximum(Q[..., 2], 1e-3)
    return np.stack([f * Q[..., 0] / z + c[0], f * Q[..., 1] / z + c[1]], -1)


def run_clip(clip):
    z = np.load(os.path.join(SELF, clip + ".npz"))
    s = np.load(os.path.join(REPO, "takes", clip + ".sam3d.npz"))
    W, H, fps = float(z["W"]), float(z["H"]), float(z["fps"])
    n = min(len(z["rel"]), len(s["kp3d"]))
    rel, uv = z["rel"][:n].astype(np.float64), z["uv"][:n].astype(np.float64)
    v = s["valid"][:n].astype(bool)
    sx = W / float(s["size"][0])
    f_sam = float(np.median(s["focal"][:n][v])) * sx
    c = (W / 2, H / 2)
    sam3 = s["kp3d"][:n].astype(np.float64) + s["cam_t"][:n, None].astype(np.float64)
    hip_sam = (sam3[:, 9] + sam3[:, 10]) / 2
    sam2 = s["kp2d"][:n].astype(np.float64) * sx
    sam2_33 = np.full((n, 33, 2), np.nan)
    for m_, s_ in MP2SAM.items():
        sam2_33[:, m_] = sam2[:, s_]
    trk = np.load(os.path.join(REPO, "takes", clip + ".track.npz"))
    px = trk["pose_px"][:n].astype(np.float64)
    tsz = [float(q) for q in trk["size"]]
    px[..., 0] *= W / tsz[0]
    px[..., 1] *= H / tsz[1]
    mp_ok = np.minimum(np.nan_to_num(px[..., 3]), np.nan_to_num(px[..., 4])) > 0.7
    ok = v & np.isfinite(hip_sam[:, 2])
    # the person's limb scale: the student's vs. SAM's (sum of 4 limb segments, medians over the clip)
    lim_st = sum(np.median(np.linalg.norm(rel[:, a] - rel[:, b], axis=-1)) for a, b in (LEG[0], LEG[1], ARM[0], ARM[1]))
    k0 = int(min(n, 2 * fps))
    lim_st_2s = sum(np.median(np.linalg.norm(rel[:k0, a] - rel[:k0, b], axis=-1)) for a, b in (LEG[0], LEG[1], ARM[0], ARM[1]))
    sam_rel = s["kp3d"][:n].astype(np.float64)
    lim_sam = sum(np.median(np.linalg.norm(sam_rel[ok][:, MP2SAM[a]] - sam_rel[ok][:, MP2SAM[b]], axis=-1))
                  for a, b in (LEG[0], LEG[1], ARM[0], ARM[1]))
    scales = {"none": 1.0, "known": lim_sam / lim_st, "adult_prior": ADULT_LIMBS_M / lim_st_2s}
    row = {"frames": int(ok.sum()), "f_px": round(f_sam, 1), "student_limb_scale_vs_sam": round(lim_st / lim_sam, 3)}
    for fac in (0.8, 0.9, 1.0, 1.1, 1.2):
        for sname, sc in scales.items():
            if fac != 1.0 and sname != "none":
                continue
            f = f_sam * fac
            pl = Placement(W, H, fps, f=f)
            outs = [pl.step(rel[i] * sc, uv[i]) for i in range(n)]
            cam = np.stack([o["cam_t"] for o in outs]).astype(np.float64)
            dz = cam[ok, 2] - hip_sam[ok, 2]
            Q = rel * sc + cam[:, None]
            p2 = project(Q, f, c)
            # only joints inside the image: off-screen limbs (close-ups) aren't part of any overlay
            ins = lambda q: (q[..., 0] >= 0) & (q[..., 0] <= W) & (q[..., 1] >= 0) & (q[..., 1] <= H)
            e_sam = np.where(ins(sam2_33[:, LIMB12]), np.linalg.norm(p2[:, LIMB12] - sam2_33[:, LIMB12], axis=-1), np.nan)[ok]
            e_mp = np.where(mp_ok[:, LIMB12] & ins(px[:, LIMB12, :2]), np.linalg.norm(p2[:, LIMB12] - px[:, LIMB12, :2], axis=-1), np.nan)
            key = f"f{fac}_{sname}"
            r = {"depth_abs_err_m": float(np.median(np.abs(dz))), "depth_bias_m": float(np.median(dz)),
                 "depth_rel_err": float(np.median(np.abs(dz) / hip_sam[ok, 2])),
                 "overlay_px_vs_sam": float(np.nanmedian(e_sam)), "overlay_px_vs_mediapipe": float(np.nanmedian(e_mp)),
                 "person_height_px": float(np.median(np.ptp(sam2_33[ok][:, [0, 27, 28], 1], axis=1)))}
            if fac == 1.0 and sname == "none":
                bins = {}
                for lo, hi in ((0, 2), (2, 3), (3, 4), (4, 99)):
                    m = (hip_sam[ok, 2] >= lo) & (hip_sam[ok, 2] < hi)
                    if m.sum() > 10:
                        bins[f"{lo}-{hi}m"] = {"n": int(m.sum()), "abs_err_m": float(np.median(np.abs(dz[m])))}
                r["by_distance"] = bins
                con = np.stack([o["contacts"] for o in outs])
                # world foot heights while in contact (placement's own levelling)
                th = np.radians(outs[-1]["pitch_deg"])
                cg, sg = np.cos(-th), np.sin(-th)
                R = np.array([[1, 0, 0], [0, cg, -sg], [0, sg, cg]])
                fz = [mp_to_blender(np.einsum("ij,nj->ni", R, (rel[:, j] + cam)))[:, 2] for j in (27, 28)]
                sp = [fz[k][con[:, k] > 0.5] for k in range(2)]
                allc = np.concatenate([q for q in sp if len(q)]) if any(len(q) for q in sp) else np.array([])
                r["floor_contact_frames"] = int(len(allc))
                r["floor_spread_m"] = float(np.percentile(allc, 90) - np.percentile(allc, 10)) if len(allc) > 10 else None
            row[key] = r
    return row


def main(argv=None):
    os.makedirs(OUT, exist_ok=True)
    rows = {}
    for p in sorted(glob.glob(os.path.join(SELF, "*.npz"))):
        clip = os.path.basename(p)[:-4]
        if not os.path.exists(os.path.join(REPO, "takes", clip + ".sam3d.npz")):
            continue
        rows[clip] = run_clip(clip)
        r = rows[clip]["f1.0_none"]
        print(clip, round(r["depth_abs_err_m"], 3), round(r["overlay_px_vs_sam"], 1), round(r["overlay_px_vs_mediapipe"], 1),
              flush=True)
    keys = [k for k in next(iter(rows.values())) if k.startswith("f") and k[1:2].isdigit()]
    summ = {}
    for k in keys:
        summ[k] = {m: round(float(np.median([r[k][m] for r in rows.values() if r[k].get(m) is not None])), 4)
                   for m in ("depth_abs_err_m", "depth_bias_m", "depth_rel_err", "overlay_px_vs_sam",
                             "overlay_px_vs_mediapipe", "person_height_px")}
    bins = {}
    for r in rows.values():
        for b, x in r["f1.0_none"]["by_distance"].items():
            bins.setdefault(b, []).append((x["abs_err_m"], x["n"]))
    summ["by_distance_f1.0_none"] = {b: {"clips": len(v), "abs_err_m": round(float(np.median([a for a, _ in v])), 3)}
                                     for b, v in sorted(bins.items())}
    fs = [r["f1.0_none"]["floor_spread_m"] for r in rows.values() if r["f1.0_none"]["floor_spread_m"] is not None]
    summ["floor_spread_m_median"] = round(float(np.median(fs)), 3) if fs else None
    summ["student_limb_scale_vs_sam_median"] = round(float(np.median([r["student_limb_scale_vs_sam"] for r in rows.values()])), 3)
    summ["clips"] = len(rows)
    print(json.dumps(summ, indent=1))
    json.dump({"summary": summ, "per_clip": rows}, open(os.path.join(OUT, "root_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
