"""Lag sweep: what each step of lookahead buys the live solver.

  python -m mocap.lag_sweep                          all cached clips, 10 fps, L = 0, 0.1 ... 1.0 s
  python -m mocap.lag_sweep --lags 0 0.2 0.5 --jobs 6 --name try

The window solver (stream.WindowResolve: the offline solver on the last `window` seconds,
re-run at every frame) outputs frame t once frames up to t + L are in. Each clip is
replayed once per L through the stream harness (no SAM 3D Body, as live) and scored
against the offline solve of the same 10 fps frames with stream.py's two skeleton
numbers:

  sk_cost  motion cleanliness (pops + 0.5 x jitter) plus judge.py's fidelity penalties,
           as a ratio to offline (1.00 = as clean as offline; lower is better)
  dev      pose drift from offline: mean 3D angle over the 18 limb segments, per frame,
           frames matched by capture time (so the delay itself doesn't count); the mean
           and 95th percentile over frames

To compare lags on the same footage, every L is scored on the same frames: from
`--skip-start` s in (all lags have warmed up by then) to `--skip-end` s before the end
(so the last frames, which the solver flushes with less lookahead than L, don't count).

No Blender/judge step: the card asks for the skeleton numbers, and 30 clips x 11 lags of
avatar retargets would take hours. Compute time per frame barely depends on L (the window
is the same 3 s), so latency here is just L plus the solve (~30 ms window, ~22 ms
incremental on the 2070).

Results: reviews/stream/<name>/ (report.md, results.json, lag_sweep.svg).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys

import numpy as np

from . import params
from .solve import solve_arrays
from .stream import (ROOT, TAKES, WindowResolve, _quiet, dev, load_clip, log, replay,
                     resample_index, sk_cost, take_slice)


def sweep_clip(clip, fps, lags, window, skip_start, skip_end):
    """One clip at `fps`, every lag: {"clip", "frames", "scored", "by_lag": {L: {...}}}."""
    params.load({})
    trk_full, _sam = load_clip(clip)
    idx = resample_index(len(trk_full["pose_px"]), float(trk_full["fps"]), fps)
    trk = take_slice(trk_full, idx, fps=fps)
    n = len(idx)
    off = solve_arrays(trk, None, log=_quiet)          # offline solve of the same 10 fps frames
    off.pop("_vis_info", None)
    a, b = int(round(skip_start * fps)), n - int(round(skip_end * fps))
    if b - a < 2 * fps:
        raise RuntimeError(f"clip too short to score ({n} frames)")
    keep = np.arange(a, b)
    off_c, trk_c = take_slice(off, keep, n=n), take_slice(trk, keep, n=n)
    off_c["video"] = ""
    out = {"clip": clip, "fps": fps, "frames": int(n), "scored": [int(a), int(b)], "by_lag": {}}
    for L in lags:
        solver = WindowResolve(window=window, lag=L)
        live, times, first = replay(solver, trk, None, fps)
        if first > a:
            raise RuntimeError(f"lag {L}: first frame {first} is after the scored range ({a})")
        live_c = take_slice(live, keep - first, n=n - first)
        live_c.update(fps=np.float64(fps), n=np.int64(len(keep)))
        cost, terms, _ = sk_cost(live_c, off_c, trk_c)
        out["by_lag"][f"{L:g}"] = {"lag_s": L, "lag_frames": solver.L, "sk_cost": cost, "terms": terms,
                                   "dev": dev(live_c, off_c), "skipped": int(solver.skipped),
                                   "compute_ms_p50": float(np.percentile(times, 50) * 1e3)}
    return out


# ------------------------------------------------------------------ summary
def summarize(results, lags):
    rows = []
    for L in lags:
        k = f"{L:g}"
        c = np.array([r["by_lag"][k]["sk_cost"] for r in results])
        dm = np.array([r["by_lag"][k]["dev"]["mean"] for r in results])
        dp = np.array([r["by_lag"][k]["dev"]["p95"] for r in results])
        rows.append({"lag_s": L, "sk_cost_mean": float(c.mean()), "sk_cost_median": float(np.median(c)),
                     "sk_cost_p95": float(np.percentile(c, 95)),
                     "sk_cost_trim": float(np.sort(c)[:-1].mean()) if len(c) > 1 else float(c.mean()),
                     "dev_mean": float(dm.mean()), "dev_p95": float(dp.mean()),
                     "clips_under_1.5": int((c < 1.5).sum())})
    return rows


def fmt_report(rows, results, cfg):
    L = [f"# Lag sweep: {cfg['name']}", "",
         f"{cfg['when']} · window solver ({cfg['window']:g} s re-solved per frame) · {cfg['fps']:g} fps · "
         f"no SAM 3D Body · {len(results)} clips · scored frames {cfg['skip_start']:g} s in to "
         f"{cfg['skip_end']:g} s before the end, the same frames for every lag", "",
         "Output frame t once frames up to t + L are in. Both numbers are against the offline solve "
         "of the same 10 fps frames (1.00 / 0° = offline). **sk_cost**: motion cleanliness + fidelity "
         "penalties, ratio to offline, lower is better; its mean is pulled up by a few clips, so the "
         "median is shown too. **dev**: per-frame pose drift (mean angle over 18 limb segments); "
         "\"dev mean\" averages each clip's mean, \"dev p95\" each clip's 95th-percentile frame.", "",
         "![sk_cost and dev against lag](lag_sweep.svg)", ""]
    if cfg.get("findings"):
        L += ["## Findings", "", *cfg["findings"], ""]
    L += ["## Table", "",
         "| L (s) | L (frames) | delay at 10 fps (L + ~30 ms solve) | sk_cost mean | sk_cost mean without worst clip | "
         "sk_cost median | sk_cost p95 (over clips) | dev mean (deg) | dev p95 (deg) | clips with sk_cost < 1.5 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['lag_s']:.1f} | {int(round(r['lag_s'] * cfg['fps']))} | ~{r['lag_s'] * 1e3 + 30:.0f} ms | "
                 f"{r['sk_cost_mean']:.2f} | {r['sk_cost_trim']:.2f} | {r['sk_cost_median']:.2f} | {r['sk_cost_p95']:.2f} | "
                 f"{r['dev_mean']:.1f} | {r['dev_p95']:.1f} | {r['clips_under_1.5']}/{len(results)} |")
    lags = [r["lag_s"] for r in rows]
    L += ["", "## Per clip: sk_cost (dev mean in deg)", "",
          "| clip | " + " | ".join(f"{x:g} s" for x in lags) + " |",
          "|---|" + "---|" * len(lags)]
    for res in sorted(results, key=lambda r: -r["by_lag"][f"{lags[0]:g}"]["sk_cost"]):
        L.append(f"| {res['clip']} | " + " | ".join(
            f"{res['by_lag'][f'{x:g}']['sk_cost']:.2f} ({res['by_lag'][f'{x:g}']['dev']['mean']:.1f})"
            for x in lags) + " |")
    L += ["", "Compute time is not measured here (clips run in parallel); the window solve costs "
          "the same at every lag. Tracking latency (~70 ms) is not included in the delay column.", ""]
    return "\n".join(L)


def plot_svg(rows, path, extra=()):
    """sk_cost and dev against L, side by side (matplotlib, SVG; `extra`: more paths, e.g. a PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lags = [r["lag_s"] for r in rows]
    blue, orange, grid = "#2f6fdb", "#d1700f", "#d8dee4"
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = ((axs[0], "sk_cost vs. offline (1.00 = offline; lower is better)", "sk_cost",
               (("mean", "sk_cost_mean", blue, "-"), ("mean without worst clip", "sk_cost_trim", blue, "--"),
                ("median", "sk_cost_median", orange, "-"))),
              (axs[1], "dev: pose drift from offline", "degrees",
               (("p95 frame", "dev_p95", orange, "-"), ("mean", "dev_mean", blue, "-"))))
    for ax, title, unit, series in panels:
        for label, key, col, ls in series:
            ax.plot(lags, [r[key] for r in rows], ls, color=col, marker="o", ms=3.5, lw=2, label=label)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("lookahead L (s)")
        ax.set_ylabel(unit)
        ax.set_xticks(lags)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=grid)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axs[0].axhline(1.0, color="#59636e", lw=1, ls=":")
    fig.tight_layout()
    for p in (path, *extra):
        fig.savefig(p)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.lag_sweep", description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="*", help="clip names in takes/ (default: all with a .track.npz)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--lags", type=float, nargs="+", default=[round(0.1 * i, 1) for i in range(11)])
    ap.add_argument("--window", type=float, default=3.0, help="seconds the window solver re-solves")
    ap.add_argument("--skip-start", type=float, default=1.0, help="seconds not scored at the start (warm-up)")
    ap.add_argument("--skip-end", type=float, default=1.0, help="seconds not scored at the end (flush)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--rerender", action="store_true", help="rebuild report and plot from <name>/results.json")
    ap.add_argument("--name", help="results folder under reviews/stream/ (default: lagsweep-<timestamp>)")
    a = ap.parse_args(argv)
    if max(a.lags) >= a.window:
        sys.exit("every lag must be shorter than the window")

    if a.rerender:
        d = json.load(open(os.path.join(ROOT, "reviews", "stream", a.name, "results.json")))
        return write_out(d["results"], d["config"], os.path.join(ROOT, "reviews", "stream", a.name))
    clips = a.clips or sorted(f[:-10] for f in os.listdir(TAKES) if f.endswith(".track.npz"))
    name = a.name or dt.datetime.now().strftime("lagsweep-%Y%m%d-%H%M")
    out_dir = os.path.join(ROOT, "reviews", "stream", name)
    os.makedirs(out_dir, exist_ok=True)
    cfg = {"name": name, "when": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "fps": a.fps, "lags": a.lags,
           "window": a.window, "skip_start": a.skip_start, "skip_end": a.skip_end, "clips": clips,
           "argv": sys.argv[1:] if argv is None else argv}
    results = []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(sweep_clip, c, a.fps, a.lags, a.window, a.skip_start, a.skip_end): c for c in clips}
        for fu in cf.as_completed(futs):
            try:
                r = fu.result()
            except Exception as e:                                  # one bad clip shouldn't end the run
                log(f"[lag] {futs[fu]} FAILED: {e}")
                continue
            results.append(r)
            log(f"[lag] {r['clip']}: sk_cost " + " ".join(f"{v['sk_cost']:.2f}" for v in r["by_lag"].values()))
    if not results:
        sys.exit("no clip finished")
    write_out(results, cfg, out_dir)


def write_out(results, cfg, out_dir):
    results.sort(key=lambda r: r["clip"])
    rows = summarize(results, cfg["lags"])
    json.dump({"config": cfg, "summary": rows, "results": results},
              open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    plot_svg(rows, os.path.join(out_dir, "lag_sweep.svg"), cfg.get("_extra_plots", ()))
    rep = fmt_report(rows, results, cfg)
    open(os.path.join(out_dir, "report.md"), "w").write(rep)
    print("\n" + rep)
    log(f"[lag] -> {out_dir}")


if __name__ == "__main__":
    main()
