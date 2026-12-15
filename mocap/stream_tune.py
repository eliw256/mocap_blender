"""Tune solver parameters for the LIVE path: sk_cost at 10 fps and zero lag.

  python -m mocap.stream_tune --hours 1                      start or resume the default study
  python -m mocap.stream_tune --report                       train/validation summary of the best

The offline tuner (mocap/tune.py) tunes the whole-clip solver at the video's frame rate.
Live sees 10 fps and only the past (the 100 ms total delay target leaves no lag), where
each sample carries more noise and the 30 fps hand-tuned values may not fit. Each trial
replays the TRAIN clips through the causal solver with candidate parameters and scores
sk_cost (skeleton, before Blender) against the offline solve of the same frames with
DEFAULT parameters (1.00 = as clean as offline); dev is recorded too. The skeleton score
skips Blender, whose retarget looks ahead. TPE (Optuna) proposes the next candidate;
the study is stored in reviews/stream/tune_<study>/study.db.

Overfitting guard: clips are split by performer. The VALIDATION clips (other people)
are never seen by the search and are scored only for the report.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time

import numpy as np

from . import params
from .stream import TAKES, CausalSolver, log, run_clip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = [k for k in params.TUNABLE if k != "body.sam_trust"]


def group_of(clip):
    return clip.split("_")[1] if clip.startswith("aist") else clip


def split_clips():
    clips = sorted(f[:-10] for f in os.listdir(TAKES) if f.endswith(".track.npz"))
    groups = sorted({group_of(c) for c in clips})
    rng = np.random.default_rng(1)
    val_groups = set(rng.choice(groups, size=len(groups) // 3, replace=False))
    return [c for c in clips if group_of(c) not in val_groups], [c for c in clips if group_of(c) in val_groups]


def evaluate(clips, prm, fps, sam3d, jobs, work):
    solver = CausalSolver(window=3.0)
    out = {}
    with cf.ProcessPoolExecutor(jobs) as ex:
        futs = {ex.submit(run_clip, c, fps, solver, sam3d, False, work, 2, prm, True): c for c in clips}
        for fu in cf.as_completed(futs):
            out[futs[fu]] = fu.result()
    return out


def costs(res):
    return {c: r["sk"]["cost"] for c, r in res.items()}


def devs(res):
    return {c: r["sk"]["dev"]["mean"] for c, r in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="live10_lag0")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--sam3d", default="none", choices=["none", "oracle"])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d = os.path.join(ROOT, "reviews", "stream", f"tune_{a.study}")
    work = os.path.join(d, "work")
    os.makedirs(work, exist_ok=True)
    train, val = split_clips()
    st = optuna.create_study(study_name=a.study, storage=f"sqlite:///{d}/study.db", direction="minimize",
                             load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=0, multivariate=True))
    json.dump({"train": train, "validation": val, "space": SPACE, "lag": 0.0, "fps": a.fps, "sam3d": a.sam3d,
               "objective": "sk_cost vs. offline solve of the same frames, default parameters"},
              open(os.path.join(d, "config.json"), "w"), indent=1)
    if not a.report:
        if not st.trials:
            st.enqueue_trial({k: params.DEFAULTS[k] for k in SPACE})
        deadline = time.time() + a.hours * 3600
        log(f"[stream_tune] {len(train)} train / {len(val)} validation clips, {len(SPACE)} params, lag 0, "
            f"{len(st.trials)} trials so far")

        def objective(trial):
            prm = {k: trial.suggest_float(k, *params.SPEC[k][1]) for k in SPACE}
            t0 = time.time()
            res = evaluate(train, prm, a.fps, a.sam3d, a.jobs, work)
            per = costs(res)
            trial.set_user_attr("per_clip", per)
            trial.set_user_attr("dev", float(np.mean(list(devs(res).values()))))
            v = float(np.mean(list(per.values())))
            best = min([v] + [t.value for t in st.trials if t.value is not None])
            log(f"[stream_tune] trial {trial.number}: train sk_cost {v:.3f} (best {best:.3f}), "
                f"dev {trial.user_attrs['dev']:.1f} deg, {time.time() - t0:.0f} s")
            return v

        while time.time() < deadline:
            st.optimize(objective, n_trials=1, catch=(RuntimeError,))

    # report: default vs best on train and validation
    done = [t for t in st.trials if t.value is not None]
    best = min(done, key=lambda t: t.value)
    first = done[0]
    rows = []
    for name, t in (("defaults", first), (f"best (trial {best.number})", best)):
        rv = evaluate(val, dict(t.params), a.fps, a.sam3d, a.jobs, work)
        cv = costs(rv)
        rows.append((name, t.value, t.user_attrs.get("dev", float("nan")), float(np.mean(list(cv.values()))),
                     float(np.mean(list(devs(rv).values())))))
    prm_best = {k: round(v, 3) for k, v in best.params.items()}
    json.dump(prm_best, open(os.path.join(d, "best.json"), "w"), indent=1)
    L = [f"# Live tuning: {a.study}", "", f"{len(done)} trials · train {len(train)} clips, validation "
         f"{len(val)} clips of other performers ({', '.join(sorted({group_of(c) for c in val}))})", "",
         "| | train sk_cost | train dev (deg) | validation sk_cost | validation dev (deg) |", "|---|---|---|---|---|"]
    L += [f"| {n} | {tr:.2f} | {td:.1f} | {vm:.2f} | {vd:.1f} |" for n, tr, td, vm, vd in rows]
    L += ["", "| parameter | default | best |", "|---|---|---|"]
    L += [f"| {k} | {params.DEFAULTS[k]:g} | {v:g} |" for k, v in prm_best.items()]
    rep = "\n".join(L) + "\n"
    open(os.path.join(d, "report.md"), "w").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
