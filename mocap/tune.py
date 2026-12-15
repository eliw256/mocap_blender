"""Overnight solver tuning: search solver parameters, judge every candidate, report in the morning.

  python -m mocap.tune --hours 8                    start (or resume) tonight's study
  python -m mocap.tune --hours 8 --study nov30      named study (resumes if it exists)
  python -m mocap.tune --report --study nov30       just (re)build the morning report

Each trial: solve every clip with candidate parameters (tracking is cached, so no neural
nets run), retarget onto the avatar in Blender, export the evaluated motion, and score it
with mocap/judge.py relative to the hand-tuned defaults. Optuna's TPE sampler proposes
the next candidate. Progress is stored in reviews/tuning/<study>/study.db after every
trial, so a crash or reboot loses at most one trial: re-run the same command to resume.

At the end, the best few candidates are rendered next to the baseline and Gemma gets a
second look at each candidate's worst moments (with thinking on). Gemma is noisy (it
caught 5/9 planted glitches with 3/9 false alarms in testing), so it never picks the
winner; it can only demote a candidate it flags clearly more often than the baseline.

Nothing is changed in the solver. To use the result:
  MOCAP_PARAMS=reviews/tuning/<study>/best.json .venv/bin/python -m mocap run clip.mp4 ...
or copy the values into the defaults in mocap/params.py once you've watched the videos.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import judge, params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLEND = os.path.join(ROOT, "skip4D_Chibi_Base_MAMMAL_V1.2.1.blend")
PROFILE = os.path.join(ROOT, "profiles", "skip4d_chibi.json")
ADDON = os.path.join(ROOT, "blender", "vrc_mocap.py")
PY = sys.executable


def log(msg):
    print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)


def available_clips():
    tk = os.path.join(ROOT, "takes")
    return sorted(f[:-10] for f in os.listdir(tk) if f.endswith(".track.npz"))


# ------------------------------------------------------------------ one evaluation
def _run(cmd, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])}... failed:\n{(p.stdout + p.stderr)[-1500:]}")
    return p.stdout


def evaluate_clip(clip, prm, work, preview=None):
    """Solve + retarget + export one clip with parameters prm. Returns (metrics, per_frame)."""
    from .devices import blender_exe
    track = os.path.join(ROOT, "takes", f"{clip}.track.npz")
    take = os.path.join(work, f"{clip}.take.npz")
    motion = os.path.join(work, f"{clip}.motion.npz")
    pj = os.path.join(work, f"{clip}.params.json")
    with open(pj, "w") as fh:
        json.dump(prm, fh)
    _run([PY, "-m", "mocap", "solve", track, "-o", take, "--params", pj])
    cmd = [blender_exe(), "-b", BLEND, "--python", ADDON, "--", "apply", "--take", take,
           "--profile", PROFILE, "--export", motion]
    if preview:
        cmd += ["--preview", preview, "--preview-size", "540x960"]
    _run(cmd)
    m, per_frame = judge.clip_metrics(np.load(take), np.load(track), np.load(motion))
    return m, per_frame


def evaluate(clips, prm, workers, keep=None, previews=None):
    work = keep or tempfile.mkdtemp(prefix="mocap_tune_")
    try:
        with cf.ThreadPoolExecutor(workers) as ex:
            futs = {c: ex.submit(evaluate_clip, c, prm, work,
                                 previews.get(c) if previews else None) for c in clips}
            return {c: f.result() for c, f in futs.items()}
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ study
def study_dir(name):
    d = os.path.join(ROOT, "reviews", "tuning", name)
    os.makedirs(d, exist_ok=True)
    return d


def load_baseline(d, clips, workers):
    path = os.path.join(d, "baseline.json")
    if os.path.exists(path):
        base = json.load(open(path))
        if set(clips) <= set(base):
            return base
    log("[tune] scoring the hand-tuned defaults (the baseline every candidate is compared to)")
    res = evaluate(clips, params.DEFAULTS, workers)
    base = {c: m for c, (m, _pf) in res.items()}
    json.dump(base, open(path, "w"), indent=1)
    return base


def score(res, base):
    per_clip = {c: judge.relative_cost(m, base[c]) for c, (m, _pf) in res.items()}
    return float(np.mean([v[0] for v in per_clip.values()])), per_clip


def run_study(a):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d = study_dir(a.study)
    clips = a.clips or available_clips()
    space = a.space or params.TUNABLE
    base = load_baseline(d, clips, a.workers)
    baseline_cost = 1.0
    st = optuna.create_study(study_name=a.study, storage=f"sqlite:///{d}/study.db",
                             direction="minimize", load_if_exists=True,
                             sampler=optuna.samplers.TPESampler(seed=a.seed, multivariate=True))
    if not st.trials:
        st.enqueue_trial({k: params.DEFAULTS[k] for k in space})
    json.dump({"clips": clips, "space": space, "started": dt.datetime.now().isoformat()},
              open(os.path.join(d, "config.json"), "w"), indent=1)
    deadline = time.time() + a.hours * 3600
    log(f"[tune] study '{a.study}': {len(clips)} clips, {len(space)} parameters, "
        f"{len(st.trials)} trials so far, running until {dt.datetime.fromtimestamp(deadline):%H:%M}")

    def objective(trial):
        prm = {k: trial.suggest_float(k, *params.SPEC[k][1]) for k in space}
        t0 = time.time()
        res = evaluate(clips, prm, a.workers)
        cost, per_clip = score(res, base)
        trial.set_user_attr("per_clip", {c: v[0] for c, v in per_clip.items()})
        trial.set_user_attr("terms", {c: v[1] for c, v in per_clip.items()})
        trial.set_user_attr("metrics", {c: m for c, (m, _pf) in res.items()})
        best = min([cost] + [t.value for t in st.trials if t.value is not None])
        log(f"[tune] trial {trial.number}: cost {cost:.3f} (baseline {baseline_cost:.2f}, "
            f"best {best:.3f}) in {time.time() - t0:.0f}s")
        return cost

    while time.time() < deadline:
        try:
            st.optimize(objective, n_trials=1, catch=(RuntimeError,))
        except KeyboardInterrupt:
            log("[tune] interrupted; progress is saved")
            break
    make_report(a)


# ------------------------------------------------------------------ morning report
def gemma_second_look(clips, d, cand_prev, base_prev, per_frame_c, n_windows=2):
    """Paired filmstrips at the candidate's worst moments: candidate vs baseline."""
    from . import glitch_check
    flags = {"candidate": 0, "baseline": 0, "windows": 0, "notes": []}
    if not glitch_check.available():
        flags["notes"].append("Gemma not reachable; skipped")
        return flags
    for c in clips:
        for f in glitch_check.worst_windows(per_frame_c[c], n_windows):
            rc = glitch_check.ask(cand_prev[c], f)
            rb = glitch_check.ask(base_prev[c], f)
            flags["windows"] += 1
            flags["candidate"] += rc["glitch"]
            flags["baseline"] += rb["glitch"]
            if rc["glitch"] and not rb["glitch"]:
                flags["notes"].append(f"{c} frame {f}: {rc['description'][:160]}")
    return flags


def make_report(a):
    import optuna
    d = study_dir(a.study)
    st = optuna.load_study(study_name=a.study, storage=f"sqlite:///{d}/study.db")
    cfg = json.load(open(os.path.join(d, "config.json")))
    clips = cfg["clips"]
    base = json.load(open(os.path.join(d, "baseline.json")))
    done = [t for t in st.trials if t.value is not None]
    if not done:
        log("[tune] no finished trials yet")
        return
    done.sort(key=lambda t: t.value)
    baseline_cost = 1.0
    top = done[:a.top]
    log(f"[tune] report: {len(done)} trials, best {top[0].value:.3f} vs baseline {baseline_cost:.2f}")

    vid = os.path.join(d, "videos")
    os.makedirs(vid, exist_ok=True)
    base_prev = {c: os.path.join(vid, f"{c}_baseline.mp4") for c in clips}
    if not all(os.path.exists(p) for p in base_prev.values()):
        evaluate(clips, params.DEFAULTS, a.workers, previews=base_prev)
    rows = []
    for rank, t in enumerate(top):
        prm = {**params.DEFAULTS, **t.params}
        prev = {c: os.path.join(vid, f"{c}_trial{t.number}.mp4") for c in clips}
        res = evaluate(clips, prm, a.workers, previews=prev)
        g = gemma_second_look(clips, d, prev, base_prev, {c: pf for c, (_m, pf) in res.items()}) \
            if not a.no_gemma else {"candidate": 0, "baseline": 0, "windows": 0, "notes": ["skipped"]}
        vetoed = g["windows"] > 0 and g["candidate"] - g["baseline"] >= max(2, g["windows"] // 3)
        better = sum(t.user_attrs["per_clip"][c] < baseline_cost - 0.01 for c in clips)
        rows.append({"trial": t.number, "cost": t.value, "params": prm, "gemma": g, "vetoed": vetoed,
                     "clips_better": better, "per_clip": t.user_attrs["per_clip"],
                     "metrics": t.user_attrs["metrics"], "previews": prev})
    pick = next((r for r in rows if not r["vetoed"] and r["cost"] < baseline_cost - 0.02
                 and r["clips_better"] >= max(1, len(clips) - 1)), None)
    if pick:
        json.dump({k: v for k, v in pick["params"].items() if v != params.DEFAULTS[k]},
                  open(os.path.join(d, "best.json"), "w"), indent=1)
        for c in clips:   # side-by-side: baseline | recommended
            out = os.path.join(vid, f"{c}_compare.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", base_prev[c], "-i", pick["previews"][c],
                            "-filter_complex", "[0:v][1:v]hstack=inputs=2,format=yuv420p", "-an", out])
    write_report(d, a.study, rows, pick, base, clips, len(done), baseline_cost)


def write_report(d, name, rows, pick, base, clips, n_trials, baseline_cost):
    L = [f"# Overnight solver tuning: {name}", "",
         f"{n_trials} candidates judged on {len(clips)} clips ({', '.join(clips)}). "
         f"Cost is relative to the current hand-tuned solver, which scores **{baseline_cost:.2f}** on every clip "
         "(0.90 = 10% better). Lower is better. Fidelity may drop at most a little before it's penalised, so a lower cost means "
         "better-looking motion that still follows the performance.", ""]
    if pick:
        L += [f"## Recommendation: trial {pick['trial']} (cost {pick['cost']:.3f}, "
              f"{(1 - pick['cost'] / baseline_cost):.0%} better)", "",
              "Watch `videos/<clip>_compare.mp4` (left: current solver, right: candidate) before adopting it. "
              "To try it on any clip:", "",
              "```bash", f"MOCAP_PARAMS=reviews/tuning/{name}/best.json .venv/bin/python -m mocap run clip.mp4 --preview",
              "```", "", "| parameter | current | candidate | what it does |", "|---|---|---|---|"]
        for k, v in pick["params"].items():
            if abs(v - params.DEFAULTS[k]) > 1e-9:
                L.append(f"| `{k}` | {params.DEFAULTS[k]:g} | {v:.3g} | {params.SPEC[k][2]} |")
    else:
        L += ["## No recommendation", "",
              "No candidate beat the hand-tuned solver clearly on nearly every clip without Gemma objecting. "
              "The current solver stays as it is.", ""]
    L += ["", "## Top candidates", "",
          "| trial | cost | clips better | Gemma flags (cand / baseline / windows) | status |", "|---|---|---|---|---|"]
    for r in rows:
        g = r["gemma"]
        st = "vetoed by Gemma" if r["vetoed"] else ("recommended" if pick and r is pick else "")
        L.append(f"| {r['trial']} | {r['cost']:.3f} | {r['clips_better']}/{len(clips)} | "
                 f"{g['candidate']} / {g['baseline']} / {g['windows']} | {st} |")
    if rows:
        r = pick or rows[0]
        L += ["", f"## Per clip, trial {r['trial']} vs current", "",
              "| clip | cost | pops | jitter | foot slide (m/s) | hand in head (m) | floating (m) | jump height (m) | motion lost | body dir. error (deg) | face error |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in clips:
            m, b = r["metrics"][c], base[c]
            f = lambda k, fmt: f"{b.get(k, 0):{fmt}} → {m.get(k, 0):{fmt}}" if k in m else "-"
            L.append(f"| {c} | {r['per_clip'][c]:.2f} | {f('pops', '.2f')} | {f('jitter', '.3f')} | "
                     f"{f('foot_slide', '.3f')} | {f('hand_head', '.4f')} | {f('levitate', '.4f')} | {f('jump_height', '.3f')} | "
                     f"{f('fid_motion', '.0%')} | {f('fid_body', '.1f')} | {f('fid_face', '.4f')} |")
        notes = [n for rr in rows for n in rr["gemma"]["notes"] if n != "skipped"]
        if notes:
            L += ["", "## What Gemma noticed (candidate flagged, baseline not)", ""] + [f"- {n}" for n in notes[:20]]
    with open(os.path.join(d, "report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    log(f"[tune] report written: {os.path.relpath(os.path.join(d, 'report.md'), ROOT)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mocap.tune", description=__doc__.split("\n")[0])
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--study", default=dt.date.today().isoformat())
    ap.add_argument("--clips", nargs="+", help="default: every takes/*.track.npz")
    ap.add_argument("--space", nargs="+", help="parameters to tune (default: params.TUNABLE)")
    ap.add_argument("--workers", type=int, default=5, help="clips evaluated in parallel")
    ap.add_argument("--top", type=int, default=4, help="candidates rendered and shown to Gemma")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-gemma", action="store_true")
    ap.add_argument("--report", action="store_true", help="only rebuild the report")
    a = ap.parse_args(argv)
    if a.report:
        return make_report(a)
    run_study(a)


if __name__ == "__main__":
    main()
