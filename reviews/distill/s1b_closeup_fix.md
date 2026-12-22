# S1b: close-up depth fix (ScaleGuard)

**The failure.** Eli's phone test clip (Dec 22; footage kept out of git) has a stretch at 15.6–17.4 s: he is at the
lens, back turned, legs cut off. There the lean path's root solve placed him **4–10 m away** (SAM 3D Body:
1.3–2.1 m).

**The cause.** The root solve wasn't the problem; it was fed wrong 3D and 2D.
- **The crop:** on re-entry MediaPipe sees only part of him, so its box (110–225 px) covers a torso fragment.
- **The student:** shown a fragment, it draws a whole, much smaller body inside it (mean limb 0.13–0.23 m, against
  0.30–0.36 m on good crops of the same person).
- **The result:** the placement correctly turns a tiny body into a large distance.

**The fix** (`mocap/distill/crop_track.py: ScaleGuard`; wired into `mocap.live --lean` and
`selftrack_eval.track_clip`):
- **Detect:** the person's limb scale is estimated live (running median over accepted frames). A collapse is a
  scale below 0.75x that median for 3 frames in a row.
- **Probe:** a collapse makes the guard propose a wider crop for the next frame, around the same centre: 2x, then
  3x, then the whole frame. The student runs on both the tracker's crop and the probe. The probe is kept only if
  its body is clearly bigger (1.1x); otherwise the tracker's crop stands and nothing moves. Live, the sidecar runs
  both crops and only the kept one enters the head's history (`Q` command). After every size has failed, the guard
  rests for 1 s.
- **Cost and scope:** one extra student pass, only on probe frames. Nothing tuned to a person, no change to
  placement.
- **Considered and dropped:**
  - A placement-side plausibility gate (hold the root on scale/speed outliers) made the stretch worse, 6.05 m
    median, because it held a bad anchor.
  - A "2D span" trigger was the wrong signal: the bad crops' 2D was not shrunk.
  - **v1 of this PR moved the tracker onto the wider crop unconditionally.** That hurt EgoBody (below): in
    egocentric close-ups with the person at the image edge, the student found a "body" elsewhere in the wide view
    and the self-tracking crop followed it away, up to 1,500 px.
  - Requiring 3 low frames alone, a crop-shrink test and a "new skeleton overlaps the old crop" test didn't
    separate good from bad triggers. Eli's real rescue jumps 570 px to the whole frame with no overlap.

## Results on Eli's clip (depth vs. SAM 3D Body's hips, SAM's focal for both, offline track)

| Eli's clip | before | v1 (widen) | **v2 (probe)** |
|---|---|---|---|
| 16.3–17.4 s, median error | 0.171 m | 0.040 m | **0.034 m** |
| 16.3–17.4 s, max error | 10.8 m | 0.73 m | **0.122 m** |
| whole clip, median / p95 error | 0.086 / 0.335 m | 0.079 / 0.274 m | **0.079 / 0.279 m** |
| guard | – | 84 frames widened | 6 probes, 4 kept |

**Live replay of the same clip never collapses.** Through the real live server (port 8796) MediaPipe's live
re-detections give whole-person boxes (400–1,950 px), not the 110 px torso fragment the offline track gave. So the
guard probes 0 times live on this clip, and the failure it fixes is an offline-track failure here. It stays as a
safety net for live: cheap, and it only acts on a sustained collapse.

## EgoBody arm A (S2 bake-off code, PR #21), before vs. after

Frame-weighted over recordings; overlay in px on 1920x1080; "affected" = the frames a guard action changed
(v1: the 3 frames after each widening; v2: the frame that used the kept probe and the 2 after it).

| val (17 rec, 25,416 frames) | before | v1 (widen) | **v2 (probe)** |
|---|---|---|---|
| overlay px, body / limb12 | 28.40 / 37.77 | 31.25 / 40.43 | **28.72 / 38.28** |
| root depth error | 0.0829 m | 0.0835 m | **0.0830 m** |
| PA-MPJPE limb12 | 57.40 | 57.93 | **57.47** |
| MPJPE body | 101.48 | 101.64 | **101.43** |
| depth flips | 7.14% | 7.18% | **7.13%** |
| accel error (pops proxy) | 18.70 | 18.95 | **18.66** |
| guard acts on | – | 435 frames (1.71%) | 141 probes, 96 kept (0.38%) |

| test (43 rec, 68,307 frames) | before | v1 (widen) | **v2 (probe)** |
|---|---|---|---|
| overlay px, body / limb12 | 35.55 / 42.42 | 36.37 / 43.48 | **35.70 / 42.94** |
| root depth error | 0.0770 m | 0.0768 m | **0.0767 m** |
| PA-MPJPE limb12 | 60.38 | 60.31 | **60.37** |
| MPJPE body | 102.95 | 102.42 | **102.80** |
| depth flips | 6.62% | 6.62% | **6.56%** |
| accel error (pops proxy) | 20.84 | 20.92 | **20.90** |
| guard acts on | – | 1,175 frames (1.72%) | 463 probes, 337 kept (0.49%) |

**Do the guard's actions help?** Per-frame on the affected frames (median before → after; share that improved):

| | depth | overlay | PA |
|---|---|---|---|
| v1 val (182 frames) | 0.224 → 0.35 m, 40% | 52.5 → 178.8 px, 25% | 94.4 → 132.2 mm, 19% |
| v1 test (492) | 0.372 → 0.254 m, 56% | 70.8 → 98.2 px, 40% | 108.8 → 125.5 mm, 36% |
| v2 val (37) | 0.344 → 0.364 m, 54% | 59.1 → 169.4 px, 43% | 104.2 → 115.7 mm, 32% |
| v2 test (112) | 0.472 → 0.367 m, 59% | 114.1 → 210.8 px, 46% | 108.2 → 127.1 mm, 44% |

**Verdict.**
- v1 hurt EgoBody: val overlay +2.8 px, PA +0.5 mm.
- v2 is close to neutral overall: val overlay +0.3 px, test overlay +0.15 px, depth flat to slightly better.
- On the frames it does act on, v2 helps depth more often than not but hurts overlay and PA. The guard does not
  earn anything on EgoBody; it earns its keep only on fragment-crop collapses like Eli's offline track.
- Few affected frames have EgoBody ground truth (37 on val), so they are too few to tune the keep threshold on.
  The 1.1–1.5x thresholds didn't separate good from bad there, and Eli's real rescue probes are 1.04–1.39x.

## Regression (S1's bars, original 30 clips)

| | S1 | S1b v2 |
|---|---|---|
| AIST++ PA-MPJPE (head L0) | 58.85 | **58.85** |
| 30-clip pops | 3.877 | **3.877** |
| placement vs. SAM: depth / travel | 0.150 / 0.194 m | **0.150 / 0.194 m** |
| track-loss recovery | 0 s | 0 s |
| live latency p50 / p95 (30 fps replay, 6 clips, port 8796) | 19.2 / 21.8 ms | **19.1 / 20.9 ms** (0 probes) |
| live replay of Eli's clip | – | 19.2 / 22.2 ms, 30.07 fps, 0 probes |

v1 never fired on the 30 clips. v2 can only probe where v1 would have flagged, and it needs 3 frames in a row, so
the 30-clip numbers carry over unchanged. A probe frame costs one extra student pass, about +8 ms on that frame.
