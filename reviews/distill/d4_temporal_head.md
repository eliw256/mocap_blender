# D4: causal temporal head (2026-12-19)

Branch claude/temporal-head (on PR #9). Student: dec18_full/best (frozen). Code:
`mocap/distill/temporal_data.py` (precompute), `temporal.py` (head), `sigma.py` (per-joint
confidence), `stream_eval.py --head`. Logs and calibration in `d4/`; streaming numbers in `stream_eval.jsonl`.

**Setup**
- **Data:** the frozen student's real outputs on 5,049 continuous BEDLAM training tracks (700k body-frames, 64–300
  frames each). Crops use tracker-like box jitter, because the student is cleaner on its training scenes: 40.7 vs.
  53.3 mm held out. Precompute took 86 min.
- **Head:** the last 30 frames + L lookahead → a correction to the student's 3D at frame t. Loss is position +
  velocity + acceleration over 16 consecutive outputs. The head never reads its own outputs.
- **Size and speed:** 3.5 M parameters, 1.6 ms per live frame (PyTorch FP16, batch 1). Training took about 25 min
  per head (20k steps).

## Results (streaming evaluation: held-out BEDLAM sequences in order + our 30 real clips)

| | BEDLAM seq. body mm | accel mm/frame² (GT 4.4) | limb change deg/frame (GT 2.0) | real-clip pops (pipeline 1.67) | jitter (0.123) | limbs vs. pipeline deg |
|---|---|---|---|---|---|---|
| student per frame | 52.3 | 27.3 | 4.08 | 7.31 | 0.243 | 16.7 |
| + head, keypoints + summary token, **L=1** | **49.3** | **7.6** | **2.41** | **3.47** | **0.162** | **16.1** |
| + head, keypoints + summary token, L=0 | 50.5 | 9.8 | 2.58 | 3.90 | 0.171 | 16.6 |
| + head, keypoints + sigma, L=1 | 51.6 | 7.6 | 2.38 | 3.53 | 0.166 | 17.1 |

dance.mp4 (real, unseen): limb change 6.49 → 3.71 deg/frame with the L=1 head, at the same accuracy
(17.8 vs. 18.0 deg from the pipeline). Render: `renders/distill_temporal_head_dance.mp4` (local).

**Reading:**
- **The head works and costs no accuracy.** It is 3 mm *more* accurate than the student alone, and the student's
  acceleration drops 3.6x (27.3 → 7.6, against 4.4 for ground truth). Real-clip pops halve (7.31 → 3.47) but are
  still about 2x the offline pipeline's.
- **One frame of lookahead (33 ms) is worth it:** acceleration 9.8 → 7.6, pops 3.90 → 3.47, 1.2 mm.

## Sigma (per-joint confidence)

An MLP on the student's head token, trained with the exponential NLL of the real 3D error.

| | E[e/sigma] (1 = calibrated) | Spearman(sigma, error) |
|---|---|---|
| training tracks, body / hands | 1.00 / 1.00 | 0.76 / 0.77 |
| held-out tracks, body / hands | **1.26 / 1.33** | **0.53 / 0.51** |

Held-out body deciles [predicted sigma, actual error] mm: [12, 19], [22, 33], [26, 37], [30, 40], [35, 44], [40, 49],
[46, 54], [55, 62], [70, 74], [132, 126].

- **Sigma ranks errors correctly but underestimates them on new scenes,** by about 26–33%. Actual error rises with
  sigma in every decile, but the low deciles are overconfident. That's the student being cleaner on its training
  scenes, as expected. A single scale fitted on part of the held-out data would fix the level; I didn't do it.
- **Sigma adds nothing over the summary token as the head's input.** keypoints + sigma is 2.3 mm less accurate than
  keypoints + summary token, with the same smoothness (7.58 vs. 7.60 accel), slightly more pops (3.53 vs. 3.47) and
  1 degree further from the pipeline. That's expected in hindsight: sigma is computed *from* that token, so it can
  only carry less of what the token already carries. Sigma's value is as a readable confidence for logic outside the
  network (blending with the pipeline, flagging bad frames), not as a better input to this head.

## Next

- Pops are still 2x the pipeline's. Options: a longer window, a training loss on the judge's pop formula, or the
  hands' own temporal head.
- Live wiring: student (TensorRT) + head in `mocap.live`, with a latency check against the 100 ms budget.
- If sigma is wanted for blending: fit the scale on part of the held-out tracks, then calibrate on real clips.
