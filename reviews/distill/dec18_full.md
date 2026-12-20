# Full pass: `dec18_full` (2026-12-18 09:40 → 12-19 ~09:40)

Commit bc934c2 · warm start from dec17_short · one pass over every training body-frame (4.94 M,
27 BEDLAM v1 scenes), batch 16 · first 6 of 12 DINOv2 blocks frozen + torch.compile · 57 crops/s,
loader wait about 1% · about 24 h including the streaming evaluations.

## Held-out validation (3 scenes, 2,100 fixed crops)

| step | body mm | hands mm | hands rel. wrist mm | body 2D px |
|---|---|---|---|---|
| dec17_short (start) | 78.7 | 110 | 46.3 | 10.2 |
| 5,000 | 90.1 | 124.6 | 50.8 | 11.85 |
| 55,000 | 71.0 | 103.4 | 43.1 | 9.43 |
| 105,000 | 66.2 | 98.2 | 40.8 | 8.42 |
| 155,000 | 62.5 | 91.1 | 38.7 | 7.86 |
| 205,000 | 57.7 | 84.5 | 36.3 | 7.15 |
| 255,000 | 55.7 | 82.3 | 35.1 | 6.69 |
| 295,000 | 53.5 | 79.3 | 34.6 | 6.42 |
| 308,499 | 53.8 | 80.1 | 34.7 | 6.48 |

Best: **53.5 mm** body (step 295k), hands 80.1 mm, hands relative to the wrist 34.7 mm, 2D 6.5 px.

## Streaming evaluation (`stream_eval.jsonl`; continuous video, student per frame, no smoothing)

| checkpoint | BEDLAM seq. mm | accel mm/frame² (GT 4.4) | limb change deg/frame (GT 2.0) | real-clip pops (pipeline 1.67) | jitter (0.12) | limb vs. pipeline deg |
|---|---|---|---|---|---|---|
| dec17_short @ 36,000 | 78.3 | 30.29 | 3.92 | 6.797 | 0.241 | 19.7 |
| dec18_full@last @ 10,000 | 89.9 | 33.06 | 4.24 | 7.683 | 0.266 | 20.9 |
| dec18_full@last @ 65,000 | 71.1 | 30.29 | 4.14 | 7.441 | 0.25 | 18.7 |
| dec18_full@last @ 115,000 | 65.2 | 29.46 | 4.3 | 7.634 | 0.249 | 17.6 |
| dec18_full@last @ 170,000 | 60.7 | 29.41 | 4.34 | 7.875 | 0.253 | 17.9 |
| dec18_full@last @ 225,000 | 54.2 | 26.89 | 4.04 | 7.172 | 0.238 | 16.9 |
| dec18_full@last @ 280,000 | 52.9 | 27.42 | 4.12 | 7.395 | 0.246 | 16.6 |
| dec18_full@best @ 295,000 | 52.3 | 27.28 | 4.08 | 7.309 | 0.243 | 16.7 |

Accuracy improved on BEDLAM (78 → 52 mm) and on real video (limb directions vs. the pipeline 19.7 → 16.7°;
dance.mp4 21.4 → 18.0°). Smoothness did not: the per-frame student's acceleration stays at about 6× ground
truth, and its pops at about 4.4× the pipeline's. That is the per-frame design, and it is D4's job.
