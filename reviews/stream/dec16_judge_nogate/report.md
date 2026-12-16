# Stream replay: dec16_judge_nogate

2026-12-16 00:10 · solver: **incremental (zero lag, history 3 s, other stages on 1.5 s)** · SAM 3D Body: none · 30 clips · live retarget: causal (3 s)

*3 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **1.93** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **7.1** / 20.1 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.14 | **2.61** |
| body bone error vs. offline take (deg) | 27.5 | 27 |
| depth backwards vs. offline take (share of deep segments) | 0.235 | 0.235 |
| main limbs (upper/fore arm, thigh, shin) vs. offline take (deg) | 17.9 | 18.6 |
| main limbs: depth backwards (share) | 0.181 | 0.188 |
| root travel error (cm) | 23.2 | 36.7 |
| head error (deg) | 19.1 | 28 |
| face blendshape error | 0.024 | 0.0345 |
| finger curl error | 0.167 | 0.17 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.01) | 4.96 | 4.13 |
| judge cost drivers, offline | pops 0.85, foot_slide 0.71, jitter 0.36, jump_height 0.15 | |
| judge cost drivers, live | pops 1.03, foot_slide 0.96, jitter 0.51, levitate 0.04 | |

**Latency:** compute p50 26 ms, p95 35 ms (worst clip 58 ms, max push 118 ms) + lag 0 ms = **35 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| aist2_KR_sFM_c01 | 3.93 | 8.2 / 33.4 | 2.69 | 1.70 | 31.2 | 13.5 | 37 |
| aist2_MH_sBM_c03 | 3.09 | 8.5 / 21.5 | 1.26 | 1.21 | 25.5 | 11.9 | 42 |
| aist_JB_basic | 3.08 | 6.7 / 18.4 | 2.51 | 2.56 | 27.4 | 60.5 | 58 |
| aist2_JB_sFM_c04 | 2.92 | 15.3 / 45.0 | 1.69 | 2.45 | 34.4 | 102.1 | 55 |
| aist2_JS_sBM_c04 | 2.84 | 2.6 / 9.0 | 0.92 | 1.61 | 26.5 | 9.1 | 32 |
| dance | 2.78 | 7.3 / 17.8 | 6.39 | 3.13 | 31.2 | 30.9 | 49 |
| phone | 2.67 | 4.3 / 14.1 | 7.85 | 4.83 | 19.8 | 13.0 | 31 |
| aist_KR_basic | 2.63 | 2.7 / 6.0 | 4.41 | 3.56 | 23.7 | 31.1 | 36 |
| aist2_LO_sBM_c01 | 2.61 | 7.5 / 30.3 | 1.76 | 3.22 | 27.5 | 16.4 | 34 |
| aist2_WA_sBM_c01 | 2.59 | 8.6 / 26.6 | 1.62 | 1.22 | 32.2 | 12.7 | 37 |
| aist_LH_adv | 1.86 | 5.4 / 14.5 | 1.53 | 1.43 | 25.4 | 31.7 | 36 |
| aist_WA_adv | 1.84 | 8.9 / 24.8 | 1.61 | 1.20 | 32.4 | 45.5 | 37 |
| aist2_JS_sBM_c01 | 1.82 | 7.3 / 13.4 | 3.26 | 2.59 | 31.7 | 59.1 | 32 |
| aist_MH_adv | 1.80 | 6.8 / 15.1 | 1.54 | 1.54 | 29.4 | 52.3 | 36 |
| expressions | 1.78 | 9.2 / 25.9 | 5.03 | 3.07 | 19.5 | 4.1 | 34 |
| aist2_PO_sFM_c05 | 1.74 | 4.1 / 11.7 | 2.60 | 1.26 | 29.1 | 44.2 | 36 |
| winner | 1.73 | 7.1 / 20.4 | 3.69 | 2.86 | 21.3 | 26.0 | 28 |
| aist2_BR_sFM_c01 | 1.63 | 11.4 / 48.9 | 1.18 | 1.02 | 26.8 | 139.4 | 22 |
| aist2_HO_sFM_c01 | 1.54 | 10.9 / 26.0 | 1.06 | 1.55 | 30.8 | 57.7 | 21 |
| aist_JS_adv | 1.49 | 8.3 / 18.3 | 3.25 | 2.09 | 30.3 | 15.7 | 37 |
| aist_PO_basic | 1.38 | 5.0 / 9.1 | 2.02 | 1.73 | 21.5 | 31.8 | 37 |
| excited | 1.35 | 7.2 / 19.6 | 1.57 | 1.33 | 22.9 | 7.4 | 33 |
| aist2_KR_sFM_c07 | 1.22 | 7.0 / 19.8 | 2.06 | 2.12 | 27.0 | 17.1 | 34 |
| aist_LO_basic | 1.17 | 5.3 / 14.6 | 1.34 | 1.81 | 24.9 | 10.7 | 28 |
| aist_HO_basic | 1.15 | 4.2 / 9.4 | 1.68 | 2.06 | 25.0 | 18.0 | 37 |
| aist2_BR_sBM_c01 | 1.14 | 5.7 / 14.3 | 4.93 | 1.39 | 27.2 | 11.2 | 21 |
| aist_BR_basic | 1.11 | 5.1 / 14.2 | 1.74 | 1.15 | 25.6 | 37.2 | 34 |
| aist2_MH_sFM_c05 | 1.03 | 8.4 / 20.4 | 2.37 | 2.40 | 30.5 | 21.9 | 30 |
| aist2_LH_sBM_c01 | 0.96 | 4.3 / 10.0 | 1.67 | 4.10 | 22.2 | 26.4 | 35 |
| aist2_HO_sFM_c03 | 0.95 | 9.7 / 29.9 | 3.17 | 2.01 | 28.5 | 142.6 | 30 |

### Face + fingers @ 10 fps (finejudge; face on 5 clips with a big enough face, fingers on 30 clips)

| | offline take (full rate) | offline @ fps | **live** | raw tracker @ fps |
|---|---|---|---|---|
| **face score** (mean of blink F1 and expression r; higher better) | 0.51 | 0.49 | 0.72 | 0.69 |
| blink F1 | 0.35 | 0.29 | 0.86 | 0.81 |
| blinks caught (recall) | 0.28 | 0.21 | 0.79 | 0.70 |
| avatar blinks that were real (precision) | 0.50 | 0.50 | 0.99 | 1.00 |
| expression r (jaw, smile, brow vs. landmark geometry) | 0.65 | 0.65 | 0.65 | 0.65 |
| **finger error**: solved hand vs. 2D hand keypoints (palm lengths; lower better) | 0.13 | 0.12 | 0.09 | 0.08 |
| finger error p90 | 0.23 | 0.22 | 0.16 | – |
| share of seen-hand frames with tracked fingers | 1.00 | 0.94 | 0.96 | – |
| finger jitter (curl change, per 1/30 s) | 0.04 | 0.02 | 0.03 | – |
| blinks: true / avatar / false | 29 / 20 / 1 | 29 / 17 / 1 | 29 / 41 / 1 | 29 / 38 / 0 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
