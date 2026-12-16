# Stream replay: dec16_judge_oldhands

2026-12-16 00:10 · solver: **incremental (zero lag, history 3 s, other stages on 1.5 s)** · SAM 3D Body: none · 30 clips · live retarget: causal (3 s)

*3 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **7.14** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **7.1** / 20.1 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.49 | **3.25** |
| body bone error vs. offline take (deg) | 27.5 | 27 |
| depth backwards vs. offline take (share of deep segments) | 0.235 | 0.235 |
| main limbs (upper/fore arm, thigh, shin) vs. offline take (deg) | 17.9 | 18.6 |
| main limbs: depth backwards (share) | 0.181 | 0.188 |
| root travel error (cm) | 23.2 | 36.7 |
| head error (deg) | 19.1 | 28 |
| face blendshape error | 0.024 | 0.0345 |
| finger curl error | 0.208 | 0.214 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.01) | 4.96 | 4.13 |
| judge cost drivers, offline | pops 1.09, foot_slide 0.73, jitter 0.38, jump_height 0.15 | |
| judge cost drivers, live | pops 1.42, foot_slide 0.99, jitter 0.54, fid_hand 0.19 | |

**Latency:** compute p50 25 ms, p95 36 ms (worst clip 65 ms, max push 122 ms) + lag 0 ms = **36 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 153.78 | 9.2 / 25.9 | 6.76 | 2.99 | 19.5 | 4.1 | 31 |
| phone | 4.28 | 4.3 / 14.1 | 7.90 | 4.85 | 19.8 | 13.0 | 38 |
| aist2_JB_sFM_c04 | 4.14 | 15.3 / 45.0 | 2.11 | 2.76 | 34.4 | 102.1 | 54 |
| aist2_KR_sFM_c01 | 3.93 | 8.2 / 33.4 | 5.51 | 3.04 | 31.2 | 13.5 | 34 |
| aist2_MH_sBM_c03 | 3.78 | 8.5 / 21.5 | 1.43 | 1.39 | 25.5 | 11.9 | 41 |
| dance | 3.66 | 7.3 / 17.8 | 9.26 | 3.53 | 31.2 | 30.9 | 34 |
| aist_JB_basic | 3.08 | 6.7 / 18.4 | 4.70 | 3.79 | 27.4 | 60.5 | 34 |
| aist2_JS_sBM_c04 | 2.84 | 2.6 / 9.0 | 1.66 | 2.09 | 26.5 | 9.1 | 32 |
| aist_KR_basic | 2.63 | 2.7 / 6.0 | 4.43 | 3.61 | 23.7 | 31.1 | 28 |
| aist2_LO_sBM_c01 | 2.61 | 7.5 / 30.3 | 1.89 | 3.27 | 27.5 | 16.4 | 34 |
| aist2_WA_sBM_c01 | 2.59 | 8.6 / 26.6 | 1.73 | 1.29 | 32.2 | 12.7 | 65 |
| aist_LH_adv | 1.86 | 5.4 / 14.5 | 1.75 | 1.58 | 25.4 | 31.7 | 47 |
| aist_WA_adv | 1.84 | 8.9 / 24.8 | 1.79 | 1.36 | 32.4 | 45.5 | 30 |
| aist2_JS_sBM_c01 | 1.82 | 7.3 / 13.4 | 6.71 | 5.11 | 31.7 | 59.1 | 28 |
| aist_MH_adv | 1.80 | 6.8 / 15.1 | 1.79 | 1.74 | 29.4 | 52.3 | 35 |
| aist2_PO_sFM_c05 | 1.74 | 4.1 / 11.7 | 2.70 | 1.36 | 29.1 | 44.2 | 30 |
| winner | 1.73 | 7.1 / 20.4 | 4.08 | 3.02 | 21.3 | 26.0 | 29 |
| aist2_BR_sFM_c01 | 1.63 | 11.4 / 48.9 | 1.26 | 1.04 | 26.8 | 139.4 | 29 |
| aist2_HO_sFM_c01 | 1.54 | 10.9 / 26.0 | 1.24 | 1.58 | 30.8 | 57.7 | 60 |
| aist_JS_adv | 1.49 | 8.3 / 18.3 | 3.76 | 2.52 | 30.3 | 15.7 | 33 |
| aist_PO_basic | 1.38 | 5.0 / 9.1 | 2.02 | 1.72 | 21.5 | 31.8 | 41 |
| excited | 1.35 | 7.2 / 19.6 | 1.69 | 1.41 | 22.9 | 7.4 | 36 |
| aist2_KR_sFM_c07 | 1.22 | 7.0 / 19.8 | 2.29 | 2.30 | 27.0 | 17.1 | 50 |
| aist_LO_basic | 1.17 | 5.3 / 14.6 | 1.52 | 2.01 | 24.9 | 10.7 | 36 |
| aist_HO_basic | 1.15 | 4.2 / 9.4 | 2.49 | 2.87 | 25.0 | 18.0 | 32 |
| aist2_BR_sBM_c01 | 1.14 | 5.7 / 14.3 | 5.07 | 1.51 | 27.2 | 11.2 | 41 |
| aist_BR_basic | 1.11 | 5.1 / 14.2 | 1.77 | 1.15 | 25.6 | 37.2 | 29 |
| aist2_MH_sFM_c05 | 1.03 | 8.4 / 20.4 | 2.81 | 2.76 | 30.5 | 21.9 | 31 |
| aist2_LH_sBM_c01 | 0.96 | 4.3 / 10.0 | 2.09 | 4.67 | 22.2 | 26.4 | 28 |
| aist2_HO_sFM_c03 | 0.95 | 9.7 / 29.9 | 3.38 | 2.21 | 28.5 | 142.6 | 24 |

### Face + fingers @ 10 fps (finejudge; face on 5 clips with a big enough face, fingers on 30 clips)

| | offline take (full rate) | offline @ fps | **live** | raw tracker @ fps |
|---|---|---|---|---|
| **face score** (mean of blink F1 and expression r; higher better) | 0.51 | 0.49 | 0.72 | 0.69 |
| blink F1 | 0.35 | 0.29 | 0.86 | 0.81 |
| blinks caught (recall) | 0.28 | 0.21 | 0.79 | 0.70 |
| avatar blinks that were real (precision) | 0.50 | 0.50 | 0.99 | 1.00 |
| expression r (jaw, smile, brow vs. landmark geometry) | 0.65 | 0.65 | 0.65 | 0.65 |
| **finger error**: solved hand vs. 2D hand keypoints (palm lengths; lower better) | 0.17 | 0.19 | 0.18 | 0.08 |
| finger error p90 | 0.30 | 0.36 | 0.37 | – |
| share of seen-hand frames with tracked fingers | 0.67 | 0.54 | 0.62 | – |
| finger jitter (curl change, per 1/30 s) | 0.03 | 0.02 | 0.03 | – |
| blinks: true / avatar / false | 29 / 20 / 1 | 29 / 17 / 1 | 29 / 41 / 1 | 29 / 38 / 0 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
