# Stream replay: dec16_phone_pops

2026-12-16 10:34 · solver: **incremental (zero lag, history 3 s, other stages on 1.5 s)** · SAM 3D Body: none · 30 clips · live retarget: causal (3 s)

*5 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **5.46** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **7.4** / 20.5 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 3.11 | **4.23** |
| body bone error vs. offline take (deg) | 27.5 | 26.9 |
| depth backwards vs. offline take (share of deep segments) | 0.233 | 0.233 |
| main limbs (upper/fore arm, thigh, shin) vs. offline take (deg) | 18 | 18.4 |
| main limbs: depth backwards (share) | 0.182 | 0.186 |
| root travel error (cm) | 23.2 | 36.3 |
| head error (deg) | 19.1 | 28 |
| face blendshape error | 0.024 | 0.0345 |
| finger curl error | 0.186 | 0.186 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.01) | 4.92 | 4.08 |
| judge cost drivers, offline | roll_pops 1.32, pops 0.81, foot_slide 0.54, jitter 0.29 | |
| judge cost drivers, live | roll_pops 2.25, pops 0.83, foot_slide 0.72, jitter 0.36 | |

**Latency:** compute p50 20 ms, p95 26 ms (worst clip 36 ms, max push 80 ms) + lag 0 ms = **26 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 110.77 | 11.8 / 35.1 | 4.97 | 3.40 | 19.4 | 4.7 | 26 |
| aist2_KR_sFM_c01 | 3.88 | 8.7 / 33.8 | 2.82 | 2.01 | 31.0 | 15.2 | 34 |
| aist2_MH_sBM_c03 | 3.06 | 8.8 / 19.3 | 4.22 | 3.57 | 25.8 | 11.9 | 26 |
| aist_JB_basic | 3.04 | 7.0 / 18.5 | 5.84 | 4.28 | 27.1 | 61.0 | 25 |
| aist2_JB_sFM_c04 | 2.92 | 15.8 / 45.0 | 3.41 | 3.43 | 34.9 | 102.0 | 21 |
| aist2_JS_sBM_c04 | 2.81 | 2.6 / 9.0 | 4.31 | 2.54 | 26.5 | 9.1 | 19 |
| dance | 2.65 | 7.3 / 16.7 | 15.80 | 8.03 | 31.1 | 28.2 | 28 |
| aist_KR_basic | 2.61 | 2.7 / 6.2 | 4.95 | 3.73 | 23.7 | 31.1 | 31 |
| aist2_WA_sBM_c01 | 2.56 | 8.8 / 26.6 | 2.70 | 1.96 | 32.3 | 12.7 | 27 |
| aist2_LO_sBM_c01 | 2.55 | 7.5 / 30.3 | 2.54 | 2.95 | 27.5 | 16.5 | 27 |
| aist_LH_adv | 1.82 | 5.8 / 15.2 | 2.23 | 1.74 | 25.4 | 31.4 | 31 |
| aist_WA_adv | 1.82 | 9.1 / 24.8 | 2.39 | 1.84 | 32.4 | 45.4 | 29 |
| aist2_PO_sFM_c05 | 1.74 | 4.2 / 11.7 | 6.04 | 3.68 | 29.1 | 44.2 | 27 |
| winner | 1.74 | 7.4 / 20.6 | 6.67 | 3.99 | 21.1 | 26.0 | 21 |
| aist_MH_adv | 1.69 | 7.1 / 15.2 | 2.58 | 2.30 | 29.3 | 52.2 | 29 |
| phone | 1.66 | 3.2 / 10.1 | 5.54 | 5.81 | 18.5 | 2.4 | 27 |
| aist2_BR_sFM_c01 | 1.61 | 11.8 / 48.9 | 1.81 | 1.37 | 26.9 | 139.4 | 27 |
| aist2_HO_sFM_c01 | 1.50 | 11.2 / 27.0 | 1.94 | 2.14 | 30.9 | 57.6 | 20 |
| aist2_JS_sBM_c01 | 1.48 | 7.9 / 16.9 | 9.55 | 6.29 | 31.2 | 59.2 | 23 |
| aist_JS_adv | 1.46 | 8.4 / 18.3 | 4.65 | 3.09 | 30.1 | 15.7 | 32 |
| aist2_KR_sFM_c07 | 1.20 | 7.3 / 20.0 | 2.54 | 2.38 | 26.9 | 17.1 | 33 |
| aist_PO_basic | 1.16 | 4.8 / 8.8 | 4.39 | 2.57 | 21.7 | 31.7 | 20 |
| aist_LO_basic | 1.13 | 5.6 / 17.5 | 1.84 | 1.94 | 25.0 | 10.6 | 31 |
| excited | 1.09 | 6.7 / 18.9 | 2.51 | 2.13 | 21.6 | 7.2 | 36 |
| aist_HO_basic | 1.08 | 4.9 / 10.2 | 3.10 | 2.70 | 25.2 | 17.9 | 20 |
| aist_BR_basic | 1.05 | 5.4 / 14.0 | 2.19 | 1.74 | 25.6 | 36.9 | 22 |
| aist2_MH_sFM_c05 | 1.00 | 8.6 / 21.3 | 3.27 | 2.66 | 30.5 | 22.0 | 26 |
| aist2_BR_sBM_c01 | 0.96 | 5.7 / 14.3 | 4.54 | 2.24 | 26.8 | 11.1 | 20 |
| aist2_HO_sFM_c03 | 0.90 | 10.0 / 29.8 | 3.67 | 2.57 | 28.5 | 142.6 | 19 |
| aist2_LH_sBM_c01 | 0.83 | 4.7 / 10.9 | 3.83 | 4.37 | 22.2 | 26.3 | 26 |

### Face + fingers @ 10 fps (finejudge; face on 5 clips with a big enough face, fingers on 30 clips)

| | offline take (full rate) | offline @ fps | **live** | raw tracker @ fps |
|---|---|---|---|---|
| **face score** (mean of blink F1 and expression r; higher better) | 0.51 | 0.49 | 0.72 | 0.69 |
| blink F1 | 0.35 | 0.29 | 0.86 | 0.81 |
| blinks caught (recall) | 0.28 | 0.21 | 0.79 | 0.70 |
| avatar blinks that were real (precision) | 0.50 | 0.50 | 0.99 | 1.00 |
| expression r (jaw, smile, brow vs. landmark geometry) | 0.65 | 0.65 | 0.65 | 0.65 |
| **finger error**: solved hand vs. 2D hand keypoints (palm lengths; lower better) | 0.16 | 0.18 | 0.13 | 0.08 |
| finger error p90 | 0.29 | 0.34 | 0.26 | – |
| share of seen-hand frames with tracked fingers | 0.67 | 0.61 | 0.94 | – |
| finger jitter (curl change, per 1/30 s) | 0.03 | 0.02 | 0.03 | – |
| wrist pops (judge's pop formula on the hand direction; lower better) | 0.06 | 0.26 | 0.61 | – |
| wrist turns > 900 deg/s, hand seen (share of frames; tracker backs them) | 0.00 | 0.02 | 0.00 | – |
| wrist turns > 900 deg/s, hand not seen (share; noise) | 0.00 | 0.02 | 0.00 | – |
| blinks: true / avatar / false | 29 / 20 / 1 | 29 / 17 / 1 | 29 / 41 / 1 | 29 / 38 / 0 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
