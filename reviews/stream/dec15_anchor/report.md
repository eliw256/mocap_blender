# Stream replay: dec15_anchor

2026-12-15 18:25 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: anchor · 30 clips · live retarget: causal (3 s)

*5 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **4.27** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **17.9** / 29.0 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.49 | **3.09** |
| body bone error vs. offline take (deg) | 27.5 | 25.4 |
| depth backwards vs. offline take (share of deep segments) | 0.235 | 0.213 |
| main limbs (upper/fore arm, thigh, shin) vs. offline take (deg) | 17.9 | 17.6 |
| main limbs: depth backwards (share) | 0.181 | 0.161 |
| root travel error (cm) | 23.2 | 36.8 |
| head error (deg) | 19.1 | 27.2 |
| face blendshape error | 0.024 | 0.0279 |
| finger curl error | 0.208 | 0.21 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.01) | 4.96 | 4.13 |
| judge cost drivers, offline | pops 1.09, foot_slide 0.73, jitter 0.38, jump_height 0.15 | |
| judge cost drivers, live | pops 1.31, foot_slide 1.21, jitter 0.48, jump_height 0.04 | |

**Latency:** compute p50 62 ms, p95 89 ms (worst clip 129 ms, max push 203 ms) + lag 0 ms = **89 ms behind live** (p95). Real time on 22/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 73.06 | 10.5 / 25.9 | 5.00 | 2.99 | 19.5 | 9.6 | 94 |
| aist2_KR_sFM_c01 | 3.75 | 21.6 / 37.5 | 2.68 | 3.04 | 27.1 | 15.4 | 87 |
| aist_JB_basic | 3.47 | 16.9 / 26.5 | 4.95 | 3.79 | 26.7 | 93.6 | 90 |
| aist_KR_basic | 3.31 | 18.6 / 22.4 | 3.56 | 3.61 | 18.6 | 19.7 | 88 |
| aist2_MH_sBM_c03 | 2.83 | 14.2 / 21.6 | 1.69 | 1.39 | 26.7 | 12.4 | 77 |
| aist2_WA_sBM_c01 | 2.81 | 25.6 / 36.2 | 1.97 | 1.29 | 28.0 | 19.5 | 107 |
| aist_WA_adv | 2.68 | 17.7 / 34.1 | 1.74 | 1.36 | 31.3 | 46.5 | 88 |
| aist2_LO_sBM_c01 | 2.66 | 25.1 / 39.0 | 1.36 | 3.27 | 23.3 | 5.5 | 107 |
| aist2_HO_sFM_c01 | 2.34 | 20.6 / 34.9 | 1.26 | 1.58 | 30.9 | 57.0 | 61 |
| dance | 2.32 | 21.1 / 30.6 | 6.86 | 3.53 | 28.5 | 29.4 | 104 |
| aist2_JB_sFM_c04 | 2.27 | 20.8 / 35.4 | 2.07 | 2.76 | 34.2 | 103.6 | 59 |
| winner | 2.20 | 17.2 / 29.8 | 3.21 | 3.02 | 22.8 | 29.5 | 86 |
| aist_HO_basic | 1.95 | 20.1 / 28.2 | 1.62 | 2.87 | 18.2 | 10.9 | 103 |
| aist_LH_adv | 1.93 | 21.8 / 29.8 | 1.49 | 1.58 | 21.3 | 21.8 | 90 |
| aist_MH_adv | 1.89 | 20.3 / 28.3 | 1.45 | 1.74 | 28.8 | 44.5 | 95 |
| aist2_JS_sBM_c01 | 1.87 | 22.5 / 34.2 | 5.14 | 5.11 | 29.1 | 73.3 | 80 |
| aist_PO_basic | 1.58 | 15.0 / 25.1 | 3.24 | 1.72 | 19.7 | 29.5 | 101 |
| aist2_PO_sFM_c05 | 1.54 | 17.8 / 23.9 | 2.89 | 1.36 | 27.8 | 31.0 | 85 |
| aist2_JS_sBM_c04 | 1.47 | 12.4 / 19.7 | 2.52 | 2.09 | 22.6 | 2.2 | 57 |
| aist2_KR_sFM_c07 | 1.28 | 11.3 / 22.7 | 2.24 | 2.30 | 26.0 | 16.3 | 76 |
| phone | 1.28 | 9.4 / 16.2 | 5.71 | 4.85 | 20.7 | 8.1 | 86 |
| aist_JS_adv | 1.27 | 14.7 / 26.2 | 4.22 | 2.52 | 28.3 | 17.0 | 99 |
| excited | 1.21 | 12.2 / 24.8 | 1.50 | 1.41 | 23.7 | 6.8 | 112 |
| aist2_LH_sBM_c01 | 1.11 | 19.5 / 25.8 | 2.61 | 4.67 | 20.8 | 23.9 | 106 |
| aist_LO_basic | 1.07 | 21.2 / 32.6 | 1.40 | 2.01 | 20.8 | 17.1 | 96 |
| aist2_BR_sFM_c01 | 1.05 | 17.9 / 41.3 | 1.36 | 1.04 | 25.8 | 136.0 | 75 |
| aist2_BR_sBM_c01 | 1.04 | 17.3 / 24.8 | 9.58 | 1.51 | 28.3 | 11.1 | 70 |
| aist_BR_basic | 1.04 | 16.4 / 28.6 | 1.69 | 1.15 | 25.4 | 46.4 | 129 |
| aist2_MH_sFM_c05 | 0.99 | 20.3 / 31.3 | 3.48 | 2.76 | 28.8 | 20.5 | 93 |
| aist2_HO_sFM_c03 | 0.94 | 17.0 / 32.7 | 4.29 | 2.21 | 28.6 | 145.4 | 59 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
