# Stream replay: dec15_anchor_cal

2026-12-15 18:29 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: anchor · 30 clips · live retarget: causal (3 s)

*3 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **4.37** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **9.9** / 25.6 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.75 | **3.09** |
| body bone error vs. offline take (deg) | 24.8 | 25.4 |
| depth backwards vs. offline take (share of deep segments) | 0.185 | 0.213 |
| main limbs (upper/fore arm, thigh, shin) vs. offline take (deg) | 15.6 | 17.6 |
| main limbs: depth backwards (share) | 0.107 | 0.161 |
| root travel error (cm) | 23.2 | 36.8 |
| head error (deg) | 18.3 | 27.2 |
| face blendshape error | 0.024 | 0.0279 |
| finger curl error | 0.205 | 0.21 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.01) | 5.03 | 4.13 |
| judge cost drivers, offline | foot_slide 1.23, pops 0.99, jitter 0.36, jump_height 0.11 | |
| judge cost drivers, live | pops 1.31, foot_slide 1.21, jitter 0.48, jump_height 0.04 | |

**Latency:** compute p50 72 ms, p95 108 ms (worst clip 150 ms, max push 253 ms) + lag 0 ms = **108 ms behind live** (p95). Real time on 8/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 72.94 | 9.2 / 28.1 | 5.00 | 3.60 | 19.5 | 9.6 | 103 |
| aist2_MH_sBM_c03 | 3.87 | 11.6 / 41.9 | 1.69 | 1.20 | 26.7 | 12.4 | 119 |
| aist2_KR_sFM_c01 | 3.76 | 11.1 / 29.2 | 2.68 | 1.53 | 27.1 | 15.4 | 106 |
| phone | 3.49 | 2.4 / 9.8 | 5.71 | 3.81 | 20.7 | 8.1 | 109 |
| aist_JB_basic | 3.30 | 10.5 / 28.1 | 4.95 | 4.58 | 26.7 | 93.6 | 131 |
| aist_KR_basic | 3.02 | 5.0 / 15.8 | 3.56 | 2.69 | 18.6 | 19.7 | 86 |
| aist2_LO_sBM_c01 | 2.74 | 13.0 / 32.1 | 1.36 | 1.05 | 23.3 | 5.5 | 110 |
| aist_WA_adv | 2.73 | 11.3 / 25.7 | 1.74 | 1.49 | 31.3 | 46.5 | 110 |
| aist2_WA_sBM_c01 | 2.70 | 14.4 / 39.0 | 1.97 | 1.48 | 28.0 | 19.5 | 112 |
| aist2_JB_sFM_c04 | 2.44 | 17.3 / 49.0 | 2.07 | 2.34 | 34.2 | 103.6 | 92 |
| aist2_HO_sFM_c01 | 2.44 | 15.7 / 31.4 | 1.26 | 1.82 | 30.9 | 57.0 | 67 |
| aist_HO_basic | 2.32 | 7.6 / 19.8 | 1.62 | 1.66 | 18.2 | 10.9 | 86 |
| aist2_MH_sFM_c05 | 2.19 | 10.7 / 21.7 | 3.48 | 3.49 | 28.8 | 20.5 | 80 |
| winner | 2.10 | 8.4 / 18.7 | 3.21 | 2.45 | 22.8 | 29.5 | 83 |
| aist_LH_adv | 2.02 | 8.6 / 21.2 | 1.49 | 1.37 | 21.3 | 21.8 | 111 |
| aist_MH_adv | 1.91 | 10.9 / 25.1 | 1.45 | 1.42 | 28.8 | 44.5 | 122 |
| dance | 1.62 | 9.9 / 22.9 | 6.86 | 4.11 | 28.5 | 29.4 | 111 |
| aist2_JS_sBM_c01 | 1.57 | 9.9 / 25.8 | 5.14 | 4.16 | 29.1 | 73.3 | 129 |
| aist2_JS_sBM_c04 | 1.46 | 5.8 / 16.9 | 2.52 | 2.44 | 22.6 | 2.2 | 95 |
| excited | 1.41 | 7.4 / 19.2 | 1.50 | 1.28 | 23.7 | 6.8 | 123 |
| aist2_KR_sFM_c07 | 1.28 | 8.8 / 24.7 | 2.24 | 2.21 | 26.0 | 16.3 | 117 |
| aist_JS_adv | 1.20 | 9.7 / 23.8 | 4.22 | 3.10 | 28.3 | 17.0 | 125 |
| aist_PO_basic | 1.16 | 6.8 / 11.6 | 3.24 | 2.28 | 19.7 | 29.5 | 112 |
| aist2_LH_sBM_c01 | 1.16 | 6.8 / 18.2 | 2.61 | 3.68 | 20.8 | 23.9 | 104 |
| aist_LO_basic | 1.14 | 10.3 / 26.5 | 1.40 | 1.62 | 20.8 | 17.1 | 150 |
| aist2_PO_sFM_c05 | 1.09 | 7.9 / 20.6 | 2.89 | 3.21 | 27.8 | 31.0 | 127 |
| aist2_BR_sFM_c01 | 1.07 | 13.4 / 43.3 | 1.36 | 1.60 | 25.8 | 136.0 | 102 |
| aist2_HO_sFM_c03 | 1.04 | 11.9 / 33.4 | 4.29 | 1.96 | 28.6 | 145.4 | 82 |
| aist_BR_basic | 1.00 | 10.6 / 26.1 | 1.69 | 1.01 | 25.4 | 46.4 | 117 |
| aist2_BR_sBM_c01 | 0.97 | 8.9 / 19.4 | 9.58 | 13.74 | 28.3 | 11.1 | 132 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
