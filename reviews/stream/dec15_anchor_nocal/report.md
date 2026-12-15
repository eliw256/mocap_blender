# Stream replay: dec15_anchor_nocal

2026-12-15 18:29 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: anchor · 30 clips · live retarget: causal (3 s)

*3 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **4.28** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **7.8** / 20.6 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.22 | **2.79** |
| body bone error vs. offline take (deg) | 26.7 | 26.8 |
| depth backwards vs. offline take (share of deep segments) | 0.212 | 0.23 |
| main limbs (upper/fore arm, thigh, shin) vs. offline take (deg) | 16.7 | 18 |
| main limbs: depth backwards (share) | 0.136 | 0.175 |
| root travel error (cm) | 23.2 | 36.9 |
| head error (deg) | 18.2 | 27.3 |
| face blendshape error | 0.024 | 0.0279 |
| finger curl error | 0.205 | 0.211 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.01) | 4.98 | 4.1 |
| judge cost drivers, offline | pops 0.85, foot_slide 0.82, jitter 0.34, jump_height 0.15 | |
| judge cost drivers, live | pops 1.10, foot_slide 1.05, jitter 0.47, jump_height 0.06 | |

**Latency:** compute p50 68 ms, p95 101 ms (worst clip 134 ms, max push 212 ms) + lag 0 ms = **101 ms behind live** (p95). Real time on 13/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 72.97 | 9.6 / 27.6 | 4.88 | 2.90 | 19.6 | 9.1 | 110 |
| aist2_KR_sFM_c01 | 3.65 | 8.8 / 26.6 | 3.02 | 1.34 | 31.1 | 16.1 | 108 |
| aist2_JB_sFM_c04 | 3.39 | 15.9 / 35.4 | 2.00 | 2.68 | 34.4 | 103.7 | 79 |
| aist2_MH_sBM_c03 | 3.20 | 10.9 / 40.9 | 1.42 | 1.22 | 25.8 | 12.3 | 91 |
| aist_JB_basic | 2.94 | 7.5 / 19.4 | 5.02 | 3.24 | 27.2 | 95.1 | 116 |
| aist_KR_basic | 2.91 | 2.6 / 6.2 | 4.00 | 3.50 | 23.6 | 19.7 | 111 |
| aist_WA_adv | 2.69 | 8.9 / 23.5 | 1.56 | 1.43 | 32.2 | 46.5 | 110 |
| aist2_LO_sBM_c01 | 2.66 | 7.9 / 24.9 | 1.30 | 3.08 | 27.3 | 5.4 | 111 |
| aist2_WA_sBM_c01 | 2.52 | 9.8 / 28.4 | 1.57 | 1.33 | 32.3 | 19.9 | 109 |
| aist2_HO_sFM_c01 | 2.48 | 12.1 / 27.4 | 1.11 | 2.03 | 31.5 | 57.3 | 66 |
| phone | 2.39 | 3.9 / 12.0 | 6.45 | 4.28 | 18.9 | 10.3 | 100 |
| dance | 2.29 | 7.5 / 16.9 | 6.43 | 2.51 | 30.7 | 29.4 | 134 |
| aist_HO_basic | 2.19 | 5.7 / 11.2 | 1.75 | 2.35 | 24.8 | 10.9 | 93 |
| winner | 2.09 | 7.8 / 23.6 | 3.20 | 2.43 | 21.0 | 29.5 | 84 |
| aist_LH_adv | 1.94 | 7.2 / 17.5 | 1.50 | 1.32 | 26.0 | 21.7 | 109 |
| aist_MH_adv | 1.89 | 7.9 / 16.9 | 1.43 | 1.46 | 29.5 | 44.3 | 104 |
| aist2_JS_sBM_c04 | 1.46 | 5.8 / 14.6 | 2.80 | 2.36 | 26.0 | 2.2 | 95 |
| aist2_JS_sBM_c01 | 1.45 | 6.5 / 12.9 | 3.16 | 2.45 | 29.8 | 73.0 | 123 |
| aist2_KR_sFM_c07 | 1.26 | 7.6 / 21.7 | 1.96 | 1.98 | 26.8 | 16.3 | 99 |
| excited | 1.23 | 6.8 / 18.9 | 1.57 | 1.29 | 22.2 | 6.4 | 134 |
| aist2_MH_sFM_c05 | 1.20 | 9.5 / 22.3 | 2.28 | 2.43 | 29.8 | 20.6 | 78 |
| aist_PO_basic | 1.18 | 5.3 / 10.0 | 2.24 | 2.19 | 21.3 | 29.5 | 85 |
| aist_JS_adv | 1.16 | 8.4 / 19.6 | 3.55 | 2.56 | 29.9 | 17.0 | 108 |
| aist2_PO_sFM_c05 | 1.16 | 5.7 / 13.9 | 2.32 | 3.66 | 29.2 | 31.0 | 90 |
| aist_LO_basic | 1.11 | 6.2 / 15.2 | 1.30 | 1.57 | 24.7 | 16.9 | 119 |
| aist_BR_basic | 1.06 | 6.3 / 14.6 | 1.63 | 1.00 | 25.6 | 46.8 | 101 |
| aist2_BR_sFM_c01 | 1.05 | 11.3 / 39.6 | 1.20 | 1.00 | 26.2 | 136.4 | 98 |
| aist2_HO_sFM_c03 | 0.98 | 10.8 / 31.1 | 3.40 | 2.16 | 28.5 | 145.3 | 91 |
| aist2_BR_sBM_c01 | 0.98 | 6.1 / 15.9 | 8.33 | 1.25 | 27.2 | 11.0 | 66 |
| aist2_LH_sBM_c01 | 0.94 | 4.9 / 10.3 | 1.25 | 3.73 | 22.3 | 23.9 | 110 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
