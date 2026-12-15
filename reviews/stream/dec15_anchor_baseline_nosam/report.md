# Stream replay: dec15_anchor_baseline_nosam

2026-12-15 18:27 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: none · 30 clips · live retarget: causal (3 s)

*5 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **4.40** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **7.0** / 19.9 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.49 | **3.06** |
| body bone error vs. offline take (deg) | 27.5 | 27.1 |
| depth backwards vs. offline take (share of deep segments) | 0.235 | 0.236 |
| main limbs (upper/fore arm, thigh, shin) vs. offline take (deg) | 17.9 | 18.5 |
| main limbs: depth backwards (share) | 0.181 | 0.188 |
| root travel error (cm) | 23.2 | 36.9 |
| head error (deg) | 19.1 | 27.6 |
| face blendshape error | 0.024 | 0.0279 |
| finger curl error | 0.208 | 0.213 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.01) | 4.96 | 4.13 |
| judge cost drivers, offline | pops 1.09, foot_slide 0.73, jitter 0.38, jump_height 0.15 | |
| judge cost drivers, live | pops 1.37, foot_slide 0.89, jitter 0.55, fid_hand 0.11 | |

**Latency:** compute p50 60 ms, p95 90 ms (worst clip 118 ms, max push 170 ms) + lag 0 ms = **90 ms behind live** (p95). Real time on 21/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 72.92 | 9.2 / 25.9 | 5.09 | 2.99 | 19.5 | 9.1 | 101 |
| aist2_JB_sFM_c04 | 4.50 | 15.2 / 41.5 | 2.35 | 2.76 | 34.6 | 104.8 | 76 |
| phone | 3.77 | 4.3 / 14.1 | 7.83 | 4.85 | 19.8 | 10.3 | 108 |
| aist2_KR_sFM_c01 | 3.69 | 8.1 / 33.3 | 4.26 | 3.04 | 31.9 | 16.4 | 96 |
| dance | 3.14 | 7.1 / 16.3 | 8.24 | 3.53 | 31.2 | 29.4 | 90 |
| aist2_MH_sBM_c03 | 3.02 | 8.5 / 21.5 | 1.49 | 1.39 | 25.7 | 12.4 | 72 |
| aist_KR_basic | 2.97 | 2.7 / 6.0 | 4.16 | 3.61 | 23.7 | 19.7 | 82 |
| aist_JB_basic | 2.90 | 6.4 / 18.3 | 5.46 | 3.79 | 27.3 | 95.0 | 82 |
| aist2_LO_sBM_c01 | 2.68 | 7.1 / 30.3 | 2.06 | 3.27 | 27.7 | 5.4 | 80 |
| aist_WA_adv | 2.67 | 8.8 / 25.9 | 1.62 | 1.36 | 32.3 | 46.2 | 98 |
| aist2_WA_sBM_c01 | 2.58 | 8.8 / 26.3 | 1.83 | 1.29 | 32.4 | 19.9 | 118 |
| aist_HO_basic | 2.32 | 4.2 / 9.4 | 2.46 | 2.87 | 25.0 | 11.0 | 90 |
| aist2_HO_sFM_c01 | 2.23 | 10.7 / 24.7 | 1.16 | 1.58 | 31.3 | 56.2 | 74 |
| winner | 2.15 | 7.4 / 23.2 | 4.05 | 3.02 | 21.5 | 29.5 | 95 |
| aist_LH_adv | 1.99 | 5.4 / 14.5 | 1.67 | 1.58 | 25.4 | 21.7 | 105 |
| aist_MH_adv | 1.94 | 6.6 / 15.1 | 1.69 | 1.74 | 29.4 | 44.3 | 102 |
| aist2_JS_sBM_c01 | 1.54 | 6.7 / 13.1 | 6.81 | 5.11 | 31.7 | 73.1 | 65 |
| aist2_BR_sFM_c01 | 1.37 | 11.4 / 49.0 | 1.30 | 1.04 | 26.8 | 136.6 | 87 |
| excited | 1.34 | 6.9 / 19.4 | 1.63 | 1.41 | 22.6 | 6.4 | 114 |
| aist_PO_basic | 1.33 | 4.9 / 9.1 | 1.83 | 1.72 | 21.6 | 29.5 | 102 |
| aist2_KR_sFM_c07 | 1.26 | 6.9 / 19.3 | 2.12 | 2.30 | 26.8 | 16.3 | 79 |
| aist2_JS_sBM_c04 | 1.22 | 2.6 / 9.0 | 1.57 | 2.09 | 26.5 | 2.2 | 53 |
| aist_JS_adv | 1.20 | 7.8 / 18.1 | 3.70 | 2.52 | 30.4 | 16.9 | 96 |
| aist_BR_basic | 1.11 | 5.1 / 14.2 | 1.72 | 1.15 | 25.6 | 46.6 | 113 |
| aist2_PO_sFM_c05 | 1.11 | 4.1 / 11.7 | 2.70 | 1.36 | 29.0 | 30.9 | 81 |
| aist_LO_basic | 1.06 | 5.3 / 14.6 | 1.56 | 2.01 | 25.0 | 16.8 | 106 |
| aist2_MH_sFM_c05 | 1.03 | 8.2 / 19.6 | 2.45 | 2.76 | 30.4 | 20.6 | 79 |
| aist2_BR_sBM_c01 | 1.02 | 5.5 / 14.2 | 3.32 | 1.51 | 27.5 | 11.0 | 74 |
| aist2_LH_sBM_c01 | 0.98 | 4.3 / 10.0 | 2.17 | 4.67 | 22.3 | 23.9 | 88 |
| aist2_HO_sFM_c03 | 0.95 | 9.2 / 29.9 | 3.40 | 2.21 | 28.2 | 145.2 | 82 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
