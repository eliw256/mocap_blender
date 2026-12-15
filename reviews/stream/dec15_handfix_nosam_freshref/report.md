# Stream replay: dec15_handfix_nosam_freshref

2026-12-15 17:13 · solver: **window re-solve (window 3 s, lag 0.5 s)** · SAM 3D Body: none · 30 clips

*6 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.39 | **2.68** |
| body bone error vs. offline take (deg) | 27.9 | 28 |
| root travel error (cm) | 21.6 | 27.9 |
| head error (deg) | 20.1 | 26.1 |
| face blendshape error | 0.0239 | 0.0245 |
| finger curl error | 0.219 | 0.218 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 5.03 | 5.32 |
| judge cost drivers, offline | foot_slide 0.83, pops 0.79, jitter 0.35, fid_hand 0.23 | |
| judge cost drivers, live | foot_slide 0.88, pops 0.87, jitter 0.37, jump_height 0.24 | |

**Latency:** compute p50 61 ms, p95 88 ms (worst clip 117 ms, max push 176 ms) + lag 500 ms = **588 ms behind live** (p95). Real time on 21/30 clips. Warm-up 0.4 s.

| clip | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|
| dance | 11.99 | 3.07 | 30.7 | 27.6 | 107 |
| aist2_BR_sBM_c01 | 4.72 | 7.63 | 27.9 | 20.5 | 65 |
| aist2_HO_sFM_c03 | 4.63 | 1.92 | 32.8 | 88.8 | 76 |
| phone | 4.33 | 9.63 | 18.4 | 6.0 | 104 |
| aist2_BR_sFM_c01 | 4.26 | 1.15 | 29.8 | 76.7 | 86 |
| aist2_JS_sBM_c01 | 3.42 | 2.51 | 30.8 | 41.9 | 58 |
| expressions | 3.28 | 2.59 | 18.9 | 2.4 | 82 |
| winner | 3.07 | 1.98 | 23.2 | 24.1 | 93 |
| aist_JB_basic | 2.99 | 3.86 | 26.5 | 55.4 | 111 |
| aist_KR_basic | 2.79 | 2.36 | 24.4 | 15.7 | 86 |
| aist_JS_adv | 2.47 | 1.79 | 30.6 | 19.5 | 92 |
| aist2_JB_sFM_c04 | 2.45 | 2.72 | 34.8 | 65.1 | 65 |
| aist2_PO_sFM_c05 | 2.45 | 1.27 | 29.5 | 22.0 | 88 |
| aist2_MH_sFM_c05 | 2.36 | 2.14 | 31.9 | 22.1 | 93 |
| aist2_MH_sBM_c03 | 2.09 | 2.05 | 25.9 | 24.2 | 70 |
| aist2_KR_sFM_c01 | 1.97 | 1.60 | 31.2 | 23.4 | 94 |
| aist_MH_adv | 1.95 | 2.65 | 30.7 | 26.7 | 117 |
| aist_PO_basic | 1.66 | 1.66 | 22.1 | 34.6 | 81 |
| aist_HO_basic | 1.65 | 1.93 | 27.0 | 7.5 | 105 |
| aist2_KR_sFM_c07 | 1.61 | 1.44 | 28.2 | 18.1 | 83 |
| aist2_LH_sBM_c01 | 1.61 | 1.49 | 22.3 | 22.4 | 102 |
| aist2_JS_sBM_c04 | 1.56 | 2.60 | 27.3 | 2.4 | 51 |
| aist_BR_basic | 1.55 | 1.84 | 28.4 | 37.7 | 107 |
| aist_WA_adv | 1.54 | 1.47 | 33.8 | 27.3 | 103 |
| aist2_WA_sBM_c01 | 1.45 | 1.36 | 33.3 | 13.7 | 94 |
| aist2_HO_sFM_c01 | 1.44 | 1.01 | 34.6 | 45.3 | 69 |
| excited | 1.41 | 1.40 | 22.1 | 10.1 | 87 |
| aist_LO_basic | 1.28 | 1.59 | 26.5 | 27.6 | 71 |
| aist_LH_adv | 1.21 | 1.49 | 26.6 | 17.7 | 106 |
| aist2_LO_sBM_c01 | 1.21 | 1.53 | 30.3 | 9.6 | 79 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
