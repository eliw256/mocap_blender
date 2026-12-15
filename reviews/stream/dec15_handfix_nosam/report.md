# Stream replay: dec15_handfix_nosam

2026-12-15 17:09 · solver: **window re-solve (window 3 s, lag 0.5 s)** · SAM 3D Body: none · 30 clips

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.42 | **2.62** |
| body bone error vs. offline take (deg) | 27.9 | 28 |
| root travel error (cm) | 21.6 | 27.9 |
| head error (deg) | 20.2 | 26.2 |
| face blendshape error | 0.0239 | 0.0245 |
| finger curl error | 0.219 | 0.218 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 5.03 | 5.32 |
| judge cost drivers, offline | foot_slide 0.82, pops 0.78, jitter 0.33, fid_hand 0.27 | |
| judge cost drivers, live | foot_slide 0.87, pops 0.86, jitter 0.35, jump_height 0.23 | |

**Latency:** compute p50 54 ms, p95 56 ms (worst clip 61 ms, max push 80 ms) + lag 500 ms = **556 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.4 s.

| clip | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|
| dance | 11.03 | 2.75 | 30.7 | 27.6 | 55 |
| phone | 5.12 | 11.60 | 18.4 | 6.0 | 59 |
| aist2_BR_sBM_c01 | 4.72 | 7.63 | 27.9 | 20.5 | 57 |
| aist2_HO_sFM_c03 | 4.63 | 1.92 | 32.8 | 88.8 | 53 |
| aist2_BR_sFM_c01 | 4.26 | 1.15 | 29.8 | 76.7 | 56 |
| aist2_JS_sBM_c01 | 3.42 | 2.51 | 30.8 | 41.9 | 56 |
| aist_JB_basic | 2.81 | 3.68 | 26.5 | 55.4 | 57 |
| aist_KR_basic | 2.79 | 2.36 | 24.4 | 15.7 | 60 |
| winner | 2.61 | 1.70 | 23.2 | 24.1 | 61 |
| aist_JS_adv | 2.47 | 1.79 | 30.6 | 19.5 | 58 |
| aist2_JB_sFM_c04 | 2.45 | 2.72 | 34.8 | 65.1 | 53 |
| aist2_PO_sFM_c05 | 2.45 | 1.27 | 29.5 | 22.0 | 50 |
| expressions | 2.41 | 2.56 | 18.9 | 2.4 | 57 |
| aist2_MH_sFM_c05 | 2.36 | 2.14 | 31.9 | 22.1 | 52 |
| aist2_MH_sBM_c03 | 2.09 | 2.05 | 25.9 | 24.2 | 50 |
| aist2_KR_sFM_c01 | 1.97 | 1.60 | 31.2 | 23.4 | 57 |
| aist_MH_adv | 1.95 | 2.65 | 30.7 | 26.7 | 57 |
| aist_HO_basic | 1.65 | 1.93 | 27.0 | 7.5 | 56 |
| aist2_KR_sFM_c07 | 1.61 | 1.44 | 28.2 | 18.1 | 52 |
| aist2_LH_sBM_c01 | 1.61 | 1.49 | 22.3 | 22.4 | 59 |
| excited | 1.56 | 1.56 | 22.1 | 10.1 | 61 |
| aist2_JS_sBM_c04 | 1.56 | 2.60 | 27.3 | 2.4 | 50 |
| aist_BR_basic | 1.55 | 1.84 | 28.4 | 37.7 | 56 |
| aist_WA_adv | 1.54 | 1.47 | 33.8 | 27.3 | 58 |
| aist2_WA_sBM_c01 | 1.45 | 1.36 | 33.3 | 13.7 | 60 |
| aist2_HO_sFM_c01 | 1.44 | 1.01 | 34.6 | 45.3 | 55 |
| aist_PO_basic | 1.35 | 1.38 | 22.4 | 34.6 | 60 |
| aist_LO_basic | 1.28 | 1.59 | 26.5 | 27.6 | 59 |
| aist_LH_adv | 1.21 | 1.49 | 26.6 | 17.7 | 59 |
| aist2_LO_sBM_c01 | 1.21 | 1.53 | 30.3 | 9.6 | 56 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
