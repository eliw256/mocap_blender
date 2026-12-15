# Stream replay: dec15_flipfix_nosam

2026-12-15 17:00 · solver: **window re-solve (window 3 s, lag 0.5 s)** · SAM 3D Body: none · 30 clips

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **judge cost vs. offline take** (1.00 = same; lower better) | 3.11 | **3.84** |
| body bone error vs. offline take (deg) | 27.9 | 28 |
| root travel error (cm) | 21.6 | 27.9 |
| head error (deg) | 20.2 | 26.2 |
| face blendshape error | 0.0239 | 0.0245 |
| finger curl error | 0.25 | 0.256 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 5.03 | 5.32 |
| judge cost drivers, offline | fid_hand 0.95, foot_slide 0.82, pops 0.78, jitter 0.33 | |
| judge cost drivers, live | fid_hand 1.26, foot_slide 0.87, pops 0.86, jitter 0.35 | |

**Latency:** compute p50 53 ms, p95 56 ms (worst clip 61 ms, max push 74 ms) + lag 500 ms = **556 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.4 s.

| clip | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|
| aist2_JS_sBM_c04 | 19.66 | 2.61 | 27.3 | 2.4 | 49 |
| dance | 17.30 | 11.95 | 30.7 | 27.6 | 57 |
| aist2_MH_sBM_c03 | 10.59 | 4.55 | 25.9 | 24.2 | 50 |
| phone | 5.12 | 11.60 | 18.4 | 6.0 | 56 |
| aist2_BR_sBM_c01 | 4.73 | 7.63 | 27.9 | 20.5 | 61 |
| aist2_HO_sFM_c03 | 4.62 | 1.91 | 32.8 | 88.8 | 52 |
| aist2_BR_sFM_c01 | 4.26 | 1.16 | 29.8 | 76.7 | 57 |
| aist_BR_basic | 4.01 | 6.61 | 28.4 | 37.7 | 58 |
| aist_JS_adv | 3.44 | 3.03 | 30.6 | 19.5 | 58 |
| aist2_JS_sBM_c01 | 3.42 | 2.51 | 30.8 | 41.9 | 56 |
| aist_JB_basic | 2.79 | 3.68 | 26.5 | 55.4 | 58 |
| aist_KR_basic | 2.79 | 2.38 | 24.4 | 15.7 | 57 |
| winner | 2.60 | 1.71 | 23.2 | 24.1 | 60 |
| aist2_PO_sFM_c05 | 2.45 | 1.27 | 29.5 | 22.0 | 50 |
| aist2_JB_sFM_c04 | 2.45 | 2.73 | 34.8 | 65.1 | 53 |
| aist2_MH_sFM_c05 | 2.43 | 2.14 | 31.9 | 22.1 | 52 |
| expressions | 2.41 | 2.56 | 18.9 | 2.4 | 58 |
| aist_MH_adv | 1.99 | 2.65 | 30.7 | 26.7 | 56 |
| aist2_KR_sFM_c01 | 1.99 | 2.01 | 31.2 | 23.4 | 56 |
| aist2_LH_sBM_c01 | 1.63 | 1.52 | 22.3 | 22.4 | 56 |
| aist_HO_basic | 1.63 | 1.87 | 27.0 | 7.5 | 56 |
| aist_LO_basic | 1.60 | 2.10 | 26.5 | 27.6 | 57 |
| aist2_KR_sFM_c07 | 1.58 | 1.45 | 28.2 | 18.1 | 50 |
| excited | 1.56 | 1.57 | 22.1 | 10.1 | 58 |
| aist_WA_adv | 1.54 | 3.37 | 33.8 | 27.3 | 59 |
| aist2_WA_sBM_c01 | 1.47 | 1.35 | 33.3 | 13.7 | 56 |
| aist2_HO_sFM_c01 | 1.45 | 0.97 | 34.6 | 45.3 | 55 |
| aist_PO_basic | 1.35 | 1.38 | 22.4 | 34.6 | 56 |
| aist2_LO_sBM_c01 | 1.25 | 1.53 | 30.3 | 9.6 | 56 |
| aist_LH_adv | 1.21 | 1.50 | 26.6 | 17.7 | 58 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
