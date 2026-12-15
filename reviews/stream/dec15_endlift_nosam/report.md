# Stream replay: dec15_endlift_nosam

2026-12-15 16:53 · solver: **window re-solve (window 3 s, lag 0.5 s)** · SAM 3D Body: none · 30 clips

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **judge cost vs. offline take** (1.00 = same; lower better) | 8.56 | **8.69** |
| body bone error vs. offline take (deg) | 30.7 | 30.8 |
| root travel error (cm) | 21.6 | 27.7 |
| head error (deg) | 25.1 | 30.8 |
| face blendshape error | 0.0239 | 0.0245 |
| finger curl error | 0.247 | 0.258 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 9.09 | 9.11 |
| judge cost drivers, offline | fid_body 5.54, foot_slide 0.92, pops 0.84, fid_hand 0.66 | |
| judge cost drivers, live | fid_body 5.01, fid_hand 1.17, pops 0.96, foot_slide 0.85 | |

**Latency:** compute p50 58 ms, p95 61 ms (worst clip 67 ms, max push 86 ms) + lag 500 ms = **561 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.4 s.

| clip | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|
| aist2_JS_sBM_c04 | 103.26 | 115.43 | 61.0 | 2.4 | 58 |
| aist2_PO_sFM_c05 | 42.02 | 45.57 | 51.3 | 23.1 | 59 |
| aist2_MH_sFM_c05 | 18.29 | 12.47 | 47.7 | 22.1 | 60 |
| dance | 16.69 | 12.05 | 30.6 | 27.6 | 60 |
| aist2_JB_sFM_c04 | 14.57 | 4.46 | 47.9 | 66.8 | 58 |
| phone | 5.04 | 5.69 | 18.0 | 6.0 | 62 |
| aist2_BR_sBM_c01 | 4.72 | 9.16 | 28.0 | 20.5 | 62 |
| aist2_HO_sFM_c03 | 4.61 | 1.90 | 32.6 | 88.8 | 56 |
| aist2_MH_sBM_c03 | 4.39 | 3.92 | 26.1 | 24.2 | 55 |
| aist_BR_basic | 4.16 | 6.88 | 28.6 | 37.7 | 62 |
| aist_PO_basic | 3.62 | 1.50 | 25.2 | 30.9 | 64 |
| aist_JS_adv | 3.61 | 2.93 | 30.4 | 19.5 | 64 |
| aist2_JS_sBM_c01 | 3.11 | 2.57 | 30.3 | 41.9 | 61 |
| aist_JB_basic | 2.80 | 3.56 | 26.5 | 55.4 | 63 |
| aist_KR_basic | 2.78 | 2.35 | 24.0 | 15.7 | 63 |
| winner | 2.64 | 1.75 | 22.7 | 24.1 | 62 |
| aist2_KR_sFM_c01 | 2.58 | 1.54 | 31.2 | 23.4 | 63 |
| expressions | 2.47 | 2.58 | 18.8 | 2.4 | 62 |
| aist2_BR_sFM_c01 | 2.18 | 2.01 | 29.8 | 71.4 | 64 |
| aist_WA_adv | 2.02 | 1.45 | 33.6 | 27.3 | 61 |
| aist_MH_adv | 1.93 | 2.66 | 30.2 | 26.7 | 61 |
| aist_HO_basic | 1.66 | 1.89 | 26.5 | 7.5 | 63 |
| aist2_LH_sBM_c01 | 1.62 | 1.52 | 22.0 | 22.4 | 63 |
| aist_LO_basic | 1.59 | 2.03 | 26.4 | 27.6 | 61 |
| aist2_KR_sFM_c07 | 1.54 | 1.42 | 27.8 | 18.1 | 55 |
| aist2_WA_sBM_c01 | 1.52 | 1.34 | 33.6 | 13.7 | 60 |
| excited | 1.49 | 1.48 | 21.2 | 10.2 | 67 |
| aist2_HO_sFM_c01 | 1.42 | 1.77 | 34.5 | 45.3 | 62 |
| aist_LH_adv | 1.24 | 1.48 | 26.5 | 17.7 | 64 |
| aist2_LO_sBM_c01 | 1.20 | 1.56 | 29.9 | 9.6 | 60 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
