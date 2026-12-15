# Stream replay: dec15_live_nosam

2026-12-15 16:24 · solver: **window re-solve (window 3 s, lag 0.5 s)** · SAM 3D Body: none · 30 clips

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **judge cost vs. offline take** (1.00 = same; lower better) | 14.20 | **15.06** |
| body bone error vs. offline take (deg) | 35.3 | 35.2 |
| root travel error (cm) | 21.6 | 27.7 |
| head error (deg) | 25.1 | 30.8 |
| face blendshape error | 0.0239 | 0.0245 |
| finger curl error | 0.243 | 0.255 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 17.2 | 17.3 |
| judge cost drivers, offline | fid_body 11.09, foot_slide 0.92, pops 0.84, fid_hand 0.66 | |
| judge cost drivers, live | fid_body 10.92, fid_hand 1.16, foot_slide 1.11, pops 0.99 | |

**Latency:** compute p50 52 ms, p95 54 ms (worst clip 58 ms, max push 60 ms) + lag 500 ms = **554 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.4 s.

| clip | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|
| aist2_JS_sBM_c04 | 90.25 | 101.03 | 65.5 | 2.4 | 49 |
| aist2_PO_sFM_c05 | 51.02 | 54.24 | 56.4 | 23.1 | 51 |
| aist2_MH_sBM_c03 | 26.43 | 20.38 | 34.7 | 24.2 | 49 |
| aist2_MH_sFM_c05 | 24.29 | 21.85 | 51.6 | 22.1 | 51 |
| aist2_JB_sFM_c04 | 22.22 | 11.88 | 52.5 | 66.8 | 53 |
| dance | 20.95 | 11.31 | 34.7 | 27.6 | 53 |
| aist_PO_basic | 20.37 | 16.29 | 32.5 | 30.9 | 55 |
| aist_KR_basic | 17.15 | 16.06 | 29.3 | 15.7 | 55 |
| aist2_BR_sFM_c01 | 14.32 | 14.58 | 36.0 | 71.4 | 57 |
| aist_BR_basic | 13.69 | 14.26 | 34.4 | 37.7 | 55 |
| aist2_KR_sFM_c07 | 13.38 | 13.43 | 36.8 | 18.1 | 49 |
| phone | 12.24 | 12.26 | 20.3 | 6.0 | 55 |
| aist_JS_adv | 11.56 | 11.93 | 36.7 | 19.5 | 56 |
| aist2_HO_sFM_c03 | 11.00 | 5.97 | 38.2 | 88.8 | 51 |
| aist2_LH_sBM_c01 | 10.40 | 10.11 | 26.9 | 22.4 | 55 |
| aist2_HO_sFM_c01 | 8.91 | 8.76 | 38.4 | 45.3 | 54 |
| aist_HO_basic | 8.90 | 8.42 | 27.6 | 7.5 | 54 |
| aist_MH_adv | 8.50 | 8.21 | 35.6 | 26.7 | 55 |
| aist2_LO_sBM_c01 | 8.14 | 8.32 | 32.6 | 9.6 | 55 |
| aist2_BR_sBM_c01 | 8.13 | 4.31 | 34.3 | 20.5 | 58 |
| winner | 7.62 | 6.06 | 25.3 | 24.1 | 57 |
| aist2_JS_sBM_c01 | 6.99 | 6.23 | 32.9 | 41.9 | 55 |
| aist_LH_adv | 6.77 | 6.92 | 28.8 | 17.7 | 55 |
| aist_LO_basic | 6.67 | 6.99 | 29.0 | 27.6 | 55 |
| aist_JB_basic | 6.36 | 9.81 | 34.0 | 55.4 | 55 |
| aist2_KR_sFM_c01 | 4.68 | 5.39 | 33.1 | 23.4 | 55 |
| aist_WA_adv | 4.48 | 4.62 | 38.9 | 27.3 | 56 |
| expressions | 2.52 | 2.66 | 19.1 | 2.4 | 56 |
| excited | 2.17 | 2.06 | 22.8 | 10.2 | 58 |
| aist2_WA_sBM_c01 | 1.65 | 1.59 | 35.7 | 13.7 | 55 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
