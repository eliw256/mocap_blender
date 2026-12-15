# Stream replay: dec15_live_samoracle

2026-12-15 16:28 · solver: **window re-solve (window 3 s, lag 0.5 s)** · SAM 3D Body: oracle · 30 clips

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **judge cost vs. offline take** (1.00 = same; lower better) | 1.89 | **2.21** |
| body bone error vs. offline take (deg) | 3.8 | 4.46 |
| root travel error (cm) | 2.86 | 5.49 |
| head error (deg) | 12.2 | 19.5 |
| face blendshape error | 0.0239 | 0.0245 |
| finger curl error | 0.12 | 0.122 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 8.84 | 8.86 |
| judge cost drivers, offline | foot_slide 0.50, pops 0.47, fid_body 0.44, jitter 0.23 | |
| judge cost drivers, live | foot_slide 0.57, pops 0.47, fid_body 0.46, jump_height 0.29 | |

**Latency:** compute p50 54 ms, p95 56 ms (worst clip 59 ms, max push 80 ms) + lag 500 ms = **556 ms behind live** (p95). Real time on 30/30 clips. Warm-up 0.4 s.

| clip | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|
| dance | 5.81 | 1.02 | 2.7 | 22.0 | 55 |
| expressions | 4.62 | 5.62 | 0.5 | 1.5 | 57 |
| aist2_MH_sBM_c03 | 4.04 | 3.77 | 4.7 | 1.8 | 52 |
| aist_HO_basic | 3.58 | 2.49 | 3.7 | 1.0 | 56 |
| aist2_MH_sFM_c05 | 3.30 | 2.54 | 4.7 | 15.0 | 53 |
| aist_MH_adv | 3.15 | 3.00 | 5.4 | 7.1 | 57 |
| aist2_BR_sFM_c01 | 2.85 | 2.85 | 7.1 | 15.9 | 57 |
| aist2_KR_sFM_c01 | 2.83 | 1.87 | 6.1 | 1.4 | 57 |
| aist2_LO_sBM_c01 | 2.57 | 2.44 | 6.8 | 2.2 | 57 |
| aist_BR_basic | 2.47 | 2.58 | 4.9 | 6.4 | 58 |
| aist2_HO_sFM_c03 | 2.40 | 2.23 | 7.3 | 10.5 | 52 |
| aist2_HO_sFM_c01 | 2.31 | 2.23 | 8.8 | 13.3 | 56 |
| aist2_PO_sFM_c05 | 2.25 | 1.06 | 2.0 | 2.3 | 51 |
| aist_LO_basic | 2.16 | 2.09 | 6.0 | 2.4 | 58 |
| winner | 2.10 | 1.17 | 3.9 | 3.4 | 58 |
| aist_LH_adv | 1.95 | 1.88 | 5.0 | 5.7 | 57 |
| aist2_JB_sFM_c04 | 1.61 | 1.32 | 5.0 | 5.9 | 53 |
| aist_KR_basic | 1.60 | 1.45 | 2.6 | 1.8 | 57 |
| phone | 1.47 | 1.42 | 0.6 | 0.2 | 56 |
| aist_JS_adv | 1.41 | 1.41 | 3.5 | 3.7 | 57 |
| excited | 1.31 | 1.40 | 2.3 | 4.5 | 59 |
| aist2_LH_sBM_c01 | 1.27 | 1.30 | 2.5 | 3.4 | 57 |
| aist2_JS_sBM_c01 | 1.26 | 1.31 | 4.9 | 6.4 | 57 |
| aist2_BR_sBM_c01 | 1.25 | 1.87 | 3.1 | 3.6 | 59 |
| aist_JB_basic | 1.23 | 0.98 | 5.6 | 8.1 | 57 |
| aist2_KR_sFM_c07 | 1.21 | 1.36 | 5.3 | 2.6 | 50 |
| aist2_JS_sBM_c04 | 1.17 | 1.08 | 3.6 | 0.9 | 49 |
| aist_WA_adv | 1.10 | 1.14 | 5.6 | 5.0 | 59 |
| aist2_WA_sBM_c01 | 1.07 | 0.98 | 7.0 | 4.1 | 57 |
| aist_PO_basic | 0.93 | 0.94 | 2.4 | 2.7 | 56 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
