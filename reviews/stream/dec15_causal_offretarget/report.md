# Stream replay: dec15_causal_offretarget

2026-12-15 17:52 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: none · 30 clips · live retarget: whole take (looks ahead)

*4 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **5.19** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **8.1** / 24.9 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.42 | **4.40** |
| body bone error vs. offline take (deg) | 27.9 | 27.4 |
| root travel error (cm) | 21.8 | 38.6 |
| head error (deg) | 20.2 | 29.9 |
| face blendshape error | 0.024 | 0.0279 |
| finger curl error | 0.209 | 0.214 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 5.05 | 4.41 |
| judge cost drivers, offline | foot_slide 0.89, pops 0.81, jitter 0.35, fid_hand 0.18 | |
| judge cost drivers, live | foot_slide 1.99, pops 1.20, jitter 0.51, fid_body 0.27 | |

**Latency:** compute p50 91 ms, p95 117 ms (worst clip 204 ms, max push 259 ms) + lag 0 ms = **117 ms behind live** (p95). Real time on 7/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 62.22 | 8.5 / 25.3 | 6.47 | 2.54 | 19.6 | 8.8 | 100 |
| aist2_HO_sFM_c03 | 25.74 | 16.1 / 69.0 | 11.33 | 1.86 | 34.3 | 148.9 | 59 |
| aist2_BR_sFM_c01 | 6.83 | 18.5 / 56.5 | 2.82 | 1.21 | 28.4 | 131.9 | 68 |
| aist2_WA_sBM_c01 | 4.94 | 8.7 / 22.9 | 2.19 | 1.40 | 32.5 | 21.9 | 204 |
| aist2_JS_sBM_c01 | 4.77 | 7.2 / 15.4 | 6.11 | 2.59 | 31.1 | 73.1 | 128 |
| aist2_LH_sBM_c01 | 4.63 | 4.1 / 7.9 | 2.12 | 1.48 | 22.2 | 24.3 | 109 |
| aist2_KR_sFM_c01 | 4.14 | 11.5 / 41.1 | 4.12 | 1.84 | 32.0 | 30.2 | 146 |
| winner | 3.26 | 6.8 / 21.6 | 2.95 | 2.30 | 20.9 | 30.0 | 120 |
| phone | 3.18 | 3.9 / 10.1 | 28.19 | 8.51 | 19.0 | 11.4 | 144 |
| aist_LO_basic | 2.96 | 5.9 / 17.0 | 2.25 | 1.65 | 24.9 | 18.9 | 120 |
| aist_JS_adv | 2.89 | 8.2 / 19.8 | 3.48 | 1.85 | 30.0 | 15.3 | 110 |
| excited | 2.82 | 6.5 / 17.3 | 1.66 | 1.40 | 22.4 | 8.2 | 122 |
| aist_KR_basic | 2.81 | 3.6 / 10.7 | 2.67 | 2.51 | 23.6 | 18.9 | 112 |
| aist_HO_basic | 2.44 | 7.0 / 18.3 | 3.19 | 2.00 | 25.3 | 34.4 | 117 |
| aist2_JB_sFM_c04 | 2.28 | 17.0 / 59.2 | 2.66 | 2.75 | 34.8 | 93.3 | 108 |
| aist2_MH_sBM_c03 | 2.10 | 11.4 / 42.1 | 2.63 | 1.95 | 25.7 | 13.4 | 96 |
| aist_WA_adv | 1.84 | 10.8 / 28.9 | 2.12 | 1.44 | 32.6 | 48.3 | 119 |
| aist2_PO_sFM_c05 | 1.82 | 3.3 / 9.3 | 1.43 | 1.25 | 29.0 | 30.4 | 97 |
| dance | 1.55 | 6.9 / 18.0 | 8.58 | 3.23 | 31.0 | 29.4 | 114 |
| aist2_KR_sFM_c07 | 1.30 | 7.8 / 29.0 | 1.85 | 1.36 | 26.6 | 16.6 | 122 |
| aist2_JS_sBM_c04 | 1.22 | 2.5 / 10.9 | 2.03 | 2.31 | 26.5 | 2.1 | 96 |
| aist2_MH_sFM_c05 | 1.20 | 9.4 / 22.2 | 1.66 | 1.95 | 30.5 | 23.4 | 104 |
| aist_JB_basic | 1.19 | 5.4 / 20.7 | 4.63 | 4.16 | 26.2 | 100.5 | 113 |
| aist2_LO_sBM_c01 | 1.17 | 8.6 / 25.4 | 1.47 | 1.56 | 28.4 | 8.1 | 99 |
| aist2_HO_sFM_c01 | 1.16 | 14.4 / 55.9 | 1.85 | 1.15 | 33.6 | 43.6 | 114 |
| aist_LH_adv | 1.12 | 5.3 / 12.8 | 1.53 | 1.23 | 25.6 | 24.2 | 133 |
| aist_BR_basic | 1.08 | 6.5 / 17.5 | 1.69 | 1.69 | 25.7 | 54.2 | 118 |
| aist_MH_adv | 1.06 | 7.7 / 19.1 | 2.02 | 2.71 | 29.4 | 49.9 | 145 |
| aist_PO_basic | 1.05 | 4.9 / 9.5 | 3.31 | 1.65 | 21.4 | 30.9 | 161 |
| aist2_BR_sBM_c01 | 0.98 | 5.5 / 14.6 | 13.13 | 9.15 | 27.4 | 13.7 | 104 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
