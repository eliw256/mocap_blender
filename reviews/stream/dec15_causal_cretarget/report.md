# Stream replay: dec15_causal_cretarget

2026-12-15 17:48 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: none · 30 clips · live retarget: causal (3 s)

*4 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **5.19** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **8.1** / 24.9 |
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.42 | **3.33** |
| body bone error vs. offline take (deg) | 27.9 | 27.4 |
| root travel error (cm) | 21.8 | 38.6 |
| head error (deg) | 20.2 | 29.9 |
| face blendshape error | 0.024 | 0.0279 |
| finger curl error | 0.209 | 0.214 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 5.05 | 4.41 |
| judge cost drivers, offline | foot_slide 0.89, pops 0.81, jitter 0.35, fid_hand 0.18 | |
| judge cost drivers, live | pops 1.18, foot_slide 1.16, jitter 0.50, fid_body 0.27 | |

**Latency:** compute p50 95 ms, p95 127 ms (worst clip 197 ms, max push 320 ms) + lag 0 ms = **127 ms behind live** (p95). Real time on 3/30 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| expressions | 62.22 | 8.5 / 25.3 | 5.15 | 2.54 | 19.6 | 8.8 | 120 |
| aist2_HO_sFM_c03 | 25.74 | 16.1 / 69.0 | 10.68 | 1.86 | 34.3 | 148.9 | 101 |
| aist2_BR_sFM_c01 | 6.83 | 18.5 / 56.5 | 2.43 | 1.21 | 28.4 | 131.9 | 110 |
| aist2_WA_sBM_c01 | 4.94 | 8.7 / 22.9 | 1.80 | 1.40 | 32.5 | 21.9 | 174 |
| aist2_JS_sBM_c01 | 4.77 | 7.2 / 15.4 | 5.95 | 2.59 | 31.1 | 73.1 | 132 |
| aist2_LH_sBM_c01 | 4.63 | 4.1 / 7.9 | 1.80 | 1.48 | 22.2 | 24.3 | 142 |
| aist2_KR_sFM_c01 | 4.14 | 11.5 / 41.1 | 4.04 | 1.84 | 32.0 | 30.2 | 175 |
| winner | 3.26 | 6.8 / 21.6 | 3.13 | 2.30 | 20.9 | 30.0 | 115 |
| phone | 3.18 | 3.9 / 10.1 | 7.29 | 8.51 | 19.0 | 11.4 | 123 |
| aist_LO_basic | 2.96 | 5.9 / 17.0 | 1.39 | 1.65 | 24.9 | 18.9 | 144 |
| aist_JS_adv | 2.89 | 8.2 / 19.8 | 3.44 | 1.85 | 30.0 | 15.3 | 140 |
| excited | 2.82 | 6.5 / 17.3 | 1.54 | 1.40 | 22.4 | 8.2 | 131 |
| aist_KR_basic | 2.81 | 3.6 / 10.7 | 2.20 | 2.51 | 23.6 | 18.9 | 141 |
| aist_HO_basic | 2.44 | 7.0 / 18.3 | 2.31 | 2.00 | 25.3 | 34.4 | 109 |
| aist2_JB_sFM_c04 | 2.28 | 17.0 / 59.2 | 2.10 | 2.75 | 34.8 | 93.3 | 197 |
| aist2_MH_sBM_c03 | 2.10 | 11.4 / 42.1 | 1.99 | 1.95 | 25.7 | 13.4 | 154 |
| aist_WA_adv | 1.84 | 10.8 / 28.9 | 1.47 | 1.44 | 32.6 | 48.3 | 135 |
| aist2_PO_sFM_c05 | 1.82 | 3.3 / 9.3 | 2.06 | 1.25 | 29.0 | 30.4 | 98 |
| dance | 1.55 | 6.9 / 18.0 | 7.28 | 3.23 | 31.0 | 29.4 | 108 |
| aist2_KR_sFM_c07 | 1.30 | 7.8 / 29.0 | 1.71 | 1.36 | 26.6 | 16.6 | 96 |
| aist2_JS_sBM_c04 | 1.22 | 2.5 / 10.9 | 1.80 | 2.31 | 26.5 | 2.1 | 104 |
| aist2_MH_sFM_c05 | 1.20 | 9.4 / 22.2 | 2.96 | 1.95 | 30.5 | 23.4 | 100 |
| aist_JB_basic | 1.19 | 5.4 / 20.7 | 4.53 | 4.16 | 26.2 | 100.5 | 118 |
| aist2_LO_sBM_c01 | 1.17 | 8.6 / 25.4 | 1.36 | 1.56 | 28.4 | 8.1 | 121 |
| aist2_HO_sFM_c01 | 1.16 | 14.4 / 55.9 | 1.14 | 1.15 | 33.6 | 43.6 | 123 |
| aist_LH_adv | 1.12 | 5.3 / 12.8 | 1.47 | 1.23 | 25.6 | 24.2 | 143 |
| aist_BR_basic | 1.08 | 6.5 / 17.5 | 1.70 | 1.69 | 25.7 | 54.2 | 130 |
| aist_MH_adv | 1.06 | 7.7 / 19.1 | 1.64 | 2.71 | 29.4 | 49.9 | 111 |
| aist_PO_basic | 1.05 | 4.9 / 9.5 | 4.43 | 1.65 | 21.4 | 30.9 | 121 |
| aist2_BR_sBM_c01 | 0.98 | 5.5 / 14.6 | 9.01 | 9.15 | 27.4 | 13.7 | 110 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
