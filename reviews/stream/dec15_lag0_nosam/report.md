# Stream replay: dec15_lag0_nosam

2026-12-15 17:19 · solver: **window re-solve (window 3 s, lag 0 s)** · SAM 3D Body: none · 30 clips

*4 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **judge cost vs. offline take** (1.00 = same; lower better) | 2.43 | **4.41** |
| body bone error vs. offline take (deg) | 27.9 | 27.4 |
| root travel error (cm) | 21.8 | 38.6 |
| head error (deg) | 20.2 | 29.9 |
| face blendshape error | 0.024 | 0.0279 |
| finger curl error | 0.217 | 0.223 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.02) | 5.05 | 4.41 |
| judge cost drivers, offline | foot_slide 0.89, pops 0.81, jitter 0.35, fid_hand 0.19 | |
| judge cost drivers, live | foot_slide 2.02, pops 1.20, jitter 0.51, fid_body 0.27 | |

**Latency:** compute p50 98 ms, p95 178 ms (worst clip 243 ms, max push 443 ms) + lag 0 ms = **178 ms behind live** (p95). Real time on 0/30 clips. Warm-up 0.9 s.

| clip | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|
| phone | 28.14 | 8.50 | 19.0 | 11.4 | 228 |
| aist2_BR_sBM_c01 | 13.13 | 9.15 | 27.4 | 13.7 | 113 |
| aist2_HO_sFM_c03 | 11.33 | 1.85 | 34.3 | 148.9 | 163 |
| dance | 8.32 | 3.22 | 31.0 | 29.4 | 199 |
| expressions | 6.46 | 2.54 | 19.6 | 8.8 | 243 |
| aist2_JS_sBM_c01 | 6.12 | 2.59 | 31.1 | 73.1 | 151 |
| aist_JB_basic | 4.61 | 4.14 | 26.2 | 100.5 | 225 |
| aist_JS_adv | 3.75 | 1.86 | 30.0 | 15.3 | 220 |
| aist2_KR_sFM_c01 | 3.74 | 1.51 | 32.0 | 30.2 | 197 |
| aist_PO_basic | 3.30 | 1.65 | 21.4 | 30.9 | 146 |
| aist_HO_basic | 3.18 | 2.00 | 25.3 | 34.4 | 141 |
| winner | 2.92 | 2.27 | 20.9 | 30.0 | 165 |
| aist2_BR_sFM_c01 | 2.82 | 1.21 | 28.4 | 131.9 | 143 |
| aist_KR_basic | 2.64 | 2.51 | 23.6 | 18.9 | 230 |
| aist2_MH_sBM_c03 | 2.61 | 1.94 | 25.7 | 13.4 | 165 |
| aist2_KR_sFM_c07 | 2.61 | 1.36 | 26.6 | 16.6 | 132 |
| aist2_JB_sFM_c04 | 2.56 | 2.77 | 34.8 | 93.3 | 130 |
| aist_LO_basic | 2.26 | 1.65 | 24.9 | 18.9 | 139 |
| aist2_WA_sBM_c01 | 2.18 | 1.42 | 32.5 | 21.9 | 196 |
| aist2_LH_sBM_c01 | 2.13 | 1.49 | 22.2 | 24.3 | 199 |
| aist2_JS_sBM_c04 | 2.04 | 2.85 | 26.5 | 2.1 | 167 |
| aist_MH_adv | 2.02 | 2.71 | 29.4 | 49.9 | 196 |
| aist_WA_adv | 2.00 | 1.43 | 32.6 | 48.3 | 214 |
| aist2_HO_sFM_c01 | 1.85 | 1.15 | 33.6 | 43.6 | 123 |
| aist_BR_basic | 1.69 | 1.69 | 25.7 | 54.2 | 215 |
| excited | 1.67 | 1.40 | 22.4 | 8.2 | 234 |
| aist2_MH_sFM_c05 | 1.66 | 1.96 | 30.5 | 23.4 | 161 |
| aist2_LO_sBM_c01 | 1.65 | 1.56 | 28.4 | 8.1 | 184 |
| aist_LH_adv | 1.53 | 1.24 | 25.6 | 24.2 | 172 |
| aist2_PO_sFM_c05 | 1.43 | 1.25 | 29.0 | 30.4 | 155 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
