# Stream replay: dec15_fps_baseline

2026-12-15 17:55 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: none · 8 clips · live retarget: causal (3 s)

*4 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **2.46** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **7.5** / 22.8 |
| body bone error vs. offline take (deg) | 27.3 | 27.1 |
| root travel error (cm) | 15 | 22.6 |
| head error (deg) | 21.7 | 41.1 |
| face blendshape error | 0.0228 | 0.0255 |
| finger curl error | 0.229 | 0.234 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.24) | 5.38 | 4.63 |

**Latency:** compute p50 90 ms, p95 105 ms (worst clip 108 ms, max push 171 ms) + lag 0 ms = **105 ms behind live** (p95). Real time on 2/8 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| aist2_KR_sFM_c01 | 4.14 | 11.5 / 41.1 | – | – | 32.0 | 30.2 | 107 |
| winner | 3.26 | 6.8 / 21.6 | – | – | 20.9 | 30.0 | 108 |
| aist_JS_adv | 2.89 | 8.2 / 19.8 | – | – | 30.0 | 15.3 | 107 |
| excited | 2.82 | 6.5 / 17.3 | – | – | 22.4 | 8.2 | 108 |
| aist2_MH_sBM_c03 | 2.10 | 11.4 / 42.1 | – | – | 25.7 | 13.4 | 96 |
| aist2_PO_sFM_c05 | 1.82 | 3.3 / 9.3 | – | – | 29.0 | 30.4 | 95 |
| dance | 1.55 | 6.9 / 18.0 | – | – | 31.0 | 29.4 | 108 |
| aist_LH_adv | 1.12 | 5.3 / 12.8 | – | – | 25.6 | 24.2 | 108 |

## 15 fps (budget 67 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **3.61** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **6.5** / 17.6 |
| body bone error vs. offline take (deg) | 26.2 | 26.3 |
| root travel error (cm) | 14 | 22.3 |
| head error (deg) | 12.9 | 33.6 |
| face blendshape error | 0.0176 | 0.0249 |
| finger curl error | 0.22 | 0.231 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.13) | 4.77 | 4.14 |

**Latency:** compute p50 124 ms, p95 136 ms (worst clip 152 ms, max push 280 ms) + lag 0 ms = **136 ms behind live** (p95). Real time on 0/8 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| aist2_KR_sFM_c01 | 5.33 | 6.8 / 16.9 | – | – | 30.3 | 25.6 | 142 |
| dance | 5.05 | 7.6 / 20.9 | – | – | 31.2 | 25.6 | 149 |
| aist_JS_adv | 4.12 | 9.2 / 28.6 | – | – | 28.9 | 24.8 | 152 |
| winner | 3.86 | 6.9 / 19.9 | – | – | 20.7 | 30.2 | 150 |
| excited | 3.84 | 7.0 / 17.1 | – | – | 22.5 | 6.6 | 149 |
| aist2_MH_sBM_c03 | 2.76 | 5.2 / 14.4 | – | – | 22.2 | 13.1 | 75 |
| aist_LH_adv | 2.16 | 5.6 / 12.6 | – | – | 25.7 | 21.7 | 144 |
| aist2_PO_sFM_c05 | 1.78 | 3.7 / 10.4 | – | – | 28.7 | 31.0 | 124 |

## 30 fps (budget 33 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **7.32** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **6.6** / 15.9 |
| body bone error vs. offline take (deg) | 25.6 | 26.3 |
| root travel error (cm) | 13.1 | 19.6 |
| head error (deg) | 13.8 | 26.8 |
| face blendshape error | 0.000341 | 0.0198 |
| finger curl error | 0.209 | 0.227 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.09) | 4.4 | 4.32 |

**Latency:** compute p50 193 ms, p95 233 ms (worst clip 254 ms, max push 321 ms) + lag 0 ms = **233 ms behind live** (p95). Real time on 0/8 clips. Warm-up 1.0 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| dance | 9.67 | 7.6 / 17.6 | – | – | 30.7 | 17.0 | 231 |
| excited | 8.25 | 6.7 / 18.2 | – | – | 22.0 | 6.5 | 245 |
| winner | 7.87 | 6.9 / 22.6 | – | – | 20.8 | 31.2 | 254 |
| aist_JS_adv | 7.09 | 8.3 / 19.7 | – | – | 29.7 | 16.9 | 243 |
| aist_LH_adv | 7.06 | 5.4 / 10.4 | – | – | 25.7 | 22.1 | 244 |
| aist2_KR_sFM_c01 | 6.81 | 7.3 / 14.9 | – | – | 30.3 | 18.0 | 237 |
| aist2_MH_sBM_c03 | 6.70 | 6.7 / 14.8 | – | – | 22.5 | 13.2 | 206 |
| aist2_PO_sFM_c05 | 5.16 | 3.9 / 9.2 | – | – | 28.8 | 32.2 | 203 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
