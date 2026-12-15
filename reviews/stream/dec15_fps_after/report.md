# Stream replay: dec15_fps_after

2026-12-15 18:01 · solver: **causal (window 3 s, lag 0, contact hysteresis 0.35/0.65)** · SAM 3D Body: none · 8 clips · live retarget: causal (3 s)

*4 clips in parallel: compute times are not trustworthy.*

## 10 fps (budget 100 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **2.20** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **6.9** / 19.8 |
| body bone error vs. offline take (deg) | 27.1 | 27.2 |
| root travel error (cm) | 15.3 | 20.4 |
| head error (deg) | 23.1 | 40.1 |
| face blendshape error | 0.0228 | 0.0255 |
| finger curl error | 0.227 | 0.233 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.24) | 5.16 | 4.73 |

**Latency:** compute p50 90 ms, p95 105 ms (worst clip 118 ms, max push 203 ms) + lag 0 ms = **105 ms behind live** (p95). Real time on 1/8 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| aist2_KR_sFM_c01 | 3.69 | 8.1 / 33.3 | – | – | 31.9 | 16.4 | 109 |
| dance | 3.14 | 7.1 / 16.3 | – | – | 31.2 | 29.4 | 105 |
| aist2_MH_sBM_c03 | 3.02 | 8.5 / 21.5 | – | – | 25.7 | 12.4 | 102 |
| winner | 2.15 | 7.4 / 23.2 | – | – | 21.5 | 29.5 | 86 |
| aist_LH_adv | 1.99 | 5.4 / 14.5 | – | – | 25.4 | 21.7 | 111 |
| excited | 1.34 | 6.9 / 19.4 | – | – | 22.6 | 6.4 | 118 |
| aist_JS_adv | 1.20 | 7.8 / 18.1 | – | – | 30.4 | 16.9 | 107 |
| aist2_PO_sFM_c05 | 1.11 | 4.1 / 11.7 | – | – | 29.0 | 30.9 | 102 |

## 15 fps (budget 67 ms/frame)

| | offline @ fps | live |
|---|---|---|
| **sk_cost** vs. offline solve of the same frames (skeleton; 1.00 = same) | 1.00 (self-check) | **3.60** |
| **dev**: pose drift from offline, mean / p95 (deg) | 0.0 (self-check) | **6.2** / 16.2 |
| body bone error vs. offline take (deg) | 26.3 | 26.4 |
| root travel error (cm) | 14.4 | 20.4 |
| head error (deg) | 13.2 | 33.9 |
| face blendshape error | 0.0176 | 0.0249 |
| finger curl error | 0.219 | 0.23 |
| fidelity to 2D tracking, fid_body (deg; offline take: 8.13) | 4.6 | 4.2 |

**Latency:** compute p50 113 ms, p95 141 ms (worst clip 155 ms, max push 205 ms) + lag 0 ms = **141 ms behind live** (p95). Real time on 0/8 clips. Warm-up 0.9 s.

| clip | sk_cost | dev mean / p95 | judge live | judge offline@fps | body deg | root cm | p95 ms |
|---|---|---|---|---|---|---|---|
| dance | 5.10 | 7.4 / 19.9 | – | – | 31.1 | 25.5 | 143 |
| aist2_KR_sFM_c01 | 4.94 | 6.1 / 16.1 | – | – | 30.5 | 14.6 | 137 |
| aist_JS_adv | 4.09 | 8.1 / 19.7 | – | – | 29.5 | 22.0 | 155 |
| aist_LH_adv | 3.47 | 4.9 / 11.0 | – | – | 25.6 | 20.7 | 149 |
| winner | 3.46 | 6.6 / 19.8 | – | – | 20.8 | 30.0 | 141 |
| excited | 2.93 | 7.5 / 18.8 | – | – | 22.8 | 6.9 | 149 |
| aist2_MH_sBM_c03 | 2.82 | 5.0 / 14.4 | – | – | 22.1 | 12.5 | 124 |
| aist2_PO_sFM_c05 | 1.98 | 3.8 / 10.0 | – | – | 28.6 | 31.1 | 128 |

Tracking cost (MediaPipe/RTMW/SAM 3D Body) is not included: tracks are cached. Live visemes are visual only (no audio).
