# Live path profile: dec15_2070

2026-12-15 18:50 · 10 fps · dance, aist_LH_adv, phone · 120 frames each · SAM 3D Body in the background: no · budget 100 ms total delay

## MediaPipe on the CPU

| stage | p50 ms | p95 ms |
|---|---|---|
| decode | 4.7 | 5.8 |
| mediapipe_pose | 64.4 | 74.3 |
| rtmw3d | 44.0 | 45.9 |
| face_crop | 13.6 | 16.1 |
| hands_holistic | 38.2 | 46.3 |
| hands_crop | 0.0 | 30.1 |
| camera_flow | 3.1 | 3.3 |
| solve | 53.9 | 55.4 |
| retarget | 27.4 | 27.7 |
| **total (sequential)** | **253** | |

Sequential p50 total is **253 ms** against a 100 ms budget (over by 153 ms).

