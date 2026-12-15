# Live path profile: dec15_2070_sam

2026-12-15 18:53 · 10 fps · dance, aist_LH_adv, phone · 120 frames each · SAM 3D Body in the background: yes · budget 100 ms total delay

## MediaPipe on the CPU

| stage | p50 ms | p95 ms |
|---|---|---|
| decode | 4.6 | 6.1 |
| mediapipe_pose | 61.2 | 75.0 |
| rtmw3d | 70.6 | 74.8 |
| face_crop | 13.1 | 16.5 |
| hands_holistic | 39.6 | 49.0 |
| hands_crop | 0.0 | 28.8 |
| camera_flow | 2.8 | 3.4 |
| solve | 54.8 | 56.8 |
| retarget | 28.0 | 28.8 |
| **total (sequential)** | **278** | |

Sequential p50 total is **278 ms** against a 100 ms budget (over by 178 ms).

