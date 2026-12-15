# Overnight solver tuning: nov30

1254 candidates judged on 15 clips (aist_BR_basic, aist_HO_basic, aist_JB_basic, aist_JS_adv, aist_KR_basic, aist_LH_adv, aist_LO_basic, aist_MH_adv, aist_PO_basic, aist_WA_adv, dance, excited, expressions, phone, winner). Cost is relative to the current hand-tuned solver, which scores **1.00** on every clip (0.90 = 10% better). Lower is better. Fidelity may drop at most a little before it's penalised, so a lower cost means better-looking motion that still follows the performance.

## Recommendation: trial 955 (cost 0.822, 18% better)

Watch `videos/<clip>_compare.mp4` (left: current solver, right: candidate) before adopting it. To try it on any clip:

```bash
MOCAP_PARAMS=reviews/tuning/nov30/best.json .venv/bin/python -m mocap run clip.mp4 --preview
```

| parameter | current | candidate | what it does |
|---|---|---|---|
| `body.hampel_k` | 3 | 2.82 | spike rejection threshold on body joints (lower = more spikes removed) |
| `body.smooth_hz` | 6 | 3.98 | body joint smoothing cutoff |
| `body.conf_hz` | 2 | 1.18 | how fast tracked/guessed blend weights may change |
| `body.hold_s` | 1.5 | 2.02 | how long an unseen limb holds its last pose before relaxing |
| `body.sam_trust` | 0.8 | 0.722 | confidence given to SAM 3D Body for limbs MediaPipe can't see |
| `hands.sharp_hz` | 5 | 2.58 | hand rotation smoothing when well tracked |
| `hands.soft_hz` | 1.5 | 0.953 | hand rotation smoothing when guessed |
| `hands.shape_hz` | 5 | 5.41 | finger curl smoothing |
| `root.x_hz` | 2.5 | 1.26 | sideways travel smoothing |
| `root.depth_hz` | 0.7 | 0.598 | toward/away-from-camera travel smoothing |
| `root.z_hz` | 3 | 4.41 | vertical (jump) smoothing |
| `root.vert_hz` | 3 | 5.67 | vertical offset smoothing |
| `contacts.hz` | 4 | 2.25 | foot contact (lock) smoothing |

## Top candidates

| trial | cost | clips better | Gemma flags (cand / baseline / windows) | status |
|---|---|---|---|---|
| 955 | 0.822 | 15/15 | 7 / 11 / 30 | recommended |
| 1208 | 0.822 | 15/15 | 13 / 12 / 30 |  |
| 1084 | 0.822 | 15/15 | 11 / 11 / 30 |  |
| 1227 | 0.824 | 15/15 | 13 / 12 / 30 |  |

## Per clip, trial 955 vs current

| clip | cost | pops | jitter | foot slide (m/s) | hand in head (m) | motion lost | body dir. error (deg) | face error |
|---|---|---|---|---|---|---|---|---|
| aist_BR_basic | 0.76 | 4.38 → 3.61 | 0.219 → 0.186 | 0.748 → 0.489 | 0.0001 → 0.0001 | 20% → 23% | 7.8 → 8.0 | 0.0377 → 0.0377 |
| aist_HO_basic | 0.74 | 0.16 → 0.01 | 0.067 → 0.051 | 0.429 → 0.363 | 0.0000 → 0.0000 | 19% → 22% | 6.7 → 6.8 | 0.0360 → 0.0360 |
| aist_JB_basic | 0.91 | 2.48 → 2.29 | 0.131 → 0.118 | 0.218 → 0.198 | 0.0001 → 0.0000 | 29% → 29% | 11.4 → 11.3 | 0.0206 → 0.0206 |
| aist_JS_adv | 0.80 | 1.25 → 0.80 | 0.118 → 0.100 | 0.210 → 0.196 | 0.0000 → 0.0000 | 26% → 28% | 7.0 → 7.1 | 0.0177 → 0.0177 |
| aist_KR_basic | 0.97 | 0.03 → 0.00 | 0.095 → 0.083 | 0.146 → 0.148 | 0.0000 → 0.0000 | 20% → 24% | 5.4 → 5.5 | 0.0229 → 0.0229 |
| aist_LH_adv | 0.82 | 0.87 → 0.59 | 0.126 → 0.106 | 0.391 → 0.337 | 0.0000 → 0.0000 | 18% → 23% | 6.1 → 6.2 | 0.0265 → 0.0265 |
| aist_LO_basic | 0.63 | 1.48 → 0.66 | 0.110 → 0.089 | 0.220 → 0.158 | 0.0000 → 0.0000 | - | 7.0 → 7.2 | 0.0201 → 0.0201 |
| aist_MH_adv | 0.77 | 1.75 → 1.02 | 0.132 → 0.106 | 0.390 → 0.362 | 0.0000 → 0.0000 | 22% → 25% | 7.9 → 8.0 | 0.0281 → 0.0281 |
| aist_PO_basic | 0.86 | 1.57 → 1.28 | 0.107 → 0.090 | 0.141 → 0.126 | 0.0000 → 0.0000 | 24% → 27% | 5.8 → 5.7 | 0.0205 → 0.0205 |
| aist_WA_adv | 0.65 | 5.85 → 4.20 | 0.210 → 0.169 | 0.197 → 0.098 | 0.0003 → 0.0002 | 27% → 31% | 10.2 → 10.4 | 0.0127 → 0.0127 |
| dance | 0.89 | 0.75 → 0.77 | 0.052 → 0.048 | 0.081 → 0.062 | 0.0000 → 0.0000 | 54% → 55% | 12.2 → 12.2 | 0.0120 → 0.0120 |
| excited | 0.90 | 1.32 → 1.23 | 0.083 → 0.079 | 0.289 → 0.242 | 0.0001 → 0.0001 | 43% → 45% | 12.0 → 12.0 | 0.0341 → 0.0341 |
| expressions | 0.85 | 0.15 → 0.12 | 0.024 → 0.019 | 0.053 → 0.047 | 0.0000 → 0.0000 | - | 11.5 → 11.5 | 0.0083 → 0.0083 |
| phone | 0.92 | 0.19 → 0.18 | 0.026 → 0.026 | 0.028 → 0.024 | 0.0000 → 0.0000 | 36% → 39% | 6.4 → 6.4 | 0.0086 → 0.0086 |
| winner | 0.88 | 0.40 → 0.29 | 0.078 → 0.079 | 0.118 → 0.103 | 0.0000 → 0.0000 | 31% → 32% | 8.7 → 8.7 | 0.0133 → 0.0133 |

## What Gemma noticed (candidate flagged, baseline not)

- aist_JB_basic frame 24: The stance in Frame 8 shows a sudden, unnatural widening of the legs compared to the preceding frames (7), suggesting a jump or snap in the weight distribution 
- dance frame 153: In Frame 6, the right arm (viewer's left) and hand appear to snap into a stiff, unnatural pose, breaking the smooth, continuous motion seen in Frame 5 and Frame
- phone frame 255: The arms in Frame 8 suddenly jump out and adopt a more extended pose compared to the smooth, tucked position seen in Frame 7 and Frame 9.
- winner frame 41: Frame 6 shows a sudden, unnatural drop and tilt of the head and neck, breaking the smooth, upright posture established in the preceding frames (1-5).
- aist_KR_basic frame 93: While the legs in frame 8 show a sudden, sharp bend at the knees, the most pronounced and unnatural jump is in the **arms**. In frame 7, the arms are held in a 
- aist_LH_adv frame 563: In Frame 8, the character's right leg (viewer's left) appears to have a sudden, unnatural bend or shift in position compared to the smooth, grounded stance in F
- aist_MH_adv frame 18: The left leg in Frame 8 appears to snap or jump into an unnatural, sharply bent position, which is inconsistent with the smooth, flowing motion of the surroundi
- aist_PO_basic frame 294: The pose in Frame 8 is a sudden jump. The character's left arm (viewer's right) abruptly moves from a neutral position (as seen in Frame 7) to a position where 
- expressions frame 181: The right arm (viewer's left) suddenly drops and moves inward between Frame 4 and Frame 5, breaking the smooth, static pose.
- phone frame 255: The arms/hands in Frame 8 appear to jump suddenly higher and become unnaturally rigid compared to the smooth, subtle movement established in Frame 7.
- phone frame 157: In Frame 5, the character's arms and hands appear to suddenly snap or jump from the relaxed, flat position seen in Frame 4 to a slightly curled and raised posit
- aist_MH_adv frame 18: The right leg in Frame 8 snaps into a highly bent and lifted position, which appears sudden and unnatural compared to the smooth motion in Frame 7 and Frame 9.
- aist_PO_basic frame 151: The character's pose jumps suddenly from a relatively neutral, standing posture in Frame 3 to a highly dynamic, arms-raised, leaning posture in Frame 4. This su
- aist_PO_basic frame 294: The detail and curvature of the fingers on the character's left hand (viewer's right) suddenly flatten and simplify in Frame 8 compared to the detailed pose in 
- dance frame 153: The pose of the arms and hands in Frame 7 appears to snap into a slightly unnatural position compared to the smooth, continuous motion established in Frame 6. T
- phone frame 157: In Frame 7, the character's left arm (viewer's right) appears to snap inward or change its resting position abruptly compared to the smooth, consistent pose in 
- aist_JB_basic frame 24: The position of the character's left leg (viewer's right) appears to snap or jump abruptly between Frame 4 and Frame 5, rather than following a smooth, continuo
- aist_MH_adv frame 18: The pose in Frame 8 shows an abrupt and unnatural snap in the right leg, which is significantly more exaggerated than the smooth motion seen in Frame 7 and Fram
- aist_PO_basic frame 294: In Frame 7, the position of the character's right arm (viewer's left) and hand appears to suddenly jump or snap to a slightly higher and more rigid position com
- expressions frame 108: The hand/wrist in Frame 5 appears to have a sudden, unnatural rotation or change in pose compared to the smooth transition from Frame 4 and into Frame 6.
