# Gemma review: dance (current)

Take `takes/dance.take.npz`, 32 frames, model `gemma4:e4b`.

- **Pose mismatch: 0.116** (0 = Gemma describes person and avatar identically)
- Control (avatar frames from elsewhere in the clip): 0.131
- Separation: +0.015 — **too small: Gemma can't tell real pairs from shuffled ones here, so don't tune against this clip's score.**

## By area (higher = worse)

| area | mismatch | where to look |
|---|---|---|
| arms | 0.18 | solve.py solve_body / lift_from_2d (arm directions, depth), vrc_mocap.py arm retarget + face-contact IK |
| legs | 0.06 | solve.py solve_body leg priors + solve_root grounding, vrc_mocap.py foot lock / leg IK |
| head | 0.02 | solve.py solve_head (face vs. body yaw fallback) |
| torso | 0.00 | solve.py body_frame / level_camera (camera tilt), torso frame in vrc_mocap.py |
| facing | 0.00 | solve.py fix_pose_flips / apply_sam3d (left-right flips, hip yaw) |

## Worst frames

![worst frames](current_worst.jpg)

- **frame 181** (6.03 s, mismatch 0.32): arm_on_image_left_height: person *above head*, avatar *lowered diagonally*; arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_height: person *raised above shoulder*, avatar *lowered diagonally*; arm_on_image_right_reach: person *out to the side*, avatar *in front of the body*
- **frame 263** (8.77 s, mismatch 0.27): arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_reach: person *out to the side*, avatar *in front of the body*; stance: person *about hip width*, avatar *feet together*
- **frame 242** (8.07 s, mismatch 0.26): arm_on_image_left_height: person *out at shoulder height*, avatar *raised above shoulder*; arm_on_image_left_reach: person *out to the side*, avatar *across the body*; arm_on_image_right_height: person *out at shoulder height*, avatar *above head*; arm_on_image_right_reach: person *out to the side*, avatar *in front of the body*
- **frame 477** (15.9 s, mismatch 0.26): arm_on_image_left_height: person *raised above shoulder*, avatar *lowered diagonally*; arm_on_image_left_reach: person *out to the side*, avatar *across the body*; arm_on_image_right_height: person *out at shoulder height*, avatar *raised above shoulder*; arm_on_image_right_reach: person *in front of the body*, avatar *out to the side*
- **frame 3** (0.1 s, mismatch 0.25): arm_on_image_left_height: person *out at shoulder height*, avatar *lowered diagonally*; arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_height: person *out at shoulder height*, avatar *lowered diagonally*; arm_on_image_right_reach: person *out to the side*, avatar *in front of the body*; head: person *looking down*, avatar *level*
- **frame 229** (7.63 s, mismatch 0.17): arm_on_image_left_height: person *raised above shoulder*, avatar *lowered diagonally*; arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_height: person *out at shoulder height*, avatar *raised above shoulder*
