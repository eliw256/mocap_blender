# Gemma review: dance (think)

Take `takes/dance.take.npz`, 32 frames, model `gemma4:e4b`.

- **Pose mismatch: 0.250** (0 = Gemma describes person and avatar identically)
- Control (avatar frames from elsewhere in the clip): 0.255
- Separation: +0.006 — **too small: Gemma can't tell real pairs from shuffled ones here, so don't tune against this clip's score.**

## By area (higher = worse)

| area | mismatch | where to look |
|---|---|---|
| arms | 0.30 | solve.py solve_body / lift_from_2d (arm directions, depth), vrc_mocap.py arm retarget + face-contact IK |
| head | 0.30 | solve.py solve_head (face vs. body yaw fallback) |
| legs | 0.21 | solve.py solve_body leg priors + solve_root grounding, vrc_mocap.py foot lock / leg IK |
| torso | 0.21 | solve.py body_frame / level_camera (camera tilt), torso frame in vrc_mocap.py |
| facing | 0.00 | solve.py fix_pose_flips / apply_sam3d (left-right flips, hip yaw) |

## Worst frames

![worst frames](think_worst.jpg)

- **frame 55** (1.83 s, mismatch 0.52): arm_on_image_left_height: person *out at shoulder height*, avatar *hanging down*; arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_height: person *out at shoulder height*, avatar *hanging down*; arm_on_image_right_reach: person *out to the side*, avatar *in front of the body*; stance: person *about hip width*, avatar *one foot lifted*; side_lean: person *leaning toward image left*, avatar *leaning toward image right*; forward_bend: person *upright*, avatar *bent forward*; head: person *level*, avatar *looking down*
- **frame 312** (10.4 s, mismatch 0.42): arm_on_image_left_height: person *raised above shoulder*, avatar *out at shoulder height*; arm_on_image_left_reach: person *across the body*, avatar *out to the side*; arm_on_image_left_elbow: person *slightly bent*, avatar *straight*; arm_on_image_right_height: person *raised above shoulder*, avatar *hanging down*; arm_on_image_right_reach: person *across the body*, avatar *in front of the body*; stance: person *about hip width*, avatar *feet together*
- **frame 435** (14.5 s, mismatch 0.40): arm_on_image_left_height: person *raised above shoulder*, avatar *out at shoulder height*; arm_on_image_left_reach: person *across the body*, avatar *out to the side*; arm_on_image_right_height: person *raised above shoulder*, avatar *out at shoulder height*; arm_on_image_right_reach: person *across the body*, avatar *out to the side*; stance: person *wide apart*, avatar *about hip width*; side_lean: person *leaning toward image left*, avatar *upright*; forward_bend: person *bent forward*, avatar *upright*
- **frame 31** (1.03 s, mismatch 0.39): arm_on_image_left_height: person *raised above shoulder*, avatar *out at shoulder height*; arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_height: person *hanging down*, avatar *lowered diagonally*; arm_on_image_right_reach: person *in front of the body*, avatar *across the body*; stance: person *about hip width*, avatar *one foot lifted*; side_lean: person *leaning toward image left*, avatar *upright*; head: person *level*, avatar *looking down*
- **frame 353** (11.77 s, mismatch 0.38): arm_on_image_left_height: person *out at shoulder height*, avatar *lowered diagonally*; arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_height: person *out at shoulder height*, avatar *above head*; arm_on_image_right_reach: person *out to the side*, avatar *in front of the body*; stance: person *about hip width*, avatar *feet together*; head: person *level*, avatar *looking down*
- **frame 250** (8.33 s, mismatch 0.35): arm_on_image_left_height: person *out at shoulder height*, avatar *raised above shoulder*; arm_on_image_left_reach: person *out to the side*, avatar *in front of the body*; arm_on_image_right_height: person *raised above shoulder*, avatar *out at shoulder height*; arm_on_image_right_reach: person *in front of the body*, avatar *out to the side*; stance: person *about hip width*, avatar *feet together*; head: person *level*, avatar *looking down*
