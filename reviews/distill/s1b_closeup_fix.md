# S1b: close-up depth fix (ScaleGuard)

**The failure.** Eli's phone test clip (Dec 22; footage kept out of git) has a stretch at 15.6–17.4 s: he is at the
lens, back turned, legs cut off. There the lean path's root solve placed him **4–10 m away** (SAM 3D Body:
1.3–2.1 m).

**The cause.** The root solve wasn't the problem; it was fed wrong 3D and 2D.
- **The crop:** on re-entry MediaPipe sees only part of him, so its box (110–225 px) covers a torso fragment.
- **The student:** shown a fragment, it draws a whole, much smaller body inside it (mean limb 0.13–0.23 m, against
  0.30–0.36 m on good crops of the same person).
- **The result:** the placement correctly turns a tiny body into a large distance.

**The fix** (`mocap/distill/crop_track.py: ScaleGuard`; wired into `mocap.live --lean` and
`selftrack_eval.track_clip`):
- **Detect:** the person's limb scale is estimated live (running median over accepted frames).
- **Widen:** a frame below 0.75× that median makes the *next* crop larger around the same centre: 2×, then 3×, then
  the whole frame, one step per failing frame. A frame back in range resets it.
- **Cost and scope:** no extra student passes, nothing tuned to a person, no change to placement.
- **Considered and dropped:** a placement-side plausibility gate (hold the root on scale/speed outliers) made the
  stretch worse, 6.05 m median, because it held a bad anchor. A "2D span" trigger was the wrong signal: the bad
  crops' 2D was not shrunk.

## Results (depth vs. SAM 3D Body's hips, SAM's focal for both)

| Eli's clip | before | after |
|---|---|---|
| 16.3–17.4 s, median error | 0.171 m | **0.040 m** |
| 16.3–17.4 s, max error | 10.8 m | **0.73 m** (the failing frame before the wider crop applies) |
| whole clip, median / p95 error | 0.086 / 0.335 m | **0.079 / 0.274 m** |
| guard flags | – | 84 frames |

Still wrong: the first ~2 frames after re-entry (15.7–15.8 s, 2.6–4.3 m off). The guard needs a failing frame to
act on.

## Regression (S1's bars, original 30 clips)

| | S1 | S1b |
|---|---|---|
| AIST++ PA-MPJPE (head L0) | 58.85 | **58.85** |
| 30-clip pops | 3.877 | **3.877** |
| placement vs. SAM: depth / travel | 0.150 / 0.194 m | **0.150 / 0.194 m** |
| track-loss recovery | 0 s | 0 s (max 0.03) |
| live latency p50 / p95 (30 fps replay, 6 clips) | 19.2 / 21.8 ms | **18.9 / 20.8 ms** |

The guard never fires on the 30 clips, so nothing there moves. **EgoBody was not rerun:** its arm A code is on the
S2 branch, and its egocentric close-ups (1.5–2.5 m) are the kind of footage where the guard may fire.
