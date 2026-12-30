# T2 plan: two people, BoT-SORT identity and one shared mask

Card T2 of the [two-person overlay test plan](https://claude.ai/artifact/XNJRgJtSxZYMwx2Cra6Ruf). Eli, Dec 30:
"Build T2 with BoT-SORT and one shared mask". BoT-SORT replaces the doc's own matcher.
- Branch `claude/two-person-t2` from PR #25's branch. PR #22 stays out. Nothing merged; no video or dataset file
  committed.
- All thresholds below are fixed before any T2 score is seen.

## What is built (`mocap/multi.py`)

1. **Identity:** BoT-SORT person tracks (Ultralytics, YOLO11s boxes) replace the single-pose MediaPipe re-detect.
   - Each track gets its own student crop and its own temporal history (L0 head) and placement.
   - Avatars are assigned by hand on the first frame, as the plan assumes.
   - Ultralytics auto-install is off. BoT-SORT's matching uses SciPy, with no `lap` package.
2. **One shared mask:** the union of every YOLO person instance in view, plus held objects touching any tracked
   hand, fed to erase v2 (`mocap/mask/plate.py` `Eraser`).
3. **One camera tilt:** every person's placement pools its leg and spine evidence into one tilt estimate, so all
   avatars share the same tilt.
4. **Two avatars drawn far to near:**
   - Each is placed by `mocap/mask/overlay.py` and rendered on its own (the second is a tinted copy of the chibi).
   - They are composited back to front by hip depth. That's a painter's order per avatar, not a per-pixel depth
     test.
5. **A fully hidden person.** This is the planning session's default, not Eli's call:
   - The avatar carries on from its last motion (last pose, hips extrapolated at damped velocity) for up to 1 s,
     then fades over 0.3 s.
   - Setting `HIDDEN_CARRY_S` (default 1.0; 0 = hide at once).
   - It applies only when the track is lost while overlapping another track inside the image. A track lost at the
     image edge (left the frame) is hidden at once.

**Not in this card:**
- Pose landing on the wrong body while overlapped is measured, not fixed. The grey crop is left out; it made things
  worse in T1.
- No speed work. Time per frame is logged.
- Live-server integration: the module is offline, like T1's harness. Wiring it into `mocap.live --lean` is the
  next step.

## Data

The same events as T1, so the numbers line up:
- BEDLAM: 405 events in 201 sequences;
- pasted AIST crossings: 30 events in 24 crossings;
- Harmony4D ballroom: 40 events; no masks, research only.

Eli's two-person clips are not filmed yet, so the bars measured on them can't be scored: leaving and returning, swapped
sides, similar clothes, contact.

## Bars (from the doc's "Measures and pass bars")

Scored on overlap frames separately where the doc says so.

| measure | bar | scored on |
|---|---|---|
| Leak, both people together, mask 2 frames old | visible area of both true masks < 1% of their area on ≥ 90% of frames, overlap frames included | pasted |
| Avatar shown for someone out of frame | 0 frames (out of frame: fewer than 6 of the person's true body joints in the image) | BEDLAM, pasted, ballroom |
| Back on the right person after a crossing | within 0.5 s (15 frames), for every event that broke | all three |
| Identity | no swap that outlasts the crossing (T1's identity failure = 0); right person on ≥ 99% of non-overlap frames where the person is in view | all three |
| Front-to-back order | right on ≥ 95% of overlap frames with a true gap ≥ 0.3 m; at most 1 change per crossing | all three |
| Pose while overlapped | 2D error ≤ 2× the same track's error alone (median over tracks, plus the share of tracks over 2×) | all three |
| Pose on the wrong body | ≤ 1% of frames where at least half the body is in view | all three |
| Fill error against the true background | ≤ 3 grey levels | pasted |

**One-person guard:** T2 must not do worse than a **fresh** one-person baseline made on this branch, without PR #22.
The doc's 0.913 / 0.894 / 3.3% used pose files made with PR #22's fix on.
- Baseline: today's one-person path (CropTracker + MediaPipe re-detect).
- T2: the multi-person path on the same clips.
- Compared on:
  - erase leak < 1% at lag 2 (30 clips; Eli's clip);
  - the avatar's distance from the person in body lengths (the four overlay clips; bar 3.3%).
- "No worse" means within 0.01 on the leak shares and within 0.3 points on the overlay distance.

## Deliverables

- T1 vs T2 table on the same events, with each bar marked pass or fail.
- The one-person guard.
- Time per frame (logged).
- A private page with before (today's tracker) and after (T2) videos showing two avatars.
- The PR, with the hidden-person setting labelled as the planning session's default, not Eli's.
