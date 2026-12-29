# T1 results: what breaks with two people

Plan, with every threshold fixed before scoring: `reviews/mask/t1_plan.md`. This card measures only; nothing is
fixed, nothing merged, and no video or dataset file is committed. The worst crossings are on a private page.

## Sources

| source | what | events |
|---|---|---|
| BEDLAM, held-out static bigOffice | 201 of 250 sequences have two people overlapping (≥ 10% box, ≥ 5 frames) | 405 |
| pasted AIST crossings | 12 pairs × B in front / behind; masks, order and background true by construction | 30 (24 crossings) |
| Harmony4D ballroom (research only, licence unclear) | 4 sequences × cam01 / 06 / 11 / 16 (spaced around the room); couples in contact | 40 |

**Harmony4D details:**
- No instance masks, so mask is not scored there.
- Camera poses were solved by PnP from the dataset's own 3D/2D labels (3.8 px median at 4K), because the COLMAP
  poses are in a different frame from the 3D joints.
- The 4K frames are downscaled to 1280 px, so the couple is small in frame.

## Failures per overlap event (pose on the wrong body / identity lost)

| arm | BEDLAM (405) | pasted (30) | ballroom (40) |
|---|---|---|---|
| A, today's tracker (two copies, MediaPipe `num_poses=1` re-detect) | 381 / 381 | 30 / 28 | 39 / 39 |
| A + true identity at re-detect | **72 / 11** | **10 / 3** | **23 / 4** |
| A + true pose | 0 / 0 | 0 / 0 | 0 / 0 |
| A + grey crop | 381 / 377 | 30 / 29 | 39 / 39 |
| A + true identity + grey crop (extra arm) | 106 / 19 | 12 / 5 | 25 / 7 |
| B, BoT-SORT on YOLO boxes | 59 / 25 | 10 / 4 | 14 / 2 |

- **How today's tracker loses identity:** both tracks end on one person in 380 of 405 BEDLAM events. The re-detect
  every 30 frames hands every tracker whichever single person MediaPipe finds, so identity is lost before people
  even overlap. Alone, its median 2D error is 233 px; it's on someone else.
- **True pose removes all failures, partly by construction:** identity is measured from the 2D. It shows that a crop
  which follows the right body keeps identity.
- **Grey crop hurts.** The student never trained on greyed-out crops, as the plan warned.

**First-break clock.** In today's code pose and identity break on the same frame in 374 of 405 BEDLAM events (pose
first in 1, identity first in 9). The measure can't separate them, since identity is read from the 2D, so the truth
swaps decide.

**The truth swaps say: fix identity first.** True identity removes 370 of 381 identity failures and 309 of 381
wrong-body pose failures on BEDLAM, and the same pattern holds on the pasted and ballroom sets.

**What's left after that is pose on the wrong body while overlapped:**

| source | share of events | pose error overlapped ÷ alone |
|---|---|---|
| BEDLAM | 18% | 1.19 |
| pasted | 33% | 1.70 |
| ballroom, couples in contact | 58% | 1.05 |

BoT-SORT already reaches 59 / 25 on BEDLAM with no change to the student.

**Recovery:** with true identity, 63 of the 75 BEDLAM events that broke were back on the right person within 0.5 s;
9 never recovered.

## Front-to-back order (overlap frames with a true gap ≥ 0.3 m)

| arm | BEDLAM | pasted | ballroom |
|---|---|---|---|
| A | 33% | 40% | 6% |
| A + true identity | 96% (1.3 flips / event) | 76% | 83% (17 flips / event) |
| A + true pose | 100% | 82% | 100% |
| B | 98% | 78% | 79% |

The pasted depth truth is constructed (B at A's depth ÷ scale), so even true pose only reaches 82% there.

## Masks and erase (pasted, true masks)

| arm | crossings with a mask on the wrong person (> 10%) | share of mask frames |
|---|---|---|
| A | 24 / 24 | 41% |
| A + true identity | 22 / 24 | 6.6% |
| B | 21 / 24 | 8.3% |

**Erase v2 with true identity.** Share of frames where each person's visible area is under 1%:

| masked | person A | person B | fill error on B (grey levels) |
|---|---|---|---|
| only A | 0.88 | 0.31 | 4.97 |
| only B | 0.32 | 0.98 | 2.03 |
| **both** | **0.90** | **0.95** | **0.94** |

The unmasked person stays visible on most frames, as the toy test predicted. Erasing both with one shared mask
fixes it. With today's tracker, "both" barely differs from "one", because both tracks hold the same person's mask.

## What to fix first (for T2)

1. **Identity:** stop the shared single-pose re-detect handing every tracker the same person. Even off-the-shelf
   BoT-SORT already removes most failures.
2. **Erase everyone with one shared mask.**
3. **Pose on the wrong body while overlapped** is the residual: 18–58% of events. Greying out the other person
   makes it worse, so it needs something else, such as a crop and matching that knows where the other person is.
   That's T2's call.

## Not verified / caveats

- On the pasted clips, the "true" pose is the student on the clean clip, not ground truth.
- Ultralytics auto-installed `lap` the first time BoT-SORT ran. It was uninstalled, those results were discarded,
  and arm B was rerun with SciPy's matcher. Nothing else was installed; the only download was the approved
  ballroom zip (checksum verified).
- The true-pose mask scoring was still running when this report was written.
- Time per part was logged, not judged: `out/two_person/*/arms/*/_timing.json`.
