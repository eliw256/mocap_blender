# T1 plan: what breaks with two people (measure only)

Card T1 of the [two-person overlay test plan](https://claude.ai/artifact/XNJRgJtSxZYMwx2Cra6Ruf). Eli said "Yes,
send both" on Dec 28: the card, plus one download (Harmony4D `test/08_ballroom2.zip`).
- Branch `claude/two-person-t1`: PR #24's branch with PR #19's branch merged in. PR #22 stays out (on hold).
- It fixes nothing. Nothing is merged, and no video or dataset file is committed.
- Every threshold below is fixed before any score is seen.

## Data

1. **BEDLAM, held-out scene** `20221022_3_250_batch01handhair_static_bigOffice`.
   - Static camera, 1280×720, three people per sequence, true 2D/3D keypoints, depth and identity. No instance
     masks.
   - **Overlap frame:** two people's body boxes (from their in-image ground-truth body joints, at least 6 of 33)
     intersect by at least 10% of the smaller box.
   - **Overlap event:** a run of at least 5 consecutive overlap frames for one pair.
   - **Count, before any scoring:** 201 of 250 sequences have one; 272 pairs, 19,310 overlap pair-frames. All
     are used.
2. **Pasted AIST crossings:** 12 pairs × 2 orders = 24 crossings, from the 30-clip set's AIST front cameras.
   - Dancer B is cut out with its YOLO × RVM mask and moved across clip A over 4 s, centre to centre.
   - B in front: scaled ×1.15 and pasted over A. B behind: scaled ×0.85 and pasted only where A's mask is empty.
   - Truth by construction: B's mask, the order, identity, and the background behind B where A is absent.
   - Pose truth: the student on each clean clip, moved like the paste.
3. **Harmony4D ballroom** (real couples in close contact), after BEDLAM, reported on its own.
   - Licence unclear (Hugging Face says MIT; another card says unspecified): treated as research only.
   - If it has no instance masks, the mask measures are not scored on it.

## Pipelines run

- **A, as is:** two copies of today's tracker (`crop_track.CropTracker`), one per person.
  - Each is assigned by hand on the first frame (the true box), as the plan assumes.
  - Re-detection is today's: MediaPipe pose with `num_poses=1`, whoever it finds.
  - Then the student on each crop, the L0 head per track, and one `Placement` per track.
- **B:** Ultralytics BoT-SORT on YOLO11s person boxes, tracks assigned by hand on the first frame; the student on
  each track's box.
- **Truth swaps** (on A):
  - true identity: re-detection gets the right person's true box;
  - true pose: the student's output is replaced by the true 2D/3D, so the crop follows it;
  - true mask: pasted clips only.
- **Greyed-out crop** (on A): pixels of every other YOLO person instance in the crop are set to mid-grey before
  the student sees it.

## Measures, per overlap event (window: the event ± 15 frames)

Thresholds are fixed here.

- **Pose on the wrong body:**
  - A frame fails when a track's 2D is closer to the other person's true joints than to its own person's: mean
    pixel distance over the joints in the image of both.
  - Only counted while its own person has at least half the body joints in the image.
- **Pose quality while overlapped:** a track's median 2D error (px, over in-image true joints) on overlap frames ÷
  the same track's error on its non-overlap frames.
- **Identity:**
  - A track is on the person with the nearest true joints (mean distance), or on nobody if that is more than 25%
    of that person's box diagonal.
  - An event fails if, 15 frames after the boxes separate, a track is on the other person, or both tracks are on
    one person.
  - **Recovery:** frames until each track is back on its own person (bar 0.5 s, reported only).
- **Mask (pasted clips only):** a frame fails when more than 10% of a track's mask lies on the other person's true
  mask. BEDLAM has no masks, so mask is not scored there.
- **First-break clock:** per event, the first frame (from the event start) each of mask, pose and identity fails.
- **Depth order:**
  - On overlap frames whose true hip-depth gap is at least 0.3 m: the share where the two tracks' placement
    depths have the same order as the truth.
  - Order changes per event, counted only while the true gap is at least 0.3 m.
- **Erase (pasted):** for each person, the share of their true area left visible after erase v2, with only the
  tracked person masked vs. both masked; plus fill error against the true background on B's region where A is
  absent.
- **Time per part:** logged, not judged.

## What is reported

- Failure counts for mask, pose and identity, per source.
- The first-break clock.
- How many failures each truth swap removes. The part whose truth removes the most is the one to fix first.
- The greyed-out crop against A.
- Depth order.
- Erase, one person masked vs both.
- One private page with the worst crossings drawn as coloured skeletons and masks.
- No pass bar: a bad score is the point.
