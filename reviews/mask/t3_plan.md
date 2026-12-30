# T3 plan: the two-person identity swaps left after T2

Eli, Dec 30: "Identity swaps. Let's tackle those". The steps below follow the planning session's design. Branch
`claude/two-person-t3` from PR #26's branch. Nothing merged; no video or dataset file committed; no installs,
downloads or retraining. Everything here is fixed before any T3 score is seen.

## 1. Fix the harness first

**The leak:** BoT-SORT state leaked between clips. One YOLO tracked every sequence with `persist=True` and no reset.
Checked: BEDLAM `seq_000001` frame 0 reused track id 2 from `seq_000000`.

**The fix:** the tracker is reset at the start of every sequence.
- Arms B, T2 and T2r are rerun on the same BEDLAM, pasted and ballroom events.
- The old numbers are kept as `*_carryover` and reported beside the new ones, whichever way they move.

## 2. Split every remaining failure by cause

The arms now save each track's BoT-SORT id and box every frame.
- **Who a track's box is on:** the person whose true body box has the highest IoU with it, if at least 0.2; else
  nobody.
- **Which failures are split:** every identity failure (T1's definition: 15 frames after the boxes separate, a
  track's 2D is on the other person, or both tracks are on one person). Also every broken event that isn't back
  within 0.5 s.
- **Each wrong track goes into one category, at the check frame:**
  1. **track switched:** its box is on another person under the same track id it had at the start of the event;
  2. **lost, not re-attached:** the track has no box;
  3. **re-attached to the wrong person:** its box is on another person under a different id (re-attach gave it a
     new track);
  4. **right box, wrong body posed:** its box is on its own person, but the student's 2D is on the other;
  5. **other:** for example, a box on nobody.
- **Tracker-caused** = 1 + 2 + 3. **Pose-caused** = 4.

**Decision, fixed now:**
- If tracker causes are at least 25% of the identity failures, over all three sources together, build the matcher
  (step 3).
- Otherwise stop after the split and report: a matcher can't fix the student posing the wrong body.

## 3. The matcher (only if step 2 says so)

On top of the BoT-SORT boxes, with nothing stored per person and no training, so it works on anyone:
- **Position and motion:** each avatar predicts where its person will be (constant velocity from its recent boxes).
- **Clothing colour:** learned during the session, as a hue/saturation histogram of the torso area (between the
  shoulders and hips of the avatar's own 2D).
  - Updated slowly while the person stands clear of everyone.
  - Frozen while they overlap someone.
- **Assignment:** solved jointly for all avatars every frame (Hungarian, SciPy). Cost = position distance + colour
  distance. That also covers people who come back after leaving.
- **Undoing swaps:** when two avatars separate after an overlap, the assignment is checked again against the frozen
  colours, so a swap made during the overlap is undone.

## Bars

| measure | bar |
|---|---|
| tracker-caused identity failures | 0 |
| tracker-caused breaks back on the right person | every one within 0.5 s |
| pose-caused failures | reported separately, no bar |
| one-person guard (T2's) | erase leak no worse than 0.934 / 0.889 (within 0.01); avatar within 0.3 points of T2 and ≤ 3.3% of body length |
| similar clothes | cases where colour can't tell the two apart are reported |
| time per frame | logged, not judged |
