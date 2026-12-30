# T3 results: the identity swaps left after T2

Plan, with the decision rule and bars fixed before scoring: `reviews/mask/t3_plan.md`. Branch `claude/two-person-t3`
from PR #26's branch. Nothing merged; no video or dataset file committed; no installs, downloads or retraining. The
before/after videos are on a private page.

## 1. Harness fix: BoT-SORT state leaked between clips

**Confirmed:** BEDLAM `seq_000001` frame 0 reused track id 2 from `seq_000000`. The tracker is now reset per
sequence, and arms B, T2 and T2r were rerun on the same events.

| T2 | BEDLAM before → after | pasted | ballroom |
|---|---|---|---|
| identity lost (events) | 26 → **19** | 4 → **3** | 2 → **3** |
| pose on the wrong body (events) | 60 → **52** | 9 → **8** | 15 → **14** |
| pose on the wrong body (frames) | 4.2% → **3.2%** | 6.9% → **4.9%** | 18.8% → **25.0%** |
| right person, non-overlap frames | 98.4% → **98.7%** | 94.1% → **96.4%** | 98.5% → **98.2%** |

B and T2r moved the same way. The ballroom moved the other way on wrong-body frames. Its 16 sequences are 4 takes ×
4 cameras of one room, so carried-over tracks from one camera had happened to help the next.

## 2. What the remaining failures are (T2, fixed harness)

Each wrong track at the identity check, by cause:

| cause | BEDLAM | pasted | ballroom |
|---|---|---|---|
| track switched to another person | 13 | 6 | 3 |
| lost, not re-attached | 14 | 0 | 1 |
| re-attached to the wrong person | 4 | 0 | 0 |
| right box, wrong body posed | 4 | 0 | 0 |
| other | 0 | 0 | 2 |
| **tracker-caused share** | **89%** | **100%** | **67%** |

Over all three sources, 41 of 47 failing tracks are tracker-caused: 87%, above the plan's 25% rule. So the matcher
was built.

## 3. The matcher (`mocap/multi.py` `Matcher`) and what it did

**How it works:**
- Avatars are assigned to BoT-SORT's boxes jointly every frame (Hungarian, SciPy).
- The cost combines predicted position, box size, torso clothing colour and a small bonus for keeping the BoT-SORT
  id.
- Colour is learned only while a person stands clear of everyone, and frozen while they overlap and for 0.5 s after.
- When an overlap ends, the avatars that were in it are re-checked by colour alone and swapped back if mixed up.
- Nothing is stored per person and nothing is trained.

**Two versions were scored, both kept:**
- **v1:** an avatar gone for a while leaned on colour and took whoever matched: BEDLAM's third person before their
  avatar started, or ballroom spectators.
- **v2:** adds two rules.
  - A track left unassigned for over 1 s is a bystander and is never taken.
  - An avatar gone over 0.5 s returns only on a clear colour match (distance < 0.3).
- I stopped adjusting after v2 rather than keep tuning against the test events.

| | T2 | T3 v1 | **T3 v2** | bar |
|---|---|---|---|---|
| **BEDLAM (405)** | | | | |
| identity lost (events) | **19** | 28 | 26 | tracker-caused = 0 |
| tracker-caused identity failures | 31 | 48 | 44 | 0 |
| pose on the wrong body (events) | **52** | 76 | 74 | – |
| broken events back within 0.5 s | 14 | 31 | 29 | all tracker-caused |
| right person, non-overlap frames | **98.7%** | 96.7% | 97.3% | – |
| depth order right | **98.5%** | 94.5% | 95.6% | – |
| **Pasted (30)** | | | | |
| identity lost | 3 | 1 | **1** | – |
| tracker-caused failures | 6 | 2 | **2** | 0 |
| broken, never back | 3 | 0 | **0** | – |
| right person, non-overlap frames | 96.4% | 99.7% | **99.7%** | – |
| pose on the wrong body (frames) | 4.9% | 2.4% | **2.4%** | – |
| **Ballroom (40)** | | | | |
| identity lost | 3 | 9 | **3** | – |
| tracker-caused failures | 4 | 11 | **4** | 0 |
| pose on the wrong body (frames) | 25.0% | 34.4% | **16.2%** | – |
| depth order right | 69.8% | 67.7% | **84.9%** | – |

**Verdict.** Neither T2 nor T3 meets the bar of zero tracker-caused failures.
- **Pasted crossings:** the matcher fixes most of them (6 → 2). Undoing a BoT-SORT switch at separation works.
- **Ballroom:** about even on identity and better on pose and depth order.
- **BEDLAM:** worse than T2 (19 → 26 identity, 52 → 74 wrong-body events).
- **The main BEDLAM cause is re-attached to the wrong person** (23 of 49 failing tracks). With three people, an
  avatar that loses its box during an overlap is given another person's box by the joint assignment, and nothing
  catches it until they part.

## Similar clothes

**BEDLAM:** in identity-failed events, the two people's torso colours, measured before the overlap, are a median
0.45 apart, against 0.75 in the events that held. 19% of failed events were near-identical (< 0.3), against 2% of
the rest. Colour can't separate those.

**Pasted pairs:** 0.27–0.63 apart. The two that failed before the re-check (0.48, 0.52) weren't the most similar.

## One-person guard (T2's)

| | baseline | T2 | **T3 v2** |
|---|---|---|---|
| erase leak < 1%, lag 2, 30 clips / Eli's clip | 0.911 / 0.875 | 0.934 / 0.889 | **0.934 / 0.889** |
| avatar to person (Eli / AIST / phone / dance) | 2.6 / 3.1 / 3.3 / 2.7% | 2.5 / 3.2 / 2.5 / 2.7% | **2.6 / 3.2 / 2.5 / 2.7%** |
| Eli's clip, frames with an avatar | 597 | 659 | **634** |

**Passes.** The stricter re-entry brings Eli back a little later than T2.

## Time per frame (logged, offline)

| source | T2 p50 | T3 p50 / p95 |
|---|---|---|
| BEDLAM | 46 ms | 48 / 71 ms |
| pasted | 37 ms | 60 / 63 ms |
| ballroom | 30 ms | 39 / 40 ms |

The colour histograms are computed on the CPU per box. Not optimised.

## What I'd do next (not done)

- Choose matcher settings on a held-out split instead of the test events: for example tune on half of the BEDLAM
  sequences, test on the other half.
- Give an avatar that loses its box during an overlap a "hidden" state instead of a fresh assignment.
- Keep T2's BoT-SORT continuity, and let the matcher act only at separation and re-entry. That's where it helped.
