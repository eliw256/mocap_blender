# T4 results: BoT-SORT tracking, matcher only at separation and return

Plan, split and bars were committed before any run: `reviews/mask/t4_plan.md`, `reviews/mask/t4_split.json`. Branch
`claude/two-person-t4` from PR #27's branch. Nothing merged; no installs, downloads or retraining.

**Verdict: T4 does not beat T2 on the BEDLAM test half, so per the plan the card stops here.**

## Tuning (tuning half only, 100 sequences / 233 events)

- **Method:** cached BoT-SORT boxes, ids and torso colours were replayed through T2's logic and through
  `Gatekeeper` over a 32–54-point grid.
- **Objective:** avatar boxes on the wrong person at T1's check frame.
- **Result:** T2 had 15; every T4 setting had 7 or 8.
- **Chosen and frozen:** K 10, margin 0.05, return colour < 0.25, too-close 0.1, learn colour after 15 clear frames
  (`reviews/mask/t4_tune_result.json`).

**Finding: the separation check almost never changes anything in BEDLAM** (0 swaps, 0 too-close calls in every
setting). The clips are 4–8 s and people overlap early, so an avatar seldom has a colour model by the time its group
separates. The tuning-half gain came from the hidden state (avatars not handed another person's box) and from the
return check.
- **Most remaining tuning failures:** overlaps already under way on the first frame, where the hand assignment puts
  one avatar on the other person's box. Nothing later corrects it, because no colour is known yet.

## Test half (101 sequences / 172 events), scored once with settings frozen

The test half is not fully unseen: T3's v1 and v2 were already looked at on all of BEDLAM.

| | T2 (reset-fixed) | T3 v2 | **T4** | bar |
|---|---|---|---|---|
| identity lost (events) | 11 | 17 | **11** | fewer than T2 ✗ |
| paired against T2: events fixed / newly broken | – | – | **0 / 0** | fixed > broken ✗ |
| pose on the wrong body (events) | 32 | 42 | **32** | – |
| pose on the wrong body (frames) | 3.9% | 6.9% | **3.9%** | – |
| right person, non-overlap frames | 99.2% | 97.8% | **99.2%** | – |
| depth order right | 97.1% | 92.5% | **97.4%** | – |
| avatar shown with its person out of frame | 212 | 232 | **167** | – |

**On the identity measure, T4 is identical to T2 on every test event.** The measure reads the student's 2D pose at
the check frame, and the box-level gain seen in tuning didn't reach it.

**Failure split (test half):**

| | switched | lost | re-attached wrong | wrong body posed | tracker-caused |
|---|---|---|---|---|---|
| T2 | 6 | 7 | 2 | 4 | 79% |
| T4 | 6 | 8 | 1 | 4 | 79% |

T3's target of zero tracker-caused failures is not met.

## Pasted and ballroom (no tuning on them)

| identity lost | T2 | T3 v2 | **T4** | bar (≤ T3 v2) |
|---|---|---|---|---|
| pasted (30) | 3 | 1 | **1** | ✓ |
| ballroom (40) | 3 | 3 | **3** | ✓ |

- **Pasted:** right person 98.7% (T2 96.4%).
- **Ballroom:** pose on the wrong body 17% of frames (T2 25%), depth order 81% (T2 70%).
- **Tracker-caused share:** 100% on both.

## One-person guard: fails on Eli's clip

| | T2 | **T4** |
|---|---|---|
| erase leak < 1%, lag 2 (30 clips / Eli's clip) | 0.934 / 0.889 | **0.934 / 0.889** |
| avatar to person (Eli / AIST / phone / dance) | 2.5 / 3.2 / 2.5 / 2.7% | **2.3 / 3.2 / 2.5 / 2.7%** |
| Eli's clip, frames with an avatar | 659 | **365** |

T4 never takes Eli back after he leaves the frame. The return check needs a colour match under 0.25, and his clothes
look different when he comes back close to the lens. T2's unambiguous re-attach (one avatar waiting, one person in
view) caught that case. That rule was replaced in T4, which is a regression.

## Time per frame (logged)

| source | p50 | p95 |
|---|---|---|
| BEDLAM | 48 ms | 71 ms |
| pasted | 39 ms | 40 ms |
| ballroom | 30 ms | 40 ms |

## What this says

**Identity left after T2 on BEDLAM isn't something a colour matcher at separation can reach:**
- the clips are too short to learn colour before the first separation;
- the hardest cases start overlapped, with the hand assignment already wrong.

**The hidden state is worth keeping:** fewer avatars shown out of frame, and better ballroom pose and order. But T2's
unambiguous re-attach should come back alongside it, for one-person returns.

Videos were not rendered: on the BEDLAM test half T4 changes no identity outcome against T2.
