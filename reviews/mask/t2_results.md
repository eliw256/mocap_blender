# T2 results: BoT-SORT identity + one shared mask

Plan and bars (fixed before scoring): `reviews/mask/t2_plan.md`. Branch `claude/two-person-t2`, from PR #25's branch;
PR #22 left out. Nothing merged. No video or dataset file committed. The before/after videos with two avatars are on
a private page.

## What changed

- **`mocap/multi.py`:**
  - BoT-SORT person tracks, with the Ultralytics auto-install off and SciPy matching.
  - One student crop, temporal history and placement per track.
  - One shared mask of everyone in view, plus held objects.
  - One camera tilt shared by all placements.
  - Far-to-near draw order.
  - A hidden-person carry.
- **Re-attach.** BoT-SORT forgets a track after 1 s; on Eli's clip he is gone 3.5 s and came back with a new id, so
  his avatar never returned. An avatar now takes a new track **only when it is unambiguous**: exactly one avatar
  waiting, and exactly one unclaimed person in view, not overlapping another avatar's person.
  - Two looser rules were tried and kept for the record. They broke the ballroom: with spectators in view and couples
    in contact, the avatar re-attached to the partner or a bystander.
  - "Re-attach to anyone": identity 2 → 3, wrong-body frames 16% → 26%.
  - "Not overlapping": identity 2 → 8, wrong-body frames 16% → 32%.
- **The hidden-person setting is the planning session's default, not Eli's call.** A fully hidden person's avatar
  carries on for up to 1 s, then fades (`HIDDEN_CARRY_S`, 0 = hide at once). It added no frames of an avatar shown for
  someone out of frame.
- **A variant with BoT-SORT's own re-identification** (T2r, detector features, no download) was run on all three
  sources and dropped. It didn't clearly help: BEDLAM 62 / 26 vs 59 / 25.

## T1 vs T2 on the same events

| | today's tracker (T1 A) | T1 A + true identity | **T2** | bar |
|---|---|---|---|---|
| **BEDLAM (405 events)** | | | | |
| pose on the wrong body / identity lost (events) | 381 / 381 | 72 / 11 | **60 / 26** | – / 0 |
| right person, non-overlap frames | 49% | 99.8% | **98.4%** | ≥ 99% |
| pose on the wrong body, share of frames | 53% | 2.0% | **4.2%** | ≤ 1% |
| broken events back within 0.5 s | 18 / 384 | 63 / 75 | **15 / 58** | all |
| depth order right (gap ≥ 0.3 m) | 33% | 96% | **98.2%** | ≥ 95% |
| events with ≤ 1 order change | 65% | 86% | **97%** | all |
| pose error overlapped ÷ alone (median; tracks > 2×) | 0.97 (15%) | 1.19 (15%) | **1.08 (9%)** | ≤ 2× |
| avatar shown with its person out of frame | 1250 frames | 1250 | **488** | 0 |
| **Pasted (30 events)** | | | | |
| pose on the wrong body / identity lost | 30 / 28 | 10 / 3 | **9 / 4** | – / 0 |
| right person, non-overlap frames | 64% | 98.4% | **94.1%** | ≥ 99% |
| pose on the wrong body, share of frames | 41% | 2.5% | **6.9%** | ≤ 1% |
| depth order right | 40% | 76% | **79%** | ≥ 95% |
| avatar shown out of frame | 0 | 0 | **0** | 0 |
| leak of both people, shared mask 2 frames old (< 1% visible) | – | – | **85% of frames; 70% of overlap frames** | ≥ 90% |
| fill error against the true background | – | – | **0.95 grey levels** (p90 1.96) | ≤ 3 |
| **Ballroom (40 events)** | | | | |
| pose on the wrong body / identity lost | 39 / 39 | 23 / 4 | **15 / 2** | – / 0 |
| right person, non-overlap frames | 56% | 98% | **98.5%** | ≥ 99% |
| pose on the wrong body, share of frames | 48% | 11% | **19%** | ≤ 1% |
| depth order right | 6% | 83% | **77%** | ≥ 95% |
| avatar shown out of frame | 0 | 0 | **0** | 0 |

**Bars passed:**
- depth order on BEDLAM: 98.2%, with 97% of events at ≤ 1 change;
- avatar shown out of frame on the pasted and ballroom sets;
- pose error overlapped ÷ alone at the median, on all three sources;
- fill error.

**Bars failed:**
- **Identity:** 26 / 4 / 2 events lost (bar 0).
- **Right person:** under 99% on every source; BEDLAM 98.4% is closest.
- **Recovery within 0.5 s.**
- **Pose on the wrong body:** 4–19% of frames, not addressed by this card as agreed.
- **Shared-mask leak with a 2-frame-old mask:** 85% (70% on overlap frames).
- **Depth order on the pasted and ballroom sets:** the pasted depth truth is constructed (even true pose only reaches
  82%), and the ballroom couples are small in a 4K fisheye downscaled to 1280.
- **Avatar shown out of frame on BEDLAM:** 488 frames. These are frames where the tracker still sees a sliver of
  someone with fewer than 6 of their joints in view.

**Not scored:** the bars that need Eli's two-person clips (leaving and returning, swapped sides, similar clothes,
contact), which aren't filmed yet.

**What T2 bought.** Against today's tracker, identity failures fall from 381 to 26 on BEDLAM, and both people are
erased.
- Against T1's true-identity arm, T2 is better on pose and order on BEDLAM, but loses more identity (26 vs 11) and
  is worse on the pasted crossings' right-person share (94% vs 98%).
- So BoT-SORT alone is not true identity. The remaining identity work is the matcher the doc proposed (position plus
  clothing colour), as a later card.

## One-person guard (fresh baseline, both without PR #22)

| | today's path | T2 | rule |
|---|---|---|---|
| erase leak < 1%, lag 2, 30 clips | 0.911 | **0.934** | no worse (within 0.01) |
| erase leak < 1%, lag 2, Eli's clip | 0.875 | **0.889** | no worse |
| avatar to person, % of body length (Eli / AIST / phone / dance) | 2.6 / 3.1 / 3.3 / 2.7 | **2.5 / 3.2 / 2.5 / 2.7** | within 0.3 points; ≤ 3.3% |
| Eli's clip, frames with an avatar | 597 / 758 | **659 / 758** | – |

**Passes.** The baseline is lower than the doc's 0.913 / 0.894, which used pose files made with PR #22's fix on.

## Time per frame (logged, not judged; offline, everything one after another)

| source | p50 | p95 |
|---|---|---|
| BEDLAM, ~3 people | 47 ms | 71 ms |
| pasted, 2 people | 60 ms | 62 ms |
| ballroom, 2 people | 31 ms | 40 ms |

Mostly YOLO + BoT-SORT plus one student pass per person. T1's single-pose tracker path was 25 ms. No speed work.

## Not done / not checked

- Live-server integration (`mocap.live --lean`): `mocap/multi.py` is offline, like the harness.
- The two avatars are drawn in painter's order by hip depth, not with a per-pixel depth test.
- The pasted crossings' "true" pose is the student on each clean clip, not ground truth.
- No install, download or retrain. Ultralytics auto-install was off throughout and `lap` stays uninstalled.
