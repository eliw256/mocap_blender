# T4 plan: BoT-SORT tracking, matcher only at separation and return

Eli, Dec 30: "Build T4: keep BoT-SORT's tracking, use the matcher only when people separate or come back, treat an
avatar that loses its box in an overlap as hidden, and tune on half of BEDLAM, test on the other half."

Branch `claude/two-person-t4` from PR #27's branch. Nothing merged; no video or dataset file committed; no installs,
downloads or retraining. The split, this plan and the bars are committed before anything runs.

## Split (`reviews/mask/t4_split.json`)

- **Unit:** BEDLAM's 201 overlap sequences, split by sequence, never by event (seed 20261230).
- **Tuning half:** 100 sequences, 233 events.
- **Test half:** 101 sequences, 172 events.
- **Tuning:** settings are chosen on the tuning half only. The test half is scored once, with settings frozen.
- **Not fully unseen:** T3's v1 and v2 were already looked at on all of BEDLAM, so the test half isn't fully unseen.
  The report says so.
- **Pasted and ballroom:** no tuning on them. They are reported beside T2 and T3 v2.

## How T4 decides who is who

1. **Frame to frame:** each avatar keeps BoT-SORT's track, as in T2.
2. **Hidden:** an avatar whose track disappears while it overlaps another avatar is hidden. It is never handed
   another person's box.
   - It uses the existing `HIDDEN_CARRY_S` default: carry on up to 1 s, then fade. That default is the planning
     session's, not Eli's.
   - If BoT-SORT brings the same track back, the avatar takes it.
   - Otherwise it comes back only through the separation or return check.
3. **Separation check:** when an overlap group comes apart, the matcher decides from K clear frames, not one.
   - The group's avatars are re-assigned to the group's boxes, plus any new unclaimed box near the group, by
     clothing colour summed over those frames.
   - A swap needs a margin.
   - If the avatars' own colours are too close to tell apart, BoT-SORT's assignment is kept. Those events are
     counted separately as "too close to call".
4. **Return check:** an avatar that is lost (gone longer than the carry, or never hidden) takes a new, unclaimed,
   non-bystander track only on a clear colour match over K frames of that track.
   - Bystander: a track unclaimed for over 1 s.
5. **Colour:** learned only from clear views (the person overlaps nobody). The first histogram waits for a clear
   view too.

**Tuned on the tuning half:** K (frames to decide over), the swap margin, the return colour threshold and the
"too close" threshold. Tuning is done cheaply by replaying cached BoT-SORT boxes and colours. The objective is
tracker identity failures: the avatar's box on the wrong person at T1's check frame.

## Bars

| measure | bar |
|---|---|
| BEDLAM test half: identity failures | fewer than reset-fixed T2 on the same half |
| BEDLAM test half: paired per event against T2 | events T4 fixes > events T4 newly breaks |
| pasted | identity failures ≤ 1 (T3 v2) |
| ballroom | identity failures ≤ 3 (T3 v2) |
| tracker-caused identity failures | reported against T3's target of 0 |
| one-person guard | erase no worse than T2's 0.934 / 0.889 (within 0.01); avatar within 0.3 points of T2 and ≤ 3.3% of body length |
| also reported | the failure split by cause, "too close to call" events, time per frame |

**If T4 doesn't beat T2 on the test half,** that is reported and the card stops. No tuning on the test half.
