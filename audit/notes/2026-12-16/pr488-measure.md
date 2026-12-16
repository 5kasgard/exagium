# PR #488 measured (review repair round + 80-line cap), 2026-12-16

Scheduled read-only measurement, Claude (routine trig_016b1UP2egBJ8LGdqYEJfouT). No code or queue changed.
Scope: worker.yml code drafts on this repository only, from the merge (2026-12-11T11:46:04Z, merge commit 211ad96e)
to 2026-12-16T09:47Z (about 4.9 days).

## Sources
- 120 `draft` artifacts created since the merge (`gh api repos/5kasgard/exagium/actions/artifacts?name=draft`); 105 hold a
  `draft.json` (code drafts); the other 15 are search/read runs. The 105 runs: 103 success, 1 cancelled, 1 running.
- `audit/2026-11-17/queue.json` on this branch, read at 09:47Z. The post-merge worker claims on code items in the queue
  (105) match the 105 artifacts.
- Only later change to `worker/code_job.py`: #544 (2026-12-16 06:26Z), which changes the second-draft chain only.

## Draft artifacts (105 code draft runs, 39 items)
| measure | value | baseline |
|---|---|---|
| runs with a `review_repair` entry | 20 | - |
| repair turned reject into approve (`review_repair[0].verdict == "approve"`) | **4 of 20 (20%)** | rule: hold at 25% or more, drop under 10% |
| repair drafts that reached a second review | 9 of 20 (2 unparsed; 9 failed the script check, 3 of those on the line cap) | - |
| approve rate among repairs re-reviewed | 4 of 9 | - |
| runs ending in a reviewer rejection | 18 of 105 (17%); 18 of the 55 runs with no approved draft (33%) | 127 of 307 failed runs (41%) |
| runs ending at the script check (no review call) | 37 of 105; the line cap flagged 27 runs | - |
| drafts over 80 changed lines that reached a review | **0** (largest reviewed: 80) | expected 0 |

What the 4 turns became: K222 landed (PR #489); K224 (PR #506) and K245 (PR #521) were refused by the tier; S1-08 is parked.

## Queue (code items, by filing time)
Note: "done" includes items the drain script closed by rule (failed sub-items, generator-gate rejections), which did
not land. They are counted as unlanded here, so these figures are not the same split as the 127 parked / 84 done baseline.

| cohort | items | landed | closed unlanded | parked | still open/other |
|---|---|---|---|---|---|
| filed before the merge | 212 | 68 | 112 | 32 | 0 |
| filed after the merge | 48 | 3 | 34 (7 generator-gate rejections) | 3 | 8 |

Median worker runs per finished (landed) item: 1 in both cohorts. The post-merge cohort is at most 5 days old, so its
landed count is not final.

Cost per landed item in equal windows (worker code runs over code items landed with a merge record in the window):
- 2026-12-06 13:45Z to merge: 70 runs, 4 landed, 17.5 runs per landed item.
- merge to 2026-12-16 09:47Z: 105 runs, 9 landed, 11.7 runs per landed item. 4 of those 9 PRs (#473, #474, #479,
  #480) were drafted before the merge; counting only the 5 PRs numbered after #488, it is 21 runs per landed item.
So whether cost per finished item rose depends on attribution; the data does not settle it (hypothesis either way).

## Decision rule (fixed in the PR body)
- Holds if at least 25% of repair rounds turn: 20% (4 of 20). Not met.
- Dropped if under 10% turn: not met. Dropped if cost per finished item rises: not settled (11.7 vs 17.5 by landing time;
  21 vs 17.5 if pre-merge drafts are excluded).
- 20 rounds is above the 10-round floor, so the data is not too thin, but it falls in the band the rule does not decide.

**Verdict: undecided (20%, between the 10% drop and 25% hold thresholds).** The 80-line cap works as intended (0 over-cap
reviews) and moved failures from the reviewer to the script.

## Next step (proposal, not done here)
Fix a decision for the middle band before more data comes in: for example, re-measure at 40 repair rounds with the same
thresholds and the cost measured per PR drafted after the merge. The main loss is that 11 of 20 repair drafts never
reached a review (9 failed the script check); a repair that also gets the script's problems before the reviewer call is
a candidate follow-up item, to be filed through `worker/queue_ops.py` by a shift, not by this routine.

Scripts: run from the routine's scratchpad (draft artifacts parsed with `worker/code_job.py` `check_edits`,
`apply_edits`, `changed_lines`); not committed.
