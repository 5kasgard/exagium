# Nightly Claude shift: measurement against the pre-registered rule

Measured 2026-12-17 23:20Z by a scheduled Claude task (exagium-agent). Rule and baseline:
`audit/notes/2026-12-11/shift-usage-audit.md` (commit cc752ff9d, written before the change ran).
Holds for: the "Forge: Claude shift" scheduled task, 7 fires 2026-12-11..17 17:20Z (03:20 Brisbane 12-12..12-18),
on branch `pilot/lgn-20261115` at dc3456e3.

## Decision

**A fails, B fails on M. Per the rule: (1) move the fire time away from 03:20 Brisbane; (2) the prompt is not
being followed on mechanical steps (listed below).** J per shift is exactly at the threshold (2.0), so B does
not fail on J and every-other-night is not triggered. No scheduled task was changed; the owner decides.

| Rule | Measured | Threshold | Result |
|---|---|---|---|
| A. Blank fires | 3 of 7 (fires 12-12, 12-13, 12-14 17:20Z) | <= 1 | **fail** |
| B. J per shift with output | 8 / 4 = 2.0 | >= 2.0 | pass (at the line) |
| B. M share | 18 / 41 = 44% | <= 20% | **fail** |
| C. repeat_faults (sum of SHIFT-METRICS) | 5 over 4 shifts | flag only | 2 faults fixed 2+ times |

## A. Blank fires

Evidence: `git log --all --author=exagium-agent` in each window [fire, fire+2h], plus PRs created in the window.

| Fire (UTC) | Handoff | exagium-agent commits | Result |
|---|---|---|---|
| 12-11 17:20 | HANDOFF-shift-2026-12-11-1720Z.md | 1 | output |
| 12-12 17:20 | none | 0 (74 worker commits only) | blank |
| 12-13 17:20 | none | 0 (95 worker commits only) | blank |
| 12-14 17:20 | none | 0 (84 worker commits only) | blank |
| 12-15 17:20 | HANDOFF-shift-2026-12-15-1720Z.md | 2 | output |
| 12-16 17:20 | HANDOFF-shift-2026-12-16-1720Z.md | 1 | output |
| 12-17 17:20 | HANDOFF-shift-2026-12-17-1720Z.md | 1 | output |

The only queue moves in the blank windows were by the Haiku tier (`tier-claude-haiku-5-5`), not the shift.
3/7 = 43% blank vs 13/30 = 43% in the baseline: no improvement. Cause not measured here (the scheduler's run log
is not readable from the repo). Hypothesis: the three consecutive blanks (Sat-Mon Brisbane) are the owner's
usage limit, as in the baseline; the owner's own sessions on 12-14/12-15 (PRs #522-#533) fit that.
Rule's action: propose a different time. Proposed: fire just after the owner's usage window resets; the owner
knows that time, the repo does not. Test it the same way for 7 nights.

## B. Classification (Haiku subagent, same four classes as the baseline)

| Shift | M | R | J | N |
|---|---|---|---|---|
| 12-11 | 3 | 5 | 1 | 0 |
| 12-15 | 4 | 1 | 3 | 0 |
| 12-16 | 5 | 3 | 2 | 0 |
| 12-17 | 6 | 5 | 2 | 1 |
| total | 18 (44%) | 14 (34%) | 8 (20%) | 1 |

Baseline: M 39%, R 28%, J 25%, N 8%; J about 2.7 per shift with output. J per shift fell (2.7 -> 2.0) and M rose.

J claims (PR): #491, #535, #536, #537, #566, #567, #608, #609. Spot-checked on GitHub: #491 (worker.yml +6,
merged 12-11 21:49Z), #566 (split.py + test, merged 12-16 17:28Z), #608 (drain.py + test, +46/-6, merged 12-17
17:33Z), #537 (shadow_sched.py + test, merged 12-15 17:39Z): all merged, all code with tests, as claimed.
Caveat: #566 did not hold (orphans 6 -> 15 the next night, fixed again by #608), so its durable value is doubtful;
counted without it, J = 7/4 = 1.75, which would fail.

Mechanical steps the shift repeated (the prompt says to read state from free scripts):
- health checks every night: unit green on main (3x), worker/propose/tier run freshness (3x), digest for
  404/410 models (3x): 9 of 18 M actions. These are already in the daily digest; a script can assert them.
- reopening items by hand: K201, Q94 (12-11), K202 (12-16, 12-17): 4.
- re-running or dispatching a workflow by hand: propose 48835658339, dash-snapshot 50113916787: 2.
- dry runs of drain / local previews: 3 (these are AGENTS.md-required checks of a J fix; even counted as J,
  M = 15/41 = 37%, still a fail).
Also: the shift lands held worker PRs (2-5 a night, 14 R actions, 34%), which the prompt leaves to the Haiku tier.

## C. Faults

SHIFT-METRICS repeat_faults: 1, 2, 1, 1 = 5. Fixed twice or more in the week:
- **Orphaned sub-items (split/drain deadlock)**: reopened by hand 12-11 and 12-15, fixed in code #566 (12-16),
  which did not hold, fixed again #608 (12-17; dry run closes 10 of 15). Watch whether #608 holds.
- **K202 (P3 anomaly_scale run)**: lost to #493 refusal (fixed #536, 12-15), ModuleNotFoundError under
  `python3 -I` (#567, 12-16), verdict labels rejected (#609, 12-17). Three different causes, one item.

## Q98 and P38

- Q98 (can a free model do the make-worker-sized step): status open, no result recorded; rule fixed
  (>= 4/10 with every accepted sub-item passing code_job). Not yet run.
- P38 (splitter): status open. Sub-items with `split_from` generated since PR #468 (2026-12-10 18:34Z): 145;
  done 127, open 6, escalated 6, waiting on the owner 4, parked 1, review 1. Of the 127 done, a keyword tally of
  each record (hypothesis-level, not a merge check) gives 51 that cite a PR or merge and 74 closed by drain or
  superseded. So most "done" sub-items were closed, not built; the accepted-and-merged count is about 51.
  Baseline: 0 startable worker items in the 10 days before #468.
