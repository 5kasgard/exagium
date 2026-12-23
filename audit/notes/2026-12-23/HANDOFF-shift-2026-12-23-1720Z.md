SHIFT-METRICS faults_found=1 faults_fixed=1 repeat_faults=1 held_prs_landed=0 claude_items_moved=1 prs_opened=#737 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfz6xTHs7De2C1YWrNW) · when: 2026-12-23T17:34:38Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-23-claude-shift-1720Z

## Summary
- One fault, a REPEAT (12-11, 12-15, 12-18): worker lane 0 startable while the claude lane held 71. Measured as the 12-18 shift asked: of 269 idle splitter runs (worker.yml job logs 2026-12-21 10:09Z..12-23 17:05Z) 250 had no candidate at all; 11 parents were asked (6 'model: nothing worker-sized', 2 achieved claims) and 7 runs proposed sub-items. So check() is not the bottleneck; candidates() is. Replaying candidates() on the live queue: 27 recently tried (7-day retry), 8 busy, 35 excluded by splittable(); of those 35, 6 (P21 P34 P38 K127 Q54 P10) have a splittable top type at p 0.21-0.48 and failed only the >= 0.5 bar. Fixed in #737 (merged 90640844a): a splittable top type qualifies below 0.5; dry run candidates 0 -> 3 (P10, P21, K127). The other 29 have non-splittable top types (owner_action, sandbox_or_workflow, analysis, review...) and are Claude or owner work, not a splitter fault. Held PR #721 (K404 choose_coder): diff matches the spec, its 3 tests pass, unit green on da969dcd0, but worker/tier.py is a guard path: left as owner-only: guard-merge. Claude lane top P3 moved to waiting on the owner: its next step needs owner PR #709.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #737 | split: a splittable top work type is a candidate below p 0.5 (worker lane 0, repeat fault) | `90640844a` | `51395125175` |
| #721 | K404 choose_coder (free worker; owner-only: guard-merge, worker/tier.py) | `open` | `da969dcd0 green` |

## Next Priorities
- Rule for #737, fixed before merge: if none of P21 P34 P38 K127 Q54 P10 gains an accepted sub-item within 7 days of being asked, revert it (count from the idle-job 'split: proposed' lines and the queue's split_from).
- Fault (c) will recur by design while 27 items sit in the 7-day retry and 29 are typed as non-worker work: the claude lane is mostly Claude work. Next measure, if it recurs: how many of the 27 the model calls 'nothing worker-sized' a second time.
- Owner: #721 (K404, worker/tier.py) and #709 (gate.yml anomaly, unblocks P3) are guard-merges; #585/#734/#698/#696 order from the 12-23 chat handoff stands.
- P5e: the classifier types it already_done (0.94) but its next still lists 'wire adaptive staged_select into propose.yml (owner guard-merge) and a procedural confirmation fold'; P5f (#735) is the related confirm test.

## Spend
- $0 paid API calls (logs via GitHub API, tests local and in CI)

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-23, check-runs on main 3c2f289c0)
1. Worker lane 0 startable while the claude lane held 71, a REPEAT (12-11, 12-15, 12-18). Measured (worker.yml idle-job logs, 269 runs with a split step, 2026-12-21 10:09Z..12-23 17:05Z): 250 had no candidate; the cause is candidates(), not check(). Fixed for the 6 items a 0.5 bar excluded although their top type is splittable (#737, unit 51395125175, merged 90640844a; dry run candidates 0 -> 3). Revert rule in Next Priorities.
- Checked, not a fault: unit green on main 3c2f289c0 (tests.yml 10:49Z); worker.yml 0.3 h and propose.yml 1.9 h since success; orphans 0; no 404/410 in the 12-23 digest.
