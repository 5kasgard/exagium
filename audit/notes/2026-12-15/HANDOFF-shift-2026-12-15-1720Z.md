SHIFT-METRICS faults_found=3 faults_fixed=2 repeat_faults=2 held_prs_landed=3 claude_items_moved=0 prs_opened=#535,#536,#537 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfxkyQNnEC87wZtrJvr) · when: 2026-12-15T17:39:50Z · kind: generated (worker/closeout.py) -->
# Handoff: shift 2026-12-15 1720Z

## Summary
- Faults: worker lane 0 startable (claude lane 70) and orphans K202 (K201 parked) and S1-07 (S1-04 parked). K202/worker-lane is a REPEAT of 12-11: K201 reopened by hand, then the Haiku tier refused worker PR #493 for a 'truncated' rule, because the shift note had been prepended to next and the rule went past the reviewer's 1500-char window. Cause fix #536 (closeout notes go after the spec). Finished #493 as #535 (rule test added, numpy lazy; local preview control True, H1 s=2; the K202 run is the record). Landed held PRs #517 (K239) and #537 (K226, replaces #498: its new test file ran in no workflow). S1-07 is not fixed (S1-04 parked, R153 escalated).

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #517 | K239 aim_rule grow/prune (free worker) | `5389dd7c2` | `49601698589` |
| #535 | K201 anomaly_scale (free worker #493, finished) | `4960316c5` | `49603690274` |
| #536 | closeout: notes after the spec (cause of the #493 refusal) | `7663a5b1d` | `49604386905` |
| #537 | K226 shadow lateness (free worker #498, finished) | `0203a966a` | `-` |

## Next Priorities
- Read K202's anomaly_scale verdict (dispatch_experiments starts it now that K201 is done) and act on its fixed rule (H1 -> rescale tasks/anomaly.py by s)
- S1-07 orphan: S1-04 parked after a failed split, R153 escalated; needs a smaller split of S1-04 (queue_ops.event in tier.py is a guard path, so the owner merges)
- Worker lane: 70 claude items have no worker-sized children; refilling it by hand each shift does not hold

## Spend
- $0 paid API calls

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-15)
1. Orphan K202: its parent K201 was parked. REPEAT of 12-11. The 12-11 shift reopened K201 by hand. The free worker then reached PR #493, but the Haiku tier refused it because the item's rule looked "truncated at 'H2 if n'". Cause: closeout.py put shift notes at the start of `next`, and the reviewer reads only `next[:1500]` (worker/tier.py:380). Fixes: #536 (notes now go after the spec) and #535 (#493 finished). After the moves: K201 is done, K202 is open, and dispatch_experiments starts it. Fixed.
2. Worker lane had 0 startable items while the claude lane held 70. REPEAT of 12-11. Same cause as fault 1. backlog.py after the moves: worker 1 (K202), splitter 2. Fixed for now, but refilling the lane one item at a time does not hold; see Next Priorities.
3. Orphan S1-07: its parent S1-04 was parked after a failed split, and its research child R153 is escalated ("no accepted edit"). Not fixed this shift.
- No fault: unit is green on main (runs 49601698589, 49603690274). worker.yml succeeded at 17:07Z, propose.yml at 16:49Z, tier.yml at 15:05Z (all within 6 h at 17:21Z). The 12-15 digest shows no 404 or 410 models.
- Local preview of K201 (numpy 2.5.3, not the record): control True; s=1 gap 0.010 (matches K199); s>=2 holds at (0, 64), gap 0.064, ci_low 0.053; rule -> H1, s=2.
