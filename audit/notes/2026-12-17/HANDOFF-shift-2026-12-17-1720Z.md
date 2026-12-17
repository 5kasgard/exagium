SHIFT-METRICS faults_found=1 faults_fixed=1 repeat_faults=1 held_prs_landed=5 claude_items_moved=1 prs_opened=#608,#609 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfyiLvPZcXnDUmduMWq) · when: 2026-12-17T18:05:00Z · kind: generated (worker/closeout.py) -->
# Handoff: shift 2026-12-17 1720Z

## Summary
- One fault, a repeat: orphans 6 -> 15. #566 (12-16) did not hold because drain.py keeps a failed sub-item that an unstarted sibling waits on, so each re-split cut a new orphan pair. Fixed in drain (#608); dry run closes 10 of the 15. Landed 5 held free-worker PRs (#562, #564, #568, #569, #571; three needed a merge of main for appended-test conflicts). K202's anomaly_scale run had computed H1 s=2 but was recorded invalid on a label mismatch; labels fixed (#609) and K202 reopened.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #562 | K287 review.py prompt-path checks (free worker) | `bdb41c721` | `153460302089` |
| #564 | K300 proposer_board counts (free worker) | `17f4838c4` | `153520373521` |
| #568 | K316 shadow met_share (free worker; merged main in) | `bb0e959a0` | `154520954323` |
| #569 | K317 shadow adoption_verdict (free worker; merged main in) | `360bd896e` | `154524355798` |
| #571 | K318 shadow slots_to_record (free worker; merged main in) | `d1a3ba8e2` | `154528276013` |
| #608 | drain: an orphan sibling closes with its failed blocker | `f5ee7ed21` | `154519448893` |
| #609 | anomaly_scale: verdicts run_one accepts (K202) | `6ff983b79` | `154531533140` |

## Next Priorities
- Check the next idle worker run's drain output: expect about 20 closes and orphans 15 -> 5 (K261/K265 wait on parentless K260, K263/K266 on K264 while K262 is live, S1-07 on a chat ruling)
- Read K202's re-run verdict (anomaly_scale, expected holds/H1 s=2 if the data repeat); if it holds, K202's H1 action (tasks/anomaly.py sizes x s, rebuild the card) should become a worker code item
- Held worker PRs still open, oldest first: #574 (K288), #587 (K280), #589 (K322 router/slots.py), #603 (K341); #604 (K342) awaits a tier verdict
- Timing note: this shift's fire time (Dec 18 03:20) is Brisbane time = 17:20Z Dec 17; read Actions timestamps as UTC before calling a stall

## Spend
- $0 paid API calls; one diagnostic dash-snapshot dispatch (run 50113916787, free) made while misreading the clock
## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-17)
1. Orphans 15, a REPEAT of 12-11, 12-15 and 12-16 (12-16 fixed split.candidates in #566). Why #566 did not hold: drain.plan keeps any parked item that a live item is blocked by. The tier parks a failed "write experiment X" sub-item, its unstarted "Run experiment X" sibling waits on it forever, and since #566 the parent is re-split anyway, so every re-split adds another orphan pair (K260 alone: K261, K265, K309, K334). Fix #608: when every live waiter is an unstarted sibling from the same split whose blockers are all parked or done, drain closes both. A waiter that has started, comes from another split, or is also blocked by a live item keeps the blocker. Regression test fails without the fix and passes with it; worker suite 355 passed. Dry run on queue @ cf2405fa1: 20 closes, 10 of the 15 orphans.
- Checked, not a fault: worker.yml 0.4 h and propose.yml 0.5 h since their last success at 17:20Z; tests.yml green (17:02Z); no 404/410 model in the digest.
- Shift error, recorded: the fire time (Dec 18 03:20) is Brisbane time. I first read it as UTC, saw "10 h with no runs", and dispatched dash-snapshot once by hand (run 50113916787, free) before the run's timestamp showed the real time, 17:27Z. Nothing else was affected.

## Held PRs
- Landed (reviewed against each item's spec, unit green, no guard path): #562 K287, #564 K300, #568 K316, #569 K317, #571 K318. #568, #569 and #571 needed main merged in (appended test classes clashed); the merged suite passed locally each time, and the unit runs are in the table above.
- Left, oldest first: #574 K288, #587 K280, #589 K322, #603 K341; #604 K342 is waiting for a tier verdict.

## Claude-lane item
- K202 (P3): run 49861436509 computed H1 at s=2, but run_one recorded it as invalid because the rule's labels were outside holds/fails/invalid and it gave no `why`. #609 fixes the labels only (the logic is unchanged since K201) and adds a test that checks every verdict against run_one. K202 is reopened, so dispatch re-runs it on free compute.
