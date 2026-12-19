SHIFT-METRICS faults_found=1 faults_fixed=0 repeat_faults=1 held_prs_landed=3 claude_items_moved=1 prs_opened=0 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg22wR5iYR7c4tM3Bux) · when: 2026-12-19T17:31:26Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-19-claude-shift-1720Z

## Summary
- One fault (orphans 4, a repeat): K382 was orphaned because the Haiku tier rejected K381's PR #659 on a misread of the atom ids; the independent known-answer fixture (#655, 8 cases) passes 8/8 on it, so #659 was reopened and merged and K382 now waits only on K385, the step-b fixture the Claude tier writes first. K261/K265 (K260, owner PR #627) and S1-07 (chat ruling) remain. Held PRs: landed #633 K322, #648 K378, #659 K381; sent back #635 K369 (E2 check dropped the value 400) and parked K375 (#643 changed worker/shadow_sched.py; F076 is record.py's monitor). Claude lane: P3 — K364 anomaly_baseline held (run 50355254700), filed K384 (anomaly in tasks/build.py's default list, worker-sized).

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #633 | K322 code_reviewer chain leads (free worker) | `efe607309` | `50358136722` |
| #648 | K378 citation follow_ids (free worker) | `5e581d8ee` | `50450198077` |
| #659 | K381 cp_predict/cp_bytes (free worker; tier reject overturned by the fixture) | `68d658bbc` | `50517193935` |

## Next Priorities
- K385: write the train_cp known-answer fixture (Claude tier, before any learner) so K382 can start
- After K384 lands: gate.yml task option for anomaly as an owner guard PR, with a no-cost dev-split dispatch first (P3)
- Redone K369 returns as a new PR: check the 400 token test is present
- Tier quality: one Haiku reject this shift (K381) was wrong on a fixture-backed item; if another fixture-backed item is rejected while its fixture passes, propose that tier.py run the item's named fixture before a model verdict
- Orphans K261/K265 wait on owner PR #627; S1-07 on a chat ruling

## Spend
- $0 paid API calls

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-18, check-runs on main 487f21d3b)
1. Orphans 4, a REPEAT. New one: K382 (Q54 step b) behind K381, parked by the Haiku tier's reject of PR #659. Cause: the reviewing model read rule [[0],1] as "class 1" when atom 1 is class 0 (nb=1); the independent fixture transfer/test_cp_fixture.py passes 8/8 on main+PR. Fixed for this item (#659 merged, K381 done, K382 now waits on K385 = the step-b fixture). Orphans 4 -> 3; the 3 left (K261, K265 on K260; S1-07) are the same as 12-18 and wait on the owner's #627 and a chat ruling, so counted not fixed.
- Checked, not a fault: unit green on main 487f21d3b (tests.yml 10:28Z); worker.yml and propose.yml last success 0.0 h (17:19Z); worker lane 1 startable (K377) at start, 3 after; no 404/410 in the 12-18 digest.
- Tier note (data, not a fix): 1 of 5 held PRs this shift was a wrong reject on a fixture-backed item; 2 of 5 were correctly not mergeable (K369 weakened the E2 rule; K375's spec named the wrong file, a splitter error on Q63).
