SHIFT-METRICS faults_found=2 faults_fixed=2 repeat_faults=1 held_prs_landed=2 claude_items_moved=0 prs_opened=#566,#567 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfziWs3wm6TbfrnvP8X) · when: 2026-12-16T17:32:52Z · kind: generated (worker/closeout.py) -->
# Handoff: shift 2026-12-16 1720Z

## Summary
- Faults: 6 orphans (repeat of 12-11/12-15: those shifts reopened parents by hand, did not hold) caused by a split/drain deadlock, fixed at the cause in #566; K202 (P3's anomaly_scale run) lost twice on a ModuleNotFoundError under python3 -I, fixed in run_one (#567) and K202 reopened; propose.yml idle 16 h is the plan's SWITCH stop (run 49690490933: '5831 proposals; first-20 verdict SWITCH: not chaining'), not a crash. Landed held free-worker PRs #538 (K250) and #539 (K253) after reading diffs and running tests.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #538 | K250 aim.beat_count (free worker) | `c87ea653a` | `49858915448` |
| #539 | K253 shadow watchdog_stale (free worker) | `3f5ac5496` | `49858932454` |
| #566 | split: orphaned sub-item no longer holds its parent busy | `0fdfa8eb4` | `49859456442` |
| #567 | run_one: sibling imports work under python3 -I (K202) | `a9c55a5b2` | `-` |

## Next Priorities
- Read K202's anomaly_scale verdict (dispatch restarts it now) and act on its fixed rule for P3
- Watch the splitter re-plan Q86 and K260 (dry run after #566: candidates [] -> [K260, Q86]); orphans K259 (Q86) and K263/K266 (P40, behind live K262) still need settling once the re-plan lands: drain.py has no orphan rule
- propose.yml is stopped by S1-01 SWITCH and waits on K260 (proposer_stall); K260's re-split is the path, not a restart
- S1-04/S1-07 wait on S1-08 (chat ruling 12-16); S1-08's K275 escalated with test failures; router/slots.py runs in keyed jobs (owner lane), and reordering the coder chain to untested models is a design choice needing its A/B (S1-07) first

## Spend
- $0 paid API calls
## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-16)
1. Orphans 6 (S1-07, K259, K261, K263, K265, K266). REPEAT of 12-11 and 12-15 (both reopened a parent by hand). Cause: split.candidates holds a parent busy while any sub-item is live, and an orphan (blocked by a parked item) is live forever; drain.py keeps that parked blocker because a live item depends on it. Q86 (K259 -> K258) and K260 (its own sub-item K265) could never re-plan. Fix #566: an orphaned sub-item counts as parked for the busy test. Rule written first: candidates must gain Q86 and K260 and not P40 (live K262); dry run [] -> [K260, Q86]. Orphans clear only after the re-plans land; S1-07 waits on S1-04, which a chat ruled reopen-after-S1-08.
2. K202 (P3's anomaly_scale run) lost twice, escalated: experiments/anomaly_scale.py imports anomaly_baseline; under python3 -I run_one.load crashed (runs 49606108924, 49696355306). Fix #567 in run_one (all sibling imports), regression test red without / green with. K202 reopened.
- Checked, not a fault: unit green on main (49858915448, 49858932454); worker.yml 0.4 h, tier.yml 0.2 h since success. propose.yml 16.2 h idle = the plan's SWITCH stop (run 49690490933), waiting on K260. Digest 2026-12-16 shows no 404/410 model.

## Held PRs
- #538 K250, #539 K253 (keyed-merge holds; neither path is a guard path): diffs match specs, worker/test_worker.py OK on each head locally, unit green; merged. Review-lane PRs #557-#565 are the Haiku tier's (not yet held); #565 has a red unit.
