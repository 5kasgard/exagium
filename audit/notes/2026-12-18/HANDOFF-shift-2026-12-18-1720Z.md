SHIFT-METRICS faults_found=2 faults_fixed=1 repeat_faults=1 held_prs_landed=3 claude_items_moved=1 prs_opened=#630,#631 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5, author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg2nn9ahCRqMnzUCZSM) · when: 2026-12-18T18:10:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-18-claude-shift-1720Z

## Summary
- One fault, a repeat: orphans 5, four of them one chain from P40's split (K264 failed; K266->K264, K262->K266, K263->K262+K264) that #608's pair rule kept because K263's blocker K262 is live. drain.plan now closes the whole unstarted chain (#630; dry run: K264, K266, K262, K263). Landed 3 held free-worker PRs (#587 K280, #628 K357, #603 K341 after merging main in); sent 2 back with exact notes (#574 K288: matches 'lease expired' but real runs say 'lease_expired'; #589 K322: NVIDIA lists stepfun-ai/step-5-preview, not step-5). Claude lane: acted on K202's H1 verdict for P3 (tasks/anomaly.py scale 2, card digests rebuilt, #631) and filed K364 to rerun anomaly_baseline on free compute.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #587 | K280 batch p_yes through the walker (free worker) | `30c3dcea6` | `153922099859` |
| #628 | K357 OpenAlex OA PDF URL picker (free worker) | `ec6faecdb` | `154896907639` |
| #603 | K341 canary 3 line_for (free worker; merged main in) | `1a732bd94` | `155322150736` |
| #630 | drain: a chain of orphan siblings closes with its failed blocker | `10ee33a87` | `155323034650` |
| #631 | anomaly: spike and shift sizes x2 (K202 H1) | `4af752535` | `155327183595` |

## Next Priorities
- Next drain run should close K264, K266, K262, K263 (orphans 5 -> 3); the 3 left are K261/K265 waiting on the top-level K260 (no parent, so no rule closes it; 20 failed splits; owner PR #627 changes the split contract for it) and S1-07 (chat ruling on S1-04)
- Read K364's anomaly_baseline verdict: holds -> worker code item to add anomaly to tasks/build.py's default --only list with a runner job (P3)
- Redone items K288 and K322 come back as new PRs; check the notes were followed
- PR #627 (split contract, owner) and #620 (forge-mail, owner) are the owner's own and were not touched

## Spend
- $0 paid API calls
## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-17, local unit run)
1. Orphans 5, a REPEAT (12-11, 12-15, 12-16, 12-17). #608 held for pairs (15 -> 5 as predicted) but not for chains: P40's split has K266 -> K264 (failed), K262 -> K266, K263 -> K262 + K264, so K264's waiter K263 had a live blocker and the pair rule kept all four for 2 days. Fix #630: drain.plan closes the closure of unstarted same-split waiters blocked only by the failed item, each other, or parked/done items. Regression test fails without the fix, passes with it; dry run on the live queue closes exactly K264, K266, K262, K263. K262 carried a Claude-written decision rule; it stays on its closed record for P40's next split.
2. Worker lane 0 startable while the claude lane held 71 (backlog.lanes at shift start). NOT fixed at cause this shift: the 71 are items the splitter marked "not worker-sized" or with no job spec (backlog.py lists 20 with files named but no spec). After this shift's moves the worker lane is 3 (K288, K322 redo; K364 experiment), which is not a fix. Next shift: measure why the splitter's check() rejects these (reason counts from idle-job logs) before changing anything.
- Orphan chain closed: K264, K266, K262, K263 are done by drain run 50350840159 at 17:35Z; orphans now 3 (K261, K265 on K260; S1-07).
- Checked, not a fault: unit suites green on main 4e934524e (run locally in CI's groupings; tests.yml did not fire on that push); worker.yml 0.4 h and propose.yml 0.7 h since last success at 17:21Z; no 404/410 in the digest.
- Caught in review, not on main: PR #589 would have put a model id NVIDIA does not list into router/slots.py (fault class e); sent back with the listed id.

## Held PRs (oldest first, 5 reviewed)
- #574 K288: redo (lease_expired spelling). #587 K280: merged. #589 K322: redo (step-5-preview). #603 K341: merged after merging main in. #628 K357: merged.
- Not touched: #627 and #620 are the owner's own PRs.

## Shift notes
- Shift error, recorded: a closeout helper wrote queue.json with a datetime and the dump failed half-way; restored with git checkout before any commit (nothing pushed).
- Spine is "degraded" (openrouter_paid; fail 162/256 in 7 d per shift_brief): not a listed fault; the 7-day code-item failure rate is the context for K260's 20 failed splits.
