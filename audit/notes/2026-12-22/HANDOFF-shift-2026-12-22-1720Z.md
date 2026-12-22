SHIFT-METRICS faults_found=2 faults_fixed=1 repeat_faults=1 held_prs_landed=2 claude_items_moved=1 prs_opened=#708,#709 result_runs=51123391888 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfzN3p7bFq8sxiRLTDi) · when: 2026-12-22T17:50:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-22-claude-shift-1720Z

## Summary
- Two faults. (1) REPEAT orphans K261/K265 (since 12-16): cause found, a deadlock between dispatch_experiments.moot() (any parked parent = closed, so K377 'run proposer_stall' was never started, startable since 12-19 05:42Z) and split.candidates (K260 busy while K377 open). Fixed in #708 (a parent parked for a smaller split is not moot; owner-parked stays moot); K377 parked as superseded (its script is K376's stub, rule() always invalid), so K260 is now the splitter's only candidate and is re-cut under #627's PLAN/run/rule contract. Orphans stay 3 until that re-cut lands. (2) propose.yml idle 33 h: not a crash, arms.py STOP at 2026-12-21T08:07Z (every arm 974+ proposals, no hit in its last 974; DECISION.json, run 50757158356); new arms need K260's evidence. Held PRs landed: #660 K384, #661 K369. Claude lane: P3, gate.yml anomaly option as owner PR #709 after a no-cost dev dispatch.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #660 | K384 anomaly in tasks/build.py default list (free worker) | `54e05a363` | `50518926436` |
| #661 | K369 canary-3 E2 key-token check incl. 400 (free worker redo) | `4f0b5afb7` | `50519388013` |
| #708 | dispatch: parent parked for a smaller split is not closed (K260/K377 deadlock) | `ccd4d4893` | `51122738957` |
| #709 | gate.yml: anomaly task option (owner-only: guard-merge) | `open` | `-` |

## Measured Runs
- `gate.yml anomaly dev (branch gate/anomaly-task)` (run `51123391888`): **runs** — label-linear 0.9290 ± 0.0057 vs majority 0.8950 ± 0.0069 on 2000 dev items; agrees with K364 (run 50355254700)

## Next Priorities
- Check the splitter re-cut K260 into a code item (run() on the proposals branch's scored records + the binomial rule in K260's spec, known-answer fixture) and a run item; if it says 'nothing worker-sized' again, write that code item by hand as the Claude tier (it is the evidence the stopped proposer needs)
- propose.yml stays stopped by arms.py STOP until K260's verdict names what to change (chance / validity collapse / exhaustion / harder front); chat PRs #694, #699, #700 also touch the proposer
- Owner PR #709 (gate.yml anomaly): after merge, P3's next is a pre-registered test-split plan for anomaly
- K217 (redo_arms) has sat escalated since 12-10 on an invalid run: the tier does not resolve escalated invalid experiments; check whether that is a pattern (backlog escalated lane)
- S1-07 orphan still waits on a chat ruling on S1-04

## Spend
- $0 paid API calls (gate dev run on GitHub runners, no keys)

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-22, check-runs on main)
1. Orphans 3 (K261, K265 on K260; S1-07 on S1-04), a REPEAT since 12-16. Cause for K261/K265: deadlock. K260 was parked for a smaller split on 12-16; its run item K377 (blocker K376 done 12-19 05:42Z) was skipped by dispatch_experiments.moot() because the parent was parked, and split.candidates held K260 busy behind open K377. Fixed at the cause in #708 (unit 51122738957; dry run of ready() on the live queue returned K377). K377 parked by the Claude tier as superseded (K376's stub rule always says invalid); split.candidates now returns [K260]. Counted fixed at cause; the orphan count falls only when K260's re-cut lands.
2. propose.yml no success for 33.2 h: arms.py verdict STOP at 2026-12-21T08:07Z (DECISION.json on proposals, run 50757158356: every arm 974+ proposals, 0 hits in its last 974). A designed stop, not a crash; restart would repeat it. Not fixed: needs new arms, informed by K260.
- Checked, not a fault: unit green on main ccd4d4893 (tests.yml 51123492708); worker.yml 0.2 h, tier.yml 0.6 h since success; worker lane 1 item (K377, now parked); no 404/410 in the 12-22 digest.
