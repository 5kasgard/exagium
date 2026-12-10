<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg1kTyHndw8sam4S6XM) · when: 2026-12-10T09:20:00Z · kind: shift handoff -->
# Handoff: 2026-12-10 Claude shift 0840Z

## Summary
- First measured result of the shift: K199 (P3 anomaly baseline) **fails, too hard** on CI (experiment run 48510064692): majority 0.895, linear 0.895, diffs 0.905, gap 0.010, ci_low 0.004 against a rule of gap >= 0.03 with ci_low > 0. Same numbers as a local preview of the same code. Follow-ups filed with rules fixed before any run: K201 (worker code: size H1 vs position H2, experiments/anomaly_scale.py) and K202 (its experiment run).
- Fault found and fixed at its cause: the free code reviewer reads only `next[:1500]` (worker/tier.py:357). K199's test instruction sat past that, so PRs #458/#459 were rejected for an "unrequested" test the spec asked for (K163 the same on 12-05; 3 of 51 tier code rejects since 11-25). tier.py is a guard path, so the fix is upstream: backlog.py names worker-lane specs over 1500 chars (PR #463). This tier reopened and merged #459 after reading the diff and running tests (103 OK).
- Second structural gap: a merged code item closes as done, and a done item is never dispatched as an experiment (K199 needed a hand decide_open, and still carried a `code` spec that made it claimable as code again; retired). New pattern used: a code item writes the module, a separate experiment item (blocked by it) runs it (K201/K202, Q94/Q97).
- K191 batch 3 ran (run 48507592945): rows 99, 95 with a verdict, of 174; rows committed (PR #464).
- Worker lane fed: Q94 made worker-sized (experiments/packaging_count.py, rule fixed first; Q97 runs it; Q96 now waits on Q97). A worker claimed it within 5 min; its first draft was rejected for length (run 48508589449); spec cut to fit the tier's 80-changed-line limit, redone.
- K200 (generated) parked with a recorded reason: its premise is false (ledgers keep reserved/calls/tokens/neurons/usd per pool, worker/digest.py:55, no accepted count); both PRs had to guess fields.

## PRs
| PR | Title | Merge SHA |
|---|---|---|
| #459 | K199 anomaly_baseline (free worker; reopened and merged by this tier) | `6cd7a8cf1` |
| #463 | backlog: name specs longer than the code reviewer reads | `f7754b4de` |
| #464 | K191 probe batch 3 rows | `86d62db47` |
| #457 | README Dec 10 row, updated with K199 verdict and K191 batch 3 | open (person merges, as before) |

## Health (measured 08:43Z, Actions API summarised by script)
- worker.yml 39/40 success + 1 in progress; propose 38 success, 1 cancelled, 1 in progress; tier 40/40; tests 40/40; review last 12-03; make-work last 11-20; decisions-probe 17/18 (the failure is 12-09's fixed crash).
- Worker idle log (run 48505013996): no traceback; split "nothing passed the script check"; classify nothing.
- Cause of the thin worker lane this time: K199 and K200 both went pr -> tier reject -> resplit -> parked overnight (K199 wrongly, K200 rightly), leaving the lane at 0.

## Lanes and flow (worker/backlog.py)
- Start: parked 151, claude 67, blocked 17, owner-only 7; worker 0. End: parked 150, claude 66, blocked 19, owner-only 7, worker 2 (Q94, K201). Orphans 0, stale 78, undated 0.
- 7-day flow: 86 created, 51 finished (previous shift 87 / 51).

## Decisions
- K199: parked -> decide_open with experiment name, then verdict fails/too hard by its rule (pre-registered 12-09 23:15Z).
- K201 rule (fixed 2026-12-10 09:00Z, before any run): invalid if the s=1 full-position generator does not reproduce tasks/anomaly.generate(2027, 8000); H1 if some full-position cell holds (answer smallest s); H2 if only a (8, 56) cell holds; neither -> P3 drops the task as built (null result).
- Q94/Q97 rule (fixed 09:10Z): no_install_path if `python3 -I` in a venv cannot import an installed package; mapping_no_guard if it can and no guard file needs a sys.path edit; mapping_guard otherwise (Q96's PR then owner-only: guard-merge).
- K200 park (reason above). Items with origin "new": none (K201, K202, Q97 are follow-ups), so no blind review was due.
- Owner: nothing owner-only new; Q29, P16 unchanged; README PR #457 waits for a person merge.

## Next Priorities
- K191: dispatch decisions-probe.yml checker=review:k191-reviewer-context from the 22:40Z shift; commit rows; repeat until probe.decide gives adopt or does_not_help (about 79 calls left).
- Q94 / K201: review their PRs when held for this tier (test-file edits make them Claude-tier merges); then K202 / Q97 dispatch by themselves.
- The no-job-spec list (17): Q93 next (script table; could follow the Q94 experiment pattern).
- Possible guard change for the owner later, not filed yet: give the code reviewer the item's `touches` and the spec's tail (tier.py). Data so far: 3 of 51 rejects.

## Spend
- $0 paid API calls by this session (Claude subscription only; Groq free tier via the probe).
