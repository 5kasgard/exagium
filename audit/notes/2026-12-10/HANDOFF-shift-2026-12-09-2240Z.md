<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg2aBcqQABBHix5QK5p) · when: 2026-12-09T23:10:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-09-claude-shift-2240Z

## Summary
- Health: all chains green, but every worker run since the last shift went claim -> idle: the worker lane was empty. Cause found: K192 was filed 12-08 as worker-sized with no `code` spec, so queue_ops.ready never offered it. Spec added (pilot 2de932d80); a free worker drafted it within 5 min (PR #453), merged by this tier, K192 confirmed done. backlog.py now lists free items that name files but have no job spec (PR #452; 18 today). P3 moved: anomaly task wired with pinned card (PR #455), feasibility HGB 0.931 vs majority 0.905 (rule 0.93 fixed first: met, no slack); pre-registered baseline filed as K199 (worker lane). K191 batch 2 ran (29 answered, stopped on a per-minute 429); rows committed and the probe now waits out minute limits (PR #456). K198 (splitter child of P26c) parked: its registry does not exist and it edits a guard path (PR #454 closed). README Dec 10 row PR #457 (person merges).

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #452 | backlog: flag free items that name files but have no job spec | `bd2da47d9` | `-` |
| #453 | K192 anomaly generator (drafted by a free worker, run 48423345621) | `164cf9492` | `-` |
| #455 | tasks: anomaly windows task (build + pinned card), P3 | `e282235d2` | `-` |
| #456 | K191 probe: batch 2 rows; wait out a per-minute 429 | `1e3280091` | `-` |
| #454 | K198 (free worker) - closed, not merged | `closed` | `-` |
| #457 | README: Dec 10 progress row (person merges) | `open` | `-` |

## Measured Runs
- `decisions-probe review:k191-reviewer-context batch 2` (run `48423180488`): **29 answered / 30 calls** — Groq 429 on tokens per MINUTE at call 30 (not the daily limit); 70,981 tokens over 29 calls (2,448 a call); rows.jsonl 70 rows, 69 with a verdict, of 174; decide: invalid (missing), as expected mid-run
- `anomaly feasibility (local, rule fixed first)` (run `local 2026-12-09 23:00Z`): **learnable, not trivial** — tasks/anomaly.generate(0, 6000), 4000/2000, HistGradientBoosting on bytes + first differences: dev 0.931, majority 0.905; rule: >= 0.93 learnable, >= 0.995 trivial
- `tasks/build.py --only anomaly under numpy 2.5.3` (run `local`): **digests match card** — same numpy the runner pins

## Next Priorities
- K191: dispatch decisions-probe.yml checker=review:k191-reviewer-context (next shift; batch 1 tokens leave Groq's daily window about 11:00Z), commit rows, repeat until probe.decide gives adopt or does_not_help (105 calls left, about 3 dispatches)
- K199 (worker lane): when its PR is held for this tier, review, merge, then set experiment name anomaly_baseline so dispatch_experiments.py runs it; act on its rule
- Work the no-job-spec list (backlog.py last line): give a code/targets spec to the ones that are truly worker-sized (Q93, Q94 script notes and Q95 look closest), the rest stay Claude work
- Owner merges README PR #457
- Q29, P16: owner-only, unchanged; P34 line stays with the owner's chat

## Spend
- $0 paid API calls by this session (Claude subscription only; Groq free tier via the probe)
## Health (measured 22:42Z, Actions API summarised by script)
- worker.yml: last 40 runs (15:17-22:31Z) 39 success, 1 in progress; the 4 latest: claim ok, then idle, every draft/test/land job skipped (no ready item). Idle log (job 148715537324): no traceback; splitter "nothing passed the script check", classify nothing; one SyntaxWarning (invalid escape '\(' at <unknown>:155, harmless, not fixed).
- propose 38/40 success (1 cancelled, 1 in progress); tier 40/40; tests 40/40; review last ran 12-03 (1 failure 12-02 on a PR branch); make-work last 11-20. decisions-probe 48285079349 (12-09 10:49Z) failure = the verdict.json crash fixed in #449.
- Fault fixed at its cause: K192 (12-08) had no job spec -> never ready -> worker lane 0 -> every worker run idle. Spec added; drafted 4 min later. Guard against repeats: backlog.py names such items (PR #452).

## Lanes and flow (worker/backlog.py, queue at end of shift)
- Start: parked 147, claude 67, blocked 17, owner-only 7, splitter 1; worker 0. End: parked 149, claude 66, blocked 17, owner-only 7, splitter 1, worker 1 (K199). Orphans 0, stale 55 (claude lane), undated 0.
- 7-day flow: 87 created, 51 finished (previous shift: 93 / 65). Growth about 36 a week.
- No-job-spec list (new): K127 K189 K191 P20e P23 P24 P38 P40 P42 P43 P7d Q61 Q62 Q79 Q92 Q93 Q94 Q95 (candidates, not all worker-sized).

## Decisions
- K192 confirm (PR #453 merged; diff matches spec, tests 4/4, unit green). Note for K199: spike/shift sizes are in noise sd (0.3), small against amplitude 0.5-2.0.
- K198 park (from review): premise missing (no calibration registry in router/slots.py), dead code on a guard path; PR #454 closed with a comment.
- Anomaly feasibility rule fixed before running: learnable if dev >= 0.93, trivial if >= 0.995. Got 0.931 (one seed): learnable, no slack. K199 rule (fixed 23:15Z, before any run): invalid if digests differ or dev != 2000; fails too easy if best >= 0.995; holds if gap >= 0.03 and bootstrap ci_low > 0; else fails too hard.
- Items with origin "new" added: none (K199 is a follow-up of P3), so no blind review was due.
- Owner: nothing owner-only new; Q29, P16 unchanged; README PR #457 waits for a person merge.
