<!-- recorded_by: Claude Opus 5.5 / scheduled shift · when: 2026-12-03 22:40Z-23:15Z · kind: measured (runs, tests, queue cited) -->
# Handoff: Claude shift 2026-12-03 22:40Z (scheduled)

## Health
- Workflows (last 40): worker 39 ok + 1 running (idle, no item ready at 22:33Z); propose 39 + 1 running; review 39 / 1
  (the known 12-02 05:26Z one); tier 40/40; tests 40/40; experiment 23/23; gate 4/4; make-work last 2026-11-20 (manual).
  Idle job of worker run 47216713074: facts 0 changed / 0 probe failures; no crash. Cosmetic: an inline script prints
  `SyntaxWarning: invalid escape sequence '\('` (line 155 of a heredoc), not chased.
- Lanes at start: parked 122, claude 69, blocked 20, owner-only 6, review 1, **orphan 1** (K150: blocked by K149, which
  the Haiku tier had parked). At close: parked 121, claude 68, blocked 22, owner-only 8, worker 1; **orphans 0**; stale 50.
  7-day flow (backlog.py): **113 created, 74 finished** (09:10Z shift: 98 / 77; its addendum 108 / 76).
- progress_7d to 2026-12-03T22:00Z: 79 closures, **7 results** (code 35, card 35), 161 worker attempts of which 72 failed
  (45%; not investigated this shift).

## Moves
- **K151 confirm -> done.** PR #350 read and merged (main e7a7a1491): matches its next step; test_worker 157 OK on the PR
  merged with main; unit green. The Haiku tier had deferred it 4 times with "no verdict".
- **No-verdict cause, hypothesis + fix: PR #355 (owner-only: guard-merge, worker/tier.py), item K152.** 18 "no verdict"
  deferrals on 10 PRs since 2026-11-22 (queue run entries). The greedy `{.*}` parse fails on prose with braces after the
  JSON or two objects: the old function returns None on 3 of 8 test replies, the new one (raw_decode scan) reads them;
  on a still-unparsable reply it logs the first 300 chars, so the next case has a cause. Grading rule in K152.
- **K149 (parked by the tier) -> waiting on the owner, owner-only: guard-merge, PR #354.** Worker PR #353's diff
  (digests() freezes runner/feedback.py; runner tests 26 OK; unit green). The tier parked #353 only because it read K144
  as pending (decided 12-03, ledger entry 10). This session's merge of #354 was refused by its permission layer
  (self-authored PR; not worked around). runner/run.py digests() is the plan-freeze gate. Unorphans K150.
- **Q95 (claude lane, high): rule fixed and a baseline reading taken by script; wiring split to K153 (worker lane).**
  Week to 12-03T22:00Z, main e7a7a1491: ops +799/-85 net **+714** code lines, core +5,015/-147 net **+4,868**; results 7;
  the rule does not fire. Trap: in a shallow clone the boundary commit counts as the whole tree (first try read core
  +1.33M); K153 must refuse shallow repos. Also: worker/indicators.py (K151) and audit/periodic/indicators.py share a
  module name; K153 is told not to import both by bare name.
- Waiting on the owner, both owner-only, unchanged: Q29 (repo-settings), P16 (owner-hold).

## Open, in order
1. Owner: merge PR #354 (K149) and PR #355 (K152). Both guard-merge.
2. K153 (worker, ready now), then close Q95 when a whole-audit issue shows the reading.
3. Claude lane by value then age: P3 (its next task choice waits on P42's scoring), P33, P5d, P5e, Q84, P39, P40, Q83.
4. Worker failure share 45% (72/161) in the last 7 days: next shift, split by result type before acting.

No items with origin "new" (K152, K153 are follow-ups), so no blind review was due. README unchanged: no new measured
product result (the Q95 reading is an ops indicator, recorded in the queue).

## Spend
No paid API. Free: GitHub Actions CI for PRs #354/#355. Claude: this shift.

## Addendum 2026-12-04 05:51Z (woken by the owner's merges)
- PR #354 (main 2a97c9f92) and #355 (main 1d7eb169e) merged by the owner: **K149 and K152 decide_done**; K150 unblocked
  (now in the splitter lane).
- **My sizing error, fixed at the cause:** K153 pointed the code job at audit/periodic/indicators.py, which
  worker/code_job.py REFUSE excludes (`^audit/`); 4 worker runs failed in prepare ("code item refused", e.g. run
  47231263035), the tier parked it for a resplit, and Q95 became an orphan. K153 now asks for a pure numstat parser in
  worker/indicators.py (both paths pass code_job.allowed(); no-cost check) and is open and ready; wiring the weekly report
  in audit/ stays with Q95 for the Claude tier.
- Lanes: parked 121, claude 68, blocked 21, owner-only 6, splitter 1, worker 1; orphans 0; stale 50. 7-day flow 100 / 69.
