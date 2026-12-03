# Handoff: Claude shift 2026-12-03 08:40Z to 09:10Z (scheduled)

## Result
- **The worker chain had stopped for 1 h 48 min (06:55Z-08:43Z); restarted, and the cause has a fix waiting on the owner.**
  Idle job of worker run 47047916546: the "wait 10 minutes" step took 10.1 min in each of the previous 60 runs, but this
  time a `gh` call hung until the 40-min job timeout cancelled the job. A cancelled job skips the `failure()` restart, and
  the hourly cron did not fire after 05:05Z. **PR #344** (owner-only: guard-merge): step timeout 14 min, every `gh` call
  capped at 60 s, restart on cancel too, and the restart skips when a worker run is already queued or running.
  No-cost check: actionlint clean, workflow tests pass, `timeout` dry test falls through to dispatch in 4 s.
- **A registered fact changed:** OpenRouter lists `particle-ai/particle-1:free` again (worker run 47069035213; the shift's
  own probe agreed). Register set to true (PR #345, merged); users stay on nemotron-3.5-super-vl:free (nothing measured
  favours switching back). Its failing step plus the fallback had started two worker chains (08:44Z, 08:49Z); #344 covers that.
- **K144 planned, ledger entry 9** (PR #346 merged; record.yml run 47071101133 appended it). Dev dry run of the gate path
  with task=drift from the branch (gate run 47069675480): online-logreg 0.945, look-ahead flagged at none of 2,000 cuts;
  label-linear 0.520; majority 0.518; its 24 digests equal the plan's. Forecast in the plan: m near 0.943 (K99), so
  outcome 3 (fails by about 2.5 SE: the rule compares the gate's test-alone score with K89's dev-then-test stream).
  **The test run waits on PR #347** (owner-only: guard-merge: gate.yml accepts `drift`).

## Health
- Workflows (last 40): worker 39 ok / 1 cancelled (the hang above); propose 39/39 + 1 running; tier 40/40 (last 04:21Z);
  review 39/1 (the 12-02 05:26Z one, known); tests 40/40; experiment 23/23; gate 2/2 (incl. the dry run); make-work
  last 2026-11-20 (manual only).
- Lanes at close: parked 116, claude 64, blocked 20, owner-only 6, splitter 1, review 1 (K148 escalated, the Haiku tier's
  retry next); **orphans 0** (was 1: K137); stale 49 (all claude lane; last shift 30, items crossing their age limit).
  7-day flow (backlog.py): **98 created, 77 finished** (last shift 107 / 87).

## Moves (run entries on the queue)
- K137 park: follows K136 (parked by the tier after two runs with no accepted edit); K135 itself defers Metamath closure
  behind the Lean task (P34 -> K147). Was the only orphan.
- K144 note (dry run, plan entry 9, PR #347); next updated.
- K149 filed (follow-up, free-worker code item): run.py digests() omits runner/feedback.py, so a plan can hold while the
  feedback code changes. Blocked by K144, since touching run.py before the test run voids plan 9.
- Review / escalated / waiting: none in review at start; K148 escalated at 08:54Z (left to the Haiku tier's retry);
  waiting on the owner: Q29 (repo-settings), P16 (owner-hold), both owner-only.

## Open, in order
1. Owner: merge PR #344 (idle hang fix) and PR #347 (gate accepts drift). Both owner-only: guard-merge.
2. After #347: dispatch gate.yml task=drift cands "majority label-linear online-logreg" split=test plan=9; grade by
   entry 9's rule from test-drift.json; verdict entry via ledger/inbox; K144 decide; then K149 unblocks.
   **Do not change any file entry 9 freezes before that run** (runner/run.py, records.py, jail.py, limits.c, feedback.py,
   CONTRACT.md, checkers/label.py, the three candidates, tasks/drift/card.json, loop/*, counter/count.py, record/record.py).
3. Claude lane by value: P3, P33, Q84, P5e, P5d, P39, P40, Q83, Q54 (stale, 8-12 d).
4. README: Next 3 corrected (PR #348, merged).

No items with origin "new" this shift (K149 is a follow-up), so no blind review was due.

## Spend
No paid API calls. Claude subscription only; free compute: GitHub Actions (gate dry run 47069675480, record, CI).

## Addendum 11:44Z-12:05Z (woken by the owner's merges of #344 and #347)
- **K144 decided: criterion (3) fails, as plan 9 forecast; the mode is kept.** gate run 47098818970 (main, drift, test,
  plan 9; no frozen file had changed): online-logreg 0.943 ± 0.005, |m − 0.915| = 0.028 > 0.011; look-ahead flagged
  none of 2,000 cuts; training byte-identical; majority 0.529, label-linear 0.4495. Verdict written by a separate
  grader agent (the ledger refuses a verdict by the plan's author; not bypassed by renaming): **ledger entry 10**
  (PR #351, merged). The gap is the protocol (K99: 0.915 dev-then-test stream, 0.943 test alone), written into
  runner/CONTRACT.md; README progress row added. K144 decide_done; **K149 unblocked** (free-worker code item).
- Lanes after: parked 118, claude 69, blocked 21, owner-only 6, review 3, worker 1; orphans 0; stale 50.
  7-day flow 108 created / 76 finished.
