# Handoff: Claude shift 2026-12-02 22:40Z to 23:15Z (scheduled; 2026-12-03 Brisbane)

## Result
- **K143 holds: the look-ahead check cuts at every item; lockstep design A is not built.** K138's step-0 rule, fixed
  before the run, decided it (experiment.yml run 46989399234, `experiments/feedback_cut_cost.py`, PR #331): under
  runner.yml's bubblewrap jail, 50 seeded reruns of online-logreg on drift dev took 0.0119-0.0188 s each (spread 1.58x),
  so 2,000 cuts extrapolate to 0.5 min against the 60-min job limit; exact controls with C = n over seeds 0..19:
  copy-k 20/20, copy-even 20/20, honest 0/20; honest flagged at none of the 50 timed cuts; dev accuracy 0.945.
  `runner/run.py` now passes c = n; CONTRACT.md records the decision (PR #334, merged, unit green). K138 decide_done.
  No guard merge needed. Remaining: K101 criterion (3) on the drift test split, filed as **K144** (plan entry ->
  test run -> result entry, as P5d did with ledger entries 5 and 8).

## Health
- Workflows (last 40 runs): worker 38 ok / 1 fail (46961900190, idle job: GitHub API `i/o timeout`, transient; its
  fallback step restarted the worker), propose 39/39, tier 40/40, review 39/1 (the 12-02 05:26Z one already known),
  tests 37/3 (PR checks on claude/k123-task, 12-02 07:2xZ), experiment 15/15 plus K143, make-work last 2026-11-20
  (manual only). Idle job log (run 46986086478): facts 0 changed; generator at its cap (10 today); splitter found
  nothing worker-sized in P26c; classify ran; no crash inside steps.
- Lanes at close: parked 112, claude 64, blocked 20, owner-only 6, splitter 1, in progress 1; orphans 0 (was 1: K137
  behind a parked K136), stale 30 (all claude lane). 7-day flow: 107 created, 87 finished (backlog.py). Previous
  shift: 105 / 88.
- New measure (P9, PR #330): items landed with no person present, 2026-11-26 to 2026-12-03: **36 of 83 (0.43)**.

## Moves (run entries on the queue)
- K120 solved: moot, parent K101 decided 4 min before it was dispatched. Cause fixed: **PR #329** (merged)
  dispatch_experiments skips an experiment whose `split_from` parent is done or parked (test fails on old code).
- R111 solved (recorded null for its question): the relevance filter's empirical-study YES control scored 0.12/0.07
  on this documentation question (runs 46910582835, 46911645817); only item to fail that way since 2026-11-29; the
  decision it served (explicit parked_reason) was already settled from queue data.
- K140, K141 solved by the Claude tier in **PR #330** (merged): the free tier failed twice on the spec (K141 asked
  for a dict key; loop_metrics returns lines; both items edited the same lines). Also fixed: actor() labelled
  experiment runs "owner or chat".
- K136 decide_open with a corrected spec ("proved" decided by minif2f_task.check, reuse its pinned build); K137 no
  longer an orphan.
- K143 filed, dispatched, verdict holds; K138 decide_done; K144 filed (follow-up).
- Q85 note: stuck because every keyed replay needs its own decisions-probe.yml branch. **PR #333** adds a generic
  `review:<dir>` checker (**owner-only: guard-merge**). After it, the claim-decider replay is an ordinary PR.
- Waiting on the owner: Q29 (repo-settings: router-runs and ci-runs protection), P16 (owner-hold). Both owner-only.

## Open, in order
1. K144: drift test-split run under the mode (criterion 3), via a ledger plan entry.
2. PR #333 merged by the owner (2026-12-02 23:08Z): Q85's claim-control replay is now an ordinary PR (router/review/claim-control/probe.py) plus a decisions-probe dispatch with checker=review:claim-control.
3. Claude lane by value: P33, Q84, P5e, P5d, P39, P40, Q83, Q54; 30 stale items, oldest 12.1 d (P3, P26a-g).
4. render notes: K144 shares runner/results and ledger/entries with P5c, P34, Q89 (no dependency set).
5. README updated with the K143 result (PR #335, merged).

No new items with origin "new" this shift (K143, K144 are follow-ups), so no blind review was due.

## Spend
No paid API calls. Claude subscription only; free compute: GitHub Actions (experiment run 46989399234, CI).
