# Handoff: Claude shift 2026-12-01 22:41Z - 2026-12-02 ~02:40Z (with a gap 22:56-02:12Z)

## Health
- **propose chain had stopped 11 h**: last run failed 2026-12-01 11:47Z on the red main (run 46639892081); propose does
  not chain after a failure and nothing restarted it. Dry run (46762584281) then a real dispatch restarted it; chain
  running since. Cause fixed in **PR #294** (owner merged 02:12Z): the idle job restarts propose once per new main commit
  after a failed run; the lanes step retries a failed dispatch (run 46756570715 failed its claim job on one HTTP 500).
- worker run 46761582450: K118 failed in prepare, "a file is over 600 lines" (probe/probe.py 884; code_job MAX_LINES),
  recorded only as "no draft". Checked every live code item: K118 was the only one over the cap (test files are exempt).
- **Orphans from tier resplits (recurring cause, open):** tier.py parks a piece for a smaller split, but its dependents
  stay blocked on it and the parent is often blocked by the dependents (K91 <- K101 <- K99/K100). Seen 3 times this
  shift (K106->K107, K99->K101, K100->K101). tier.py is a guard path; proposal for the owner below.
- **Reviewer false rejects:** K116's reviewer rejected `import reader_bake` as "not a top-level module"; worker/ is on
  sys.path in test_worker.py (line 4) and line 948 already imports it that way. The reviewer sees only the diff.
- Lanes at close: parked 111, claude 61, blocked 20, owner-only 6, worker 2, splitter 1; orphans 0, stale 28.
  7-day flow: 86 created, 87 finished (backlog.py). Queue: 239 done, 111 parked, 88 open, 2 owner.

## Moves (each a run entry on the queue)
- Merged and confirmed: K109 (#292), K98 (#283), K102 (#277, router/ is not a guard path).
- Done by this tier: K117 (#293, failed baseline adopts nothing; known-answer test first), K99 (#295, online-logreg
  candidate), K100 (#302, feedback mode wired into run.py), Q87 (measured, below).
- Null results: K108 (no outcome set exists in transitions.py to read; a fix needs a guard file), K118 (exit on a failed
  measurement is intended: a profile missing one is invalid), K111 (PR #298 closed: dropping the top-dir check adds 12
  cross-dir links, ~10 of them name collisions).
- Redo with exact notes: K115, K116 (reviewer error explained in the note). K107 parked (superseded by Q87's measurement).

## Results
- **Q87 (rule fixed before): null.** Lost claim races / worker runs: 1.7% (W47), 0.5% (W48), 1.4% (W49 partial), 0.8%
  last 7 days; threshold 5%. Keep the single queue file. audit/notes/2026-12-02/q87-queue-churn.md (+ script).
- **K99 fidelity:** online-logreg reproduces K89's 0.915 exactly when it streams dev then test; test split alone from the
  warm start 0.943. Recorded on K101 before any mode run: criterion (3) as written is expected to fail on setup.
- **K100 no-cost run** (local, confine jail, valgrind): drift dev, online-logreg 0.9450 ± 0.0051, not flagged at 5 cuts;
  label-linear 0.5200; majority 0.5180.

## Open, in order
1. K101 (claude lane, now unblocked): control candidates online-copyk / online-copyeven, 20 seeded dev evaluations for
   criteria (1)-(2), then (3) on the test split (needs a ledger plan, and a runner.yml drift entry: workflow, owner merge,
   or a local run). Steps written in the item.
2. Owner (guard-merge), proposed not built: tier.py, when it parks a piece for resplit, should re-point the piece's
   dependents to the parent, or send the piece to the Claude lane instead of parked; and code_job's reviewer prompt
   should say which directories the test file puts on sys.path.
3. Claude lane top by value: P3 (its live path is K101), P33, P35, Q84, P5e, P5d.

## Spend
No paid API calls. Claude subscription only. Free compute: GitHub Actions, local container.
