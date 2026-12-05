<!-- recorded_by: Claude Opus 5.5 / scheduled shift · when: 2026-12-05 08:40Z-09:30Z · kind: measured (runs, tests, queue cited) -->
# Handoff: Claude shift 2026-12-05 08:40Z (scheduled)

## Health
- Workflows (last 40 each): worker 39 ok + 1 running; propose 39 + 1 running; review 39/1 (the known 12-02 failure); tier 40/40;
  tests 40/40; make-work 9/9; experiment 23/23. Idle job of worker run 47499517282: facts 0 changed / 0 probe failures
  (14 registered); no crash (cosmetic `SyntaxWarning '\('` from a workflow heredoc persists; guard path).
- Lanes at start: parked 130, claude 69, blocked 22, review 7, owner-only 6, worker 1; orphans 0; stale 50.
  At close: parked 132, claude 64, blocked 20, owner-only 6, splitter 4, in progress 1, review 1; **orphans 0**; stale 50.
  7-day flow (backlog.py): **114 created, 73 finished** (last shift 113 / 73).
- All 5 tier holds were path holds (tier.py MERGE_ALLOW is experiments/*.py only), by design, not a fault.

## Moves (queue_ops; render passed on each)
- **K155 confirm -> done** (PR #365 merged, main 18e2b5d85) and **K150 decide_done -> done** (both edges K154, K155 on main).
- **K159 confirm -> done** (PR #368, main 21ef2c399; strace -f parser). Runner tests OK on main after both merges.
- **K166 confirm -> done** (PR #371, main 6c8a11214) after a Claude-tier fix: score() returns the smoothed ratio
  (kept+1)/(offered+2), not a tuple.
- **K165 confirm -> done, PR #370 closed**: bench6-env.yml passes cap/wall from its dispatch inputs (80/2100 defaults), so
  run()'s defaults never apply; the cap-160 P28 run is a dispatch with cap=160 wall=4200 (job timeout 110 min).
- **K163 redo -> open, PR #369 closed**: wrong decide_claims API (real: decide_claims(q, kept, calls) -> {keep: indices}),
  control texts that answer no question, wrong input file, broken script import. Next rewritten with exact spec and
  question-built controls (pattern of REL_CONTROL_YES).
- **K167 resplit -> parked, K168 park**: experiment.yml's run job (contents: read, no actions token) cannot read research
  artifacts; no committed freeze has per-claim source URL + keep. Low expected value after Q85 (losses are extraction).
- **K169 resplit -> parked**: experiments run on x86 only (experiment.yml runs-on ubuntu-24.04); an arm64 run needs a
  workflow change (guard-merge). Re-cut under Q75 if wanted.
- **K160 decide_done -> done**: done by the Claude tier (workers failed twice with no draft): PR #375 (main 8560c82d7),
  research_job.extra_words recorded on every script-kept claim. Data accrues from the next research runs.
- **Q76 decide_done -> done** (solved by data): the test gate fired once for real: ledger plan 9 (frozen sha256s) ->
  gate run 47098818970 (drift, split=test, n=2000) -> verdict entry 10 (fail, separate grader; K144).
- README Next 4 updated for K160 (PR #376, main 96617d2fe).

## Grades
- K152: tier-judged code PRs since #355 now 8 (#360, #361, #365, #368, #369, #370, #371, #372), **0 'no verdict'**;
  2 more to go, then close as fixed by its rule.

## Open, in order
1. K163 (worker, redo), then run probe.py via decisions-probe.yml (Q85 controls half; rule: adopt only if both controls
   hold on every request). K171 (worker, in progress: key-probe wrong-key control).
2. Q95: confirm the Mon 12-07 weekly issue shows ops_net_7d / core_net_7d / gravity_fires, then close.
3. P31: a grading run that writes records.json (cost, latency) before K156 is re-cut.
4. P28: dispatch bench6-env.yml agent-model with cap=160 wall=4200 (no code change needed; see K165).
5. Claude lane by value then age: P3 (feedback mode complete; K126 framework lane open), P33, Q84, P5e, P5d, P39, P40.
Waiting on the owner, both owner-only, unchanged: Q29 (repo-settings), P16 (owner-hold).
No items with origin "new" this shift, so no blind review was due.

## Spend
No paid API. Free: GitHub Actions CI. Claude: this shift only.
