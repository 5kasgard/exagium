<!-- recorded_by: Claude Opus 5.5 / scheduled shift · when: 2026-12-04 08:40Z-09:50Z · kind: measured (runs, tests, queue cited) -->
# Handoff: Claude shift 2026-12-04 08:40Z (scheduled)

## Health
- Workflows (last 30 each): worker 29 ok + 1 running; propose 28 ok + 1 running + 1 cancelled (47234240261, 12-04 00:12Z);
  review 29 / 1 (the known 12-02 05:26Z failure); tier 30/30; tests 30/30; experiment 23/23; gate 4/4; make-work last
  2026-11-20 (manual). Idle job of worker run 47298305651: facts 0 changed / 0 probe failures (14 registered); no crash;
  the cosmetic `SyntaxWarning: invalid escape sequence '\('` is still printed (a workflow heredoc: guard path, not chased).
- Lanes at start: parked 121, claude 69, blocked 21, owner-only 6, review 1; orphans 0; stale 50. At close: parked 121,
  claude 69, blocked 22, owner-only 6, worker 5; **orphans 0**; stale 50. 7-day flow (backlog.py): **106 created, 69 finished**
  (last shift 100 / 69).
- progress_7d (audit/periodic/indicators.py progress, queue at pilot after this shift): 69 closures, **6 results** (code 35,
  card 26, other 2); 147 worker attempts, 73 failed, 31 research nulls; attempts per closure 2.13.
- Worker failure split (queue run entries, worker-* runs, last 7 days): failed/no accepted edit 38, no_claims 33,
  guard_blocked 20, failed before a note 8, no draft 6, conflict 1; against pr 36 and merged 7. Research: 11 of the 13
  research items worked since 12-02 ended with no claims twice (null result recorded) and 2 merged. README Next 4 already
  names the cause (Q85: the free claim decider drops verified claims; no known-answer controls). Not acted on this shift.

## Moves
- **K153 confirm -> done.** PR #356 (worker) read and merged (main 3b3d1fa83): `net_by_group` matches the spec; test_worker
  159 OK on the PR merged with main; worker/indicators.py is not a guard path.
- **K150 decide_blocked; split into K154 and K155** (code items on runner/run.py, ready for the free workers). Its blockers
  K144/K149 are done, so the run.py freeze no longer held; the splitter had found nothing worker-sized because K150 carried
  no `code` field. K154: alternate key from the task card (refuse a non-binary feedback task with no rule). K155 (after
  K154): budget stop for the every-item cut check (LOOKAHEAD_BUDGET_S 3000 under the 60-min job). K154 is in `ready`.
- **Q95 wiring merged: PR #357 (main 14b5a44c1)**, `gravity()` in audit/periodic/indicators.py, three scalars in `delta()`
  so the weekly issue shows them; refuses shallow clones; tests 7 OK. No-cost run of the whole script on an unshallowed
  main against the 2026-12-01 report: ops net **+807**, core net **+4,683**, results 6, **does not fire**. Q95 closes when
  the Mon 2026-12-07 21:43Z whole-audit issue shows the three fields.
- **P42 step 1: rule fixed before any scoring** (audit/notes/2026-12-03/aim-scores.md, pilot branch): gates G1 evaluability,
  G2 free compute, G3 contamination; score E = h x p / (c_card + c_plan); grow top 3, prune after 5 plans with no result
  beating the bar. G1 applied by checker type (Claude judgement; controls: the 7 carded kinds all pass) to 68 kinds:
  **45 pass, 23 fail**. Headroom research, one per hypothesis, filed as R124 (miniF2F Lean), R125 (closed-loop control),
  R126 (tabular, TabArena/CC18), R127 (PDE surrogates); a null card sets h = 0.5 by the rule.
- **Process slip, fixed:** commit 8124d5a01 pushed queue.json before render.py ran (a `;` let the commit through after the
  move script failed); render then passed on the same content and 40b7dc972 committed the rendered QUEUE.md. The move
  script now gates the commit on render's exit code.
- Waiting on the owner, both owner-only, unchanged: Q29 (repo-settings), P16 (owner-hold). K152's grade (0 'no verdict' in
  the next 10 tier-judged code PRs) is pending: no tier run since #355 merged at the time of reading.

## Open, in order
1. K154 then K155 (worker); close K150 when both are done. R124-R127 (worker research).
2. Q95: confirm the 12-07 weekly issue shows ops_net_7d / core_net_7d / gravity_fires, then close.
3. P42: G2 needs a named dataset per G1 survivor; p and c_card by script from runner/results, the ledger and git.
4. Research null rate (Q85's cause) is the largest single source of failed worker attempts this week; next Claude shift
   that has room: check Q85's labelled replay status before filing more research items.
5. Claude lane by value then age: P3 (waits on P42), P33, P5d, P5e, Q84, P39, P40, Q83.

No items with origin "new" this shift (K154/K155, R124-R127 are follow-ups), so no blind review was due. README unchanged:
no new measured product result (Q95's reading is an ops indicator, recorded in the queue).

## Spend
No paid API. Free: GitHub Actions CI for PRs #356/#357. Claude: this shift.
