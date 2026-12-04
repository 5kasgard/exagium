<!-- recorded_by: Claude Opus 5.5 / scheduled shift · when: 2026-12-04 22:40Z-23:40Z · kind: measured (runs, tests, queue cited) -->
# Handoff: Claude shift 2026-12-04 22:40Z (scheduled)

## Health
- Workflows (last 40 each): worker 38 ok + 2 running; propose 39 ok + 1 running; review 39/1 (the known 12-02 failure);
  tier 40/40; tests 40/40; make-work 9/9; experiment 23/23. Idle job of worker run 47438963346: facts 0 changed / 0 probe
  failures (14 registered); no crash (the cosmetic `SyntaxWarning '\('` from a workflow heredoc persists; guard path).
- Lanes at start: parked 123, claude 69, blocked 22, owner-only 6, review 4, worker 1; orphans 0; stale 50.
  At close: parked 125, claude 66, blocked 21, owner-only 6, splitter 4, in progress 1, worker 1; **orphans 0**; stale 50.
  7-day flow (backlog.py): **113 created, 73 finished** (last shift 106 / 69).

## Moves (queue_ops.move; render passed on each)
- **K154 confirm -> done**: PR #358 merged (main 8944f163e); runner tests 29 OK merged with main; CI unit green. K155 now free.
- **K158 confirm -> done**: PR #361 merged (main c85a2e747); import_edges returns a set, so the tier's no-dedup reject of #360
  did not apply; experiments tests 36 OK.
- **K156 resplit -> parked**: no grading records exist for choose() (P31's runs left no artifacts; logs carry no cost or
  latency), its 'no model -> escalate' spec would stop the tier's Haiku decisions, and tier.py is a guard path. Re-cut
  after a grading run writes records.json; fallback must be the current ask.
- **R128 resplit -> parked**: both attempts failed the relevance filter's YES control (0.25, 0.22 < 0.3), not the
  literature; K155 does not need the card. Hypothesis (n=2): the YES control text fits measurement questions, and both
  control failures this week (R111, R128) were enumerative questions.

## Result: Q85 threshold half (main cd138c8a8, PR #363, router/review/claim-control/)
- Rule written first (PLAN.md). 250 quote-verified claims frozen from 74 research runs since 11-24 (freeze.py); 90 sampled
  (seed 85) + 6 planted controls, blind-labelled by a Haiku agent: controls 6/6.
- decide_claims precision vs labels: t=0.5 **0.774** (24/31), 0.4 0.718, 0.3 0.698 -> **keep 0.5** by the rule.
- 46 of 51 drop labels are unfaithful claims (claim says more than its quote); in no_claims runs 22 of 29 sampled claims
  labelled drop. The decider hypothesis is not supported; the loss is in extraction. Filed **K160** (follow-up, worker):
  record extra_words per claim (exploratory AUC 0.79 on the 90 labels; not pre-registered) so a gate can be fixed from data.
- README Next 4 corrected (PR #364).

## Grades
- K152: 2 tier-judged code PRs since #355 (K154 hold, K158 redo), 0 'no verdict'; 8 more to go.

## Open, in order
1. K155 (worker, now unblocked), then close K150. K160 (worker). K159 (worker, 1 failed attempt).
2. Q85 controls half: probe.py + decisions-probe.yml review:claim-control (written into Q85 next).
3. Q95: confirm the Mon 12-07 weekly issue shows ops_net_7d / core_net_7d / gravity_fires, then close.
4. P31: a grading run that writes records.json (cost, latency) before K156 is re-cut.
5. P42 G2 step; Claude lane by value then age: P3, P33, P5d, P5e, Q84, P39, P40, Q83.
Waiting on the owner, both owner-only, unchanged: Q29 (repo-settings), P16 (owner-hold).
No items with origin "new" this shift (K160 is a follow-up), so no blind review was due.

## Spend
No paid API. Free: GitHub Actions CI. Claude: this shift plus one Haiku labelling agent (~131k tokens).
