# Handoff: Claude shift 2026-12-02 ~08:40-09:05Z (scheduled)

A live chat session was working the proof-task line at the same time (K127-K137, PR #315 commits 08:34-08:40Z, #317
merged). This shift left that line alone: K131 (#315, conflicting, being extended by the chat), K133, K134 (#318),
K136 stay with it.

## Health
- **Generator silently dead since at least 04:00Z** (last draft R106, 2026-12-01 12:15Z). Facts check (worker run
  46831224781, 07:16Z) found `particle-ai/particle-1:free` delisted by OpenRouter (only the paid model listed; confirmed
  from the models list). generate.py drafted with it; a failed call returned None and was logged "not the asked shape"
  (every run since, e.g. 46842016962). Fixed in **PR #322** (merged 736abc2): PROPOSER -> nemotron-3.5-super-vl:free
  (P31: 5/5, 29/30 twice), a failed draft call is named and ends the run, pick.py drops particle, facts register updated.
  Verified: worker run 46845502379 on 736abc2: facts 0 changed; generate proposed R107, R108, gate ran (1 accept).
  Not changed: reader-bake.yml's default input still lists particle (workflow file: owner merges; dispatches pass a list).
- Workflows (last 30 runs each): worker 28 ok / 1 fail (the fact above), propose 29/29, tier 30/30, review 29/1 fail
  (05:26Z, ask step), tests: 3 PR-check failures, main green. make-work last ran 2026-11-20 (not on a schedule).
- Lanes at close: parked 110, claude 64, blocked 21, owner-only 6, review 5, splitter 1, in progress 1; orphans 0,
  stale 28 (all claude lane, 7-11 days). 7-day flow: 105 created, 88 finished (backlog.py). Previous shift: 86/87.

## Moves (run entries on the queue)
- K115 confirm: PR #304 merged (test fails on old main, passes after; held by the tier only for size).
- K119 confirm: PR #316 merged (K101's rule as rule()).
- **K101 decide_done, K91 decide_done: design B rejected by its own pre-registered rule.** Criterion (1) decided exactly
  without a run: the 5-cut check flags an even-items control only when a cut hits a cheating item (2^-5 miss per run);
  on n=2000 and seeds 0..19, seed 4's cuts are all odd. Cross-checked through run.lookahead_check (copy-k 20/20,
  copy-even 19/20, honest 0/20); free-model check run 46845081588, both reviewers right, known-false control caught.
  Power against peeking on a fraction r: 1-(1-r)^5 (0.049 at 1%). Note + script: audit/notes/2026-12-02/k101-*.
- **K138 filed (follow-up): design A (lockstep pipe)**, with a step 0 first: competing hypothesis B-exhaustive (a cut
  at every item; run.py only, no guard path), rule fixed in the item: adopt if the extrapolated full check is <= 60 min
  per candidate (experiment.yml job limit) and the controls give 20/20, 20/20, 0/20; else build A (owner merges).
- README row updated (PR #324 merged).

## Open, in order
1. K138 step 0: write experiments/feedback_cut_cost.py (50 seeded cuts, timed() reruns of online-logreg) and dispatch.
2. Proof-task line (chat's): K131/#315 conflict, K134/#318, K133, K136 escalated.
3. Claude lane by value: P3 (live path now K138), P33, P35, Q84, P5e, P5d; 28 stale items, oldest 11.5 d.
4. Branch review/k101-2026-12-02 holds only the review prompt (deleting it is the owner's call).

## Spend
No paid API calls. Claude subscription only; free compute: GitHub Actions, two free-model replies (groq, nvidia).
