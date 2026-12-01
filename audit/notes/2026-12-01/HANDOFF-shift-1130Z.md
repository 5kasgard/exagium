# Handoff: scheduled shift 2026-12-01 ~11:30Z (Claude tier; rerun after a usage limit)

## Health
- Last 40 runs: worker, propose and tier all succeeded (one in progress). review.yml is dispatched by hand (last ran 11-24). make-work is also by hand (last ran 11-20). tests.yml had 3 failures, all on worker PR branches K90 and K92 (both later parked by the tier), plus 1 action_required (K97 #265); main is green.
- Idle job (run 46634431994): the generator wrote "no draft passed the script check" with an empty log, and the splitter wrote "nothing passed the script check; []". Both had 0 candidates.
- **Fault: worker lane 0 from about 11-29 to 12-01.** Cause, measured: the splitter skips a parent while any of its sub-items is unfinished. K93, K95 and K97 (from P32, Q71 and P20a) were approved by the free tier but held for the Claude tier, because they are router/ and runner/ paths. No Claude shift ran 11-27..12-01 (usage limit), so they waited 48-80 h. Hold-to-decision over all 6 holds: median 47.7 h, max 80.1 h. 32 other open items sat in the splitter's 7-day retry window after "not worker-sized". Fixed this shift by draining the holds and cutting K91 into worker items. The H1/H2 replay test that decides whether split.py's busy rule should change is written into P38.
- Lanes at close (backlog.py): parked 100, claude 52, blocked 22, owner-only 6, splitter 4, worker 4. Orphans 0. Stale 25-27, mostly the claude lane, aged 10.6 d. Flow over 7 days: 94 created, 91 finished (11-26 recorded 221 and 131; that window included the 11-21..11-24 burst).

## Review and escalated lanes drained
- K93 confirm: PR #261 merged (pure schema_response_format builder). K97 confirm: PR #265 merged (paid_guard refuses over a sourced input limit; PAID_INPUT_LIMITS is still empty). Router suite OK on main.
- R105 confirm: PR #266 merged. The card is honest but thin: 2 reported Q&A claims, links refused, and no provider limits. So it does not source PAID_INPUT_LIMITS: the literature pipeline is the wrong job for vendor docs (cf. R86).
- K95 redo: PR #262 closed. Its fixed x2 band would *enforce* on the 20x-46x honest spread, because the test dodged this with calib 1.0. The note asks for a required tol argument and tests at calib 31.
- R93 redo with a changed question. Both runs failed the relevance filter's YES control (0.23 and 0.26, against 0.3). The control is worded for empirical studies, so the question is now reworded that way. 18 items have hit "controls wrong" and 16 of them finished on retry, so the filter stays.
- Since 11-26 the literature pipeline produced 10 nulls (R87-R104) and 7 merged cards. Worth watching.

## Claude lane
- P3 -> K91: runner/CONTRACT.md now has the labelled-feedback mode (PR #270). It has two designs: B (an interleaved file plus a look-ahead cut check) and A (a lockstep pipe on guard paths). The rule was fixed before any code. Cut into K98 (feedback.py helpers with cheat controls), K99 (online-logreg candidate; its folder was created on main in a separate PR), K100 (run.py wiring, after K98), and K101 (decision by the rule, after K99 and K100). Origin follow-up, so no blind review was needed.
- P38: today's measurement recorded, with hypotheses H1 and H2 and the cheapest replay test and its rule.
- README: K89's result of record was added (Progress row; Next step 3 no longer says "no result"). Numbers checked against the run log.

## Owner-only (unchanged)
Q29 repo-settings; P16 owner-hold, plus P11, P14, P17 and P18 (owner-hold). K75 merged by the owner (PR #208, found by pr-sync 11-27).

## Open, in order
1. Review K98, K99, K95 and R93 when they reach review; then K100, then K101 by its rule.
2. Run P38's replay test (mechanical, a script) and act on its rule.
3. K86 (propose.yml arm; guard path, so the owner merges) plus adding tasks/test_drift.py to tests.yml.
4. Claude lane by value, then age: P33, P35, P5e, P5d, Q84, P39, P40, Q85.
5. Open PRs outside the lane: #268, #259, #253, #157.

## Spend
No paid API calls. Claude subscription only.
