<!-- recorded_by: author:claude-opus-5-5 (claude.ai chat, The Forge project) · when: 2026-12-16T06:45Z · kind: handoff (hand-written; closeout.py needs a delta with author cards this chat does not have) -->
# Handoff: Claude chat 2026-12-16, whole-system refresh and wiring

## Measured (scripts over queue.json at 090bb22 and worker-runs:ledger/calls.jsonl, 12,336 calls; provenance.py at main b40b3451a)
- Where worker calls go (3,336 joined): research no_claims 25%, code failed 21%, code guard_blocked (reviewer refused every edit) 14%, code redo 6%, code resplit 5%; verified passes 20% (code 7%, research 13%).
- Code runs: 591, verified 71 (12%). 1-11 Dec 34 of 258 (13.2%); 12 Dec on 1 of 59 (1.7%) after the paid OpenRouter credit ran out (`paid-outage-code-pass.md`, independently reviewed; verdict fragile while K250/K253 are open).
- What the worker is asked to do: of 259 code items ever made, 8 touch product code, 157 the system's own machinery, 94 experiment or mixed.
- What cannot be worked at all: 94 open items have no job type; 70 sit in the claude lane, oldest 25 days (P3, P5d, P5e, Q63-Q81...), "split tried: not worker-sized".
- Proposer: 0 front hits in the last 1,000 (S1-01 SWITCH, run 49716686039), but the base rate is 13 in 4,694, so P(0 in 1,000) ≈ 0.06 by chance: not yet evidence of a stall (K260 decides).
- Main-branch output since 1 Dec: free workers 53 commits / ~2,400 lines (cards, machinery); Antigravity chats 26 / ~12,000 (experiments, store). Lines are a weak measure; the gap in kind is the point.

## Done
- PR #544 reviewed by a separate agent: no crash on a missing outcomes file, paid filter kept, actor renames safe. Two issues: bad-shaped outcomes crash the draft (fixed in #546), and with PAID_FALLBACK=1 the cost model ranks paid fillers ahead of Cloudflare's free quota in reader/drafter/code_reviewer (owner decision: spend policy; moot while the key is 403). #544 was merged by the owner during the review.
- PR #546 (open, non-guard): research no_claims now records per-stage counts in the run record (sources, reader claims, script kept/dropped, checker kept), so the 25% loss can be diagnosed after artifacts expire; slots.chain() falls back to the static order on bad-shaped outcomes (test fails without the fix); README "Who does what" coding row now states the measured verified-pass counts.
- Queue (832ef90): K260/K261 proposer-stall experiment (rule fixed: chance / validity / exhaustion / harder front), R160 harness research, P45 agentic-worker pilot (rule fixed: harness passes >= 2 of 4 product items and the current worker <= 1). All origin follow-up, batch B3 with P5d/P5e.
- Corrected my own note: guard_blocked is reviewer refusal, not guard-path edits; the coder chain puts paid DeepSeek first.

## Open, in order
1. Owner (spend): coder fallback while OpenRouter is empty: Haiku 5.5 on the Anthropic key (~$0.004 per coder call at the median 10.4k in / 6.3k out) or the Cerebras/Gemini credit, via S1-08, with code review on a different family (Haiku is the tier reviewer). When topping up OpenRouter: a separate capped key for the Forge.
2. Owner (spend policy): should the selector ever rank a paid filler ahead of a free one (reader/drafter/code_reviewer)? Today's cost model does, when PAID_FALLBACK=1.
3. After #546 lands: read the stage counts of the next ~30 no_claims runs; the losing stage decides the research fix (search vs reader vs quote check vs checker).
4. Headline counts: QUEUE.md and the Exagium connector still show raw "done" (485), of which 131 were closed by the drain script (epistemic_hygiene_audit 49716676666). Not changed here.
5. P45 is the structural fix for "real work only comes from chats": it needs R160 first, then a keyed workflow path (a person merges).

## Running
- Scheduled checks already set: PR #488 measurement (2026-12-16 09:47Z), nightly-shift measurement (2026-12-18). Nothing new started.

## Spend
- $0 paid API calls from this chat's work (agents ran inside the chat session).

## Evening update (2026-12-16 ~10:10Z)
Merged by Claude (non-guard, unit green): #546 (research stage counts; selector fail-soft), #548 (circuit breaker: pools whose recent calls all failed go last, 1-in-10 probe). Merged by the owner: #544, #547 (Haiku coder).
Open, owner merge (guard paths), each with tests that fail without the change:
- #549 split: outcome -> goal. Re-plan a parent as soon as a sub-item finishes; a failed item with no parent becomes its own goal. Replay on the live queue: splitter candidates 0 -> 22.
- #550 ledger: department budgets (guarantees paced by the UTC day left, from ledger/budget.json on worker-runs = the measured status quo), a whole-system dollar cap, refused (4xx/5xx) calls not billed (openrouter_paid booked $0.15-0.24/day for 403s on 12-15 Dec), use kept by department. Independently reviewed; 3 issues fixed.
- #551 queue_ops.save restores the queue when render refuses. Cause: my own error, a refused queue committed and pushed twice this afternoon (fixed within minutes; 3924a4b reverted by 2022ffd); other writers' saves failed for ~3-4 min.
Queue: K260/K264 re-cut under the 80-line gate (drafts measured 98-192 lines), K265/K266 carry the rest; P26 restarted on the four public repos (Axiom excluded by construction: anonymous fetch can't read a private repo), K267 fetch, K268 index; K269/K270 budget reallocation by measured value (rule fixed before use).
Measured: change size does not separate chat from worker success (chat median 43 lines); spec features don't predict worker success (10-15% regardless); which option answered does (paid 19% vs free 3%). Recorded in vision-capability-loop.md.
Next, in order: (1) goal completion: nothing but a person or chat ever marks a parent done, so dependents (K261 on K260) stay blocked; (2) K269/K270; (3) P45 and R160 (research found no claims twice: the quote check dropped all 3 reader claims, stage counts in the run record).

## Late update (2026-12-16 ~10:30Z)
Merged by the owner: #549 (outcome -> goal), #550 (department budgets), #551 (queue save restores on refusal), #552 (script repair before the second review). Scheduled: re-measure #488 + #552 on 2026-12-27 00:37Z (trig_015X1FHN7i6eTiM2Yuj6W1oF).
Open, owner merge: #553 goal completion (judge sees every sub-item and the full next step; three controls incl. partly-done; rejected goals wait). Independent review found the first version would likely have closed P20e, P9 and P26c wrongly; fixed before the PR.
Found: K264's 09:44 draft was clean and approved, then failed the repo's experiment contract (every experiments/*.py needs PLAN/run/rule; run 49767072761) because my spec asked for a helper module there. K264/K266/K262 re-cut onto one experiment file. Hand-filed items bypass split.check(); worth a render-time check (not filed yet).
