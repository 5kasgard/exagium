<!-- recorded_by: author:claude-opus-5-6, author:claude-opus-5-6 (session cse_01DdaGfyAxnKzaghNGsXRWZ7) · when: 2026-12-23T01:10:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-22-claude-opus-5-6-sprint

## Summary
- Engineering sprint on the owner's brief. Common cause found in four places: failures of the machinery were recorded as evidence about the work, or their reason was dropped before the next attempt; and coders guessed what a script can look up. Eleven PRs. Merged by the owner on 12-22: #694 (the proposer, stopped since 12-21, runs again) and #697 (its last three commits, after GPT's review, are by another Claude session). Open: #699, #700, #714 (proposer and its record), #695, #698, #696, #718 (worker, experiments, queue), #715 (one run that checks six of them), #701 (Q54 fixture). K260 answered: no proposer stall; 2,029 unanswered calls were counted as failed proposals. Q100 answered: 1 of 939 failed worker attempts carries an answer. Reviewed #585, #660, #661, #720.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #694 | proposer: an unanswered call is not a failed idea; wait out outages | `38caa32e6` | `51068590821` |
| #697 | store: every proposal's outcome with its reason (P44) | `802751fc3` | `51187275057` |
| #699 | proposer: half of the proposals see what earlier ones found (pre-registered comparison) | `open` | `51209291705` |
| #700 | proposer: one numpy crash repaired by rule, then scored | `open` | `51209453072` |
| #714 | proposer_stall: K260 answered, no stall | `open` | `51157406996` |
| #695 | worker: every retry is told why the last attempt was refused | `open` | `51098770589` |
| #698 | experiments: must give a verdict before they land | `open` | `51099339909` |
| #696 | queue: every waiting state gets an automated way out | `open` | `51157274842` |
| #718 | worker: names, imports and calls looked up before a review (Q100) | `open` | `51208953964` |
| #715 | one run answers the six checks fixed in advance | `open` | `51184605024` |
| #701 | fixture for train_cp (Q54 step b, K385) | `open` | `51096297007` |

## Next Priorities
- Owner: merge the nine open PRs in the order of the table (#699 before #700; the rest in any order). All squash cleanly in two opposite orders on main 802751fc3; every unit check is green.
- After #718: K407, the free test of the reviewer with looked-up facts (108 Groq calls, three dispatches of decisions-probe.yml). The session's permission check refused to start it from the unmerged branch.
- K408: the tier refuses 67% of the PRs that passed tests and review, and its single verdicts are noisy. Needs 40 decisions read by someone other than Claude, then a rule fixed in the item.
- K403 (PR #720): its three model ids are invented; the real ones are in the item's note.
- After #714: K261 runs the stall experiment for the record, then K260 can close.
- After #701: K385 closes and a free worker can take K382 (train_cp).
- K399, from 12-30: rescore the 20 newest runs that known_fix.py repairs, then decide on the other 379.
- K398, from 2027-01-08: run checks_due and act on it as its item says.
- K400: the research relevance filter refuses about one run in eight on its own control question; the test is specified in the item.
- K409, from 2027-01-15: drafts just over 80 changed lines, once 20 refused texts are on record.
- Not started: the text task's own crashes (129 uint8 overflows, 49 tables indexed with raw bytes); the history text of #699 warns about them, no rule repairs them.

## Spend
- $0 on the repository's providers. No paid model call and no workflow started by this session except the tests of its PRs.

## Measured, and only assumed
- Live since #694 landed (2026-12-22 22:26Z): the proposer had been stopped since 12-21 08:07Z and has run since 22:34Z; 24 of 24 calls answered in its first eight batches, 14 proposals valid, no front hit yet. Too few to say anything about cut-offs (its rule needs 200 calls).
- Measured on the record: 2,708 unanswered calls counted as proposals, 2,029 in a row; no stall without them (5 front hits in the last 1,000 answered, 13 in the 4,659 before); 164 of 210 retries without a reason; 8 of 11 split-born experiments without a verdict; 26 distinct prompts for 5,655 answers; 444 of those stopped on one numpy slip; 1 of 939 failed worker attempts carries an answer.
- Replayed, not live: the outage wait (12 batches instead of 677), the dry run (refuses 10 of 10 runs that gave no verdict, passes 7 of 8 that gave one), the queue's exits (8 runs settle, 3 goals and 3 experiments become startable), the look-up (a defect in 85 of 499 refused or failed drafts, 0 of 93 merged; agrees with real imports of all 142 experiments and 599 test files, except 3 the drafts exempted themselves).
- Assumed until checked: streaming stops the cut-offs at 340 s; reasons make retries succeed more often; coders repair what the look-up tells them; the history text raises the mean gain (my forecast p = 0.6); repaired programs are mostly valid.
- Reviews: each PR up to #700 by a separate Claude agent, then all seven together by another; #718 by another, which asked for changes (all made). GPT reviewed #697; a second Claude session made the changes. #701, #714 and #715 had no review.

## Blocked
- Starting `decisions-probe.yml` for `review:q100-facts` on the branch of #718 was refused by the permission check of this session. Not tried by another way. It can start from main once #718 has landed (K407).

## Left running
- Nothing. Forge Mail lease 4 is released. Queue items moved by this session name the actor chat-claude-opus-5-6-2026-12-22.
