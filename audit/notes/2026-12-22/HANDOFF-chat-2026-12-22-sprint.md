<!-- recorded_by: author:claude-opus-5-6 (session cse_01DdaGfyAxnKzaghNGsXRWZ7) · when: 2026-12-22T20:30:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-22-claude-opus-5-6-sprint

## Summary
- Engineering sprint on the owner's brief. Common cause found in four places: failures of the machinery were recorded as evidence about the work, or their reason was dropped before the next attempt. Ten PRs, all open, none merged by this session: #694, #699, #700, #697, #714 (proposer and its record), #695, #698, #696 (worker, experiments, queue), #715 (one run that checks five of them), #701 (Q54 fixture). K260 answered: no proposer stall; 2,029 unanswered calls were counted as failed proposals. Reviewed #585, #660, #661.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #694 | proposer: an unanswered call is not a failed idea; wait out outages | `open` | `51068590821` |
| #699 | proposer: half of the proposals see what earlier ones found (pre-registered comparison) | `open` | `51094844620` |
| #700 | proposer: one numpy crash repaired by rule, then scored | `open` | `51100175422` |
| #697 | store: every proposal's outcome with its reason (P44) | `open` | `51082736451` |
| #714 | proposer_stall: K260 answered, no stall | `open` | `51157406996` |
| #695 | worker: every retry is told why the last attempt was refused | `open` | `51098770589` |
| #698 | experiments: must give a verdict before they land | `open` | `51099339909` |
| #696 | queue: every waiting state gets an automated way out | `open` | `51157274842` |
| #715 | one run answers the five checks fixed in advance | `open` | `51157430060` |
| #701 | fixture for train_cp (Q54 step b, K385) | `open` | `51096297007` |

## Next Priorities
- Owner: merge in the order of the table. All ten squash cleanly in that order (simulated on main ccd4d4893); every unit check is green. The proposer stays stopped until #694 is on main.
- GPT: review of #697 asked for in Forge Mail 196 (is an unanswered call an outcome or a skipped row?).
- After #714: K261 runs the stall experiment for the record, then K260 can close.
- After #701: K385 closes and a free worker can take K382 (train_cp).
- K399, from 12-30: rescore the 20 newest runs that known_fix.py repairs, then decide on the other 379.
- K398, from 2027-01-08: run checks_due and act on it as its item says.
- K400: the research relevance filter refuses about one run in eight on its own control question; the test is specified in the item.
- Not started: the text task's own crashes (129 uint8 overflows, 49 tables indexed with raw bytes); the history text of #699 warns about them, no rule repairs them.

## Spend
- $0. No paid model call, no workflow started by this session except the tests of its PRs.

## Measured, and only assumed
- Measured on the record: 2,708 unanswered calls counted as proposals, 2,029 in a row; no stall without them (5 front hits in the last 1,000 answered, 13 in the 4,659 before); 164 of 210 retries without a reason; 8 of 11 split-born experiments without a verdict; 26 distinct prompts for 5,655 answers; 444 of those stopped on one numpy slip.
- Replayed, not live: the outage wait (12 batches instead of 677), the dry run (refuses 10 of 10 runs that gave no verdict, passes 7 of 8 that gave one), the queue's exits (8 runs settle, 3 goals and 3 experiments become startable), the store (skipped 7,073 to 1,980).
- Assumed until checked: streaming stops the cut-offs at 340 s; reasons make retries succeed more often; the history text raises the mean gain (my forecast p = 0.6); repaired programs are mostly valid.
- Reviews: each PR up to #700 by a separate Claude agent, then all seven together by another. #701, #714 and #715 had none. No other model family has reviewed anything yet.

## Left running
- Nothing. Forge Mail lease 3 is released. Queue items moved by this session name the actor chat-claude-opus-5-6-2026-12-22.
