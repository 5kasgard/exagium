# Result (2026-12-26): too_blunt. No check goes live.

Plan and rule: `PLAN.md`, commit 133e1a0, pushed before the test half was scored. No model was called to score anything.

| | Attempts saved | Useful jobs blocked | Other jobs blocked | Verdict |
|---|---|---|---|---|
| Rule asks for | at least 20% | at most 5% | at least twice the rate of the useful ones | |
| Test half, as planned (`score.py`) | 23.7% (89 of 375) | 12.8% (5 of 39) | 31% | too_blunt |
| Test half, labels mended (`relabel.py`) | 23.7% | 10.3% (3 of 29) | 30% | too_blunt |
| Development half, labels mended | 25.2% (95 of 377) | 8% (2 of 25) | 29% | too_blunt |

**Why there are two scorings.** A separate reviewer (Claude Sonnet, blind to my labels) agreed on 6 of 10 sampled labels and found four faults in "useful": work marked
superseded counted as landed, uses were matched by name alone, a docstring edit counted as a change, and an experiment's older verdict counted. With
only the disputed blocked jobs relabelled the verdict could have become adopt, so all jobs were relabelled by the same mended script. The second
scoring was made after the first was seen. The counts are small: one or two jobs more or less move the middle column by 3 to 7 points.

**The query check was wrong.** It flagged 34 of 177 jobs. The reviewer read 8 of them: none could be answered by one query on stored records.
The check for known kinds of fix flagged none. What was said in chat on 25 December ("many could probably be one database query") is not supported.

**Seen on the way, exploratory** (345 settled jobs, 752 attempts)
- The worker landed 81 of the jobs, and the work of 41 of them is used today. Others were split, refused, closed or landed by hand.
- Attempts ended as: a PR 269, refused by the reviewer 160, tests failed 135, no edits 120, no reply from a coder 34, other 34.
- First attempts: 291 made, 43 landed, 23 of those used today (8 in 100). All later attempts: 461 made, 32 landed, 13 used (3 in 100) (`retry.py`; six more
  landed with no attempt on record). A hypothesis for a new test: after one failed attempt, change something (the split, the facts given, the tool)
  instead of asking again. Jobs that need a second attempt may simply be harder, so this does not show that retries are the cause.

**Limits:** the checks read the text of a job as it stands today without its "previous attempt" note, not the text as first filed. A function that nothing uses today may
be used later. A use through a computed name is missed.
