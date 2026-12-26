# Would a second answer of the same checker save good changes?

Fixed 2026-12-26, before the first shadow answer. From the merge of the shadow on (worker/tier.py, `second_look`), a refused change is put to the same model
once more, unchanged (at most 3 a run). The answer is printed in the log of the tier run ("SECOND-LOOK {...}"), not in the event note, which has readers. Nothing follows from it.

**When** 30 refusals have a second verdict, or on 2027-01-09, whichever comes first: a separate reader, blind to both verdicts, reads every change whose second answer
was "approve" and as many whose second answer was "reject" (drawn by hash), in the repository, by the criteria of `PLAN.md`.
**Rule.**
- adopt (a change is merged when either answer approves; paths only a person merges stay as they are): at least 8 second approvals, at least 90% of them good, none harmful.
- does_not_help: fewer than 8 second approvals in 30 refusals.
- too_mild: otherwise.
