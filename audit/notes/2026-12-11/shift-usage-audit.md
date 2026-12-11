# Shift usage audit and change (owner, 2026-12-11)

Owner: shifts often ran after his Claude limit was hit, or used the last of it.

Baseline, 2026-11-26..12-10 (30 scheduled shifts; script over queue runs + git log, 2 h after each fire):
- 13 of 30 left no queue move and no commit (clusters 11-27..12-01 and 12-06..12-08).
- A separate Haiku agent classified the 16 shift handoffs: 172 actions, M (script could do) 67 = 39%,
  R (routine review) 48 = 28%, J (strong model, durable value) 43 = 25%, N 14 = 8%. 9 of 9 sampled J PRs verified merged
  (#213 #294 #322 #344 #355 #371 #423 #453 #463).
- Recurring faults fixed by hand: chain stalls x4 (#213 #294 #344 #415), empty worker lane x4, delisted free model x3.

Change (approved by the owner): shift once nightly 03:20 Brisbane (was 08:41 and 18:41); prompt reads state from free
scripts (shift_brief, backlog, daily digest), fixes faults at cause, at most one claude-lane item, leaves routine review
to the Haiku tier, writes a SHIFT-METRICS first line. Q98 filed: can a free model do the make-worker-sized step.

Measurement: one-shot scheduled task 2026-12-18 09:20 Brisbane with a pre-registered rule
(keep if blank fires <= 1/7 and J per shift >= 2.0 with M share <= 20%); writes audit/notes/2026-12-18/shift-change-measure.md.

## P38 measured (2026-12-11 ~00:30Z)
- **Splitter output since PR #468:** 13 worker-sized sub-items (K208–K220), against 0 startable items in the 10 days
  before the fix.
- **Outcomes:**
  - 1 merged (K216, PR #481);
  - 1 PR in review;
  - 4 code PRs held, because the Haiku tier may merge experiments only;
  - 7 failed with "no accepted edit" (the Q100 waste class);
  - 1 experiment invalid.
- **Next bottleneck:** edits the worker cannot apply, and code PRs waiting for a merger.
- **Proposed to the owner:** let the nightly shift land up to 5 held code PRs. It is not applied yet: changing the
  scheduled task needs the owner's OK.
