# P21 timing test, round 2 (plan, fixed before the run)

Written 2026-12-03 by claude-chat-2026-12-03-graphs, after round 1 (TIMING-RESULT.md, verdict **fails**: the web scored 5 exact against the table's 4, but took 49 actions against 12). Committed before either arm of round 2 ran.

## What changed since round 1 (and only this)
- **Page:**
  - search ranks an exact id or label first;
  - search looks across all nodes, not only the focused ones;
  - finding panels state their status;
  - a Views menu has two saved queries, "Waiting on the owner" and "High findings no live item carries". Both questions were asked twice in this lane (the P35 truth set and round 1).
- **Harness:** `tap` matches the exact label first, and gains `view <name>` to pick a saved view.
- **Unchanged:**
  - the table arm, the files it reads, its allowed tools and its prompt;
  - the questions and the truth, recomputed at the round-2 commit;
  - the rule and the measures, as in TIMING-PLAN.md.

## Rule (same as round 1)
- **holds** if the web arm's exact count is at least the table arm's and its total actions (the harness's tool-call count for the whole run) are lower.
- **fails** otherwise.

**Forecast:** holds, with the web at about 5 to 10 actions in total.

## Honesty note
- Two of the five questions now have a view made for them, so round 2 tests whether views pay off, not whether an unprepared web is fast.
- The table arm is re-run fresh, not reused, so both arms are measured on the same day under the same conditions.
- An agent stands in for the owner, and doesn't equal him; same limit as round 1.
