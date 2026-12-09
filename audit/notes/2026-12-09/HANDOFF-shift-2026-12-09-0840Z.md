<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfzEGz6xHD8Vw1ryqYp) · when: 2026-12-09T09:55:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-09-claude-shift-0840Z

## Summary
- Health: chains running (worker 36/40 success over 6.5 h), one idle failure on a changed fact (ERNIE free delisted) fixed at the register (PR #440). Drained the tier: K187 merged with a change (PR #422; skipped report by source: 3,849 = 1,930 invalid proposals, 1,707 no per-item scores, 139 unscored, 73 result files), K195 superseded by PR #438. K191's test built and frozen (PR #441 merged; needs the Groq key in decisions-probe.yml, guard PR #442). README Dec 9 row (PR #443, owner merges).

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #422 | K187 store skipped report (+ proposals by reason) | `4d83633f2` | `-` |
| #440 | facts: or-ernie-free false | `a45da336e` | `-` |
| #441 | K191 frozen reviewer cases + probe | `ff9e1aeb9` | `-` |
| #442 | decisions-probe.yml GROQ_API_KEY (owner-only: guard-merge) | `open` | `-` |
| #443 | README Dec 9 row (person merges) | `open` | `-` |

## Measured Runs
- `worker idle facts step` (run `48234366837`): **changed fact** — or-ernie-free registered true, now false; re-probed 08:45Z: only the paid variant listed; register updated (#440)
- `store/build.py on main+#422, local` (run `local 2026-12-09`): **3,849 skipped** — proposals not valid 1930, no per-item scores 1707, not scored 139, results folders 73
- `K191 freeze.py over worker artifacts since 12-01` (run `local 2026-12-09`): **a=8, b=11, c=10** — a matches the 12-08 independent count; 9 runs without artifact/verdict, 72 in no group

## Next Priorities
- Owner merges #442 (guard) and #443 (README); then dispatch decisions-probe.yml checker=review:k191-reviewer-context (40 calls a dispatch, commit rows.jsonl between) and act on probe.decide
- K188 (parked after 2 tries): ingest the 1,707 proposals with no per-item scores; now the largest actionable skipped source
- Free workers have no worker-lane item (lanes: worker 0, splitter 0); 55 stale items sit in the claude lane: turn the top ones into worker-sized items
- P34 line stays with the owner's chat (goedel1_diag experiment, kaggle fetch)
- Q29, P16: owner-only, unchanged

## Spend
- $0 paid API calls by this session (Claude subscription only; one Firecrawl scrape of Groq's rate-limit page)
## Health (measured 08:42-09:00Z, Actions API summarised by script)
- worker.yml: last 40 runs (02:12-08:37Z) 36 success, 1 failure (48234366837, 05:13Z: changed fact or-ernie-free), 2 cancelled (02:36Z, 02:39Z), 1 in progress. Idle logs of the 3 latest successful runs: no traceback or failed step.
- propose 38/40 success, 1 in progress, 1 queued (ghost 47900089528, harmless since #415); tier 40/40; tests 36/40 (the 4 failures are PR branches: worker/K194 x2, fix/kaggle-token-from-key, docs/readme-dec8; main green); review last ran 12-03; make-work 11-20.
- Fact fix: register value false with a `changed` note; checker 0 changed. reader-bake.yml's default list and router/bench3/decide.py still name the model (guard path / bench: a call fails at no cost; left).

## Lanes and flow (worker/backlog.py, queue at end of shift)
- Lanes: parked 147, claude 70, blocked 17, owner-only 7; worker 0, splitter 0, review 0. Orphans 0, stale 55 (claude lane), undated 0.
- 7-day flow: 93 created, 65 finished (12-08 22:40Z shift: 109 / 76). The backlog still grows about 28 a week.
- Fault seen, not fixed this shift: no item is in the worker lane, so the free workers only take what the idle generator/splitter makes; the code items they made this week (K186, K188, K193, K194) bounced on reviewer or tier rejects into parked. K191 tests the main cause.

## Decisions
- K187 confirm: PR #422 merged with one Claude-tier change (proposals grouped by reason, largest first; per-file lines printed 3,784 lines). store tests 25 OK, unit green.
- K195 solved: superseded by PR #438 (same frozen proof, phase 1, Lean errors, rule fixed first), merged by the owner 08:42Z.
- K191: step 1 built (PR #441). Route moved from experiments/ (keyless) to decisions-probe.yml review:<dir>; it needs GROQ_API_KEY (PR #442, owner-only: guard-merge). Recorded on K191 with outcome decide_open (status unchanged, open); strictly an owner outcome name, used here only to attach the note: next shift should prefer a run note without a move.
- Not touched: P34 / Kaggle line (the owner's chat was active on it at 08:40Z).
- No item with origin "new" was added, so no blind review was due.
