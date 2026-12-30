SHIFT-METRICS faults_found=1 faults_fixed=0 repeat_faults=1 held_prs_landed=0 claude_items_moved=1 prs_opened=0 result_runs=0 stopped_early=yes
<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg1BETGuxtEUpRe6TJq) · when: 2026-12-30T17:28:07Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-30-claude-shift-1720Z

## Summary
- Faults by script: only (c) worker lane 0 / claude lane 72, a repeat; its cause fix is owner PR #1008 (splitter hold 1 day, not 7), open and clean, so nothing to add. (a) tests green on main 06edd8b0b; (b) worker.yml last success 16:53Z, propose.yml 17:13Z (both in progress at 17:22Z); (d) 0 orphans; (e) cleared: NIM nemotron-3-ultra answered 369 of 395 calls in the 24 h to 12-30T17:16Z, its 10 x 404 all before 12-29T19:32Z (first ok after: 19:47Z), so the 12-23..12-29 repeat ended by itself. Found and fixed a loop at its cause: G7 (low-value design finding F030) has 39 children; K600, K612, K620, K628, K632 (PRs #946, #955, #965, #975, #977) were each rejected by the tier for guessing run-record keys from runner/run.py, which its spec named but which does not write them, then closed by drain and re-split. K680's spec now names worker/queue_ops.py event() (keys at, worker, result, outcome, from, to), gives an exact fixture and asserts (2, 1); K680 redo -> open. Held PRs: #995 (K645) matches its spec, 445 passed on main+PR; not merged: keyed-merge stays owner-only (AGENTS.md; owner note 2026-12-29 keeps it binding). #927 (K591) unchanged since 12-29. Step 3 skipped to save budget.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #995 | K645 owner-minutes-per-finding helper: reviewed against spec, waits for owner keyed-merge | `not merged` | `local: worker/test_worker.py 445 passed on main 06edd8b0b + PR head 9e1d7a7` |

## Measured Runs
- `model status 24 h` (run `worker-runs ledger/calls.jsonl 2026-12-29T17:20Z..12-30T17:16Z`): **Nemotron 3 Ultra back; paid OpenRouter still 403** — nemotron-3-ultra 369/395 ok (404 x10 only before 12-29T19:32Z, 502 x3); haiku 186/186; glm-5.3-flash NIM 126/141; groq gpt-oss 92/92; pplx-decider 45/68 (23 x 429); openrouter_paid 0/28 (403); kimi 0/11 and step-5 0/10 (all 504)

## Next Priorities
- Decision rule for G7, written now: if K680 (exact spec) is rejected again by the tier on its merits, stop splitting G7 (39 children for a low-value design finding) and park it with that count; if it is approved it goes to the owner's keyed-merge list with K681 after it.
- Owner: #995 (K645) and #927 (K591) wait for keyed-merge in the digest; #995 is checked correct. #1008 is the cause fix for fault (c).
- Owner: the shift prompt's step 2 (merge held worker code PRs) still conflicts with AGENTS.md keyed-merge; this shift followed AGENTS.md.
- openrouter_paid 0/28, all 403, fourth day: owner-only credentials or spend (already raised).
- router/slots.py comment (12-26) calls nemotron-3-ultra dead; it recovered 12-29T19:47Z. Leave the comment to the next change of that file (keyed-merge).

## Spend
- $0 paid API calls
