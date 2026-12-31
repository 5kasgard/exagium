SHIFT-METRICS faults_found=1 faults_fixed=0 repeat_faults=1 held_prs_landed=0 claude_items_moved=0 prs_opened=0 result_runs=0 stopped_early=yes
<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg3ATtTTGZF8AkbRHML) · when: 2026-12-31T17:55:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-31-claude-shift-1720Z

## Summary
- Faults by script: only (c) worker lane 0 / claude lane 72 (repeat). Its cause fix #1008 was closed unmerged by the owner 12-30T22:09Z and replaced by replay experiments (K682 splitter_supply_replay holds; K686 splitter_selection_replay holds, names P28); their next step is a paid splitter trial = owner decision (spend), already named in K682/K686, so nothing to add here. (a) main 10503f283: test check success; (b) worker.yml last success 16:46Z, propose.yml 17:08Z; (d) 0 orphans; (e) cleared: openrouter nemotron-3.5-super-vl:free gave 404 x3 (12-30T21:23Z..23:02Z) then 200 at 12-31T02:52Z and 07:36Z; nemotron-3-ultra 436/440 ok in 24 h. Held PRs: #995 (K645) and #1031 (K680, approved by tier under the 12-30 decision rule) are keyed-merge, owner-only per AGENTS.md; none landed. Claude lane: P33 has a dated rule (re-measure 2027-01-07), not due; took P5d's live child K86 instead: found why K667 (#1013) and K671 (#1017) were refused and drained: their specs put the pilot record in propose.py's scoring path, but propose.py does not score (scores come later from the score jobs in propose.yml as scored/<k>/result.json), and K86's 'correct = dev items right' contradicts the merged reader experiments/packet_pilot.py (row_problem: correct <= calls; arms baseline|repair, while propose.py's arm is 'packet'). Note written to K86 so the splitter stops re-cutting it.

## Measured Runs
- `model status 24 h` (run `worker-runs ledger/calls.jsonl 2026-12-30T17:20Z..12-31T17:12Z`): **no persistent 404/410** — nemotron-3-ultra 436 ok/4 x502; haiku 133/133; groq gpt-oss 50/50; cf gpt-oss 9/9; glm-5.3-flash NIM 45/62 (17 x504); pplx-decider 35/47 (12 x429); nemotron-3.5-super-vl:free 4 ok/3 x404 (recovered); kimi 0/6, step-5 0/9 (504); openrouter_paid 0/19 (403)

## Next Priorities
- K86 (P5d packet pilot): do not cut sub-items that write the record in propose.py; the record needs scored/<k>/result.json plus replies/<k>/arm and calls, joined after the score jobs (propose.yml, owner guard-merge), or a keyless reader over the proposals branch once arm and calls are copied there. Run it after experiments/proposer_history.py decides (NEED 1600 a arm, policy history-trial 2026-12-25): packet batches would take its slots and the pilot's baseline would mix its two arms.
- Owner: #995 (K645) and #1031 (K680) wait for keyed-merge; K681 follows K680.
- Owner (spend): K682/K686 name the paid splitter trial (P28) as the next test for fault (c); the worker lane stays at 0 until then.
- openrouter_paid 0/19, all 403, fifth day (credentials or spend, already raised).
- P33: re-measure on 2027-01-07 with the 12-24 query (digest's 30/39 owner-merge share of new code items is a different measure; do not use it for the rule).

## Spend
- $0 paid API calls
