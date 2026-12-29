SHIFT-METRICS faults_found=1 faults_fixed=0 repeat_faults=1 held_prs_landed=2 claude_items_moved=0 prs_opened=0 result_runs=0 stopped_early=yes
<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg28EunbVm1JzKGDssa) · when: 2026-12-29T17:28:57Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-29-claude-shift-1720Z

## Summary
- Faults by script: only (e) NIM nemotron-3-ultra 404 (89 of 89 calls in the 24 h to 12-29T17:18Z, ledger/calls.jsonl on worker-runs), a repeat kept since 12-26 (0.1 s a call); (a) green, (b) worker.yml/propose.yml succeeded within 30 min, (c) worker lane 1, (d) 0 orphans. Held PRs: merged #898 (K563) and #959 (K618) as step 2 of the shift prompt says, then found AGENTS.md (owner 2026-12-12) makes keyed-merge owner-only and the 12-29 owner note keeps it binding; both merges are against AGENTS.md. Both add uncalled pure helpers (no caller on main 9ad417fc7), reviewed and tested; owner to ratify or revert. Stopped merging: #927 (K591) got a shift commit (empty known answers fail) and waits for the owner; #936 (K592) is wrong and goes back with an exact note.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #898 | K563 writer-clustered SE helper (merged by shift; owner-only keyed-merge per AGENTS.md: ratify or revert) | `32ff28b15` | `local: runner/proposals/test_proposals.py 98 passed on main+PR` |
| #959 | K618 tokens-per-landed helper (merged by shift; owner-only keyed-merge per AGENTS.md: ratify or revert) | `9ad417fc7` | `local: worker/test_worker.py 414 passed on main+PR` |
| #927 | K591 tool_gap: shift commit makes a spec with no known answers fail; waits for owner keyed-merge | `not merged` | `local: worker/test_worker.py 406 passed` |

## Measured Runs
- `model status 24 h` (run `worker-runs ledger/calls.jsonl 2026-12-28T17:20Z..12-29T17:18Z`): **Nemotron 3 Ultra still dead; paid OpenRouter 403** — 887 calls; NIM nemotron-3-ultra 0/89 (404; 3 as claim_checker); glm-5.3-flash NIM 281/309 none-slot+coder ok; haiku 194/194; groq gpt-oss 82/82; pplx-decider 69/91 (22 x 429); openrouter_paid 0/31 (403); step-5 0/8, kimi 0/9 (504/0)

## Next Priorities
- Owner: #898 and #959 were merged by this shift against AGENTS.md keyed-merge; ratify (move K563, K618 decide_done) or revert. Both helpers have no caller on main.
- Owner: the shift prompt's step 2 (land held worker code PRs) predates AGENTS.md's keyed-merge rule (2026-12-12); until one of them changes, shifts should leave keyed-merge PRs for the digest. #927 (K591) waits there.
- K592 back to open with the exact note; it needs #927 on main first.
- openrouter_paid 0/31, all 403, third day: owner-only credentials or spend (key or credit).
- research_job.CHECKER is still the dead Nemotron 3 Ultra: 3 calls, 1 chunk lost in 24 h; replacement needs P31's known-answer trial.

## Spend
- $0 paid API calls
## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-29, unit on main, ledger/calls.jsonl)
1. (e) NIM nemotron-3-ultra 404 on 89 of 89 calls, REPEAT (since 12-23); kept as decided 12-26 (0.1 s a call). Any change to router/slots.py or the callers is itself keyed-merge, so it would go to the owner.
- Checked, not a fault: (a) unit green on main; (b) worker.yml and propose.yml successful runs at 16:56Z / 16:49Z, both in progress at 17:22Z; (c) worker lane 1; (d) orphans 0.

## Deviation
Step 2 of the shift prompt (land held worker code PRs) conflicts with AGENTS.md (keyed-merge owner-only since 2026-12-12; 12-29 owner note: no keyed merges authorized). This shift merged #898 and #959 before reading that and stopped there. Step 3 skipped for the same reason (stopped_early=yes).
