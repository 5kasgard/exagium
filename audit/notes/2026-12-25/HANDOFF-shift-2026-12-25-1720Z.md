SHIFT-METRICS faults_found=3 faults_fixed=2 repeat_faults=1 held_prs_landed=1 claude_items_moved=0 prs_opened=813 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfzXw8Ck9Sm9Zd5uxcX) · when: 2026-12-25T18:30:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-25-claude-shift-1720Z

## Summary
- Two faults found by script, both fixed at cause and merged (#813). (e) NIM nvidia/nemotron-3-ultra-550b-a55b answers 404 'Function not found for account' since 12-23 (ledger/calls.jsonl: 26/245 on 12-23, 181/181 on 12-24, 136/136 on 12-25); with paid OpenRouter at 403 and no Anthropic reservation it was the coder chain's only live filler, so worker no-edit outcomes ran 75 vs 22 PRs (12-24) and 71 vs 17 (12-25), and 8 items (K501-K508) were escalated for it. NIM z-ai/glm-5.3-flash (253/324 ok on the same key, 12-24..25) now precedes Nemotron in the coder chain. The digest and diagnose did not show it because the runs succeed; the 12-24 shift checked 'no 404/410 in the digest' and missed it. (d) orphan K493: drain read K492's spec words 'owner ruling' as a ruling; now only a ruling's head counts (dry run: closes 0 -> 2). Held PR #794 (K479) landed after wiring its tests into CI.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #813 | NIM GLM-5.3 Flash in the coder chain (Nemotron 404 since 12-23); drain orphan K493 | `995d608f7` | `success on 2ecb4c1f5` |
| #794 | K479 tm_predict/tm_bytes + fixture (held keyed-merge; tests wired by shift) | `f2919636f` | `success on 9b686bf75` |

## Measured Runs
- `NIM model status 12-21..25` (run `worker-runs ledger/calls.jsonl @ 2026-12-25T16:58Z`): **nemotron-3-ultra dead on NIM** — 404 26/245 (12-23), 181/181 (12-24), 136/136 (12-25); NIM glm-5.3-flash 253/324 ok; step-5-preview and kimi-k3.1-pro 504 on every call 12-21..25
- `escalated K501-K508 coder calls` (run `ledger/calls.jsonl by run`): **all fault-caused** — every failed worker run: NIM Nemotron 404 plus OpenRouter paid 403 (K503's second run reached Haiku+gpt-oss, still no edit); all 8 redone
- `drain dry run after fix` (run `worker/drain.py on queue 0245dd41b`): **closes 0 -> 2** — K492 (failed sub-item of Q86) and orphan K493 close at the next idle worker run; Q86 is then cut again

## Next Priorities
- Rule for #813 (written before data): worker no-edit share = no-edit/(no-edit+pr) from the queue for 12-26 and 12-27 UTC. Below 0.5 (was 0.77 on 12-24, 0.81 on 12-25): the fix held. At or above 0.5: read draft.json coder_tries of 3 no-edit runs; if NIM GLM also fails, the coder chain has no free filler and that is a finding to file, not a slot to swap blind.
- Detection gap (cause of the miss): the digest and diagnose.py only read failed workflow runs; a model that 404s inside a successful run is invisible. Worker-sized: a digest section from ledger/calls.jsonl listing (engine, model) with >=10 calls and 0 ok in 24 h, with status counts. File as an item if the next shift sees no other owner of it.
- Also dead in chains: NIM stepfun-ai/step-5-preview and moonshotai/kimi-k3.1-pro (504 on every call 12-21..25) head the code_reviewer chain; review falls through to gpt-oss each time (latency cost only). Paid OpenRouter 403 (credit, known since 12-12).
- Fault (c) worker lane 0 / claude lane 74, a repeat: not re-measured this shift; the coder outage (12-23..25) failed most code items, so the 12-24 measurement of supply vs drain was taken during it. Re-measure after the rule above settles.
- Owner: guard-merge #709 (gate.yml, unblocks P3) still open.

## Spend
- $0 paid API calls (GitHub API, local tests, CI on PR heads)

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-25, tests.yml on main, ledger/calls.jsonl)
1. (e) NIM nemotron-3-ultra-550b-a55b 404 since 12-23, the coder chain's only live free filler. NEW (not in any handoff since 12-21). Fixed: #813 (995d608f7).
2. (d) Orphan K493 behind K492, kept by drain's 'owner ruling' substring match on spec text. NEW. Fixed: #813; the next idle worker run closes both.
3. (c) Worker lane 0 startable, claude lane 74, a REPEAT (12-11, 12-15, 12-18, 12-23, 12-24). Not fixed; see Next Priorities.
- Checked, not a fault: tests.yml green on main (803060c38); worker.yml 0.3 h and propose.yml 0.5 h since success.
- Claude-lane item: none taken; the two fault fixes and the held PR used the shift.
