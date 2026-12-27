SHIFT-METRICS faults_found=2 faults_fixed=0 repeat_faults=2 held_prs_landed=0 claude_items_moved=1 prs_opened=891,892,893 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfykWPwwdmK4kqvyqbi) · when: 2026-12-27T18:05:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-27-claude-shift-1720Z

## Summary
- Faults by script: (c) worker lane 0 / claude lane 72, 8th repeat: the planned read of the splitter's rejections found none to read (split.json is not uploaded; per-parent reasons print only when no parent yields a sub-item), so #892 prints each parent's verdict every run, with a rule for reading 24 h of them. (e) NIM nemotron-3-ultra 0/121 (404), repeat, left (0.1 s a call). Shift 12-26's pre-written rule fired: NIM step-5 and kimi 0 of 6 each (all 504, ~302 s) -> moved behind gpt-oss in the code reviewer chain (#891). Claude-lane P33: its splitter looped 7 sub-items on an impossible spec (only engines.call/slots.call/anthropic_call, while propose.py calls engines.compat_call and the worker jobs slots.run); #893 adds both names, K558 solved. No held worker PRs: #887-#890 are unjudged because tier has no Claude budget left today (tier run 52131376939), not held.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #891 | code reviewer chain leads with gpt-oss (NIM step-5/kimi 0 of 13, all 504) | `290207df5` | `success 52144981519` |
| #892 | splitter: print each parent's verdict every run (fault (c) evidence) | `7fa304263` | `success 52145639019` |
| #893 | P33: call-site list covers the propose and worker keyed jobs | `9cab27b82` | `success 52145932283` |

## Measured Runs
- `model status 24 h` (run `worker-runs ledger/calls.jsonl 2026-12-26T17:04Z..12-27T17:03Z`): **step-5/kimi still dead; rule met** — NIM step-5-preview 0/6, kimi-k3.1-pro 0/6 (all 504, median 302.1 s); nemotron-3-ultra 0/121 (404); glm-5.3-flash 195/270 (62 x 504, median 263 s); haiku 159/159; groq gpt-oss 53/53; cloudflare gpt-oss 20/20; pplx-decider free 63/111 (48 x 429); openrouter_paid 0/72 (403)
- `splitter rejection read` (run `worker 51984482977 idle job log`): **no reasons logged** — P7f, Q63 marked split_tried at 17:46:10Z; the log shows only 'proposed [K539, K540, K541]'
- `P33 sub-item loop` (run `queue a pilot 2767b134a`): **impossible spec** — K502, K519 (#839 held), K528, K530, K544, K545 failed or no accepted edit; K558 escalated; propose.py:332 uses engines.compat_call

## Next Priorities
- Rule for #892 (written before data): from the 'split: verdicts' lines of 24 h of worker idle jobs, classify parents marked split_tried. >= 50% check() refusals -> fix check() or the prompt's file guidance; >= 50% model empty replies -> the items' next-step text needs a worker-sized spec; else both, by count.
- #887-#890 (K559, K555, K560, K562) wait for tier's next Claude budget (no budget at 15:37Z 12-27). If still unjudged by the next shift, check tier's cap use (0.2648 of 0.3 USD used or held) before landing them by hand.
- #813 no-edit rule (from 12-25): read the no-edit share for 12-26 and 12-27 from the digests (12-27 digest not yet out at 17:20Z).
- research_job.CHECKER is still the dead Nemotron 3 Ultra; replacement needs P31's known-answer trial, worker-sized as a spec.
- openrouter_paid 0/72, all 403: if it continues, owner-only: credentials or spend (key or credit), not checked this shift.
- Owner: nothing owner-only this shift.

## Spend
- $0 paid API calls
## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-26, tests.yml on main, ledger/calls.jsonl)
1. (c) worker lane 0 / claude lane 72, REPEAT (8th). Not fixed: the evidence the 12-26 shift planned to read is not logged; #892 logs it from now on, with its rule in Next Priorities.
2. (e) NIM nemotron-3-ultra 404 on 121 of 121 calls, REPEAT; kept in chains (median 0.1 s a call), as decided 12-26.
- Checked, not a fault: (a) tests.yml green on main (3df4ce0c3, run 52111420872); (b) worker.yml and propose.yml last success 2026-12-27T16:58Z / 16:55Z (in progress at 17:21Z); (d) orphans 0.
