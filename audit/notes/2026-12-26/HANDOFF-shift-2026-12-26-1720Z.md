SHIFT-METRICS faults_found=2 faults_fixed=0 repeat_faults=2 held_prs_landed=1 claude_items_moved=1 prs_opened=859 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfy79LdbwbHv1hqnYJS) · when: 2026-12-26T17:40:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-26-claude-shift-1720Z

## Summary
- Faults by script: (e) NIM nemotron-3-ultra-550b-a55b still 404 on 118 of 118 calls in the 24 h to 2026-12-26T17:04Z (worker-runs ledger/calls.jsonl), left in the drafter, reviewer, coder and reader chains, the proposer's first model and research_job.CHECKER. Measured cost of the 404s: median 0.135 s, 17 s total, so no slot change; but every research card credited it with checking claims although the decision model decides (since P31), so cards named a checker that never answered: fixed (#859). (c) worker lane 0 / claude lane 73, a repeat (7th): measured, not fixed (see Next Priorities). Held PR #815 (K505, keyed-merge, not a guard path) landed. Claude-lane Q95 closed: its own close condition (one weekly whole-audit issue shows the gravity reading) is met by issue #689.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #859 | research cards: name the model that kept the claims (decider, not the dead NIM majority) | `48c0a3a61` | `success 51982645202` |
| #815 | K505 digest.no_human_trend (held keyed-merge; landed by shift) | `dc2e26b51` | `success 51835407764` |

## Measured Runs
- `model status 24 h` (run `worker-runs ledger/calls.jsonl 2026-12-25T17:20Z..12-26T17:04Z`): **Nemotron 3 Ultra dead, cheap; step-5/kimi dead, dear** — NIM nemotron-3-ultra 0/118 (all 404, median 0.135 s); NIM glm-5.3-flash 228/278 (35 x 504); haiku 143/148; groq gpt-oss 51/51; NIM step-5-preview 0/7 and kimi-k3.1-pro 0/7, all 504 at a median 302 s, 2,115 s each in worker runs (code_reviewer heads); openrouter_paid 0/44 (403)
- `claude lane by splitter eligibility` (run `queue a47519492 + worker/split.py`): **supply-limited, splitter live** — open items outside worker jobs: 36 splittable but judged not worker-sized within 7 days, 31 not splittable by type (owner_action 6, sandbox_or_workflow 6, held 5, doc_change 3, review 3, analysis 3, already_done 2, other 3), 11 busy with sub-items; splitter proposed K511-K537 from G7, P26a, P33, Q93, Q103, Q105 on 12-26
- `Q95 close check` (run `whole-audit.yml 50957785021, issue #689, ci-runs audit/periodic/2026-12-22.json`): **reading shown; drift_fires true** — gravity_7d: ops net +5,310, core net +3,045, results 5 of 44 closures (0.114), fires false, drift_fires true

## Next Priorities
- Rule from 12-25 for #813 still pending: worker no-edit share no-edit/(no-edit+pr) for 12-26 and 12-27 UTC, below 0.5 = held. Read it from the 12-27 and 12-28 digests.
- code_reviewer heads NIM step-5-preview and kimi-k3.1-pro: 0 of 14 calls in 24 h, each a 504 at about 302 s (about 10 min per review that reaches them). Cheapest test, rule first: if the 12-27 ledger still shows 0 ok of >=5 for each, move both after the gpt-oss fillers in router/slots.py; if either answers >=1 in 5, keep the order.
- research_job.CHECKER is the dead Nemotron 3 Ultra: when the decision model fails, the majority gets no votes and the card has no claims (no false claims, lost cards). A replacement needs a known-answer trial (P31's 6 known answers); worker-sized as a spec.
- Fault (c), 7th repeat: the worker lane is empty because sub-items are taken as fast as the splitter makes them (55 of 100 worker runs found no ready item, digest 12-26) and 36 splittable goals were judged not worker-sized within 7 days. The lever is the splitter's acceptance on those 36, not more claude-lane items by hand: next shift, read the splitter's rejection text for 3 of them in worker logs before changing anything.
- Q95's reading: drift_fires true (ops outgrows core, 0.114 result share) is input for P42 (where to aim).
- Owner: nothing new owner-only this shift.

## Spend
- $0 paid API calls (GitHub API, local tests, CI on PR heads)

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-26, tests.yml on main, ledger/calls.jsonl)
1. (e) NIM nemotron-3-ultra 404, REPEAT of 12-25 (coder chain moved then; it stays in drafter, reviewer, coder, reader, the proposer and CHECKER). Not removed: the 404 costs 0.135 s a call. Its side effect, cards crediting it with checks it never made, fixed by #859.
2. (c) worker lane 0 / claude lane 73, REPEAT (12-11, 12-15, 12-18, 12-23, 12-24, 12-25). Measured, not fixed: see Measured Runs and Next Priorities.
- Checked, not a fault: (a) tests.yml green on main (5ec4314a6 and PR heads); (b) worker.yml 0.3 h, propose.yml 0.4 h since success; (d) orphans 0.
