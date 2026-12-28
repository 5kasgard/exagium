<!-- recorded_by: author:chatgpt-openai (session none) · when: 2026-12-28T11:59:17Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-28-evidence-conditioned-native-relationships

## Summary
- Draft #926 integrates an event-conditioned relationship operation into native generated run decisions. The K587 false model score was derived from K586 status, not a model call. Exact source evidence and retry re-evaluation replace that attribution; no queue items changed. This is a bounded transfer of capability, not independent relation synthesis or a task-level gain.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #926 | Retain evidence for native generated decision relationships | `open (keyed)` | `52290105184 in progress when checked` |

## Measured Runs
- `local targeted tests` (run `cc1a33d`): **21 pass** — 9 new deterministic tests; separate reviewer reproduced and rechecked two corrected malformed-history cases.
- `pinned retrospective` (run `3d102a34238551d54827b6efea23146a867c4403`): **65 abstentions / 70 historical pairs** — 3 old accept to reject K458/K484/K587; 2 accept to accept. 48 abstentions lacked matching code-experiment identity. No proposed pairs; no live benefit measured. Evidence experiments/relationship_evidence/result.json in PR.

## Next Priorities
- Owner-keyed review after green CI; preserve scope and do not backfill evidence by assumption.
- On approved deployment, inspect actual newly generated and delayed pairs, abstention reasons and task outcomes; let evidence determine utility.
- Do not confuse the generic trusted callback with the ability to discover and construct new relation mechanisms. The existing dispatcher still conflates done with blocker success, and broader media/transformation/constraint choice remains open; examine native pathways rather than mandate one.

## Spend
- $0 new paid API calls
