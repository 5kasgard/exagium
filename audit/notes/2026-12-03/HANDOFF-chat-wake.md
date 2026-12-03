<!-- recorded_by: Claude Opus 5.5 / claude.ai chat · when: 2026-12-03 · kind: model-output + measured (tests, CI runs cited) · source: owner chat 2026-12-03 -->
# Handoff: chat 2026-12-03, n8n/Nod parked (P41) and deferred items made watchable

## Done
- **P41 filed and parked** (pilot 2a89a87), owner's request: n8n Community + Nod as mechanisms for some parts; report
  `audit/notes/2026-12-03/n8n-nod-fit.md` (first draft checked by an independent agent: 8 findings fixed before filing).
  Blind review (review.yml run 47094432683, both free models): **defer**, matching the parked state. Their "missing":
  credentials in n8n's DB vs the ledger, and whether Cloudflare Workflows approvals / Browser Rendering already cover the
  two unbuilt gaps. Both are already steps (0) and the alternatives list in P41's next step; nothing changed.
- **Wake conditions** for every deferred item (pilot 03a997d): Q27, Q32, Q50, Q53, Q91, P41 now carry `wake` lists
  (item-status triggers, filed-title regexes, and a 2027-01-02 backstop; 30 days is a guess, no revisit rate measured).
  Q27/Q32/Q50/Q53 had no date at all: `aged_from` set. Retro check: each regex matches 0-2 existing titles.
- **PR #349** (worker/backlog.py `wake_state`, 9 new tests, unit green): a met condition puts the item in a `wake` lane,
  flagged at once (exit 1; the dashboard's stale count via snapshot.py, unchanged); an unwatchable deferred item is an
  ORPHAN. Code review (review.yml run 47094427367): applied 3 nemotron points (zoneless-time TypeError, reproduced;
  missing status; exit-code test), rejected 2 gpt-oss points with evidence (returns are in the nested lane(); strict
  schema fails loud by design). **Not merged**: this session's merge call was refused by its permission layer; it waits
  for the owner or the next Claude shift (not a guard file; unit green).

## Not done / hypothesis
- AGENTS.md says queue data goes through queue_ops.py; filing a new item and adding fields has no queue_ops command, so
  both were hand edits validated by render.py (transition check run with main's transitions.py), as Q91 was filed.
- README not changed: no measured result this session.

## Open, in order
1. Merge PR #349. Until then the wake fields sit unread (harmless).
2. Unchanged from the 09:10Z shift: PRs #344, #347 (owner-only: guard-merge), then K144's drift test run.

## Spend
No paid API. Free: review.yml x2 (groq gpt-oss-120b, openrouter nemotron free), tests CI. Claude: this chat plus one
checking agent.
