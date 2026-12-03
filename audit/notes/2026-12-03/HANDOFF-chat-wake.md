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
  schema fails loud by design). **Merged** as main a62303d (this session's own merge call was refused by its
  permission layer; merged by the owner).

## Not done / hypothesis
- AGENTS.md says queue data goes through queue_ops.py; filing a new item and adding fields has no queue_ops command, so
  both were hand edits validated by render.py (transition check run with main's transitions.py), as Q91 was filed.
- README not changed: no measured result this session.

## Open, in order
1. Unchanged from the 09:10Z shift: PRs #344, #347 (owner-only: guard-merge), then K144's drift test run.
2. Q95 (ops-lines vs results indicator, value high) and Q93/Q94 (script-only counts) are in the Claude lane: no job type
   fits them yet.

## Spend
No paid API. Free: review.yml x2 (groq gpt-oss-120b, openrouter nemotron free), tests CI. Claude: this chat plus one
checking agent.

## Later the same chat: outside review (Gemini, relayed by the owner), checked against the repo
- Confirmed: ops code ~14,015 lines + 5,094 workflow lines vs core ~9,297 (non-blank, a62303d); 126 sys.path.insert;
  no packaging; 867 commits; 8 of 54 workflows idle over 14 days. Wrong or overstated: loop.yml is not dead (26 Nov);
  deploy workflows have no code refs but are the only deploy path; pick-arm/reader-bake/probe-youtube serve live modules
  or open P7b; spoof5 was invalid by its own rule (P34), not a catch; its K147 design mostly restates K147.
- Filed (origin review, follow-ups): K150 (runner edges, after K144 and K149), Q93 (workflow evidence table, rule fixed),
  Q94 (packaging cost count), Q95 (ops-lines vs results indicator, batch B8), Q96 (installable core, after Q94).
  K147's next step gained: lean binary run directly in the jail, an .olean size cap, network and tampered-statement controls.
- Scope (narrow to formal/SAT/C vs broad): neither adopted. Correction from the owner: his goal is not a broad library
  either; scope is whatever the evidence says beats the problem across the most dimensions. Filed P42: score every
  problem kind by headroom, evaluability, contamination, our record and cost, with grow/prune rules fixed before scoring.
- Owner, later: the ops/core split is real (raised by him and by Claude chats before); all fixes and the scope question
  are hypotheses, not a choice between his view and an outside one. P42 reworded so; filed P43 (batch B8): eight
  hypotheses for the split (separate repo, Q95 freeze rule, archive, package, off-the-shelf replacement, state off git
  branches, shift time to product items, change nothing as control), each to get a metric and a rule before running.
