# Handoff, Claude chat 2026-12-12 (S1 program)

## Done

- **Findings:** S1-F001..F015 are in `audit/findings/register.jsonl`. The program and the corrections are in `system-findings.md`; the boundary decision is in `merge-boundary-design.md`.
- **Queue page:** `render.py` now counts only items a worker can claim (S1-F004, fixed: "Can run now (0)"). Open items with no executor get their own group (75).
- **Merge boundary kept.** The computed-boundary design was rejected by an independent security review, which found the reach-scan blind spots (S1-F015).
- **PR #491 held**, with the reason given on the PR (S1-F012).
- **PR #494 (owner merge):** the idle job settles machine-parked items by rule (S1-F014). The dry run settles 101 of 163.
- **PR #488 (merged 2026-12-11):** code-job repair round and size cap. Its measurement is scheduled for 2026-12-16 09:47Z.

## Open, in order (each with its decision rule in `system-findings.md`)

1. **The splitter knows each sub-item's landing lane** (`tier.merge_allowed` as the single source). Owner-lane PRs go to one batched list, and a cross-stage rule test is added (S1-F001, F003, F013).
2. **Reduce programme-sized open items to one experiment with a pre-fixed rule** (the 30 "experiment" items among the 75 with no executor).
3. **Event schema on every stage, evidence kept beyond artifact expiry, interaction map computed** (S1-F008).
4. **Free decision models against Haiku** on a known-answer set of past tier and splitter decisions (S1-F010). The sandboxed test-feedback design for the coder goes to security review and the owner (S1-F009).
5. **Recurring keep/stop rule for the proposer** (S1-F002). Release #491 after that.
6. **Fix the reach-scan blind spots and add control cases** (S1-F015), before anyone widens the merge boundary.

## Running

Nothing started from this session, apart from the 2026-12-16 measurement task.
