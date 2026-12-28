<!-- recorded_by: author:chatgpt-openai (session none) · when: 2026-12-28T23:29:01Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-29-formulation-observation-lineage

## Summary
- Gemini review treated as hypotheses, not architecture. Existing provenance and resource mechanisms cover some questions; commit authorship/file counts do not identify causal triggers or net utility. Pinned queue 1088 items/5716 events, one explicit derived_from source ref, 575 split children across 87 parents. Replayed exact existing history: 571 resolving event refs, 4 no event, all 575 text lines unchanged. Extended draft #941 native splitter to preserve actual offered sources and stale/changed observations with shared manifest; median compact counterfactual 2524 B, max 8059 B, sibling ref 118 B. Independent 18 focused tests on 5e6ad8a; no live model run or causal/task improvement established. No merge/guard change.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #941 | Open artifact discovery and formulation exposure | `open` | `new head pending; old head 52406537321 green` |
| #929 | Native prerequisite composition | `open` | `last checked green` |
| #939 | Native result feedback | `open` | `last checked green` |

## Measured Runs
- `formulation exposure replay` (run `5e6ad8a / pilot 9d9383e`): **input provenance addressable; actual causal attribution unknown** — 575/575 text lines match, 571 event references resolve, 4 absent; counterfactual compact storage costs recorded; no native live model run

## Next Priorities
- Integrate already reviewed native prerequisite and measured-result feedback through authorized merges; do not bypass owner-only keyed scope. Avoid a new generic orchestration architecture.
- Native exploration should use the actual offered observation records to investigate whether repeated failed formulations reflect environmental, interface, evaluation, or substantive constraints; do not impose a universal conclusion from counters or a provider error.
- Compare net lifecycle resource vectors (discovery, verification, execution, maintenance, missingness) using existing provenance/ledger and measured target task; no single scalar or hand-labelled attribution as universal.
- Assess failure reuse under changed conditions using actual retained evidence, not a handpicked recovery recipe; current #941 metadata/lineage does not establish retrieval utility or internal problem formulation.

## Spend
- $0 paid API calls
