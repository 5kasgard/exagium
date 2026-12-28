# Interface discovery — recorded result, 2026-12-28

## Result against the predeclared plan

The two already-landed primitives (#913, #914) were scanned from their actual Python source, without importing them. The old index listed Session as a class and had no test imports for either module. The revised index exposes eight public Session method/constructor rows (including capture, copy, apply, read, events and retention inspection), and links worker/test_provenance.py to both worker/state_session.py (qualified) and worker/admission_probe.py (from-package-member). These are **syntactic candidates, not test coverage or runtime callable contracts**. The approximate signatures omit defaults, annotations and decorators; they must not replace source inspection. The splitter prompt label was corrected accordingly. Existing top-level signature rows remain first and methods consume spare max_parts rows.

The first independent review reproduced an ambiguity bug with same-directory vs root-package imports and missing local dotted imports. The revision resolves both lexical possibilities, marks multiple candidate paths ambiguous and records the distinct reference kinds. A context-managed file read also removes an existing ResourceWarning. Revised review: PASS, 13/13 TestProvenance tests and 2,000/2,000 comparisons against historical default TF-IDF/BM25 across random corpora. Rechecked the original import ambiguity and nested import reproducers. A known inherited limit: explicit path and basename matches share priority (same-basename collisions may beat an exact path). Another: max_parts bounds signature rows but the test-reference line is not byte-bounded. Neither was changed here.

## Observed worker-generated query replay

- Inputs are verbatim titles and next texts from generated queue K577, K578, K581, K583, K579 (via queue_item), not human-curated search queries. All declared primary/test/context paths are present in the pinned 28-module local corpus. The corpus is a **partial** copy of the repository, 29 verified blobs including one non-Python fixture; see corpus.json. It is not a fresh evaluation set, nor evidence of full-repo retrieval or autonomous tool use.
- Query construction is the existing splitter's title + " " + next; k=8. Code-job's skip filtering and max_parts=15 are not replayed. Historical and revised ranking are evaluated on the same source files, and the comparison also checks both rank functions on the very same indexed records. Read-only replay.py, queries.json and result.json retain inputs, output order, import references and byte counts.
- Known hits are top-eight membership in the task's already declared primary/test/context paths. This is a weak reference metric, not a relevance judgment or actual task completion.

| Query | TF-IDF known paths default → members | BM25 known paths default → members |
| --- | ---: | ---: |
| K577 | 3 → 4 | 3 → 4 |
| K578 | 3 → 3 | 4 → 4 |
| K581 | 2 → 2 | 3 → 2 |
| K583 | 4 → 4 | 4 → 4 |
| K579 | 3 → 3 | 3 → 3 |
| Sum | 15 → 16 | 17 → 17 |

Default rank order stayed identical in all 10 replay comparisons. All five primary paths remained selected by every variant. Optional method terms improved K577 and displaced a known context path for K581 with BM25. **No universal retrieval gain.** All inputs are explicit path-rich code tasks, not a test that a mechanism is discovered when an unfamiliar task needs it.

| Ranking | Old summary bytes | New default bytes | New optional-member bytes |
| --- | ---: | ---: | ---: |
| TF-IDF, summed across 5 queries | 66,610 | 68,991 | 68,389 |
| BM25, summed across 5 queries | 56,367 | 59,055 | 62,230 |

The additional evidence costs context: default summaries were ~3.6% and ~4.8% larger in this particular partial corpus. A single local build measured 302 ms old / 316 ms revised (not a calibrated runtime result; prior run had different timings). Prompt bytes are not billed token counts. No paid provider calls.

## Decision

Expose the capability through the existing AST index; leave ranking terms unchanged by default. No universal new registry, mandatory state-session use, workflow activation, queue write, scheduler, guard or paid work. This is an interface-discovery candidate, not completion of the adaptive mechanism-selection loop. The existing key-dependent caller remains owner-governed; no merge/deploy until normal approval and exact-head CI. The next evidence must come from naturally arising jobs selecting or constructing computational forms when appropriate, tracked against alternatives and costs; avoid making a job artificially demand the new primitive.