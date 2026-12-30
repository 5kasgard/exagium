# Result — bounded data-procedure formulation

Predeclared plan commit: c520c77507fb9fde599fdad77b6fa4aebb90e8f8.
See PLAN.md and result.json. Replay uses the actual recorded K590 result and nine
source blobs from eb45f2cf23ebdf751602cb569bf03fe2f516897e. All ten Git blob
identities are checked before computation. The verifier walks the actual test
ASTs directly; it neither calls the repo index's linking function nor reads the
candidate recipe to determine the expected answer.

| Catalogue | Accepted recipe steps | Probes | Operation calls | Retained states | Unique payload bytes |
|---|---:|---:|---:|---:|---:|
| Bulk reader available | 4 | 252 | 13 | 15 | 3,733,748 |
| Bulk reader omitted in data specification | 12 | 238 | 12 | 14 | 3,733,748 |

Both saturated the deduplicated frontier under their respective predeclared
bounds. Available/absent bulk reader are data catalogue selections of the same
trusted operation implementations; the search was not told an order, fallback or
repetition count. Both independently reproduce the four lexical contradictions
on the exact two test files. They do not establish test coverage, correctness of
the tests, or absence of references outside that source population.

This is a native, opt-in callable using state_session and repo_index, not a
production queue policy. The procedure is a data-only finite recipe with
ordered input slots, asserted revisions and payload digests; exact replay rejects
wrong input or changed/unavailable operators, and verification is repeated.
Explicit changed-input replay requires a new appropriate verifier. The
catalogue can be changed as data within the preauthorised set. Neither the goal,
verifier, search algorithm nor new callable implementation is generated in this
experiment. Repetition is unrolled, not synthesis of conditionals or general
loops. The search prunes byte-identical intermediate states and is not a
global cost optimiser; equal payloads from different paths may lose alternative
lineage. Probe and retained-byte counts are not time, memory, or energy
measurements. The search costs more operations than replay in both cases.

Local targeted worker.test_provenance: all 16 passed. The three new tests cover
catalogue replacement, revision and input binding, replay on new scope with a
fresh verifier, probe/retention limits and ordered multi-input composition.
Review exposed an oversized-output blind spot: one rejected retention used to
stop the search before a feasible sibling. The correction consumes the probe/call,
records the rejection and continues where feasible, without claiming saturation.
The new regression exercises both catalogue orders. The historical cases have
zero retention rejections and their measured counts and recipes are unchanged.
Broader local suite on the partial checkout is not a full-repository CI result;
it had failures/errors including missing checkout context. No external model,
paid call, queue mutation, new privileges, or autonomous live selection exercised.

To reproduce from a full clone, materialise the historical source blobs using
git show <source commit>:<path> in a separate temporary directory (see
SOURCE_BLOBS in replay.py) and run:

    python experiments/native_process_formulation/replay.py /path/to/historical experiments/native_observation_replan/result.json

Then compare the output against result.json on this exact implementation.
