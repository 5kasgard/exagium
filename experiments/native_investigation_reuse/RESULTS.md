# Evidence-conditioned scoped question, method selection, record and reuse

Plan committed before measurement: f06c096cf36267d6292a063c33d3c8eacb8b195d.
Stacked on #968 at 7b45d299ed6ca72e5e6f94a76534428f5bcdd750.

## Historical result

K590 run 52327277082, exact recorded experiment event and verdict/result blobs
from native_observation_replan. The report's file_commit is the last edit of the
experiment file (run_one.py uses git log -1 -- path), not generally the actual
run checkout. For this particular run, GitHub Actions job 161836957707 checkout
log independently confirms HEAD eb45f2cf23ebdf751602cb569bf03fe2f516897e:
at 2026-12-28T15:35:26.8597465Z git log -1 --format=%H, output at
15:35:26.8629442Z. The same commit appears in the result's metadata. The runtime
adapter labels the general comparison basis as reported-experiment-file-revision
and never assumes that all future runs share that property.

Both cases used the actual seven named modules, exact K590 result/verdict
and a disjoint recorded test-source scope whose blob identities were checked.
The known interpretation derived each concrete scoped question from the
recorded claim and available sources. No desired output was supplied as an
objective. The independent verifier directly examined the appropriate raw ASTs
and is separate from the candidate index/linker.

| Source scope | Choice | Search probes | Search calls | Verified replay operations | Contradicted paths |
|---|---|---:|---:|---:|---:|
| worker/test_provenance.py | formulate | 221 | 12 | 4 | 2 |
| worker/test_worker.py | reuse | 0 | 0 | 4 | 2 |

First: admission_probe and state_session. Second: shadow_sched and source_ledger.
Different verified output hashes, same retained procedure structure, new exact
input/output bindings. A record is reloaded from JSON before the second
independent question. Unknown observation kind and mismatched source revision
abstain. The next questions about explaining the measurement discrepancy are
derived from the verified facts, explicitly unresolved. No claim of global test
coverage or a completed P13. No physical resource saving is measured: independent
AST checks, applicability, candidate search, retention and replay all cost
computation. In particular the verifier itself computes the known scoped answer;
this is a capability/reuse test, not a benchmark of optimal computation.

The historical experiment is a two-scope caller-controlled replay; it is not
two autonomous production scheduler invocations. No provider call, source
execution, permission, budget, queue branch or workflow changed.

## Actual queue persistence, native routing

The native splitter, when already considering a parent, can interpret a known
recorded measurement, use available lexical references as relevance hints,
read only regular tracked source blobs at the locally present reported file
revision (aggregate existing artifact-size allowance), derive a scoped question
and choose a retained compatible procedure or formulate. Unknown contracts,
missing source revision or missing relevance hints abstain, without a new
network fetch. Unresolved same-question records with unchanged catalogue/limits
do not starve other scopes on a later eligible invocation. Changed inputs,
interpretation or catalogue can justify reconsideration. A changed goal is not
closed by a verified local answer.

A separate CAS save on the existing queue path stores content-addressed
investigation records under their parent. Full source event identity, child
relationship and parent title/full objective/status/route must still match.
Existing status transitions and owner-held scopes are untouched. Retained
records are historical data, never execution grants. Verified data is projected
within the existing context allowance with explicit scope; prior relevant
records can be shown as retained, not freshly checked. If the referenced record
is lost or damaged before enqueue, withhold that proposal batch rather than
claim current provenance. The ordinary splitter still uses its existing
provider call and gate. A new investigation is attempted only on an already
eligible parent with a recognised evidence contract and relevance hint.

queue_roundtrip.json verifies actual recorded 1,116-item queue blob and pinned
renderer at historical pilot commit 282c616ca042afe7c0449cf85fd3c34913702249:
Q.save and Q.load in a disposable Git checkout, renderer accepted the two new
records, all other queue fields byte-value identical, markdown produced.
The native test uses fixture transport/decisions and real pinned Git reads;
the fixture's first native splitter invocation retains evidence, then directly
exercises the native selection helper on the next available scope. No actual
source run or live push. The full queue renderer test is not a simulation of
an external CAS race; targeted controls exercise stale source/parent/record.

## Limitations and tests

Only one native interpretation is connected (lexical gap measurement), and the
generic bounded mechanism is separately tested on a non-JSON byte relation.
Unknown purposes are not silently relabelled as import problems. Trusted
interpretation and completion contracts, current operator implementations,
candidate ranking and bounds remain supplied; the concrete questions and
answers depend on data. The system does not yet autonomously invent the
interpretation, choose arbitrary terminal purposes, construct its own verifier,
or rewrite/retire mechanisms. Retained recipes are parent-local evidence, not
a universal library or a signed authority. The attempt reservation includes
zero-step replays; fresh root consideration, applicability, verifier and storage
costs are separate from operation probes. No total physical time/energy cap.
Relevance hints can miss evidence. A shallow checkout may lack the reported
historical commit; the adapter abstains. Parent eligibility still belongs to
the existing governed selector, so a verified/open further question does not
guarantee future scheduling or automatic self-modification. No new loop is
required for general computation.

54 focused local tests passed (provenance, native owner feedback, formulation
inputs, result feedback, native loop integration), covering zero-step replay
allowance, changed input/revision, invalid retained hash, missing sources,
unresolved earlier scope, no stale pointer on enqueue, CAS checks and non-JSON
output. This is a partial checkout; full repository CI is required. The
independent reviewer reproduced exact historical replay and the concrete
reservation, stale-reference and scope-starvation seams; fixes are covered by
regression tests.

Reproduce: materialise pinned historical sources per native_process_formulation
replay.py, then

    python experiments/native_investigation_reuse/replay.py /path/to/historical

For local queue roundtrip, fetch the exact historical queue and renderer blobs
from the pilot revision above, then

    python experiments/native_investigation_reuse/queue_roundtrip.py /path/to/queue.json /path/to/render.py experiments/native_investigation_reuse/result.json

Compare result.json and queue_roundtrip.json on this exact implementation.
