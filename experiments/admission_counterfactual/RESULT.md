# Admission counterfactual — result and scope

Plan precommitted at d076739926e8934b84422547cda987289cac1b49 after the retrospective observation issue #254, before building the reusable primitive. Code committed 6adfdef701dad5efd6634a45e4873037af8539db. Recorded Q103 data subset in recorded.snapshot (blob 92e3334bca30e2587222a66d8d5a40d27d766485). Source main 27ecad62c6db194cb33f8872c77a89f5a41d42f7, queue_ops.py blob be3132d852ac33c6913bac2a05a265f876d0ee43, provenance.py blob f887cd9e17b8556ffcbda87608db02ba83df786f. Exact local source/test/fixture blobs verified before test (10 files). Source files and actual copied records, no live queue moves.

## Measured observations

Seven Q103 children are administratively marked done. The existing closure classifier says six admin_drained and one verified (K496, merged skeleton #806). Main file experiments/register_queue_join.py still returns missing. K515/516/517 generated together with empty blocker lists. K515 (loader) four claims, K516 (counts) four claims, K517 (rule) two claims. K517 actually rejected by reviewer because run() still returns missing (PR #823); K516 exceeds existing line constraint in last refusal, K515 has a test failure. These are distinct causes. The ten claims are recorded admissions, not all claimed to be wasted, simultaneous, or attributable to absent prerequisites. Lease overlap prevents simultaneous writes.

The predeclared retrospective experiment extracted actual pure functions, independently of import setup, and matched all five controls. New implementation uses the normal source imports and reproduced the same five results:

| Isolated hypothetical K517 | Ordinary ready() |
|---|---|
| A: actual empty blocker list, loader open | yes |
| B: explicitly declared loader blocker, loader open | no |
| C: same blocker, loader admin-drained done | yes |
| D: explicitly declared verified skeleton blocker, done | yes |
| E: missing blocker | no |

Three new tests in existing TestProvenance class passed; all eight tests in that local test module passed. Fixture includes actual selected historical records, not a whole live queue. Tests also verify overlap lease present vs expired, missing target, duplicate IDs, missing blocker, explicit timezone, repeatability and no mutation/IO/network/subprocess calls. CLI executed against B vs C and reported K517 newly ready and K515 no longer ready, with admin_drained observation. Full unit CI still requires the actual full repo checkout.

## What was added

`worker/admission_probe.py` provides `compare(before_queue, after_queue, item, as_of)` and a CLI:
```sh
python3 -I worker/admission_probe.py BEFORE.json AFTER.json ITEM --as-of 2026-12-28T00:00:00Z
```
The caller supplies both complete or explicitly partial snapshots, at the same as-of time. The result is the existing worker-admission output, delta, and the selected item's declared blocker observations. It does not infer a dependency, treat a historical closure classification as achievement of a specific precondition, compare other lanes, choose a policy, change a guard or apply an alternative. Inputs may be hypothetical; their provenance and realism are the caller's responsibility. There is no cost estimate or causal attribution.

The useful distinction is that a caller can now compare those conditions as data without changing live state. The existing ordinary blocker semantics cannot express the specific distinction demonstrated above. Whether a future mechanism should expose evaluation of required artifact evidence, revise planning, alter the way work is decomposed, or leave the current semantics intact depends on actual need and evidence. Do not impose verified-closure checks on all existing blockers or remove the existing 80-line merge guard. This does not implement the Q103 task or decide how the system must solve it.

No activation, paid/provider calls, guard, queue, settings, workflow or merge changes. Independent reviewer reproduced 8/8 module tests, CLI output, all five admissions and six drained/one verified classification; 100 seeded differential checks against the exact ready() implementation passed, no input mutation. Extra worker expiry and chat 24-hour boundary cases matched delegation. Reviewer identified malformed string-valued blockers silently interpreted as character dependencies. Corrected in 8520ae0d30c02886438cbe7e46f2ad69ad190ebd, added five malformed-element/container controls in 5ab506022ee64c6a648de7802d9dba01509ef979; both committed prior to local replay, source blobs verified (code de4972af8c9603bc891293e785851e44f84761c4, tests 859d0313f4591c01a96fc6d9dd035c3284e38fe1), 8/8 again. Input snapshots assumed queue-shaped; the minimal structural checks do not authenticate them. In particular the inherited classifier can label a bare done row with no runs 'verified'; this is not independent evidence. No new claim of a causal or authoritative gate.

Second independent review of revised code: 8/8, 28 malformed blocker alternatives rejected across target/non-target and both snapshots, 100 seeded differential/immutability controls still passed. No blocker; scope remains ordinary worker admission query, not claim/dispatch or evidence authentication.
