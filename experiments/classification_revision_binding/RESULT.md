# Objective classification revision binding — result, 2026-12-29

[Predeclared plan](PLAN.md) 46ffc0cee4792b56a02629be7f7bef62dbb5c803; main eb45f2cf23ebdf751602cb569bf03fe2f516897e; pinned authoritative queue commit fb1ab565243b2979e64c3da6e68411a7d9f8dfda, Git blob 376b73943ec57cc0c9958cad322c956bf8ef0403 (3,935,751 bytes, verified locally).

## Pinned live census

1,102 unique item IDs; 112 live (excluding done/parked); 111 with matching current work_types key and nonempty types; one matching empty (K191, open); zero no-key or mismatched live rows; classifier todo empty. Computed from the pinned bytes and actual main classify.key/todo, with no inference. Matching key does **not** prove the score was judged against that text; this is precisely what the race can conceal.

P13 is open with build .724 (code_change .408) and split.splittable true. P10 is open with review .726, analysis .495, decision .462 and split.splittable false. Recorded model values, not calibrated probabilities. Both current keys match. Neither current classification establishes capability or justifies forcing a specific work type. The earlier #924 held/already_done observation belonged to a prior snapshot after mixed historical and current instructions; the owner objective was separately revised in the queue.

## Reproduced actual defect and targeted correction

Run the unmodified main classify.run with a disposable queue and a mocked decision function that observes the original next field, then changes the remote objective before the write reload. On the original code, the model's fixture .9 code_change judgment was saved on the **revised** objective, with its new key, so classify.todo never reselected it. On the amended code, the historical held=.91 value and old key remained unchanged; the revised objective remained reclassifiable. The independent reviewer reproduced both this race and the variant where the first push loses, then a new revision arrives before retry.

Bind every returned score to the exact offered title/next (captured before the decision call) and existing classification key. On every queue sync, skip changed text, absent/ambiguous or terminal targets, and an already-current concurrent classification rather than overwrite it. Skip ambiguous initial IDs before inference. Only genuine matching writes are attempted; logs distinguish judged, persisted, skipped reasons and push failure. No change to scoring, type list, key format, known-answer control, workflow, or queue authority. Tests independently vary a second unchanged item, lost compare-and-push, same-text concurrent current judgment, terminal/missing/duplicate targets, ambiguous initial input and newline-boundary collision with equal legacy key but changed exact fields.

Original control plus five new test methods: old code failed eight assertions/subtests (incl. the stale write); patch passes all six methods, 20 targeted existing classification/split/generate tests pass. Independent reviewer ran nine focused tests, reproduced both races and checked all-five-push failure logs report no persisted records. No actual provider call or queue write. No full local CI claim.

## Limits / next gap

There was no visible live mismatched-key cohort in the pinned data, no proof either P10/P13 had a stale write, and no measured work-type inference gain. The correction protects one inference-to-commit interval, not stale consumption of an already-recorded judgment after a later objective change. Existing split.splittable and generate.is_literature still read work_types without validating its key. The existing key encodes joined text and type names (not full descriptions) and truncates the digest; exact field comparison in the write interval is not a historical key migration. No unrequested consumer veto or key migration, which could suppress real work or force unnecessary reclassification. P10's actual review-to-response ability remains a separate functional gap, not evidence its label should be changed.

The draft is keyed worker code; no active queue, guard/workflow, spend or production change. Keep owner authority and full-CI gate. Reconcile the test file with integration #950 if both are accepted; no need for a new planner or authority.

Replay: materialize the exact queue bytes and run from checkout root with standard Python:
```py
import json, collections
from worker import classify as C
q = json.load(open("queue.json"))
live = [i for i in q["items"] if i["status"] not in ("done", "parked")]
print(len(q["items"]), len(live), collections.Counter(
    ("no_key" if not i.get("work_types_key") else
     "matching" if i["work_types_key"] == C.key(i) else "mismatch",
     bool(i.get("work_types"))) for i in live))
print(len(C.todo(q, len(live))))
```
Tests: `python3 -m unittest -q worker.test_worker.Classify worker.test_worker.Split worker.test_worker.SplitTypes worker.test_worker.Generate worker.test_worker.GenerateControls`.
