# Strategic continuity baseline — 2026-12-28

Recorded by: ChatGPT Dot. Kind: dated, read-only evidence record and hypotheses for independent review. This is not a governing specification, queue instruction, proposed permanent orchestrator, or permission to run work. No provider model calls initiated from the repository; no runtime, queue, guard, infrastructure, workflow or credential changes. Independent review of 18048db received on 2026-12-29. ChatGPT added the provenance correction below on 2026-12-30.

## Purpose and boundary

The owner's direction is to make Exagium progressively capable of discovering, selecting, constructing, evaluating and revising useful computation itself, including what it investigates and how it represents that investigation. The external owner and models should not be required to decompose and steer every step. A long-horizon continuity function is temporary scaffolding; success includes making it unnecessary. This is a direction, not a fixed ontology, decomposition, or target architecture. The system's own historical trajectory is evidence, including abandoned and superseded work. See [the existing purpose and principles](https://github.com/5kasgard/exagium/blob/7ba1d70c0e7e7aba3f5c140b0e284f6b6bdf502e/README.md#what-this-is-for), [issue #796](https://github.com/5kasgard/exagium/issues/796) and [comparative audit #653](https://github.com/5kasgard/exagium/pull/653).

The role of continuity is to preserve this purpose against short-context drift, relate previously measured work to the current conditions, and surface evidence that changes a decision. It must not become another authority above Exagium or turn evidence maintenance into a substitute for experiments. Existing guard, independent-evaluation, credential, isolation and spending boundaries remain in force. Preserve owner direction separately from inferred interpretations; no action is warranted solely because a mechanism exists, a label changed, or a PR was produced.

## First observation: objective interpretation can block a live objective

Observed 2026-12-28 around 09:36 UTC. Pinned sources:
- main: [7ba1d70](https://github.com/5kasgard/exagium/tree/7ba1d70c0e7e7aba3f5c140b0e284f6b6bdf502e)
- authority for the queue: pilot branch commit [418c419](https://github.com/5kasgard/exagium/blob/418c4192f54624a87226d9141af51a18ac7be0ef/audit/2026-11-17/queue.json), queue blob `ba6b3bd3711b9dc3cf2366da3aa08acbf0eee7fa`, 1,069 items.

| Objective | Queue status | Named blockers | Recorded classifier scores (not calibrated probabilities) |
| --- | --- | --- | --- |
| P13 — Tool-making | open | P11, P5: both done | held 0.979 |
| P10 — Whole-system auditor | open | Q07: done | already_done 0.54; code_change 0.319; review 0.26; build 0.215 |

**Provenance correction.** The [P13 revision](https://github.com/5kasgard/exagium/commit/8e7a7e2bc2190d77cb04c1d858df0035c21ad795) at 09:19:13 UTC and [P10 revision](https://github.com/5kasgard/exagium/commit/78ba63112e9804d9f590a0fea90e0f1aff5469be) at 09:29:38 UTC were recorded via GPT-6.2 using the owner's GitHub account. They preceded the [classification](https://github.com/5kasgard/exagium/commit/d42aa912de7d66c3090f78fd7d5e29a514e83ead). The queue wording records an agent's interpretation of the owner's direction. It does not independently confirm approval of the exact text or authorise spending.

Both classifications are recorded at 2026-12-28T09:30:55Z. P13's historical Nov 19 queue-only/no-work instruction is expressly superseded in its Dec 28 queue revision, which calls for the system to discover an actual capability gap and own the selection, evaluation and follow-up under its existing boundaries. P10's existing weekly indicator machinery is described as landed, but its Dec 28 follow-up asks Exagium to interpret and respond to the evidence it produces. The record explicitly distinguishes these from completed objectives.

[Classifier source, lines 18–59](https://github.com/5kasgard/exagium/blob/7ba1d70c0e7e7aba3f5c140b0e284f6b6bdf502e/worker/classify.py#L18-L59): the input to each type decision is the item's title and its `next` text, including historical and current material together. The known-answer control distinguishes a documentation typo from an experiment, not superseded authority, active vs historical holds, or partial vs demonstrated completion.

[Splitter source, lines 284–319](https://github.com/5kasgard/exagium/blob/7ba1d70c0e7e7aba3f5c140b0e284f6b6bdf502e/worker/split.py#L284-L319): `splittable` excludes an item whose top type is in `NOT_NOW`, including `held` or `already_done`. The exclusions above follow directly. This is not a claim that these were otherwise necessarily claimable; further gates include existing children, retry age and job type.

**Scope check (not a claimability census):** Of 37 open build/fix items with `needs != "the owner"` and all named blockers marked done, three had held/already_done as the top type: P10, P13, and P5e (already_done 0.939). P5e was not assessed for misclassification. The cohort can be reproduced from the pinned queue without calling a model:

```python
# Input: exact pinned queue JSON above, saved locally as queue.json.
import collections, json
q = json.load(open("queue.json", encoding="utf-8"))["items"]
by = {i["id"]: i for i in q}
def top(i):
    wt = i.get("work_types") or {}
    return max(wt, key=wt.get) if wt else "unclassified"
eligible = [i for i in q if i["status"] == "open"
    and i["kind"] in ("build", "fix") and i.get("needs") != "the owner"
    and all(by.get(b, {}).get("status") == "done"
            for b in i.get("blocked_by", []))]
print(len(eligible), collections.Counter(top(i) for i in eligible))
print([(i["id"], top(i)) for i in eligible
       if top(i) in ("held", "already_done")])
```

Counts computed directly on the pinned JSON by a read-only script; the Python equivalent above is supplied for replication. No model inference replay or production change performed.

**Separate static risk:** [classifier run, lines 74–90](https://github.com/5kasgard/exagium/blob/7ba1d70c0e7e7aba3f5c140b0e284f6b6bdf502e/worker/classify.py#L74-L90) collects scores, then syncs and loads the latest queue before saving them. It computes the stored key from the latest item, not necessarily from the text judged. A concurrent revision can therefore receive a stale judgment with a current key. This is a code-path hypothesis, not a demonstrated cause of P10/P13's observed classifications.

The precise reason for the model's scores is unknown. The observed exclusion and static path support an investigation of objective revision/authority and evidence of achieved capability; they do not establish a particular solution. Stripping historical text, forcing a favorable label, or removing all hold vetoes would not establish the wanted capability and could break legitimate owner holds.

## Existing strategic mechanism and evidence

The project already has a periodic whole-system auditor (P10), so a continuity function should use its record rather than duplicate it.

[Weekly audit 2026-12-22, ci-runs](https://github.com/5kasgard/exagium/blob/ci-runs/audit/periodic/2026-12-22.json), blob `a1f6f12d670d30c9d072d5bdf3a5dd51c04a64f0`, records:
- `gravity_7d.drift_fires=true`.
- 5 result closures of 44 substantive closures (reported 0.114).
- ops net +5,310 lines versus core net +3,045 lines in its window.

These use the auditor's own definitions and are neither causal evidence nor a universal productivity measure. The [whole-audit workflow](https://github.com/5kasgard/exagium/blob/7ba1d70c0e7e7aba3f5c140b0e284f6b6bdf502e/.github/workflows/whole-audit.yml) publishes a snapshot and opens an owner issue. No step consumes that observation in the workflow itself. This does not rule out consumers elsewhere; the next question is whether an actual resulting investigation, justified decision, execution, evaluation or evidenced abstention can be traced to the observation.

## Discriminating evidence for further checks (not imposed tasks)

These are candidate controls future investigations may use or supersede, not an implementation plan:
- A genuinely held objective should stay held; an owner-superseded hold should not exclude an otherwise active objective because historical text is retained. Distinguish historical, current, and inferred claims without discarding provenance.
- Evidence that one part of an objective exists should not be treated as evidence that the objective's currently defined capability is satisfied. Conversely a genuinely fulfilled objective should not generate redundant work just because a description is long.
- A concurrent objective revision should never receive a judgment bound to an unjudged revision.
- Trace an observation through a real, governed investigation to its independently checked outcome (including null/negative results and justified abstention). A changed label, new issue, generated task or PR alone does not count.
- Compare earlier mechanisms and their actual conditions before inventing new ones; look for changed constraints, unmet needs, weak seams and alternative forms of computation, including non-model computation. A benchmark result alone establishes neither need nor general gain.

Each case can be framed as a cheap discriminating test before any live intervention. The system may find a better test or representation. The key distinction is preserved evidence, legitimate authority, observed execution and effect versus interpretation.

## Continuation and exit

Treat this record as a dated observation, not a moving single source of truth. Future dated records should cite exact commits/artefacts, note coverage limits, and distinguish unchanged hypotheses from revised conclusions. Use existing review and evidence paths, not a competing dashboard or persistent external work allocator. No fixed cadence or architecture is imposed on Exagium. A continuity review should be judged by changes in useful capabilities and owner/model dependence under measured conditions, not by review frequency. Retire the external continuity role when Exagium itself demonstrates sustained equivalent strategic observation, independent judgment and governed follow-up.
