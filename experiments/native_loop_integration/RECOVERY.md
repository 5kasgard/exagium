# Recovery checks on the integrated feedback drafts

Review branch based on #969 at 1e8a06d5 and main at 9ad417fc. The integration
commit ee26b230 includes the current main changes to worker/test_worker.py.
The recovery plan records scope and commit order. Independent timing of earlier
plans and experiments has not been established.

## What changed

- A coherent manual decide_done can settle a producer without proving that
  its output exists. Once its other prerequisites settle, a proposed dependent
  is rejected by the existing witnessed decision path and parked. The decision
  cites the source events. The parent can be considered again. A still active
  or ambiguous prerequisite continues to wait. A wrong PR witness cannot
  establish successful closure.
- The prior wall-clock baseline survives recording an exact abstention or
  retry. Unavailable evidence uses the existing retry interval. New live
  rounds around owner-held work default off. If enabled, reservation is a
  queue write before the model call. Two attempts per unchanged set of
  held IDs and scopes is a trial allowance for one call plus one retry.
  Changing a note does not replenish it. Existing gates remain independent.
- Only the last 20 sibling history rows in queue order are stored verbatim
  in each formulation manifest. This trial projection keeps an omitted
  digest and count. The full sibling history still enters the prompt.
  The existing artifact size limit also bounds each stored manifest. The
  remaining manifest and proof metadata can still grow up to that limit.
- The optional investigation reader defaults off, including its imports,
  prompt additions and queue writes. Its trial capacity of two records per
  parent is based on the two scopes in native_investigation_reuse/result.json.
  Existing records are preserved at capacity. This may defer later questions.
  Individual records use the existing artifact size allowance. No automatic
  archival or retirement policy is asserted.
- Linked-plan instructions and ordinary live experiment reads are on by
  default. See worker/README.md for the two separate optional switches.

## Checks

On the local Linux Python 3.12.16 partial checkout, 74 tests passed with
fixture decisions and no paid calls. Run from the repository root using

    PYTHONWARNINGS=ignore python -m unittest -q worker.test_plan_links.NativePlanLinks worker.test_provenance worker.test_backlog.NativeOwnerFeedback worker.test_backlog.FormulationInputs worker.test_backlog.NativeResultFeedback worker.test_backlog.NativeLoopIntegration

The earlier 54-test selection at #969 used the same command without
worker.test_plan_links.NativePlanLinks. Test counts depend on revision.
The depth-one fixture uses a real local shallow Git clone and checks that
neither a missing recorded revision nor the clone's unavailable parent is
silently replaced by HEAD. It does not establish production availability.
The lexical verifier still calculates the scoped answer independently on
each replay. Search reuse alone gives no total cost result.

The P13 fixture is historical and contains seven queue records. Its held
statuses describe that snapshot only. No authority is inferred from a
historical goal, no live queue was changed, and no workflows were enabled.
Downstream tests of the keyed worker require separate review before activation.

## Review follow-up (2026-12-29, Claude)
- `plan_links.closure()` now treats every coherent closure to `done` that has no success witness and no rule failure
  (manual `decide_done`, `solved`, `achieved`, or a `confirm` without the tier merge witness) as `settled`, so its
  dependent is parked for replanning instead of staying `proposed`. Incoherent chains and ambiguous pr-sync or drain
  evidence still wait.
- A later `done -> done` decide_done keeps an earlier success witness unless it records an explicit rule failure
  (`drain-script`, "closed by rule:"). Tests: `worker/test_plan_links.py` (solved/achieved/shift confirm, merged then
  owner close) and the updated drain case in `worker/test_backlog.py`.
