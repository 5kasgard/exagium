# P24 — representation, persistent context and intervention space (partial system model)

Recorded by ChatGPT (OpenAI, GPT-6.2 family), 2026-12-22 UTC. **Owner-statement (paraphrased):** a task should bound active computation, not knowledge; retain evidence of failed approaches and unknowns; allow changes of representation, medium, constraints, method, objective and whether to spend effort. Persistent effects must outlive a task, message or model instance. Exergy/anergy are motivating analogies here, not claimed physical measures of information. This is a hypothesis map and a retrospective diagnostic, not an accepted architecture.

## The queue already asks these questions

Source: `pilot/lgn-20261115` commit `a6d888b59540ef3676035340b42b33c2ee2b110a`, `audit/2026-11-17/queue.json` blob `63aa1f9cc8da2c694674ab46e6732bd6832fb078`. Code at main `ccd4d4893b94fd3df3573bb15ae8d3dc469af2c7`. No new parent items are proposed.

| Question / intervention | Existing owning items and evidence | What's still unknown |
|---|---|---|
| Is a single engine or interoperating views better? | P24 explicitly hypothesises shared typed, time-varying relations, fitted abilities and allocation across P6, P11, P20, P21, P22, P23. Its R11/R13/R14 blockers are done at the snapshot. P35's Graphify comparison failed its rule (run 46993544564); P21's graph_q comparison did not meet the token-reduction gate, although retained for accuracy/speed. | Do not assume one universal graph, matrix or database. P24's original requirement to map every live item and get an independent verdict on at least three eliminated duplicate designs remains open. |
| Does changing form avoid work? | Q54, P19, P12, P26: P19 text distillation measured exact agreement and large instruction reduction (run 49436586627; the pre-registered size criterion failed); Q54 weakened on non-digit tasks, not universally established. P26 cites RabbitHole's IR and P24; K268 indexed public parts. | Include representation build/maintenance, transfer and validation costs, not only execution. Compare equivalent outputs within declared environments; don't infer global superiority. |
| Can a failed method become useful under new conditions? | P6 per-item complementarity, P11 store, P44 debt, Q54 cross-task results. Open PR #697 separates unanswered calls from negative results but retains only aggregate below-bar measures, not all failed per-item behaviour. | Preserve valid negative evidence separately from composition eligibility, and distinguish infra/missing outcomes from tested failure. Unknown applicability is not impossibility. |
| How does information change future work? | P39 shared-state fabric, P26d revocation propagation, P21 graph_q/shift brief, P20d context shaping, P7f depth injection, P38 worker reach. PR #695 proposes explicit refusal history; #699 tests proposal-history feedback. | Persisted records are not necessarily selected, interpreted or applied by other contexts. Measure actual consumer inputs and downstream effect. |
| When should the system invest, redirect or wait? | P22 value-of-information ordering, P26e discriminating-test planner, P42 grow/prune-to-watch, Q99 strategy switching, P45 agentic harness pilot, P20 worker placement. | A watch state should be re-evaluated when evidence, capability, constraint or environment changes, not treated as a deletion. Estimate opportunity cost and make reversals possible; no universal utility function asserted. |

## Current direct-context loss (retrospective measurement)

`worker/closeout.py:add_note` appends notes to preserve pre-registered specifications. `worker/split.py:run` passes only the first 3,000 characters of the parent next field directly to the splitter, while ranking parts using the full next field and showing child history. `worker/generate.py:_run` supplies only the first 1,500 characters directly to the literature-draft prompt. `worker/code_job.py:context` sends up to 2,000 characters of a code item's next; `worker/tier.py` review sends 1,500. These are different consumers, not all applied to all goals. An agent can still retrieve other evidence.

On the pinned snapshot (825 queue records, 87 open P/Q goals), using `experiments/context_reach.py:audit` with the complete relevant next fields and actual main ASTs:

| Direct prefix | Open goals longer | With at least one complete date marker starting beyond prefix |
|---|---:|---:|
| Splitter (3,000) | 10 | 9 |
| Research generator (1,500) | 27 | 18 |

P38's next is 9,460 characters and the Dec 22 Opus note date starts at offset 9,173. It cannot appear in the direct splitter next prefix. This illustrates loss of direct reach after successful persistence, NOT proof of a missed decision or that a marker represents new information. P/Q cohort includes blocked items; it does not claim all are eligible. Three known-answer tests pass locally; another agent independently reproduced the counts and checked the two actual ASTs. The script records queue SHA/blob, code SHA and item IDs plus offsets, never full prompt text. The corpus result is exploratory; the registered experiment is for repeatable audit, not independent confirmation of a previously unseen result.

## Minimal proposed shared model, not a mandated storage format

- Source observation, owner statement, hypothesis, constraint, invariant, attempt, outcome and transformation are distinct records or types; retain attribution, version, scope, evidence and status. Evidence absent, invalid, disproved under named conditions, or presently inactive must not be conflated.
- A work item is a temporary projection from that persistent record. Context is a derived artifact, not the source of truth. Two contexts with the same weights/tools may differ in useful state; a KV cache is one architecture-specific example, not a solution for all media.
- Explicit dependency changes may trigger bounded rechecks; exploratory discovery of new dependencies is separate. A change may have nonlocal effects without broadcasting all evidence to every task.
- Keep representations and executable transformations as candidates with measured construction, query/execution, update, reconstruction, storage and verification costs. A lossless transform can be verified on a declared contract; lossy forms must record what was discarded and how to return to source when feasible.
- Work allocation can change computation, medium, structure, route, constraints or objective, or defer. Do not prune evidence merely because current expected value is low. No finite system guarantees recall for all future unknown questions.

## Next discriminating test (proposal under existing P24/P20d/P38; not run)

Reuse original cases before calling models: choose a fixed cohort from the 9 P/Q goals with date markers beyond the direct splitter prefix. An independent reviewer selects one actual decision-relevant dated fact for every eligible case (or records that none exists), cites its source span and freezes the known-answer fixture before any comparison. Compare the existing direct prefix + module ranking + child history against a bounded, explicit evidence packet assembled from source-linked records with the same input budget; both preserve the operative specification. No broader context or larger model by default. Use the same checker and free model if judging task completion, record successful decisions, false inclusions, missing relevant evidence, total input tokens, elapsed/metered cost, and source coverage. Adopt only if it recovers at least one independently established relevant fact missing from baseline and loses no baseline-required fact, without more input tokens or worse objective pass rate; otherwise keep baseline and study which cases fail. This preliminary gate measures reach, not a universal architectural benefit. Verify that the current splitter's existing full-text module ranking, child history and graph_q retrieval are included in the baseline, not stripped to exaggerate a gain.

`docs/system-model-closeout.json` is an **unapplied** existing-format closeout delta with compact links for P24, P39, P20d and P44. Apply it with `worker/closeout.py` against an authorized pilot worktree only after independent review/merge; it preserves existing specs and does not change status. Do not append another long paragraph to P38. A later worker should use its existing queue operations to file the run item for `context_reach`; no new parallel parent or claim of completion is warranted.

The P24 full-item map and original independent merge/duplicate-design test, P38 end-to-end autonomy, P39 coverage and P44 ingestion recovery remain open. Do not close them on this diagnostic.
