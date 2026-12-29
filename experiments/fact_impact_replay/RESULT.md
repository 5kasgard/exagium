# Fact-to-review feedback replay (P30 / P26d)

Predeclared at [9fd4774](https://github.com/5kasgard/exagium/commit/9fd4774664c89fd979f6012e816acb141dc8c839) after inspecting the actual saved observations but before implementing or running the reconciliation. Source pin: 9cab27b82e6520035e71845e85c2206bf3ce55a8. Status blob: 8e49aed5b117cba626cb6d0f9b6e870a6cc3b3aa from worker-runs at retrieval. Explicit replay time: 2026-12-27T20:15:00Z, after the newest observation. The exact status bytes and raw replay output are retained with non-scanned extensions, as is the verified source manifest.

**Scoped verdict: holds on the pinned local source subset and known-answer controls. No full-repository or live-production verdict.** The replay used 11 verified source blobs, including the register and provenance code, not a complete checkout (zero research cards); messages/paths can be incomplete. The actual graph was 40 nodes, 40 edges, 21 fact roots. Independent fixed-point reachability exactly agreed with BFS for both mismatches and all 5 root-target paths. The test implementation's own files and the status snapshot were outside the pinned graph root. Measured one local graph build 8.01 ms, reconciliation 0.139 ms, serialized report 4,642 bytes before replay metadata; five reachable edges over the two root traversals. These are local observations, not scalable performance or energy claims.

| Observation relative to pinned register | Count |
|---|---:|
| Last recorded value matches | 12 |
| Last recorded value differs | 2 |
| No usable recorded success | 7 |

The current saved observations report Particle-1 free relisted (P31; historical references to worker/generate.py and router/pick.py, not proven current consumers) and reranker free delisted (P32; worker/research_job.py). Neither warrants automatically changing model routing or retesting an obsolete path. A real decision needs current use, objective, scope, and verification. The system can now emit machine-readable *review intent* rather than depend on an agent remembering the latest event.

Independent reviewer ran the first seven controls and identified two issues: old status lacked a probe-revision binding and an extraordinarily large integer interval overflowed math.isfinite. Fixed both (explicit probe_identity_unverified reason, integer-safe elapsed-time comparison) and added tests. All 9 new known-answer tests pass, and 19 selected tests passed including existing fact checker and cascade-verdict tests. Full unit CI was not run locally because source was deliberately partial; existing facts/test_check.py imports the tests to make the normal unit job discover them without workflow changes. The tests demonstrate multiple concurrent roots, cycles, synthetic dataset change and recovery, retained mismatch through failed probe, changed register comparison, stale records, invalid/future evidence, no network and no mutation. They do not prove that any graph-linked artifact is live, invalid, or necessary to remeasure.

## Scope reconciliation

The independent review of e956fc4 reported 41 nodes, 54 edges and 6 targets when all 12 manifest entries were scanned. Its full branch checkout reported 433 nodes, 369 edges, 95 cards and 6 targets, including this RESULT.md. These reviewer observations cover different file populations. Keep the original saved result tied to its 11-source subset. GitHub Actions run [52169415894](https://github.com/5kasgard/exagium/actions/runs/52169415894) passed on e956fc4. The additional counts come from review and have not been independently replayed in this correction.

## Reproduce

On the proposed branch, use a separate checkout/worktree of the pinned base as ROOT (old provenance scanner may interpret evidence/report text containing fact IDs as a citation, which is why the baseline tree matters). For precisely this local reading, populate ROOT with the 11 source entries of source-manifest.snapshot. The manifest lists 12 entries in total. Keep the twelfth entry, snapshot/status.json, outside ROOT as the separate observation input. Including it as a graph source changes the measured population. No probes or sealed data are needed.

```sh
python -m unittest -v facts.test_check.Check facts.test_check.Impact facts.test_check.ProvenanceCascadeRule
python -I experiments/fact_impact_replay/replay.py ROOT experiments/fact_impact_replay/recorded-status.snapshot --as-of 2026-12-27T20:15:00Z --expect or-particle1-free or-reranker-free
```

ROOT is an actual path, not a literal. A full pinned worktree will give different graph and possibly additional candidate review targets. Result scope follows that tree. Test distinguishes missing/uncertain from mismatch; status has no trusted probe-revision binding, so this is not a verification/authorization gate. Neither the current fact checker, its event-style exit codes, any existing workflow, queue, scoring, credential path, nor runtime router was changed.

**Next boundary:** independent full-repository replay and evaluate the least-cost existing consumer that can use this structured output to decide whether review is actually needed. Prefer recomputation while it remains cheap; measure before adding incremental caches or event infrastructure. A successful fresh observation can clear its own intent; an unresolved independent root remains. Do not automatically close, reopen or invalidate prior work from heuristic references. This is one concrete step from recorded environmental observations to adaptive review, not a universal adaptive mechanism or a closed production controller.
