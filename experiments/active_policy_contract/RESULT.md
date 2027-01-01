# P42/P2 — finite contingent computation, result and independent review

**Verdict: holds for the declared finite contract only.** This is evidence about an expressibility gap under P42, not a ranking of problem kinds, a new control algorithm, a physical result, or a production scorer. P42 is still open.

## Evidence identity

- Base main: `9cab27b82e6520035e71845e85c2206bf3ce55a8`.
- Plan fixed before execution: `5fb137e52dff4b4b0b6e6781d17ec0cb17b49bd7` ([PLAN.md](PLAN.md)).
- Original code fixed before execution: `b0ea0d471b36e3b536c9d49f683b800069fddc95`, SHA256 `6cacd1a9a3692599e6aa7ca9ddb84cbd9835f99f32c9db5fbada422feb8345f6`. Original runner record: [verdict.original.json](verdict.original.json).
- Post-review result-schema hardening committed before replay: `e83660f9424f49cfb0a8d345b903686f6ccedb8d`, SHA256 `9c42123271bfa8ab061c3584b0c60fc0d6fb5bba80e22217ec1615c28c372480`. The numerical result remained byte-identical. [Result](result.json), [replay verdict](verdict.json).
- Both runs on a local CPU scratch checkout with the repository source and pinned runner files. The local commit in each runner verdict identifies that scratch checkout, **not** the corresponding remote commit. Source blob equality was checked: original `be85e6b88d2cdb4dab9191adcbee54418e259c9c`; replay `cd83baac07d485892cbf5975ce82af4e521f8a5f`.
- Reproduce from this source: `python3 -I experiments/run_one.py active_policy_contract /tmp/p42-active-contract-result`. No external calls, no paid compute, no guarded path.

## What happened

All 80 initial-state/disturbance combinations, all 20 time/state cells and all eight record/known-answer controls passed. The trace SHA256 independently reproduced was `768f124a1cbd9ebfa8249e4382e7cfc88d239a0f708e327aa685f039d0fe27bb`. With initial occupancy 2 and arrival 0, choosing action 0 results in next occupancy 2; action 1 results in occupancy 1. Starting at 0 with disturbance sequences (0,0,0,0) versus (0,2,2,0), at time 3 the observed occupancy is 0 versus 4 and action 0 versus 2. The candidate policy never receives realized future arrivals.

The independent reviewer additionally found that **every row of the table is identical**: [0,0,0,1,2]. This is just the stationary threshold `max(0, occupancy - 2)`. Consequently this task establishes observation-conditioned execution, not a necessity for recursion or time-dependent planning. A much simpler computation implements this particular policy. Do not quietly elevate the table or threshold into an architecture for Exagium.

| Initial occupancy | Causal/table objective (lost, requested effort, terminal occupancy) | Best fixed schedule objective |
|---|---|---|
| 0 | (0, 5/4, 11/4) | (0, 4, 5/4) |
| 1 | (0, 17/8, 23/8) | (0, 5, 5/4) |
| 2 | (0, 3, 3) | (0, 6, 5/4) |
| 3 | (0, 4, 3) | (0, 7, 5/4) |
| 4 | (0, 5, 3) | (0, 8, 5/4) |

Both forms can eliminate overflow. Causal control uses less **requested service effort** but leaves more terminal occupancy; the specified lexicographic objective prefers the former. Changing priorities can change the tradeoff. These are not universal savings. 

The table is 20 bytes (24 with record framing; 1920 bytes for 80 records). There were 120 compile transition evaluations, 148800 intentionally uncached online recursive transition evaluations across all episodes, 7770 additional recursive reference transitions, 320 table lookups, and 320 environment transitions in each evaluated causal form. These counters count different primitives; they are not a speedup, energy estimate or instruction comparison. The replay runner reported 0.706813 s for the combined run, not individual methods or a benchmark.

## Independent review

A separate reviewer implemented an integer scenario-sum Bellman reference, separate interventions and simulator, exhaustive fixed schedules, and checked all 80 traces, all 20 cells, all objective vectors and meters. They independently reproduced the trace hash and derived the stationary threshold. Their review found a result-validation defect: removing the numeric objective vectors while leaving success flags true, or replacing the witness with an empty object, could pass the original rule. We hardened structural and numeric consistency validation without changing the preregistered success criteria, committed it before replay, and repeated the exact run.

Eight malformed/inconsistent result variants were rejected in local controls (five missing fields, flag-only objective rows/empty witness, inconsistent objective vector, false witness action). A second review of the hardening approved its scope, additionally checking fixed-schedule objective and frame-byte consistency and distinguishing failed controls from malformed evidence. The validator checks schema and internal consistency; it is **not** authentication. Co-fabricated equal numbers or plausible positive counters can still pass; independent replay is the basis of this evidence. The known-answer trace checker is not an execution of the production scorer.

## Decision

This test refutes the necessity of a new stepwise guard path **for this finite case only**: a bounded data policy can produce dynamically contingent behavior inside the old record framing. It does not establish that a general controller belongs there, or that modeling this example is useful on its own. No main, guard, workflow, or paid scorer change; no new provider, queue transition or automatic activation.

P42's actual decision remains evidence-ranked problem kinds with named data, checker cost, contamination and headroom. Before investing in a stepwise path, identify a concrete downstream control problem whose task requirements cannot be met by the simple observation-conditioned representation, and compare alternative computation forms against its requirements. Distinguish whether the missing capability lives in problem identification, representation, environmental observations, feedback, acquisition, computation, evaluation, or coordination. Preserve a null result if there is no demonstrated need. Do not privilege this form or any other; dynamic and static mechanisms can interact, share work, or be replaced.
