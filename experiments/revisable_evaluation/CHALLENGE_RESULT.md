# Changed workload: when a cost specification is challenged

Plan fixed before replay at f14ed807a7ab677723b98e3b21afe7f4d59dbb0c; depends on #952 head 55c0f32b9d64e1ac3c7b7f44a1492126999131ea. Same pinned direct x86/GCC/Cachegrind records as #952; prior measurements N=0 and N=dev and the already-known synthetic cyclic 32768-record batch. Nothing is newly run under Cachegrind, and no fresh held-out test is claimed. Forecast implementation receives only the two prior files and the intended workload. Both forecasts are materialised into immutable bytes, then the batch is read and scope/identity/record links verified. The subsequent comparison rederives the prior forecast to reject a changed specification, input hash or predicted value.

| Task | Recurring-only selected | Affine startup + recurring selected | Actually lowest observed total Ir | Worst regret recurring / affine (Ir) |
|---|---|---|---|---:|
| Adult | original | original | original | 0 / 0 |
| Optdigits | original | original | original | 0 / 0 |
| Text | original | materialized | materialized | 960,952 / 0 |
| Anomaly | original | original | original | 0 / 0 |

Exact rational values and all 24 per-model residuals in challenge_result.json. Affine improves absolute forecast error for 11/12 variant/task comparisons, with no ties. It worsens the direct shared optdigits error: 32146748/239 (~134,505.222 Ir) to 33667160/239 (~140,866.778 Ir). All 24 forecasts differ from the recorded outcomes. The affine specification therefore has strictly better decision regret on one task and ties the others, but fails the predeclared conjunction requiring Pareto dominance on both regret and absolute error. **Decision: mixed/negative under the fixed rule.** Retain both specifications and evidence; do not automatically install the affine estimator or reinterpret the rule to make it pass. Neither is an exact total-Ir forecast for this set. No temporal/resource causality inferred for the error.

The experiment exposes a useful distinction: an estimator that selects better can still predict a cost less accurately in one setting. If Exagium later chooses a decision-only specification rather than a dual decision/calibration specification, that is a different proposition and needs its own justification, rule revision record and independent evidence, not retroactive relabelling. The fixed-criterion retrospective replay does not discover new objective functions from data, prove that affine is the best possible model, measure overhead of adapting the rule, or grant any authority to change production systems.

Reproduce from repository root:
    python -m unittest -q experiments.revisable_evaluation.test_replay
    python -m experiments.revisable_evaluation.challenge | cmp - experiments/revisable_evaluation/challenge_result.json

11 tests passed (seven inherited + four challenge tests). The new tests check exact rational derivation and forecast-before-outcome sequence, workload mismatch, binary/weight identity mismatch, and separately corrupted forecast source linkage, formula label, and predicted cost. Both test classes are explicitly imported by the existing experiments/test_experiments.py unit workflow suite; guards unchanged. Full CI needed on full checkout. challenge_result.json SHA-256 a46b8a461f133e492edd333d8ae30b3c24491b796bb955bb6b6c682afaf45ee5.

Independent reviewer: verified all three Git blob pins, exact Fraction predictions, all 24 signed and absolute errors, minima, observed costs, worst regrets and the negative conjunction; 11 tests passed independently. No runtime leakage (the outcome is read only after the forecast bytes). The forecast callable itself checks only prior linkage, equivalence and slope/repetition, not all identity fields; the pinned run and subsequent assessment require full replay.evidence plus exact forecast binding. Thus no blocker for this retrospective artifact, but standalone forecast bytes are unvalidated hypotheses until assessment. No superiority beyond these measured comparisons.
