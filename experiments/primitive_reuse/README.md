# Learned primitive alphabets: source fragmentation and native recomposition
Follow-up to #876/#878/#881/#882. Rules fixed before each run. Existing compose/distill whole-part lineage differs from this bounded primitive extraction. No dev/test, model calls, production change. Four exact pinned train sets, same 20 held folds as #876. Source 64-leaf growth on fit prefix; core first 15 splits, tail later unique tests absent from core; not actual historical failed Forge proposals. Recompose 31-leaf max model on outer train, test held fold. Matched random atoms same column/type counts and size, random mixture same arity/count. Compounds from immediate parent/child signed tests, short-circuit. New models use only chosen primitives, do not run source tree. No universal alphabet claim.

| Task | Direct acc | Core | Tail | Learned all | Matched random | Learned mixed | Random mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adult | 85.412% | 84.912% | 82.275% | 85.592% | 83.768% | 85.669% | 83.703% |
| Digits | 81.374% | 78.340% | 77.328% | 80.851% | 78.270% | 82.490% | 79.770% |
| Text | 29.904% | 28.442% | 24.404% | 29.708% | 26.550% | 29.725% | 26.613% |
| Anomaly | 92.575% | 92.850% | 92.775% | 92.725% | 92.825% | 92.775% | 92.825% |

Learned all minus matched random +1.824pp (SE .180), +2.581pp (.884), +3.158pp (.209), -.100pp (.232). Learned mixed vs all +.077pp, +1.639pp (SE .729), +.017pp, +.050pp. Learned all vs ordinary direct +.180pp (SE .076) on Adult, lower on digits/text, +.150pp on anomaly. Digits mixed +1.116pp (SE .766) vs direct but more checks/Ir. Tail-only weaker than core for all observed tasks; learned both recovers some value. All-mode selected tail-feature references across five models 60/60/65/79 and actual modeled tail predicate calls 36477/3130/51241/46712; mixed 79/73/81/90 selected, tail checks 63696/6070/65401/71535. Random library may overlap tail too. These are source-prefix rejected components, not whole proposal failure salvage. No claim about mathematical optimality or corpus novelty.

## Exact compiled native C
After exploratory fit, fixed LOWER_RULE before run: compile all modes, no new fitting or outcome-based selection. Same C code emitter and framing, appropriate held-fold model by record range, exact output regression all 398405 predictions. Native direct local Cachegrind repeated at N=0/train length, subtract startup; includes I/O and dispatch. 5-fold runnable artifacts not deployable single model.

| Task | Direct | Core | Tail | All | Random | Mixed | Random mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adult | 289.54 | 286.46 | 285.20 | 289.36 | 287.70 | 293.01 | 289.24 |
| Digits | 302.29 | 302.40 | 302.56 | 302.91 | 301.80 | 311.10 | 303.88 |
| Text | 292.19 | 290.02 | 291.95 | 291.75 | 292.69 | 299.37 | 293.90 |
| Anomaly | 337.45 | 312.50 | 329.74 | 338.42 | 304.90 | 353.80 | 305.94 |

Numbers Ir/item. Most costs dominated by common framing; actual native effects smaller/different than raw check counts. Adult all modest observed acc increase/cost near same; no adoption. Anomaly matched random has lower Ir and tiny higher overall acc than learned-all but worse class1 recall (27.97% vs 31.93%; FPR .39% vs .91%; 9.475% class1 prevalence). Learned mixed sensitivity 33.77% (FPR 1.05%). Accuracy alone cannot infer desired detector. Later shape-control study examines this without changing these results.

Independent full fit: all 20 source trees and 140 recomposed trees rebuilt, exact 398405 held predictions/36 paired comparisons and modeled check counts, matched library construction independent. Native audit independently recompiled 28 byte-identical binaries and ran all predictions, fold dispatch, source/weight hashes and count arithmetic. Spot Cachegrind agrees within .019 Ir/item; has slight environment-dependent variation. No blockers. No hardware/latency/energy or official runner claims.

Limitations: known tasks, fixed grammar and size, held fold overlap/Adult inherited unlabeled covariates, seed only one prior random control per fold, random inherited supervised column/type distribution, compound larger operation budget than atom-only, prior experiment motivation. Non-independent descriptive SEs. Terms "alphabet" and "fragment" used concretely not proof of a general architecture. No archive failure recovery.

Reproduce separately in scratch with #876 dependencies and exact Q104 train data:
    python primitives.py /path/to/regional_composition /path/to/pooled_regional_evidence /path/to/Q104/measure
    python lower.py /path/to/regional_composition /path/to/Q104/measure /path/to/valgrind.bin /path/to/valgrind/libexec
gzip archive contains original result.json, C source tar contains all native generated sources (not executables), hash and rerun proof in native.json. Manifest binds historical bytes, not authenticated execution. Never overwrite original evidence.
