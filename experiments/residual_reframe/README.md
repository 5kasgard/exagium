# Residual task reframing: simpler direct trees win
Follow-up to #876/#878; fixed RULE before this run. Four exact train sets, five contiguous held folds. No dev input, formal test, model call, production change. Same Q104 tree grammar; prefix 80% of outer train: frozen 16-leaf trunk. Remaining 20%: separate direct and residual label learners on augmented raw input + base prediction. KEEP=0 otherwise correct class+1; residual second stage maps KEEP to base output. Error gate extra binary tree predicts when to use direct second stage. Plain 31-leaf direct controls prefix vs full outer train. Maximum splits 30 for plain 31 vs two 16-leaf stages; actual counts and training allocation differ. Base not refit unlike pooled pilot: base results need not equal other experiments.

| Task | Base accuracy / visits | Direct prefix | Direct full | Direct stack | Residual stack | Error gate |
|---|---:|---:|---:|---:|---:|---:|
| Adult | 84.836% / 4.505 | 85.281% / 5.804 | 85.412% / 5.816 | 84.866% / 8.637 | 84.809% / 8.365 | 84.889% / 9.129 |
| Digits | 73.073% / 4.665 | 80.851% / 5.536 | 81.374% / 5.421 | 76.177% / 10.639 | 76.352% / 8.739 | 78.340% / 10.545 |
| Text | 26.913% / 5.361 | 29.558% / 7.501 | 29.904% / 7.520 | 27.796% / 10.134 | 27.758% / 9.841 | 27.904% / 15.950 |
| Anomaly | 92.625% / 11.085 | 92.500% / 23.506 | 92.575% / 22.698 | 91.175% / 22.014 | 91.725% / 23.213 | 92.100% / 21.977 |

Visits are traversed branch decisions per item, not measured Ir/time/energy. Error-gate visitation is conditional path accounting: vector reference actually computes direct stack on every held row then masks outputs. Gate has extra tree and budget not matched.

Residual vs base: Adult -.027pp (paired SE .115); digits +3.279pp (.599); text +.846pp (.166); anomaly -.900pp (.209). Residual vs direct stack: -.058pp (.045), +.174pp (.798), -.037pp (.144), +.550pp (.187). Thus no robust consistent improvement for this reframing; digits/text gain vs base but simple direct full 31-leaf model beats all stacks accuracy and visit count on these and Adult, even prefix-only larger tree does better. Anomaly base dominates all stacked modes. Full direct 31 also beats residual accuracy/visits on anomaly though base stronger. Do not add correction stage on this evidence. Fixed training partition for stage independence leaves fewer correction records; not evidence against other methods of training error experts or task reframing.

Independent reviewer rebuilt all 120 serialized trees on independently reconstructed fit/correction subsets using Q104 routine, independently traversed to regenerate all 341490 ordered outputs across 24 modes/task vectors, 60 paired contrasts, and all visit/change/keep/gate counts. No held label leakage or semantics blocker.

Limitations: arbitrarily fixed tree cap and data partition, prior task evidence, Adult inherited unlabeled covariate exposure, text overlapping contexts, descriptive dependent-fold SEs not calibrated inference. Equal max node cap not equal budget, runtime, memory, training allocation. No donor transfer claims. Four known classification tasks not representative of arbitrarily different problems. No production adoption.

Reproduce in scratch:
    python reframe.py /path/to/regional_composition /path/to/pooled_regional_evidence /path/to/Q104/measure
    python verify.py /path/to/regional_composition /path/to/pooled_regional_evidence /path/to/Q104/measure
result.json.gz preserves all trees and ordered vectors with fold counters and pairs. Manifest binds archive bytes, not authenticated execution.
