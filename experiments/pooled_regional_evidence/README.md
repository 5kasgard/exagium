# Pooled regional evidence: fixed five-fold training-only follow-up
Follow-up to #876 at aa26c853798dde503bfbcbba0fcd2d3ec435fa9f. Same grammar; fixed rule in RULE.md. No dev access in this run, no sealed test, no model call. Prior dev/training-validation summaries (including counts from the same training rows later cross-fitted here) motivated the rule; the rule was committed alongside results, not independently timestamped; cross-fitted exploratory analysis on known tasks, not independent external replication. Four exact pinned train sets, five contiguous held-fold partitions each, one prediction per row per method. result.json.gz contains full ordered predictions and gates, groups, fold and paired counts. Costs are expert calls and class-score counts, not measured instructions or energy.

| Task (train rows) | Trunk | Uniform | Leaf gate | Root pool | Hierarchy | Calls local → pool |
|---|---:|---:|---:|---:|---:|---|
| Adult (26048) | 84.863% | 85.788% | 84.943% | 85.707% | 85.707% | 749 → 6525 (25.05%) |
| Digits (2867) | 72.794% | 83.641% | 73.422% | 82.072% | 82.072% | 37 → 1812 (63.20%) |
| Text (24000) | 26.987% | 35.900% | 34.858% | 35.954% | 35.954% | 15912 → 19872 (82.80%) |
| Anomaly (4000) | 92.625% | 92.575% | 92.625% | 92.625% | 92.625% | 0 → 0 |

Pool-minus-leaf paired: Adult +0.764pp (649/450 wins/losses, descriptive SE .127pp); digits +8.650pp (287/39, SE .609pp); text +1.096pp (359/96, SE .089pp); anomaly zero. Pool-minus-uniform: Adult -0.081pp, digits -1.570pp, text +0.054pp, anomaly +0.050pp. Uniform higher accuracy for Adult/digits with more calls. Text root pool exceeds uniform by 13 correct rows (42/29); small difference, not robust significance. Anomaly uniform -2 correct in this exercise, no generalized abstention claim.

**Root and hierarchy produced identical gates, ordered predictions and scores in all 20 folds.** Root passed all 15 Adult/digits/text folds, so root and hierarchy were identical by construction in those folds. Only the 5 anomaly folds exercised the hierarchy fallback; it activated no additional gate there. No case to ship extra hierarchy complexity on this evidence. Pooling weak positive local signals improved on separate leaf gates, with higher calls. No comparison to Q104 baseline in these folds because its full-train model would leak held-fold labels.

Independent reviewer: re-routed exact training bytes with an independent implementation and reconstructed exact integer binomial tails, all local/root/hierarchy decisions and node audits; decoded and checked all 20 ordered vectors, 24 paired comparisons and 20 fold scores, per-fold calls/class counts; verified every policy prediction equals the uniform or trunk output according to gate. No blocker, no independent refit or hardware measurement. No held-fold label leakage identified.

Limitations: fixed 16 leaves/four features/heuristic .025 depth schedule chosen after prior pilot; folds not necessarily independent (text contexts overlap, Adult encoding inherited upstream covariate exposure). Paired SE descriptive; union gate not calibrated FWER. Class-score count misses dispatch, cache, memory and actual instructions. No formal test, no production adoption.

Reproduce in scratch with dependency from #876 and pinned Q104 train files:
    python pooled.py /path/to/regional_composition /path/to/Q104/measure
    python verify.py /path/to/regional_composition /path/to/Q104/measure

The manifest binds current bytes, not authenticated execution. Do not overwrite preserved evidence.
