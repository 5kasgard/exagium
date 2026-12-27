# Primitive compatibility controls (cross-fitted train only)
This follows primitive_reuse without altering its source trees or original result. Fixed RULE.md before execution. Four distinct random draws per policy/fold, same 31-leaf trainer, learned anchors fixed; all four datasets, 20 folds, 240 fits. No dev or sealed test read. No new compute-service/production operation. "Shape" means concrete input column, predicate type and fit-prefix activation prevalence, not semantic or biological equivalence.

Accuracy / macro recall (%) averaged over four seeds; learned anchor is the frozen stage14 all-atom model.

| Task | Type-only | Column/type | + activation support | Learned |
|---|---:|---:|---:|---:|
| Adult | 80.113 / 64.633 | 83.738 / 72.441 | 83.488 / 71.976 | 85.592 / 75.568 |
| Digits | 74.721 / 74.744 | 78.915 / 78.926 | 79.456 / 79.488 | 80.851 / 80.884 |
| Text | 18.442 / 3.852 | 25.552 / 6.159 | 26.843 / 7.041 | 29.708 / 8.131 |
| Anomaly | 92.588 / 63.571 | 92.619 / 64.563 | 92.938 / 65.034 | 92.725 / 65.507 |

Column-type improvement in accuracy for each seed (percentage points): Adult +3.770,+3.843,+3.447,+3.440; digits +4.465,+4.325,+5.302,+2.686; text +6.850,+7.046,+8.108,+6.438; anomaly -.150,-.100,+.250,+.125. Support minus column: Adult -.284,+.019,+.027,-.760; digits +1.570,-.070,-1.570,+2.232; text +.925,+1.062,+1.279,+1.896; anomaly +.425,+.100,+.550,+.200. Matching support reduced mean absolute activation mismatch (percentage points) Adult 27.14 to 3.56, digits 19.66 to 3.97, text 12.02 to 2.58, anomaly 46.37 to 1.91. Same learned atoms still present in support libraries: 20.01%,10.36%,25.1%,.4%. Support selections within band/nearest fallback/exact fallback: 867/89/12,954/190/0,1024/40/0,1252/0/0 respectively.

Anomaly sensitivity / false-positive rate: learned 31.93% / .91%; support matched 30.61% / .54%; column matched 29.95% / .82%; type-only 27.77% / .63%. Accuracy and sensitivity represent different tradeoffs; no objective-independent optimum. The learned input column histogram contains prior supervised information, not unconstrained randomness. Matching prevalence helps some tasks, not others; the residual overlap, greedy ordering and conditional class structure are not controlled. The known tasks, fixed grammar, same held folds and four correlated seed evaluations limit generalization. No ordinary independent-test inference. No native performance measurement for this study (raw predicate checks only).

Independent review reproduced all 13,284 selected pairs, 240 tree refits via independent frame parsing/feature materialization with the pinned trainer, 682,980 held predictions, checks, confusion/metrics and 80 paired comparisons exactly. No blocker. Paired comparisons in JSON concern accuracy only. No evidence of universal receptors nor arbitrary task transfer. Candidate next directions include differing task grammars, archive remnants, matching conditional behavior/cost, and direct non-model computation; not adoption.

Reproduce in scratch: decompress primitive_reuse/result.json.gz to result.json next to its original script; run python shape.py /path/to/regional_composition /path/to/primitive_reuse /path/to/Q104/measure. Preserve original evidence. Verify archived result using verify.py with the same three paths (primitive raw result not necessary for verify). Manifest binds bytes, not authenticated execution.
