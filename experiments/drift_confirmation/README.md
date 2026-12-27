# Fresh synthetic drift confirmation — passes precommitted local rule
Rule and executable were separately committed at 4ee522893cc33d49652a0109a39abc703a7d574d (server committer timestamp 2026-12-27T12:32:15Z) before either execution or independent replay generated fresh streams. Exact remote file blob hashes were verified against local sources at that commit; archive/card source blobs verified against #833 merge 267d01bb5b8ff9a5078dc4744904615af2ade05d. This is stronger timing provenance than prior pilots but is not authenticated execution or a hidden independent benchmark. No changes to the rule, code, seed list or declared metrics after commit.

24 deterministic SHA-derived synthetic seeds, same generator distribution and causal block protocol. Fixed adaptive parameters from #833, 12 fixed-rate controls plus per-stream training-only calibrated rate. Full score 48,000 rows/arm, no formal test block generated/read/scored.

| Comparator | Correct | Accuracy |
|---|---:|---:|
| Strongest global fixed rate .10 | 45504 | 94.8000% |
| Per-stream training-calibrated rate | 45352 | 94.4833% |
| Original fixed .05 | 45248 | 94.2667% |
| Original fixed .40 | 44903 | 93.5479% |
| Per-stream hindsight comparator oracle (diagnostic, not deployable) | 45553 | 94.9021% |
| Frozen feedback-regulated law | 46048 | 95.9333% |

Gain vs strongest eligible aggregate baseline +544 correct (+1.1333pp), strict wins 24/24 (per-stream gain 5–36), passes precommitted >=480 correct and >=16 wins. Even relative to per-stream oracle, +495 (+1.03125pp). First 200 rows of each stream 4056/4800 vs 3917/4800; final 1000 rows 23476/24000 vs 23275/24000. All 12 fixed rates in raw results. Original +1.5667pp exploratory six-stream result did not directly replicate in magnitude; new comparison is larger and harder. Direct native C predictions exactly match all 48000 frozen Python outputs; state remains 144 bytes vs prior 136 bytes, not newly measured speed/energy. No guarded Forge execution or production promotion here.

Independent replay produced byte-identical raw result SHA256 950292e07781828da9b9ffe9b4de45496c30d4e3132cd4ece2a1412bc8e13aaf, checked 336 ordered vectors, labels/digests, counts, calibration, native output hashes and both decision thresholds. No blockers.

Reproduce in scratch with #833 archived sources and its task card from the pinned merge commit:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python confirm.py /path/to/experiments/drift_feedback /path/to/tasks/drift/card.json /tmp/confirmation.json --rule-commit 4ee522893cc33d49652a0109a39abc703a7d574d
    python verify.py /path/to/experiments/drift_feedback /path/to/tasks/drift/card.json

Still the same synthetic abrupt linear-rule problem, not a novel task distribution; no cost frontier, natural-stream transfer, optimality, universal adaptability or guarded score claim. The next independent question is measured cost and behavior on different drift/noise structures, not retuning on these now-seen streams. Archive the result separately from the original rule commit; do not reinterpret the evidence to approve paid scoring.
