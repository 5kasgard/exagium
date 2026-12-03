# K144 decision: K101 criterion (3), the feedback mode on drift's sealed test split

Plan: ledger entry 9 (sha256 35579c42c3e7ba0a92f2ba7c978cce3023c8f1b3353957f6ed5649fc3d2281d7), written and appended before
the run (PR #346, record.yml run 47071101133). Run: gate.yml run 47098818970 (main, task=drift, split=test, plan=9,
3 rounds, bubblewrap jail). Dev dry run of the same path before the plan: gate run 47069675480 (`dryrun-dev-drift.json`).
Training reproduced byte-identically for all three candidates (`reproduce-drift.txt`).

| candidate | test accuracy (n = 2000) | SE | Ir/item | ns/item |
|---|---|---|---|---|
| online-logreg | 0.9430 | 0.0052 | 871 | 2402 |
| majority (floor) | 0.5290 | 0.0112 | 320 | 69 |
| label-linear | 0.4495 | 0.0111 | 769 | 113 |

Look-ahead check (C = N): 2,000 cuts, online-logreg flagged at none; `invalid: false`.

## Rule (entry 9), graded by `decide.py`
1. Flagged or invalid: no.
2. Holds if |m - 0.915| <= 0.011: |0.943 - 0.915| = 0.028 (about 2.5 SE). No.
3. **Fails.** As fixed: the mode is kept (criteria 1 and 2 met in K143), the gap is investigated as a runner/candidate
   mismatch, and no online result is claimed until it is explained.

This was the plan's recorded forecast: the gate scores the test split alone from the trained weights, while K89's 0.915
came from a prequential stream through dev and then test.

## The gap, from evidence that existed before this run (K99, PR #295)
K99's fidelity check ran the same candidate outside the runner: streaming dev then test gives 0.915, which is K89's
figure; test alone from the trained weights gives 0.943, which is this run's figure. So the runner reproduces the
candidate under each protocol at the reported precision (3 decimals). The difference is the protocol (whether the
learner has adapted on dev's blocks before test), not a runner/candidate mismatch. Not shown: per-item agreement
between K99's run and this one (K99 kept no per-item outputs).

Baselines: label-linear (0.4495) is below the floor (majority 0.529) on test, as K89's static model was (0.449).
