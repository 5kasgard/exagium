# Q104: guarded anomaly evaluation + fresh-window confirmation

- Source/candidates: `2c05ccabd6e91be9ae8512f47fa3269ec9aad982`, PR #845. Guarded run [52160340762](https://github.com/5kasgard/exagium/actions/runs/52160340762), job 161291547053, artifact 17995539692. The original run 52112338296 reproduced both candidates but failed before scoring because the operator omitted the required majority baseline. The corrected run used all three on dev, no ledger test plan.
- The retained original ZIP is byte-for-byte the GitHub artifact (SHA256 `5c3cc45d89169e3c574bfca7f686959a831a57ec4ab91f52b7f37d2af463f657`); unlike a rebuildable model archive, it preserves the original host, counter records, raw outputs, per-item scores and timing observations against artifact expiration. `guarded-result.json` indexes it. All 6,000 per-item scores checked against the pinned dev key and all six counter record SHA256s verified; Ir/item recomputed exactly from Ir_n minus Ir_0. All weights reproduced in the jail.
- Fresh confirmation rule+evaluator committed on this branch **before generation**, at `95f6de0ddabf41cbf5da5bc213dee73e261651e1` (GitHub UTC 2026-12-27T19:37:15Z). `result.json.gz` decompresses to result.json SHA256 `46fc19192b8bfd20d96188996329abb56a06450756ab2e8b0b589202dde4a419`; separate reviewer independently reproduced byte-for-byte including all 72 rows. All three frozen train-only model weight hashes match guarded reproduced weights, despite local vs CI runtime differing. Local C inference is not a guarded score. No formal test split scored or read by evaluator.

## Guarded dev (2,000 windows)

| candidate | correct | Ir/item | ns/item | weights bytes |
|---|---:|---:|---:|---:|
| majority | 1790 | 320.002 | 72.109 | 1 |
| label-tree | 1826 | 684.658 | 280.253 | 1300 |
| label-linear | 1858 | 1920.254 | 250.761 | 131096 |

All three are non-dominated by point-estimate accuracy vs runner instruction metric on this dev set. Tree gains 36 correct over floor, costs more than floor, trails linear by 32 correct but uses 2.805× fewer instructions and 100.84× smaller weights. This is not a wall-speed claim: timer estimate was slower than linear. No claim of statistical indistinguishability or of dominance over other candidate families. Q104's anomaly card's stated non-domination test is met against majority and also compared with linear. Only anomaly has guarded results in this series; other tasks' local results remain exploratory.

## Fresh synthetic windows (48,000 per scale; exactly 4,800 anomalous)

| scale | majority correct | tree correct | linear correct | tree − majority |
|---|---:|---:|---:|---:|
| 1 (stress) | 43200 | 43184 | 44266 | -16 |
| 2 (primary) | 43200 | 44183 | 44637 | +983 |
| 4 (stress) | 43200 | 44665 | 44753 | +1465 |

Primary rule PASS: +983/48000 (+2.0479 pp); 24 wins, 0 losses, 0 ties; one-sided seed sign p=2^-24. Linear beats tree on all 24 primary seeds (454 more correct). Tree has more true positives (1642 vs 1447), also more false positives (659 vs 10). On weak scale=1 the tree loses to floor in aggregate; 9 wins, 12 losses, 3 ties. On stronger scale=4 its gap to linear narrows, but linear is still 88 more correct overall. Scale diagnostics are descriptive (not extra admission tests); scale affects spike and level-shift amplitudes, not frequency-change cases. The fresh batches condition on 10% prevalence versus 10.5% original dev; same generator mechanism and primary scale, not exactly same marginal sampling. Not real-world transfer or a fresh formal holdout.

## Decision and limits

The tree is a useful different trade-off rather than a universally superior model. Its local fresh primary advantage over mandatory floor survives seed variation, and its operating boundary matters. No new PR, production card change, paid proposer activation, or protected scoring change. The existing Q104 draft remains the owner decision. Guarded runs for the other three tasks have not been performed. No measurements of fresh-window instruction counts or real-world accuracy.
