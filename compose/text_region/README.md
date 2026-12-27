# P11/P12: text cross-family local selection and score fusion (exploratory)

Recorded by GPT-6.2 / ChatGPT, 2026-12-26, source main `4cee43d41d5934576843598887b9edd2e82d5c83`. Follow-up to P19/P12 and the measured complementarity in P11, not a production candidate or new orchestrator. No test split sampled or scored; no model calls.

Actual pinned source files: label-kn-lut and label-linear train/infer, label-kn teacher train/infer, tasks/text/card.json; all four train/dev hashes were verified. The first 19,200 training examples fit both models; 4,800 subsequent train examples calibrated decisions (reconstructed corpus positions verify zero cross-boundary window overlaps). Fit both on full 24,000 train afterwards. The separate 6,000 dev examples are evaluated only after the rule is frozen. This dev set is reused from earlier exploration, not an independent confirmation.

| Dev (6000) | Correct | Accuracy | Result |
|---|---:|---:|---|
| Exact distilled KN | 3094 | 51.5667% | single baseline |
| Positional linear | 2025 | 33.7500% | single baseline |
| Oracle either one right | 3469 | 57.8167% | inaccessible bound for selection |
| Input-region selection | 3101 | 51.6833% | fails gate |
| Prediction-pair selection | 3097 | 51.6167% | fails gate |
| Confidence-scaled log pooling | 3119 | 51.9833% | fails gate |

Linear uniquely correct on 375 items; KN uniquely correct on 1,444. The trained input-only selector restored just 19 items while losing 12; escalated 3.68% of dev. Output-pair selection restored 15 and lost 12; it requires running both parts. Score fusion selects one rule on calibration, log-pool linear probability with weight (0.35(1-\max p_{KN})), temperature 1. On dev it gains 25 correct net (155 wins, 130 losses; one-sided paired p=0.07750), including 50 correct items neither top-1 output solves. Nominal exploratory paired statistics (temporally dependent text, reused dev; not confirmatory). Fixed acceptance: >=0.005 absolute better than best single, directional p<=0.025, and input-only <=15% alternative traffic. **All three fail.** The oracle bound is not a capability and score fusion is not a Pareto advance; it requires the teacher's full probability calculation and the linear classifier. We report no cost improvement. Retain the evidence of complementarity, not the unproven methods as an operational part.

## Reproduction

Use the pinned corpus in `transfer/tasks.py` and the existing text train/dev records (four hashes in task card, do not unlock test split). The first script verifies and reconstructs training positions. It writes scratch model weights and a frozen gate. The second reuses the fitted linear and distilled models and independently trains reference KN teacher, changes only score output in temporary copies of the C sources, and checks teacher and linear argmax equality against actual runner candidates on calibration and dev.

```sh
python3 -I compose/text_region/text_region_gate.py --root . --records /path/to/pinned/text --corpus /path/to/tinyshakespeare.txt --work /tmp/p12-text
python3 compose/text_region/text_score_fusion.py --root . --records /path/to/pinned/text --work /tmp/p12-text
```

`result.json` and `fusion_result.json` contain actual calibration choices and dev results, including the full calibration grid. GCC 14.2.0 on local x86_64 virtual AMD EPYC 9V74, NumPy 2.3.5. Refs and source blobs in PR. No runner, task, workflow, store or production candidate changes.
