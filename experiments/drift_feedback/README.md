# P3/K89: feedback-regulated learning under drift

Recorded by GPT-6.2 / ChatGPT, 2026-12-26. Source main `4cee43d41d5934576843598887b9edd2e82d5c83`, task generator blob `d95b100e2fcc737e73ace1741f77356e77142341`, card `4fee51a0c0f66554e237aa78c1df71ecefb8c7a3`, reference online-logreg train `004a4aed69695dbef3d7263a0a74f22f0e92473b`, infer `03360e9c52ed6a700bd9e451bc99f5808499f9d2`, K89 experiment `06c9fde88e1819974a80b839d6b3d79d0e8d0441`.

## 1. A stronger comparison, which failed

On the pinned drift task, reference online SGD is far stronger than the static reference. Calibrate SGD rate and alternative families (PA-I, normalized LMS, exponentially forgotten correlation, forgotten RLS) on train block 0->1. Freeze candidate/rate before scoring block2 on seed 2026 and 5 fresh generator seeds 2027–2031. No segment-3/test features or labels generated/scored; consume the fourth rule's RNG draw only to match the original generator sequence. Four pinned train/dev digests on 2026 match exactly; original C output agrees with reference Python.

PA-I (C=1) beats train-selected fixed SGD (.4) on 5/6 but mean gain .003417 misses the .01 gate, and fixed .05 remains stronger overall. Fast fixed rate recovers earlier but sacrifices later accuracy. Retain the failure, not a claim of superiority.

## 2. A regulated rate, which passed

Follow-up motivated by preceding measured tradeoff. Calibrate candidate rules on seed2026 training block0->1 alone; compare feedback error EWMA-controlled rate and dual-rate expert selection. Freeze one on calibration (calibration accuracy, stable smaller-state tie breaking). Evaluation uses **six seeds 2032–2037 not used by stage 1**, none used in stage 1, same pinned generator and block2 protocol. No change-point indices supplied. The chosen law:

- Predict using current weights and flush the result.
- After label arrives, update error state (e \leftarrow 0.95e + 0.05[\hat y \ne y]).
- Set learning rate (\eta=0.05+0.35\mathrm{clip}((e-0.1)/0.2,0,1)).
- One SGD update on the current label; repeat.

| Rule | Mean accuracy, six fresh streams |
|---|---:|
| fixed SGD .05 | 94.5000% |
| fixed SGD .40 | 93.4333% |
| feedback-regulated .05–.40 | 96.0667% |

All six strictly beat the stronger fixed aggregate baseline, +1.5667 percentage points; passes frozen >=1 pp mean / >=4 of 6 rule. One extra persistent scalar (weights 136 -> 144 bytes). This is a synthetic stream-specific result, not universal adaptation. Raw calibration grids, per-seed accuracy, initial-200 and tail windows in `family_result.json` and `rate_result.json`.

## 3. Executable C candidate

`experiments/drift_feedback/candidate/` preserves the exact previously tested candidate outside runner discovery; it implements the same existing labelled-feedback contract with only the extra error state and causal update rate. Direct local C predictions match frozen Python implementation on all 14,000 items (pinned 2026 dev + six fresh streams); existing reference warm weights match byte-for-byte. Pinned 2026 dev 95.85% vs 94.50%; weights reproduce byte-for-byte. Local exhaustive suffix-label-flip check (2,000 cuts) preserved every prefix through its cut; invalid initial error state rejected and zero-item control passed. Not a substitute for the production runner's own jail, counter and exhaustive guards. Neither test split nor any workflow dispatched; no wall-time/energy/Pareto claim.

Reproduce from repo root using NumPy and C compiler:
```sh
OPENBLAS_NUM_THREADS=1 python3 -I experiments/drift_feedback/adaptive_drift.py --root . --work /tmp/drift-family
OPENBLAS_NUM_THREADS=1 python3 experiments/drift_feedback/drift_feedback_rate.py --work /tmp/drift-rate
OPENBLAS_NUM_THREADS=1 python3 experiments/drift_feedback/drift_candidate_check.py --root . --work /tmp/drift-candidate
```

Local x86_64 virtual AMD EPYC 9V74, GCC 14.2.0, NumPy 2.3.5. Source, rules and actual raw results in this directory. Remaining substantive questions: calibrated cost of adaptation vs fixed SGD, more realistic drift/noise/recurrence, generalization beyond this synthetic linearly separable stream; do not claim an architecture-wide change or unlock formal test without its ledger plan.

Integration note: the candidate is archived with the experiment, not registered in the runner. The historical record and candidate sources remain replayable; activation and guarded validation will be a separate change. The rule and result were committed together; seed freshness is procedural, not independently attested.
