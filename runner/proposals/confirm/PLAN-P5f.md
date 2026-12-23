# P5f: do the proposer's programs for the anomaly windows hold on new data? (plan fixed before any run, 2026-12-23)

**Why.** `anomaly` (tasks/anomaly.py; the third generated task, queue P3) has had 751 answered proposals, 426 valid (proposals branch at
48225e31b93df2ff8d62949796cdfffa097a026b). 135 of the valid ones read above every trained family on dev, 108 of those for fewer instructions than
the most accurate family. No other task looks like that: P5b, P5c and P5d found one leader (text), and it lost to the textbook
method. But each leader here is the best of hundreds of scores on the same 2,000 dev items, and none was ever scored on other
data. This is the product's own question (does the loop find better models?), so it comes before more machinery.

**Candidates, fixed now by rule:** the entries of the accuracy-cost front on dev that read above every family, without the one that
gains least over the next cheaper (prop-50475900070-0, +0.0005 at 1.7 times the cost), since the workflow takes five:

| candidate | dev accuracy ± SE | Ir/item |
|---|---|---|
| prop-50388001848-1 | 0.9595 ± 0.0044 | 2,310 |
| prop-51300380520-1 | 0.9625 ± 0.0042 | 2,508 |
| prop-51204074474-0 | 0.9640 ± 0.0042 | 5,009 |
| prop-51217519837-0 | 0.9700 ± 0.0038 | 5,976 |
| prop-50380682638-0 | 0.9770 ± 0.0034 | 11,079 |

Baselines: label-gbdt (dev 0.9240, 3,044 Ir/item), label-mlp16 (0.9290, 7,725), label-linear (0.9240, 1,920), and also
label-mlp2l (0.9405, 33,831), the most accurate family on this task. The majority class is run beside them as the floor; no rule uses it. label-knn (0.9215) and label-wisard (0.9030) are left out: on
dev both are less accurate than label-gbdt, and label-knn costs 3.1 million Ir/item.

**Data.** The windows come from a generator, so the held-out set is new: 8,000 windows from `tasks/anomaly.py` with seed 20261224 (the
task itself uses 2027), same length, rate and scale. Every candidate and baseline trains on the task's own 4,000 training items, as it
did for its dev score, so what is scored is the same program. P5c's way, a fifth of train held out, would give 800 items and a
paired SE near 0.008 on differences near 0.02; 8,000 give about 0.003. Neither dev nor the sealed test split is used.

**Rules, fixed now** (P5b's and P5c's, with label-mlp2l among the families; decided by `decide.py`):
1. "Above every family" stands for a proposal if its paired difference over each of gbdt, mlp16, linear and mlp2l exceeds 2 SE.
2. An advance on the accuracy-cost front if no baseline is at least as accurate (within 1 paired SE) and cheaper in Ir/item.
3. Winner's curse: the five's mean drop from dev to the new data, minus the baselines' mean drop.
4. Reported, not deciding: the cheapest proposal for which rule 1 holds, and its Ir/item as a share of label-mlp2l's.

**What a result changes.** Rule 1 holding for any of the five: the README's Best result and Progress gain it with the run id, worded
as "above our trained families on a generated task", and the next plan asks the two questions P5d asked for text: does it hold on
the sealed test split, and does it beat a textbook detector written for exactly these three anomalies (a least-squares sinusoid with
tests on the residual)? Until that is run nothing here says "better than known methods". Rule 1 holding for none: the dev
leaderboard overstates progress on this task too, and arms.py's reward needs a held-out part before more calls go to it.

**Forecast (Claude Opus 5.6, before any run).** Rule 1 holds for prop-50380682638-0 (p = 0.97), for at least 4 of 5 (p = 0.85) and for
all five (p = 0.7). Rule 2 advances at least 4 (p = 0.8). Rule 3: the proposals drop more than the baselines, by under 0.005 (p = 0.7).

**Run.** One dispatch of confirm.yml once this is on main: task=anomaly, the five above in that order, commit
48225e31b93df2ff8d62949796cdfffa097a026b, seed 20261224. Free compute, no model call, no secret; generated code runs only in the jail.
Results and DECISION.md go to runner/results/2026-12-2x-p5f/ with the run id.
