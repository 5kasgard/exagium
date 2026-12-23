# P5f result: the proposer's programs for the anomaly windows hold on 8,000 new ones; a search without a model is still better (plan: runner/proposals/confirm/PLAN-P5f.md)

Run 51434632742 (confirm.yml on main 77f52eede, the plan's one dispatch; proposals commit 48225e31b93df2ff8d62949796cdfffa097a026b, seed
20261224, free compute, no model call). `DECISION.md` and `confirm.json` are the run's artifact, unchanged. `recheck.py confirm.json`
works the decision out again from the results per item, without `decide.py`, and agrees.

## By the rules fixed before the run
| | new windows (8,000) | dev (2,000) | instructions an item | over `label-mlp2l` |
|---|---|---|---|---|
| prop-50388001848-1 | 0.9604 ± 0.0022 | 0.9595 | 2,309 | +0.0060 ± 0.0026 (2.3 SE) |
| prop-51300380520-1 | 0.9617 ± 0.0021 | 0.9625 | 2,507 | +0.0074 ± 0.0027 (2.8 SE) |
| prop-51204074474-0 | 0.9639 ± 0.0021 | 0.9640 | 5,007 | +0.0095 ± 0.0025 (3.8 SE) |
| prop-51217519837-0 | 0.9663 ± 0.0020 | 0.9700 | 5,975 | +0.0119 ± 0.0026 (4.6 SE) |
| prop-50380682638-0 | 0.9789 ± 0.0016 | 0.9770 | 11,078 | +0.0245 ± 0.0023 (10.4 SE) |
| `label-mlp2l`, the most accurate family | 0.9544 ± 0.0023 | 0.9500 | 33,625 | |

- **Rule 1: 5 of 5 hold.** Each is above the four families compared (gbdt, mlp16, linear, mlp2l) by more than 2 paired SE; `label-mlp2l` is the closest
  for all five. The two cheapest hold narrowly. (Not in the plan: all five also pass Holm's correction for five tests at 0.05.) `label-knn` and
  `label-wisard` were left out by the plan; on dev they have 0.9350 and 0.9215, less than any of the five.
- **Rule 2: 5 of 5 advance** the accuracy-cost front of those families.
- **Rule 3: an excess drop of 0.0040.** The five lost 0.0004 on average from dev while the families gained 0.0036. The error of that excess is about
  0.0045, so this run cannot tell a small winner's curse from none. The leads over `label-mlp2l` shrank from 0.0095, 0.0125, 0.0140, 0.0200 and
  0.0270 to those in the table.
- **Rule 4:** the cheapest one above every family costs 0.069 of what `label-mlp2l` does.

## What it says
1. **The loop finds programs above our trained families, on a generated task.** The five are five of the six entries on the accuracy-cost front of 221 valid
   programs that read above every family (by accuracy alone they rank 1, 2, 12, 26 and 53), and they come in the same order on the new windows as on dev.
   How far dev flatters such a choice stays open: by rule 3 it could be as much as the cheapest program's whole lead.
2. **The proposer is not the best tool for this task.** The search in `../2026-12-24-no-model-search/`, which calls no language model while it runs, has
   0.9869 ± 0.0008 on 20,000 other new windows for 2,301 instructions. At that price the proposer's program has 0.9604 here (0.0265 ± 0.0023 less), and
   its most accurate one 0.9789 for 11,078 (0.0080 ± 0.0018 less). These two gaps are between different sets of windows, so they are not paired. Two
   things favour the search: Claude Opus 5.6 wrote its building blocks once, knowing the generator and the proposer's scores, and its price rests on
   hand-written vector instructions, while the proposer's prompt allows libc and libm only. In plain C the same program costs 4,613; a smaller searched
   one then costs 1,212 and has 0.9760 on those windows, still 0.0156 above the proposer's cheapest.

## What it does not say
- That the outcome was a surprise. The reviewer of #740 had scored two of these programs on other new windows before this run. The candidates, rules and
  forecast were committed before that (f68b8bec3, 12-23) and were not changed for it; 62d485d8c corrected only the families' dev scores and two counts.
- One generated task, with three kinds of anomaly that we wrote ourselves; nothing about optdigits, text or adult.
- Nothing about known methods: no textbook detector was compared.
- One training run for each program, on the task's own 4,000 windows.

## Next
The plan's next questions were the sealed test split and a textbook detector (a least-squares sinusoid with tests on the residual), to see whether these
programs beat known methods. The search already shows that they are not the best program we have. So a proposal, to be decided before anything runs: keep
the one look at the sealed split for the best program of this task, whichever way it was found, with the textbook detector beside it.

## Forecasts (in the plan, made before the run)
| forecast | p | outcome | Brier |
|---|---|---|---|
| rule 1 holds for prop-50380682638-0 | 0.97 | yes | 0.001 |
| rule 1 holds for at least 4 of 5 | 0.85 | yes (5) | 0.023 |
| rule 1 holds for all five | 0.7 | yes | 0.090 |
| rule 2 advances at least 4 | 0.8 | yes (5) | 0.040 |
| the proposals drop more than the families, by under 0.005 | 0.7 | yes (0.0040) | 0.090 |

Mean Brier 0.049.

Claude Opus 5.6 (`claude-opus-5-6`), Claude app cloud session, 2026-12-24.
