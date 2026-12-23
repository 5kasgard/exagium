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

- **Rule 1: 5 of 5 hold.** Each is above every trained family by more than 2 paired SE; `label-mlp2l` is the closest family for all five. The two
  cheapest hold narrowly. (Not in the plan: all five also pass Holm's correction for five tests at 0.05.)
- **Rule 2: 5 of 5 advance** the accuracy-cost front of the trained families.
- **Rule 3: little winner's curse.** The five lost 0.0004 on average from dev, the families gained 0.0036: an excess of 0.0040. The leads over
  `label-mlp2l` shrank from 0.0095, 0.0125, 0.0140, 0.0200 and 0.0270 to those in the table.
- **Rule 4:** the cheapest one above every family costs 0.069 of what `label-mlp2l` does.

## What it says
1. **The loop finds programs above our trained families, on a generated task.** They were the best of 221 valid programs on 2,000 dev items, and
   that choice cost them next to nothing, so the dev scores that `arms.py` learns from can be trusted here.
2. **The proposer is not the best tool for this task.** The search in `../2026-12-24-no-model-search/`, which calls no language model, has 0.9869 ± 0.0008 on
   20,000 other new windows for 2,301 instructions. At that price the proposer's program has 0.9604 here (0.0265 ± 0.0023 less), and its most
   accurate one 0.9789 for 11,078 (0.0080 ± 0.0018 less). These two gaps are between different sets of windows, so they are not paired.

## What it does not say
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
