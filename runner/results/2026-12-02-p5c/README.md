# P5c result: the proposer's new leaders on a held-out 20% of train (plan: runner/proposals/confirm/PLAN-P5c.md)

Runs: text 46792188966, optdigits 46792204554 (confirm.yml, proposals commit d98de1e9b52e5e80662c61cfa435f3e8aa8299b2,
split seed 20261202; confirmation items: text 4,800, optdigits 573). Files: `DECISION-<task>.md` and `confirm-<task>.json`
are the runs' `confirm` artifacts, unchanged; `overlap.py` and `overlap-text.json` are a check added after the run.

## Text: the first proposal confirmed above every family on held-out data
- **Rule 1: 5 of 5 hold.** The leader, prop-46084072558-2 (an interpolated n-gram character model, orders up to 5),
  reads 0.5375 against label-gbdt 0.4033: **+0.134 ± 0.0064 (21 SE)**, and +0.198 / +0.193 over mlp16 / linear.
  The fifth-ranked proposal is still +0.050 ± 0.0069 over gbdt.
- **Rule 2: 5 of 5 advance.** The leader costs 40,533 Ir/item against gbdt's 88,068 (0.46×): more accurate and cheaper.
- **Rule 3: no winner's curse here.** Every score rose from dev to this split (proposals by 0.023, baselines by 0.011);
  the proposals rose 0.013 more, the opposite of the forecast direction.

**Check added after the run (not one of the fixed rules): window overlap.** Text items are 16-byte windows cut at random
places in one text, and the 80/20 cut is random, so 1,560 of the 4,800 held-out targets lie inside a kept item's window.
The n-gram proposals count n-grams inside their inputs, so on those items they have seen the target in context. That leak
is real but small, and it does not explain rule 3's sign: on the clean items the proposals still rose 0.013 more than
the baselines from dev. The leader scores 0.567 on the overlapping items and 0.523 on the rest; gbdt 0.415 and
0.398. On the 3,240 items with no overlap, every proposal still holds rule 1: the leader is +0.126 ± 0.0079 over gbdt
(16 SE), the fifth +0.049 ± 0.0085 (5.8 SE). The dev split (a separate region of the text, no such overlap) gave the
leader +0.108 over gbdt. `overlap.py` rebuilds the positions and checks them against `tasks/text/card.json`'s digests.

## Optdigits: one of five holds, narrowly
- **Rule 1: 1 of 5.** prop-46768330808-0 reads 0.9843 against gbdt 0.9703: +0.0140 ± 0.0065 (2.14 SE; the rule needs
  more than 2), +2.4 SE over mlp16, +3.0 SE over linear. The other four (identical scores, 0.9738) are within 1 SE of gbdt.
- **Rule 2: 1 of 5 advances** (the same one). It costs 263,447 Ir/item, 6.2× gbdt: more accurate, much dearer.
- **Rule 3: winner's curse, in direction.** The five dropped 0.013 from dev; baselines 0.006; excess 0.0068.
- 573 items and a 2.14 SE margin: one more split could easily read it as a tie, as P5b's leader did.

## Forecasts (made before the runs)
| forecast | p | outcome | Brier |
|---|---|---|---|
| text leader holds rule 1 | 0.75 | yes | 0.063 |
| at least 3 of 5 text proposals hold rule 1 | 0.5 | yes (5) | 0.250 |
| rule 2 advances at least 1 on text | 0.6 | yes (5) | 0.160 |
| optdigits: rule 1 holds for 0 of 5 | 0.65 | no (1) | 0.423 |
| proposals drop more than baselines on both tasks | 0.7 | no (text rose more) | 0.490 |

Mean Brier 0.277: under-confident on text, over-confident that digits would repeat P5b.

## Caveats
One split per task, one host. The held-out items were in train when the proposals were scored on dev, so this removes
selection on dev, not every fit to train. Splits differ in difficulty (every model scores higher here than on dev), so
only paired differences within a run compare. Text inputs are 16 bytes of context: these results say nothing about longer
contexts or other corpora.
