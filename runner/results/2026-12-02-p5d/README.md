# P5d result: the text proposal holds on the sealed test split; a textbook Kneser-Ney n-gram beats it

Plan: `runner/proposals/confirm/PLAN-P5d.md`, frozen as ledger plan entry 5 (sha256 38f66bd3…) before the run.
Run: gate.yml 46826559076 (text, split=test, plan 5, 3 rounds; GitHub-hosted, Xeon 6975P-C, bwrap jail); dry run on
dev: 46816901959. Every candidate's training reproduced byte-identically twice (`reproduce-text.json`). `DECISION.md` is
`runner/proposals/confirm/decide_p5d.py` applied to `test-text.json` (script written while the run was in progress,
checked on the dry run's dev output, before the test output was read). `records/` are the counter's raw records.

Test split: 5,000 next-character items from the last 10% of tinyshakespeare, never scored before.

| | accuracy | ± SE | Ir/item |
|---|---|---|---|
| label-kn (Kneser-Ney reference) | 0.4824 | 0.0071 | 80,396 |
| label-ngram (the free model's proposal) | 0.4600 | 0.0070 | 38,966 |
| label-gbdt | 0.3674 | 0.0068 | 131,154 |
| label-linear | 0.3282 | 0.0066 | 7,360 |
| label-mlp16 | 0.3200 | 0.0066 | 10,130 |
| majority | 0.1494 | 0.0050 | 319 |

- **Rule 1 holds.** The proposal is above every family: +0.093 ± 0.006 over gbdt (15.7 SE), +0.140 over mlp16 (21.3 SE),
  +0.132 over linear (20.1 SE). The P5c result survives the sealed split.
- **Rule 2: the reference is better.** label-kn − label-ngram = +0.022 ± 0.005 (4.4 SE). The proposal is a weaker form
  of a known method: equal-weight interpolation with additive smoothing, against Kneser-Ney's discounting and
  continuation counts (and a context one symbol longer: label-kn tuned to order 6, label-ngram's grid stops at 5; on dev
  label-kn fixed at order 5 still led, 0.5113 against 0.4998).
- **Rule 3: neither dominates.** label-kn is more accurate; label-ngram costs 0.48× its instructions per item. Both
  sit on the accuracy-cost front.
- Every score is lower than on dev (e.g. gbdt 0.392 → 0.367): the end of the play is harder text. Only paired
  differences within this run compare.

## Forecasts (before the run, PLAN-P5d.md)
| event | p | outcome | Brier |
|---|---|---|---|
| rule 1 holds | 0.93 | yes | 0.005 |
| rule 2: reference better | 0.60 | yes | 0.160 |
| label-kn costs more Ir/item | 0.80 | yes | 0.040 |

## What it means
The loop found, on its own, a model family that beats every baseline it had by 9-14 points on unseen text, and that
result holds on a sealed split. It did not beat what is already known: a 1998 smoothing method is 2.2 points better.
Per the plan, label-kn becomes a text baseline the proposer must beat (a follow-up change to the proposer), so the
leaderboard stops rewarding rediscovery.
One task (16-byte context, one small corpus), one host.
