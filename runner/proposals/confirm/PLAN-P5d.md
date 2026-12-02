# P5d: does the confirmed text proposal hold on the sealed test split, and how far is it from the textbook method? (plan fixed before any test run, 2026-12-02)

**Why.** P5c confirmed prop-46084072558-2, an n-gram character model a free model wrote, above every family on a
held-out 20% of text train (+0.134 ± 0.006 over gbdt; `runner/results/2026-12-02-p5c/`). Two questions are left before
that is a result about the loop and not about one split:
1. Does it hold on `text`'s test split? Test is 5,000 items from the last 10% of tinyshakespeare, a region no
   proposal, baseline or tuning step has scored (tasks/build.py; the card's `test_gate: plan`). Unlike P5c's random cut,
   no test window overlaps a training window.
2. Is it better than what is already known? Gradient-boosted trees are a weak bar for next-character prediction;
   the standard one is an n-gram with interpolated modified Kneser-Ney smoothing, "the de-facto choice for language
   modelling" (Chen & Goodman 1998, TR-10-98; Pibiri & Venturini 2018, arXiv:1806.09447). If the free model only
   rediscovered a weaker version of a textbook method, the claim is "the loop finds known good methods", not "it beats
   them".

**Candidates, fixed now** (all in `runner/candidates/`, code frozen by the ledger plan's digests):
- `label-ngram`: prop-46084072558-2, byte-identical to P5c's (train.py 90ff792c…, infer.c 2515f3df…).
- `label-kn`: interpolated modified Kneser-Ney, three discounts per order from count-of-counts, continuation counts
  below the top order, order chosen from 3-7 on the last 20% of train (the card's tuning rule), written by Claude for
  this plan from Chen & Goodman sec. 3.5. Same information as label-ngram: every n-gram inside each 17-symbol item.
- Families: label-gbdt, label-mlp16, label-linear; floor: majority.

**Seen before this plan (disclosed):** on dev (6,000 items, one local run, confine jail) label-kn read 0.5157 and
label-ngram 0.4998 (P5's recorded dev score, reproduced exactly); paired difference kn − ngram +0.0158 ± 0.0047.
label-kn's design and order grid were written before that dev run. One change after it, from an independent review
of label-kn: each discount is clamped to [0, k] (at order 1 the third discount came out negative); dev predictions are
unchanged (0.5157). Its tuning picks order 6; the reviewer measured label-kn fixed at order 5 (label-ngram's grid
ceiling) at 0.5113 on dev, so the gap is not only the wider order grid. Both figures are reported with the result.

**Run.** `gate.yml` with task=text, cands `majority label-linear label-mlp16 label-gbdt label-ngram label-kn`, 3 rounds.
First split=dev with no plan (the no-cost dry run AGENTS.md requires of a new path); then split=test with this plan's
ledger entry number. run.py refuses the test split unless the entry freezes every digest and the ledger verifies.

**Rules, fixed now.** Paired difference d(X, Y) over the 5,000 test items and its SE as
`runner/proposals/confirm/decide.py` computes them (`paired`).
1. **Holds on test:** label-ngram is above every family if d(ngram, F) > 2 SE for F = gbdt, mlp16 and linear.
2. **Against the textbook reference:** d = d(ngram, kn).
   d < −2 SE: the reference is better (the proposal is a weaker form of a known method);
   |d| ≤ 2 SE: matches the reference; d > 2 SE: beats the reference.
3. **Cost:** label-ngram advances over label-kn on the accuracy-cost front if label-kn is not at least as accurate
   (within 1 paired SE) and cheaper in Ir/item; reported both ways.

**What a result changes.**
- Rule 1 holds: the README's Best result gains "holds on the sealed test split" with the run id. Rule 1 fails: the P5c
  claim is withdrawn from Best result and the README says why.
- Rule 2 says the reference is better or matches: the README says the loop rediscovered n-gram modelling, and
  label-kn becomes a text baseline the proposer must beat (P5's family list), so the leaderboard stops rewarding
  rediscovery. Beats the reference: that becomes the Best result, after an independent check of label-kn's code
  (a weak reference would make that claim empty).
- A ledger verdict entry records the outcome against this plan.

**Forecast (Claude, before the test run).** Rule 1 holds (p = 0.93). Rule 2: reference better (p = 0.6), matches
(p = 0.35), beats (p = 0.05). label-kn costs more Ir/item than label-ngram (p = 0.8; dev: 81,785 against 39,672).
