# Q85: is the research claim decider miscalibrated? (rule fixed before any label is read)

Written 2026-12-04 22:40Z shift, before the labels exist.

## Data
- `claims.json`: every quote-verified claim (script kept) of every worker research attempt since 2026-11-24 that reached
  the claim decider (outcome no_claims, merged or pr): 250 claims, 74 runs, 63 items (freeze.py over the runs' `result`
  artifacts; queue at pilot 2026-12-04 22:40Z). `p_old` is worker/research_job.py decide_claims' p for that claim in that
  run (keep at p >= 0.5). Bands: 85 at >= 0.5, 41 in 0.3-0.5, 121 below 0.3, 3 with no p.
- `sample.json`: 90 claims drawn uniformly (random.Random(85)) from the 247 with a p, plus 6 planted known answers
  (3 keep: the claim restates its quote and answers part of the question; 3 drop: off-question, or the claim says more
  than its quote), shuffled.

## Labels
One separate labeller (a Claude Haiku agent, no p, no run or item id, not told which rows are controls) labels each row
by the decider's own standard: keep only if the quote supports the claim, the claim says no more than the quote, and it
answers at least part of the QUESTION (not merely the same field). Labels go to `labels.json`.
- If any of the 6 controls is labelled wrong, the labels are not used; the labelling is redone once by another labeller,
  and if that also misses a control the test is recorded as invalid (not bent).

## Rule
Precision at threshold t = share labelled keep among sampled claims with p_old >= t; recall = share of labelled-keep
claims with p_old >= t. For t in 0.5, 0.4, 0.3:
1. Adopt the lowest t whose precision is >= 0.85 (Wilson 95% lower bound reported alongside, not used to decide).
2. If no t below 0.5 reaches 0.85, keep 0.5 and record why (the decider is not the bottleneck at lower bars, or the
   claims themselves are off-question: the share of labelled-drop claims among the 9 no_claims runs says which).
3. Separately, the request with two controls added (Q85's second half) is a replay on free compute
   (decisions-probe.yml checker review:claim-control, probe.py): the controls must hold on every request before
   decide_claims gains them. That step is a free-worker item; it does not change the threshold decision above.
