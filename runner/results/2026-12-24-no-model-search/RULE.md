# Trial: can a search that calls no language model match the proposer on `anomaly`? (fixed 2026-12-23 19:31:00 UTC, before any dev score)

Task data: tasks/anomaly scale 2 (card digests 6810825b train.in, 091b6aaa dev.in). The sealed test split and P5f's seed 20261224 are not touched.

Search: MAP-Elites over cost cells (Mouret & Clune 2015). A program is a set of cheap byte-sequence features plus boosted oblivious trees. Two
islands (seeds 1, 2) of 4,000 programs each. Selection uses the 4,000 training windows only, by 4-fold cross-validation.
The feature grammar was written once by Claude Opus 5.6 for any fixed-length time-ordered byte input. No model is called while it searches.

Comparison: at the cost of each of the proposer's five front programs that P5f names (2,310 / 2,508 / 5,009 / 5,976 / 11,079 instructions an item),
take the searched program with the best training score whose measured cost is no higher, and score it once on dev (2,000 windows), paired by item.
The proposer's five were picked on dev as the best of 225 valid programs, so this comparison favours the proposer.

Rule, per cost: better if the paired difference exceeds +2 SE, worse if below -2 SE, else level.
Overall: the search holds if it is worse at none and better at 3 or more; fails if worse at 3 or more; otherwise mixed.

Added 2026-12-23 19:44:21 UTC, still before dev was opened. The search gave one program for all five limits (2,300 instructions, cross-validated
accuracy 0.9900), so the five comparisons are of that program with each of the proposer's five. Reported beside it, not deciding: the best
training-side programs under 310, 520 and 1,000 instructions (308 at 0.9752, 512 at 0.9808, 981 at 0.9865).
