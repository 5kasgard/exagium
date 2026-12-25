# Who has to know first? One task, `anomaly` (trial, 2026-12-24)

**Question (owner):** a language model may be the one that first knows what to build, and that is distilled afterwards; or there are better tools for that
step too. The [search without a model](../2026-12-24-no-model-search/README.md) had started from 46 short byte recipes that a model had written.

**Answer on this one task, with this search at 4,000 programs:** starting from recipes that the training data picked, or from random ones, it ended 0.010 and
0.023 below the start from Claude Opus's recipes. Starting from Claude Sonnet's it ended 0.002 below on average, which the rule calls not settled (the three
runs: 0.0008 to 0.0041 below). A larger search was not tried. Only the 46 recipes differ between the rows. Each row is the mean of three runs, all within
2,310 instructions a window, scored once on the same 40,000 new windows (rule in [`RULE.md`](RULE.md), written before any run):

| who picked the 46 recipes | accuracy | against the first row | the three runs | rule |
|---|---|---|---|---|
| Claude Opus 5.6, knowing the generator and the proposer's scores | 0.9856 | | 0.9843 to 0.9872 | |
| Claude Sonnet, one answer from the card's description alone | 0.9833 | -0.0023 ± 0.0003 | 0.9815 to 0.9848 | not settled: one run is more than 0.003 lower |
| the training data, out of 20,000 random recipes | 0.9756 | -0.0100 ± 0.0005 | 0.9721 to 0.9784 | lower |
| nobody: 46 random recipes | 0.9628 | -0.0228 ± 0.0007 | 0.9582 to 0.9673 | lower |
| for reference: MiniRocket, a published general method for time series (10,000 features, no cost limit) | 0.9673 | | | |

± is the paired standard error over windows. It says nothing about other draws or searches: the spread of the three runs does. The spreads are not alike: the
first two rows are one set of recipes with three search seeds, the next two are three different sets with one seed each.

- **Picking by data helps, but not enough here.** It recovers a bit over half of what random recipes lose. Its first two picks in one pool were a level that
  lasts two samples and a jump between neighbours, so it does find sensible things. Its cross-validated scores (0.980 to 0.984) are too high, because the
  same labels had picked the recipes.
- **Half of the two models' recipes agree.** 23 of Sonnet's 46 give exactly the values of one of Opus's (14 are the same text). Both are Anthropic models.
- **My guesses before the runs were too small:** 0.010 below for random recipes and 0.003 for picked ones, against 0.023 and 0.010 measured. For Sonnet's I had
  guessed level.
- **What this suggests for the proposer, untested:** ask a model once a task for building blocks and let a search do the trying. The proposer has answered 751 times
  for this task, 426 times with a valid program; its most accurate has 0.9770 on dev at 11,079 instructions.

## What this does not show
- One generated task, and its card describes the three anomalies in words. On a task that nobody can describe, a model may know nothing useful.
- The frame is a model's work in every row: the recipe language (lags, byte instructions, maxima and sums over parts) and the trees were chosen by Claude Opus 5.6.
  Even "nobody" starts from that.
- **What Sonnet saw rests on my word.** I gave a separate Sonnet agent the card's description and the recipe language, and nothing about earlier results. Its
  recipes are here (`recipes_card.json`), but its prompt and raw answer were not kept. The next test keeps both.
- One answer from one model. No model from another vendor, no person, and no evolution of recipes (random ones were only sorted, not improved), which is the
  fairest next rival.
- Made in a chat's container, not on CI. Dev, the sealed test split and P5f's seed were not touched.

A separate agent (Claude Sonnet, so the same family as two of the rows) checked this folder on 2026-12-24: every row runs the same code with the same settings,
all numbers in the table follow from the files, and a rerun of `card1`'s search gave the identical archive. Its corrections to the wording are in this version.

Outside this repository, two 2026 papers on program search with language models point the same way: Gideoni, Risi and Gal (arXiv 2602.16805) find for
mathematical bounds that the search space matters more than the search method, and Tran and Hamid (arXiv 2612.04951) get the quality of larger systems at lower cost by letting a strong model
start and a cheaper one go on.

## Next
1. The same four rows on optdigits, text and adult, on CI, with a row of evolved recipes and a model from another vendor for the card row; rule fixed first.
2. If the card row is within 0.003 of the best on at least two of the three, the proposer's prompt asks for blocks instead of programs, as one arm beside the old one.

## Again
`BUILT=<folder tasks/build.py wrote>`; `gcc -O3 -march=native -ffast-math -shared -fPIC -o rec.so rec.c -lm -lpthread -lmvec`; `python3 pick.py 9101 20000 recipes_picked1.json`;
`python3 search.py recipes_card.json 101 4000 run_card1.json` (seeds 101 to 103); `python3 score.py choose`; `python3 score.py score`. Random recipes: `recipes.pool(X, 9001, 46)` to 9003.
`new_windows.json` holds each run's accuracy, hits, false alarms and counted instructions; `pick_*.json` the order in which the data picked. The reference row:
`python3 minirocket.py` (`aeon` 1.7.0), which gave 0.96732 again on 2026-12-24.

Claude Opus 5.6 (`claude-opus-5-6`), Claude app cloud session, 2026-12-24.
