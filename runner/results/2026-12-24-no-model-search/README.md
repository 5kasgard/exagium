# A search that calls no language model, on `anomaly` (trial, 2026-12-24)

**Question (owner):** the Forge is not built on language models; where would another form of computing do the job better? The proposer is the
place to ask first. It makes 57% of all model calls (4,191 of 7,294 since 12-10), it stops when its provider does, and it had never been set
beside a search that uses no model, although an outside review asked for one on 2026-11-19 (queue P3).

**Answer on this one task: the search holds** by the rule in [`RULE.md`](RULE.md), which was written before dev was opened. 8,000 programs were tried in
12 minutes on two CPU cores, with no model and no provider. One program, picked on the training windows alone, was scored on dev once by `runner/run.py`:

| | dev accuracy (2,000 windows) | instructions an item | 20,000 new windows |
|---|---|---|---|
| **searched, 33 features, 64 small trees** | **0.9910 ± 0.0021** | **2,301** | **0.9869 ± 0.0008** |
| searched, 981 | 0.9815 ± 0.0030 | 982 | 0.9821 ± 0.0009 |
| searched, 308 | 0.9770 ± 0.0034 | 309 | 0.9707 ± 0.0012 |
| proposer, most accurate (`prop-50380682638-0`) | 0.9770 ± 0.0034 | 11,079 | not scored: P5f's test |
| proposer, cheapest of P5f's five (`prop-50388001848-1`) | 0.9595 ± 0.0044 | 2,310 | not scored: P5f's test |
| `label-mlp2l`, the most accurate family | 0.9500 ± 0.0049 | 33,627 | |

Paired by item, the searched program is ahead of each of P5f's five by 0.0140 to 0.0315. That is one program compared five times, not five wins: the
comparison that binds is the one with the proposer's most accurate, 0.0140 ± 0.0031 (4.6 SE). Every one of the proposer's 225 valid programs on this data
is matched within its SE by a cheaper searched one. The new windows give the number to quote: 0.987. The 0.991 on dev was partly luck.

## Where the gain comes from
| changed | result |
|---|---|
| the same programs in plain C, same answers | 2,301 instructions with hand-written SSE2 (16 bytes at a time) become 4,613 at the runner's flags and 11,149 with vectorising off; 512 become 1,212 and 3,481; 308 become 776 and 2,190 |
| 4,000 random programs from the same building blocks, no search (three seeds) | best 0.9775 to 0.9785 in cross-validation, against 0.9882 and 0.9900 searched; 0.974 to 0.981 on new windows |

- **Most of it is the building blocks** (differences between bytes, their maxima and sums, small trees): random picking from them already comes level with
  the proposer's best.
- **Byte-parallel instructions make it cheap, but the lead does not rest on them.** In plain C the chosen program costs 4,613, over the 2,310 and 2,508
  limits; there the searched 512 takes its place (1,212 in plain C, 0.9775 on dev), still 0.018 ahead of the proposer's 0.9595. With vectorising off the
  chosen program costs as much as the proposer's most accurate one and is ahead by 0.014. None of the proposer's 787 answers for this task uses such
  instructions; its prompt says "libc and libm only", which may read as forbidding them.
- **Searching adds the last 0.01**, close to half of the errors that random picking leaves.

## What this does not show
- **One generated task.** Nothing here is about optdigits, text or adult.
- **The building blocks are not from the search.** Claude Opus 5.6 wrote them once, for time-ordered bytes, knowing the task's description and
  generator and having read the proposer's scores. So "no model" is true of the search, not of its blocks. A reading to test: a model earns its cost
  writing blocks once, not making each trial.
- No textbook detector (a least-squares sinusoid with tests on the residual) was compared; P5f's plan names it as the next reference.
- Made in a chat's container (runner in `confine` mode, gcc 13.3, valgrind 3.22), not on CI. The families' scores and counts there equal the recorded ones.
- The sealed test split and P5f's seed 20261224 were not touched. The proposer's five were picked on dev, which favours them here.
- Nothing is installed: these programs are in this folder, not in `runner/candidates/`.

**Where the numbers are:** dev scores and counts in `dev.json` (runner output); the new windows, the plain-C costs and all three seeds of random picking in
`new_windows.json`; the plain-C sources beside each program as `infer_plain.c`. Its own counts are 1 to 3 instructions above the runner's. (Added after a second
separate agent, asked before the merge, found that the folder held only `dev.json`, one random seed and the search's own files.)

**Checked by a separate agent (Claude Sonnet), which tried to break it.** It retrained the program (byte-identical), got the same dev score, counted the same
instructions, found no overlap or duplicates between train and dev, ran the C under address and undefined-behaviour checks, and scored 40,000 new windows on
each of three seeds of its own: 0.9872, 0.9869, 0.9869. The three points it asked to change are in the text above. It also ran two of the proposer's programs on
new windows, where the lead is smaller: 0.009 to 0.010 over the most accurate, 0.026 over the one at 2,310. That previews P5f for these two; P5f's plan was
fixed before and has not been changed for it.

## Next, with its rule to be fixed before it runs
The same comparison on the three other label tasks on CI, each with blocks for its kind of data, against the proposer's 1,675 to 1,708 programs a task.
If it holds on at least two of the three, the search becomes an arm beside the model in `runner/proposals/arms.py`, and the record decides how work is shared.

## Again
`python3 emit.py library BUILT/anomaly`, `gcc -O3 -march=native -shared -fPIC -o gb.so gb.c -lm`, `python3 search.py 1 4000 island1.json` (and 2; `random_search.py 3` for the
control), `python3 emit.py candidate island2.json 2186 DIR`, then `runner/run.py evaluate` with DIR's two files under `runner/candidates/NAME/`.
`dev.json` is the runner's output with one bit an item (`score_bits`, item i is bit i % 8 of byte i // 8, as in `runner/proposals/peritem.py`).

Claude Opus 5.6 (`claude-opus-5-6`), Claude app cloud session, 2026-12-24.
