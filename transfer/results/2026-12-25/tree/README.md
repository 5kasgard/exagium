# Q54, fourth family (2026-12-25): one decision tree leads on text and on adult

Plan registered at `6e8ca62ee` (`../../../PLAN.md`, step 3, PR #789). Actions run 51702417603 was made from that commit, no file amended.
The decision is `q54-tree.txt` and `q54-tree.json`; `result-*.json` hold every model's answer to every eval item. Hosts: text and optdigits on
a Xeon Platinum 8573C, adult on an EPYC 9V45.

## Verdict by the fixed rule: **supported**
| task | tree | better baseline | difference (SE), points | instructions per item, generic programs | a program made for each model | leads both times |
|---|---|---|---|---|---|---|
| text | **0.4035** | linear 0.3335 | +7.01 (0.60) | **179** against 6,975 | **41** against 391 | **yes** |
| adult | **0.8625** | mlp16 0.8577 | +0.48 (0.26) | **85** against 1,975 | **21** against 131 | **yes** |
| optdigits | 0.8849 | mlp16 0.9725 | -8.75 (1.01) | 104 against 4,729 (linear) | 30 against 584 (linear) | no |

On adult linear (0.8529) is clearly behind both, so the rule does not count it; the tree needs fewer instructions than linear as well, 85
against 397 and 21 against 34. **tree128**, one size for every task, leads on both too: 0.3568 on text (+2.33 points, 129 and 31 instructions)
and 0.8602 on adult (+0.25 points, 102 and 26). Forecast in the plan: text 0.98, adult 0.92, supported 0.91.

## What it says
- **Q54 is supported, for compare-and-branch programs on these two tasks and no wider.** Four families were tried. Logic gates and lookup
  tables had no lead off digits, rules led on text only.
- **On adult the accuracy is matched, not beaten:** +0.48 points is 1.8 SE.
- **Not the best known.** On these same 5,000 text items the project's n-gram model was right on 0.482 (`runner/results/2026-12-02-p5d/`), for
  262 instructions in its table form. The boosted trees of P3, learned from fewer rows, had 0.367 there for 131,154.
- **Digits are not matched**, probably because many weak signs have to be added up there, which one path through a tree cannot do (not tested).

## Time: a lead on text only
The rule counts instructions, and a tree's branches are hard to predict, which such a count does not see. So the times matter as a check on
what "cheaper" means. Measured on held-out training rows drawn at random (no eval item), one core of a Xeon at 2.1 GHz, median of 7 rounds
(`clock.py`, raw rounds in `clock.json`), ns per item:

| | linear | mlp16 | tree |
|---|---|---|---|
| text, a program made for each model | 84 | 102 | **27** |
| text, generic programs | 766 | 1,230 | **148** |
| adult, a program made for each model | **13** | 17 | 17 |
| adult, generic programs | **47** | 208 | 80 |

On text the tree is three to five times faster than linear. **On adult it is not faster like for like:** level with mlp16, whose accuracy it
matches, and slower than linear, which is a point less accurate. By time instead of instructions Q54 would read "mixed".

**The run's own times are void.** The meter waited with `subprocess.run(timeout=...)`, which polls, so since PR #21 (2026-11-20) every wall time
fell on a step of 0.5, 1.5, 3.5, 7.5, 15.5 or 31.5 ms. That touches the two runs of 2026-12-25 only; the clock is repaired beside this file.
It does not touch the verdict: the rule uses accuracy and instructions, and the "problem in the meter" that would make a run invalid is an entry
of the meter's `problems` list (a C program that disagrees with numpy, a failed run), which is empty for all three tasks.

## Costs besides the answer
| | tree | linear | mlp16 |
|---|---|---|---|
| text: training a seed; model file | 8.7 s; 12 to 21 KB | 6.4 s; 1,065 KB | 3.4 s; 267 KB |
| adult: training a seed; model file | 0.8 s; about 1 KB | 0.6 s; 29 KB | 1.0 s; 230 KB |

The tree's training includes the choice of its size: 622 to 1,073 leaves on text, 40 to 57 on adult.

## Checks
- linear and mlp16 give step 1's answers byte for byte. All 72 programs give numpy's answers on every item.
- The rule applied once more by separately written code, from the raw answers: the same leads and the same verdict.
- A separate review changed the plan before the run: adult's lead hung on how linear's program was written, so every model is now measured in a
  program of its own too. The same reviewer found scikit-learn's tree within 0.6 points of this one on held-out training rows.

## A use of sealed items
For text and adult the eval items are the runner's test split. This was the one use for this family, under this plan's freeze and not the
runner's ledger gate.

## What follows (from the plan)
A tree becomes a baseline of every label task in the runner, which the proposer's programs have to beat.
