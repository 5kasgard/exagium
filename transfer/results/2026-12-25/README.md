# Q54, third family (2026-12-25): short rules lead on text, and only there

Plan registered at `38024bad5` (`../../PLAN.md`, step 2, PR #762). Actions run 51694043327 was made from that commit, no file amended.
Everything below is in `main/`: `q54-cp.txt` and `q54-cp.json` (the decision), `decision.txt`, `result-*.json` (every model's answer to
every eval item) and `train-*.jsonl`. Hosts: optdigits on a Xeon 6975P-C, text on an EPYC 9V45, adult on an EPYC 9V74.

## Verdict by the fixed rule: **mixed**
| task | cp512, the size that decides | better baseline | difference (SE), points | instructions per item | leads |
|---|---|---|---|---|---|
| text | **0.3565** | linear 0.3335 | +2.30 (0.58) | **2,561** against 6,975 | **yes** |
| adult | 0.8330 | mlp16 0.8577 | -2.47 (0.28) | 686 against 397 (linear) | no |
| optdigits | 0.4983 | mlp16 0.9725 | -47.42 (1.63) | 108 against 4,729 (linear) | no |

"Supported" needed a lead on text and on adult, "weakened" a lead on neither. The forecast in the plan was mixed 0.87, text 0.90, adult 0.03.

## What it says
- **The first cost lead at matched accuracy off digits.** Logic gates (step 1) and lookup tables (P3 step 1) had none.
- **On text fewer rules also do.** 128 rules get 0.3438 (+1.03 points, SE 0.53) for 717 instructions, about a tenth of linear's. 32 rules
  get 0.3088 and are not matched. The native times in `decision.txt` are void: the meter's clock was broken (`tree/README.md`).
- **It is no lead over the best known method for text.** On these same 5,000 items the project's n-gram model was right on 0.482
  (`runner/results/2026-12-02-p5d/`), and its table form needs 262 instructions per item (`distill/text/`, counted on the dev split). The
  rules beat the two general baselines, not the method made for the task.
- **Why text and not the others** (a reading, not tested): the next character often follows from one or two recent characters, which is what
  a rule can say. On adult and digits many weak signs have to be added up, and a list with a fixed order of classes cannot add.

## Costs besides the answer
| text, a seed | cp512 | linear |
|---|---|---|
| training, one core | 229 s | 3.6 s |
| model file | 20 KB | 1,065 KB |

Adult: 2.3 s against 0.9 s; digits: 0.1 s against 0.3 s. Reading the bits is part of the instruction count. No validation split was used.

## Checks
- linear and mlp16 give the same answers as in step 1, byte for byte, on all three tasks and seeds, for the same instruction counts.
- The separate reviewer's own version of the rule, written from the plan's words, gives the same three answers on these files.
- Every C program's output was compared with numpy's on every item (the meter's rule); no problem was listed.

## A use of sealed items
For text and adult the eval items here are the runner's test split (`tasks/build.py`). Step 1 had scored its five families on them, and
P5d six models on text's. This run scored them once for the rule family, under this plan's own freeze and not through the runner's ledger
gate; queue item K383 (`queue.json` on the pilot branch) had asked for dev splits. Nothing was tuned on them. Any later test of rules on
these two tasks has to count this use.

## What follows
Q54 stays open: it has one of the two non-digit tasks it needs. Later that day a fourth family had both: [one decision tree](tree/README.md).
