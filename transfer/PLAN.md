# Transfer plan, step 1: do rankings transfer across kinds of task?

Fixed on 2026-11-18, before any full run. The commit that adds this file is the registration; the run that
answers it must come from a later commit that leaves this file, `decide.py` and the hyperparameters in
`families.py` unchanged (a check in `transfer.yml` compares them with the registered commit).

## Why
Every result so far holds for one task: optdigits (8×8 digit images). If the order of families changes from one
kind of task to another, a one-task Forge misleads its own spec cards, and the next steps (a general task contract,
a mixed suite) are needed before any "best part" claim. If no order changes, the cheaper path stays open.

## Hypothesis
Rankings of the same families differ across kinds of task.

## Tasks (byte records, `tasks.py`; downloads pinned by sha256)
| task | kind | items: train / eval | bytes per item | classes |
|---|---|---|---|---|
| optdigits | vision: 8×8 pixel counts 0..16 | 2,867 / 956 (loop.py's dev split) | 64 ordinal | 10 |
| text | language: next character from the previous 16 bytes, tinyshakespeare | 30,000 / 5,000 (eval from the last 10% of the text) | 16 categorical | 65 |
| adult | tabular: UCI Adult income; 6 numeric (255 training-quantile bins), 8 categorical | 32,561 / 16,281 (official split) | 14 mixed | 2 |

Eval is never used for a choice: no hyperparameter is tuned, on any split. The text metric is next-character
**accuracy**, not bits per character: the logic-gate network and the C programs output a class, not a
distribution, and one metric must serve every family.

## Families (`families.py`, one shared encoding rule per feature kind)
- **linear**: logistic regression. **mlp16, mlp32, mlp64**: one ReLU layer. Ordinal bytes z-scored, categorical
  bytes one-hot. Adam lr 3e-3, L2 1e-4. Exported as per-feature lookup tables (`infer_table.c`).
- **lgn**: logic-gate network with learned Top-K wiring (as lgn_d): K = 8, widths 2000, 1000, 50 × classes,
  tau 4, Adam lr 0.01. Ordinal bytes as thermometer bits at the training quantiles 0.2/0.4/0.6/0.8; categorical
  bytes as one bit per value (64 most frequent). Exported as gates, run bit-sliced (`infer_lgn.c`).
- **Same budget for all:** epochs = min(100, ⌈600,000 / n_train⌉), minibatch 64; 3 seeds (1, 2, 3) each.
- Mandatory baselines: linear is in every comparison; the majority class (most frequent training class) is
  reported, and any family at or below it is listed.
- **Not in this step:** a PFN (TabPFN needs PyTorch and downloaded weights, and its context limit is below
  adult's 32,561 rows; whether it fits CI's CPU limits is untested). Trees and boosting: step 2.

## Measures (`meter.py`, one CI host per task)
- **Per-item outcomes**: every artifact's class for every eval item, kept. The C output must equal the numpy run
  of the exported form byte for byte.
- **Accuracy** on eval, averaged over seeds.
- **Instructions per item**: cachegrind I refs at N = n_eval minus N = 0, over n_eval. Deterministic.
- **Native ns per item**: wall time at 20,000 items (eval repeated) minus N = 0, over 20,000; 7 rounds, random
  order each round, one pinned CPU.

## The rule (`decide.py`), fixed now
For each pair of families A, B and each task, an order holds when:
- **accuracy:** D = mean over items of (A's correct, averaged over seeds) − (B's); SE² = per-item variance of the
  differences / n + seed variance of A's accuracy / 3 + the same for B. A above B when D > 2 SE.
- **instructions:** A cheaper when Ir_A × 1.10 < Ir_B (a deterministic meter has no SE; 10% is a fixed tolerance).
- **native time:** A cheaper when the mean of per-round differences is below −2 SE.

**A flip:** an order holds one way on one task and the other way on another. **Verdict:** "rankings differ" if
there is any flip on any of the three measures; else "no flip found". Any problem in the meter (a C/numpy mismatch,
a failed run) marks the verdict invalid.

**Budget check (fixed now):** for every accuracy flip, the two families are retrained on both of its tasks at 4×
the epochs (`budget_x = 4`, same seeds) and `decide.py` is run on those results alone. The flip "survives the
budget check" if it is found again; otherwise it is reported as a possible budget effect, not a structural one.

**What follows:** "rankings differ" → step 2 (a general task contract and a mixed suite) before any cross-task
claim. "No flip found" → step 2 is still needed for breadth, but a single-task result gains weight. Either
way, accuracy flips and cost flips are reported apart, because cost flips can follow from input shape alone.

## Limits, stated in advance
- Three tasks, one host each, one budget rule: a flip may come from the budget (logic-gate networks often need
  more epochs than MLPs) rather than from structure. Training accuracy is reported so that underfitting shows.
- The encodings are one choice each; a family with its own preferred encoding could rank differently.
- Seed variance from 3 seeds is a rough estimate.
- No jail: every program here was written in this plan; none was proposed by an agent. Step 4's proposals
  must go through loop's jail.
- The generic logic-gate program is not lgn_d's compiled circuit (no constant folding or pruning), so its costs
  are not lgn_d's numbers.

## Outside review before registration
gpt-oss-120b (Cloudflare, free) reviewed the first draft: `router-runs`, `reviews/44237547673/`. Each point checked:
- "LGN gradients are applied to the wrong layers": **rejected**. The loop runs from the last layer down and
  prepends, so `grads` is in forward order, as `params` is; lgn reached 0.9948 training and 0.9697 dev accuracy on
  optdigits in the pre-run check (lgn_d: 0.973), which a mis-wired update would not.
- "Flips are counted twice": **rejected**. The condition is one-directional, so each flip is listed once per
  task pair (checked with a planted flip).
- "Instruction counts are noisy": **rejected**. Three cachegrind runs gave 4,063,623 I refs each (lgn, optdigits).
- "Multithreaded BLAS": **already done**; `transfer.yml` sets one thread per training process.
- "The seed term double-counts": **rejected**. Its proposed fix is the formula already used (per-seed means over
  items are the per-seed accuracies), and item sampling and training randomness are separate terms.
- "The budget differs by task": **partly applied**. Equal samples is one fair choice and equal epochs another;
  neither removes the confound, so the budget check above tests it.
- "The majority class is said to be reported but is not": **applied**.
- Division by zero, empty rounds: **not applied**; neither can occur with these families and a failed run
  stops the job.

# Step 2, for Q54: the rule family (constraint propagation)

Written on 2026-12-24; on 2026-12-25 its cost rule was made stricter after a separate review, twice. Both came before its run. The merge
commit of this section is its registration; `transfer.yml` refuses to run if this file, the scripts, the programs or the workflow change
after it.

## Question
Q54 is the owner's hypothesis (2026-11-18): the cheapest artifact is the one whose structure is the process the hardware already runs.
Its rule, as registered: supported if a family's cost lead at matched accuracy holds on at least 2 non-digit tasks; weakened if it holds
only on digits or vanishes once accuracy is matched. Logic gates (step 1) and lookup tables (P3 step 1) weakened it.

## Family
- **cp32, cp128, cp512**: rules "if this input bit is on (and that one), the class is c"; the lowest class with a rule that fires is the
  answer, else the most frequent class. Bits as for lgn. `train_cp` adds, one at a time, the rule that raises training accuracy the most,
  and stops when none does or at 32, 128 or 512 rules. `infer_cp.c` tests one byte for each bit and stops at the first rule that fires.
- **linear** and **mlp16** as in step 1. Same three tasks, eval splits, measures and seeds (1, 2, 3).

## The rule (`decide_cp.py`), fixed now
On a task the family leads if its accuracy is not below the better of linear and mlp16 by more than 2 SE (step 1's SE), and its
instructions per item x 1.10 are below those of every baseline that counts. A baseline counts unless it is more than 2 SE behind both
the better baseline and the family: beating a dear baseline is no lead where a cheap one does as well. **cp512 decides**; the other two
sizes are reported. Supported: it leads on text and on adult. Weakened: on neither. Mixed: on one. Any problem in the meter, or a
missing task or family: invalid.

## Why 512 rules, and one or two bits
Measured on the training rows only: 80% to learn from, 20% held out, the eval splits not opened. The question and what would follow from
each answer were written down first (01:52Z). Accuracy on the held-out rows:

| task | linear | mlp16 | 32 rules | 128 rules | up to 512 rules | three bits, best size |
|---|---|---|---|---|---|---|
| optdigits | 0.970 | 0.976 | 0.516 | | 0.517 (stops at 36) | 0.554 |
| text | 0.354 | 0.350 | 0.309 | 0.356 | 0.369 | not run |
| adult | 0.855 | 0.863 | 0.834 | 0.833 | 0.832 (stops at 155) | 0.836 |

With 32 rules, as first planned, text would have read "not matched". Three bits were tried on optdigits and adult and bring neither
within 2 points of the better baseline; on text two bits already pass both baselines, so the question was settled there and three bits were not run.

## Forecast
Leads on text 0.90, on adult 0.03. Supported 0.03, mixed 0.87, weakened 0.10.

## Limits, stated in advance
- 512 was chosen after 32 fell short on text's training rows. The eval split is the test, and it is used once for this family.
- Digits cannot support Q54, and here they will not: a list of rules with a fixed order of classes cannot add up weak evidence.
- Instructions count the answer only. Training time is in the logs (text, 512 rules: about 12 minutes a seed on one core); reading bits is included.
- One encoding, one learner. A weaker result on adult is a result about this learner as well as about the family.

# Step 3, for Q54: one decision tree

Written on 2026-12-25, before its run. The merge commit of this section is its registration, as in step 2.

## Question
Step 2 gave Q54 its first lead, on text only. Rules lost adult, probably because a list with a fixed order cannot weigh signs against each
other. A decision tree is the plainest program there is: compare one byte, branch, compare the next. Does it hold a cost lead at matched accuracy on
text and on adult? The project has only tried boosted trees (P3 step 1), which add up dozens of them and cost 3 to 18 times what linear and
mlp16 do.

## Family
- **tree**: one tree on the raw bytes, grown best first by Gini impurity. A test is "byte <= v" on any column or "byte == v" on a categorical
  one. It chooses its size inside the training rows: a tree of at most 2,048 leaves is grown on four fifths of them (drawn with the seed) and
  scored on the last fifth after every split; then a tree with the best number of leaves is grown on all of them.
- **tree128**: the same tree with 128 leaves, whatever the task. It answers the objection that only the tree may choose its size.
- **linear** and **mlp16** as in step 1. Same three tasks, eval splits, measures and seeds (1, 2, 3).

## Two programs for every model
A separate review of this step's first version found that adult's lead hung on how linear's program is written: `infer_table.c` needs 397
instructions per item there, a program made for two classes and 14 bytes needs 35. So every model is measured twice:
- in the **generic** program of its kind, as in steps 1 and 2 (`infer_table.c`, `infer_tree.c`);
- in a **program of its own** (`own.py`, artifacts `<family>.own`). A table model gets every benefit found: fixed sizes, all loops unrolled,
  eight floats added at a time, one score for two classes. A tree becomes nested ifs. Same compiler and flags for all. The answers are the
  generic program's; one item in a thousand may differ, because the sums run in another order.

## The rule (`decide_cp.py --family tree`), fixed now
Step 2's rule, word for word, with **tree** in the place of cp512, applied twice: among the generic programs, and among the programs made for
one model each. The tree leads on a task only if it leads **both times**. tree128 is reported.

## What was looked at before
Training rows only, 80/20 as in step 2, the eval splits not opened. The question and what would follow from each answer were written down
first; there the size was still to be fixed from these rows, and letting the tree choose it came after the first look at the curve. A dress
rehearsal through the real scripts, mean of three seeds, read "supported":

| task | accuracy: linear | mlp16 | tree | tree128 |
|---|---|---|---|---|
| text | 0.350 | 0.340 | **0.413** (509 to 551 leaves) | 0.365 |
| adult | 0.856 | 0.862 | **0.866** (60 to 86 leaves) | 0.860 |
| optdigits | 0.971 | 0.967 | 0.880 (70 to 89 leaves) | 0.892 |

| instructions per item | generic: linear | mlp16 | tree | tree128 | own: linear | mlp16 | tree | tree128 |
|---|---|---|---|---|---|---|---|---|
| text | 6,975 | 9,709 | **170** | 132 | 392 | 543 | **40** | 32 |
| adult | 398 | 1,976 | **100** | 108 | 35 | 132 | **25** | 27 |
| optdigits | 4,732 | 8,336 | 95 | 106 | 587 | 695 | 31 | 34 |

On the anomaly windows (training rows, 80/20) a tree gets 0.940, linear 0.950 and mlp16 0.959: one byte at a time cannot see a shape.

## Forecast
Leads on text 0.98, on adult 0.92. Supported 0.91, mixed 0.09, weakened 0.00.

## What follows
- **Supported:** Q54 is recorded as supported for compare-and-branch programs on these tasks, no wider. A tree then becomes a baseline of every
  label task in the runner, which the proposer's programs have to beat.
- **Mixed or weakened:** recorded as it is. The size rule is not changed and the run is not repeated.

## Limits, stated in advance
- It is the fourth family tried for Q54, and the hypothesis needs only one to hold: "supported" says that such a family exists, not that
  every native structure is cheap. On adult the tree is expected to match the baselines, not to beat them: +0.39 points, SE 0.30, above.
- **Adult's lead is small like for like**, about 25 instructions against 35, and instructions can be traded for memory: one table for every
  pair of bytes would halve linear's count for 2 MB of tables. That is not done, for the tree neither. Native time is reported beside it and
  decides nothing: a tree's branches are hard to predict, which this count does not see.
- **A use of sealed items.** For text and adult the eval items are the runner's test split. Steps 1 and 2 and P5d (text) have scored other
  families on them. This is the first and only use for this family, under this plan's freeze and not the runner's ledger gate.
- Digits will not be matched (0.88 against 0.97 on the held-out rows), so Q54 cannot say more here than "off digits".
- linear and mlp16 are the baselines the rule names, not the best known: boosted trees are more accurate on both tasks, and the n-gram model
  is far better on text. The claim is about cost at the baselines' accuracy.
- Instructions count the answer only. Training time and size are in the logs.
