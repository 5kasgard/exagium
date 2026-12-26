# Q104: one decision tree, runner contract port

Source pin: main `dffb80ec3031d8b65ab4b863931d736a1298dd84`.
Queue Q104 followed the transfer tree result (Q54). Its decision rule:
include the tree as a card baseline only if no family there is at least as
accurate and at least as cheap in instructions per item on dev. This change
provides the missing candidate, direct train/dev measurements, and local
instruction counts; the official guarded runner evaluation, card changes,
and before/after count of front hits are still outstanding.

## Reproduce without formal test data

Requires NumPy, cc, the pinned source tree, and the pinned adult.data and
tinyshakespeare.txt source files in a cache (paths and hashes in
`transfer/tasks.py`). Optdigits train source is in the repository. The
script reads no adult.test or optdigits.tes, samples no text test contexts,
and does not allocate anomaly test inputs/labels. It advances the random
stream past unused future draws to preserve the anomaly prefix; all sixteen
train/dev input and key digests match the existing task cards.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/label_tree_candidate/measure.py \
  --root . --cache /path/to/cache --out /tmp/q104-measure
python experiments/label_tree_candidate/count_local.py --measure /tmp/q104-measure \
  --valgrind /usr/bin/valgrind
```

The candidate is trained twice with byte-identical weights. The C predictions
match the Python reference model and the original transfer C walker, byte
for byte, on all dev items. Both current card families (majority and
label-linear) where present, or majority alone (anomaly), are measured
on the same data. All use fixed settings chosen inside train.

| Task | Dev n | Tree correct | Tree bytes | Tree Ir/item | Majority accuracy | Majority Ir/item | Linear accuracy | Linear Ir/item |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| optdigits | 956 | 844 | 1,400 | 243.25 | .09310 | 300.49 | .96130 | 4,851.01 |
| text | 6,000 | 2,506 | 13,300 | 325.32 | .15733 | 296.91 | .33750 | 7,295.14 |
| adult | 6,513 | 5,582 | 1,700 | 253.70 | .75434 | 296.85 | .85245 | 660.31 |
| anomaly | 2,000 | 1,826 | 1,300 | 675.93 | .89500 | 298.23 | — | — |

On these local counts every tree is non-dominated by the current named
card families. Text gains 8.02 percentage points vs label-linear with about
22.4x fewer simulated instructions per item and 80.1x smaller serialized
weights. Adult gains 0.46 percentage points and ~2.6x fewer simulated
instructions. Optdigits trades accuracy against cost; anomaly trades
cost against accuracy vs majority. These are not claims against every
candidate in the entire Forge archive. No independent confirmation of
a population-level generalization gain or calibrated physical energy.

Machine for this read-through: x86_64, reported AMD EPYC 9V74,
Debian 13, gcc 14.2.0, NumPy 2.3.5. Counts from Valgrind 3.24.0 with
the same reference cache parameters as counter/count.py; package version
1:3.24.0-3, SHA256
0359e30820ccee7ee5c8d4c951ca276e3978b18f157d71bd77981de05b344907,
authenticated with Debian archive key, signed Release and Packages digest.
Extracted into scratch only. Both rep counts match per candidate at N and
0, both outputs match hashes, and the entire Ir measurement was re-run
after restoring the workspace with identical Ir/item. This is a direct
unjailed script, with process startup subtracted; it is not a result from
runner/run.py, and it must not substitute for the guarded runner's
counter, permutation checks, or formal test gate.

Independent direct review (separate GPT agent) reproduced all non-timing
metrics and digests on the four tasks. AST comparison verified all seven
ported routines unchanged. It additionally rejected 16 malformed
weights, invalid N and malformed records, and independently checked
the C range predicate over 8,421,376 valid byte/range combinations.
Its follow-up instruction-count review could not run due to an agent
usage limit; direct instruction repetitions above were run by the
implementing GPT, not by that separate agent.

Artifacts: result.json (direct scores, hashes and exploratory timings),
local_counts.json (per-rep simulated counts and derived local Pareto
comparisons). Timings are short-process descriptive local observations,
not calibrated hardware cost. No formal test split generated or scored,
no training on development data, no paid API calls, no queue mutation,
card/workflow changes, merge or deployment.
