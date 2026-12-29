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

## Archive replay: feedback consequences, not a guarded score

On proposals commit `f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6`, the read-only
`replay_archive.py` uses the unmodified source's actual `arms.decide`,
`arms.refs`, `judge.with_reply` and `judge.fronts` (source #845
`457527c421fe045b45ad4edd1919f0cca423c047`; both arms.py and judge.py
were byte-identical to main when checked). Reproduce with:

```sh
curl -fL https://codeload.github.com/5kasgard/exagium/tar.gz/f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6 -o /tmp/proposals.tar.gz
python experiments/label_tree_candidate/replay_archive.py /tmp/proposals.tar.gz /tmp/archive_replay.json
```

9,254 records, of which 3,031 are not scored (2,804 no reply).
The anomaly task's historic reference has two incompatible dev signatures:
linear .924 (225 scored records, 189 valid) and .929 (466 scored records,
395 valid). The current reference is .929 (P5f, see confirm/decide.py).
`arms.refs` takes the earliest measured family values where no table exists,
therefore the raw replay uses the obsolete .924 reference. A cutoff by run
number is not sufficient: the two signatures overlap in run order. The
read-only proxy drops 225 known mismatches, retains 406 anomaly attempts
whose reference score cannot be recovered (none valid), and separately
shows a sensitivity excluding those unknown attempts. Score agreement
does not prove dataset identity; a durable fix needs the exact train/dev
card digests on each result, and partitioning of reference and proposal
histories by them. Do not rewrite or discard the original archive.

| Task | Actual history rewards | Compatible-score proxy rewards | Tree scenario rewards | Active after tree scenario |
|---|---:|---:|---:|---|
| adult | 10 | 10 | 3 | no |
| anomaly | 13 | 10 | 10 | yes |
| optdigits | 26 | 26 | 17 | yes |
| text | 14 | 14 | 5 | no |

Window 864 in the actual and proxy replay; 722 if the tree is included as
a reference. Text and adult have no hit in the scenario's last window.
These outcomes are identical at .8x, 1x and 1.2x the local marginal
instruction counts (illustrative sensitivity, not a cross-host calibration).
Excluding the 406 unknown-signature scored anomaly attempts also gives
window 722 and the same two retirements at all three costs (anomaly has
10 rather than 5 last-window hits). An independent reviewer separately
parsed the pinned archive and hand-replayed the reward rule, reproducing
all counts, window/retirement outcomes, and the whole-run coverage below.
The existing 69 proposal tests passed locally.
The tree is not dominated by any of the currently selected measured family
references at local costs, but it has not been admitted or scored by the
guarded runner. The whole-run judge, a different metric from the marginal
reward in arms.py, gives 18 confirmed board points under the proxy;
6 would be covered by the hypothetical tree at direct whole-run counts
(adult 3, optdigits 2, text 1, anomaly 0). This is not a formal change to
the board or evidence that any prior proposal has actually become obsolete.

The exact unmodified runner jail probe was attempted on the local host.
Bubblewrap failed creating its network-isolated loopback socket
(NETLINK_ROUTE, operation not permitted); the confine fallback reported
Landlock ABI -1 (requires 4+). No guard was bypassed, no formal test split
was generated or scored. The primary remaining acceptance step is the
guarded dev reproduction and meter on a supported host. Changes to task
cards and the active reference policy remain outstanding. No queue changes,
merge, deployment or paid API calls.

**Review/merge hold (2026-12-26):** Claude's separate local reproduction (Forge Mail #292)
matched weights, predictions and scores on digits, text and anomaly; its Ir
was 2–4% higher across the compared candidates (compiler/Valgrind versions
differed). Adult could not be downloaded there. The guarded runner was not
available on either host. The candidate inventory test exposed a missing
README entry and count, corrected here.

Merging this candidate folder would automatically expose it to family
discovery in the proposer, including prompts and extra co-scored families
on eligible tasks without committed tables. This is an actual behavior change
that must not occur before Q104's guarded dev evaluation and reference
admission decision. Keep #845 draft; do not merge or deploy based on local
results alone. No workflow edit in this change.
