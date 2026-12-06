# The task contract (queue P2): bytes in, bytes out, a checker

**Status: held on its first four tasks (2026-11-18; `results/2026-11-18/`), still a hypothesis for the kinds
not yet tried** (proofs, programs, slow verifiers). Written after transfer step 1 showed one-task results don't carry
over (`../transfer/results/2026-11-18/`).

## Hypothesis
One contract expresses every kind of task the Forge means to hold, with **no task-specific code in the runner**:
labels (vision, language, tabular) and tasks scored by a verifier with no answer key (SAT first; proofs and
emitted programs later).

**It fails for a kind of task if** adding that kind needs a change to `runner/run.py` beyond the contract, or if the
same artifact scores differently through the runner than through a direct run (see **Equivalence check** below).

## A task (`tasks/<name>/card.json`, data built by `tasks/build.py`, every download pinned by sha256)
- **Records.** Every input and output is a file of records: a 4-byte little-endian length, then that many bytes.
  Fixed-size tasks just use one length. Inputs and outputs may vary in size per item (a SAT instance, a proof).
- **Splits.** `train`, `dev`, `test`; each has `<split>.in` (inputs) and `<split>.key` (what only the checker sees:
  labels, or empty records when the checker needs no key). Training sees `train.in`, `train.key` and the card.
- **Checker.** `"label"` (the built-in: an output must equal its key byte for byte) or a task's own `check.py`:
  `python3 -I check.py IN KEY OUT` prints one JSON line per item `{"score": s}` with 0 ≤ s ≤ 1. The checker is task
  code, trusted, run outside the jail; it treats the candidate's output as untrusted bytes.
- **Floor.** A named baseline whose dev score is reported, not enforced, as a gate: a candidate below it still counts (majority class; all-false assignment).
- **Baselines.** Named candidates that every evaluation of the task must include.
- **Test gate.** The test split is scored only under a ledger plan that freezes the runner, the card, the built data
  and the candidates' code, after the ledger verifies (as `loop.py` does).

## A candidate (`runner/candidates/<name>/`): code only, no weights
- `train.py`: `python3 -s -P train.py card.json train.in train.key weights.bin` (stdlib + numpy, deterministic,
  one process, single thread). A candidate with nothing to learn still writes a weights file.
- `infer.c`: `./infer weights.bin in.rec N` writes exactly N output records to stdout. N = 0 is start-up only.
- Weights are made by training in the jail at run time. `reproduce` trains twice and requires identical bytes;
  the test gate requires it.

## What the runner measures (`runner/run.py`; reuses `loop.py`'s jail, timer and counter by import; `loop.py` is not edited)
Per candidate and task, on one host: every item's output and score (kept), the mean score with its SE, simulated
instructions (cachegrind via `counter/count.py`) at N items and at N = 0, and native time at N and at 0 over R
rounds in random order, pinned to one CPU.

## Equivalence check
The runner records each candidate's per-item outputs for a scored run in `local/*.pred` (one file per candidate,
task and split). The equivalence check is the out-of-band procedure of training and running the same candidate
directly, outside the runner's scored path, on the same card and record files, then comparing the resulting
`local/*.pred` files byte for byte and the checker's per-item scores. A kind of task fails this check if the
direct run and the runner produce different output bytes or scores; the procedure and comparison are kept with the
run's results.

## Labelled-feedback (prequential) mode: design B built (K100, 2026-12-02), not yet judged by K101's rule
K89 held of record (experiment.yml run 45907417078): on the drift task's test block a prequential online model scored
0.915, the static one 0.449, majority 0.529. Online families can only be candidates if `infer` sees each item's key
after it answers. Two designs; the data decides between them, not this file.
- **B, interleaved file plus a look-ahead check (cheaper; tested first).** A card with `"feedback": true` gets
  `in.rec` = x1, k1, x2, k2, ... (2N records; the keys of the split being scored). `infer` writes out_i before it may
  use k_i. The file is readable ahead, so this mode *detects* look-ahead instead of preventing it: at C seeded cut
  points m, the runner re-runs with every key k_j, j >= m, replaced by a different valid value, and requires out_1..out_m
  byte-identical to the original run. A candidate that reads k_i to answer item i changes out_m at any cut m where
  it does so. In this mode the "items independent" reorder check does not apply (order is the task); the cut check
  replaces it. Code: `runner/feedback.py` (K98), runner wiring (K100), reference candidate (K99).
  As built (K100): only candidates named `online-*` get the interleaved input, and only on a card with
  `"feedback": true` (an `online-*` candidate on another card is refused); the card's baselines get the split's items
  alone, as before. Changed key = the label byte flipped. Timing rounds re-run the same interleaved file (no permutation)
  and require the scored output. A flagged candidate is reported with `invalid: true` and no `above_floor`.
- **A, lockstep pipe (prevents; costs more).** The runner writes k_i to `infer`'s stdin only after reading out_i.
  It changes the jail's and the counter's I/O (`runner/jail.py`, `counter/count.py`: guard paths, owner merges).
  Built only if B fails its rule.
- **Rule, fixed before any run (K101).** B is adopted if (1) the look-ahead check with C = 5 cuts flags a control
  that copies k_i at every item, and a control that copies k_i on even items only, in every one of 20 seeded runs;
  (2) it flags the honest reference candidate (K99) in none of them; and (3) the honest reference, scored under
  the mode on the drift task's test split, is within 1 SE (0.011 at n = 2000) of K89's 0.915. If (1) or (2) fails,
  B is rejected and A is filed; if only (3) fails, the mode is kept and the gap is investigated as a runner/
  candidate mismatch before any online result is claimed.
- **Decided (2026-12-02/03).** B with C = 5 was rejected by (1), exactly: the even-items control escapes when all
  5 cuts are odd, on seed 4 of 0..19 (K101, `audit/notes/2026-12-02/k101-decision.md` on the pilot branch). Before
  building A, its rival was timed (K143, rule fixed first in K138): **B-exhaustive**, a cut at every item (C = N). For a
  deterministic `infer`, any read of k_j (j >= i) while answering item i changes out_i at cut i, so detection is
  certain, as A's prevention is, with no guard-path change. Measured under bwrap on ubuntu-24.04 (experiment.yml run
  46989399234): 50 reruns of online-logreg on drift dev, 0.012-0.019 s each, 0.5 min extrapolated for N = 2000
  against the 60-min job limit; controls 20/20, 20/20, 0/20; honest flagged at none of the 50 cuts; dev accuracy
  0.945. So the runner uses C = N and **A is not built**. Not covered: a non-deterministic `infer` (the reproducibility
  checks already refuse one whose output changes between runs). Criterion (3), measured (K144, plan fixed first as ledger entry 9; gate run 47098818970; verdict entry 10 by a separate grader): online-logreg on drift's sealed test split scores 0.943 ± 0.005, not flagged at any of 2,000 cuts, so (3) **fails** (0.028 from 0.915, limit 0.011), as the plan forecast. As the rule says, the mode is kept. The gap is the protocol, not the runner: K99 ran the same candidate outside the runner and got 0.915 streaming dev then test, 0.943 on test alone, and the gate scores a split alone from the trained weights. Online results are therefore claimed only under that protocol (`runner/results/2026-12-03-k144/`).

## Framework lane (lane=framework)
The pure lane (`train.py` + `infer.c`, `lane: "pure"`) remains unchanged. To evaluate Python/ML-framework candidates inside the same jail (`runner/jail.py`: rlimits, seccomp filter, no network) without loosening the pure lane:
- **Candidate form (`train.py` + `predict.py`, no `infer.c`).** A candidate directory with `train.py` and `predict.py` (and no `infer.c`) runs in the framework lane; having both `infer.c` and `predict.py` or neither is refused.
  - `train.py`: `python3 -s -P train.py card.json train.in train.key weights.bin` (deterministic, single-process, reproducible byte-for-byte in `reproduce` and under `--split test --plan SEQ`).
  - `predict.py`: `python3 -s -P predict.py weights.bin in.rec N` writes exactly `N` length-prefixed output records to stdout (`N = 0` writes no bytes).
- **Read-only framework mount.** The trusted side installs pinned frameworks outside the jail and passes them via `--framework-dir <path>` (repeatable) or `EXAGIUM_FRAMEWORK_DIR`. Each directory is bound read-only into the jail (`/fw`, `/fw1`, ...) and placed on `PYTHONPATH` for both `train.py` and `predict.py`.
- **Metering.** Valgrind/cachegrind instruction counting is skipped (`instructions: null`, `ir_n: null`, `ir_0: null`, `ir_per_item: null`). Instead, `runner/run.py` measures per-run wall time (`wall_s`, seconds) and peak resident set size (`maxrss_kb`, KiB via `wait4` `ru_maxrss` in an in-jail meter wrapper) under the same item-permutation and `N = 0` checks.
- **Labelling & comparison rule.** Every candidate result carries `"lane": "framework"` (pure C candidates carry `"lane": "pure"`). Framework-lane candidates are **NEVER** ranked against the pure lane without an explicit stated rule.
- **Contract invariance.** Task cards (`tasks/*/card.json`) and task checkers (`tasks/*/check.py`, `runner/checkers/label.py`) do **not** change for the framework lane; inputs, outputs, records, and scoring are identical.

## Open questions, to settle with data, not here
- Whether one checker call per split is fast enough for slow verifiers (Lean): per-item calls may be needed.
- Whether a fixed per-task output bound is enough, or proofs and programs need a resource budget per item.
- Tuning budgets: transfer step 1 showed capacity effects can pass for structural ones. A candidate may split
  `train.in` itself; whether the card should fix a tuning split for everyone is open.

## Checks on every evaluation (added 2026-11-21, GLM review F051-F053; `results/2026-11-21-glm-guards/`)
- **Items independent.** Each timed round feeds the items in a fresh order. Each item's answer, or failing that its
  checker score, must not change: a candidate answers from the item, not from its position or the input file.
- **No items, no output.** At N = 0 a candidate writes nothing.
- **Counted run is the scored run.** The counter's recorded output must equal the native output at N and at 0, and
  only a clean count (count.py exit 0) is accepted.
- **Time per instruction** relative to the lowest candidate is reported (`ratio_flag` above 30x), not enforced.

