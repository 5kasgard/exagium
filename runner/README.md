# runner — spec card

**What it is.** The general task contract ([`CONTRACT.md`](CONTRACT.md)) and the runner that applies it. Any task is
records in, records out and a checker; any candidate is a `train.py` and an `infer.c`, trained and run in
`loop.py`'s jail, metered with its timer and counter. It replaces the single-task `loop.py` for new work.
`loop.py` stays frozen and is reused by import.

**Status (2026-11-18): the contract held on its first four tasks** ([`results/2026-11-18/`](results/2026-11-18/README.md)):
- three label tasks (optdigits, next-character text, UCI Adult) and one verifier-scored task (planted 3-SAT, checked
  with no answer key) ran with no task-specific code in `run.py`;
- training reproduced byte for byte in the jail on each host;
- outputs matched a direct run on the same host.

Weights first did not reproduce across hosts: OpenBLAS chose its kernels per CPU. Since Q55 the jail pins one
kernel type on x86, and text weights now match byte for byte across two CPU families
([`results/2026-11-18-q10-q55/`](results/2026-11-18-q10-q55/README.md)).

**The jail (Q10):** `loop.py`'s jail, plus `jail.py` and `limits.c`:
- rlimits (8 GiB address space, 1 GiB per file, 256 open files, CPU seconds) and the seccomp filter on every candidate
  run, in both modes;
- in bubblewrap mode, the counter's valgrind run inside confine, `--disable-userns`, and a 2 GiB tmpfs;
- a probe that fails closed if any of these is missing.

**Parts.**
- `run.py`: `evaluate` (dev; test only under a ledger plan) and `reproduce` (train twice, compare).
- `jail.py`, `limits.c`: the hardened jail. `q55.py`: the cross-host weights test.
- `records.py`: the record format. `checkers/label.py`: the built-in label checker.
- `candidates/`: `majority`, `label-gbdt`, `label-knn`, `label-linear`, `label-mlp16`, `label-mlp2l`, `label-wisard` (any label task); `label-ngram` (P5's text proposal, P5d), `label-kn` (Kneser-Ney reference, P5d), `label-kn-lut` (lossless backoff-pruned Kneser-Ney LUT/hash distillation, P19) (text only); `sat-zeros`, `sat-walksat`, `sat-walksat-indexed`, `online-logreg` (labelled-feedback mode only, see the contract; K99); `proof-unknown` (minif2f's floor: answers '?', K123); `lean-sorry` (minif2f_lean's floor), `lean-tactics` (a fixed Lean tactic portfolio, P34).
- `../tasks/`: `build.py` (all tasks, downloads pinned by sha256), one `card.json` per task, `sat/check.py`.
- `../.github/workflows/runner.yml`: builds each task, runs the tests, reproduces and scores on dev (manual; no secrets).

**Run locally** (Linux, gcc, valgrind, Python 3 with numpy; bubblewrap, or Landlock for the fallback jail):
```
python3 tasks/build.py /tmp/built --only sat
python3 runner/run.py evaluate --data /tmp/built --task sat --cand sat-zeros sat-walksat --out /tmp/sat.json
python3 -m unittest runner/test_runner.py
```

**Adding a task:** a `card.json` (input and output description, output bound, checker, baselines, floor, pinned data
digests), a builder in `tasks/build.py`, and a `check.py` if labels don't fit. If that needs a change to `run.py`, the
contract failed for that kind of task: record it.

**Limits.** Fixed output bound per task; one checker call per split; no per-item time limit; the SAT task is easy;
weights reproduce across x86 hosts only with the kernel pinned (ARM untested); in confine mode the counter's run has
the filter but not the rlimits.


**Opt-in native source construction (experimental).** [The predeclared scope and controls](proposals/NATIVE_CONSTRUCTION_PLAN.md)
cover a no-provider producer that uses task-card contracts and compatible historical dev records to make source variants.
It does not change the paid proposer trial. It freezes a lineage, comparators, code hashes and native input identities;
a separate run invokes the existing reproduce/evaluate commands only after revalidation. One eligible mutation
operator is implemented, not general program synthesis. Historical records may be incompatible; abstention is expected.
No fresh task utility is asserted by construction alone. The [fixed historical replay](proposals/HISTORICAL_CONSTRUCTION_RESULT.md)
found 9 freezes across 24 verified historical records, but only 3 distinct changed-source identities (5 task/variant pairs).
11 records had changed contracts, 3 SAT records had no applicable mutation, and one anomaly record had no eligible
reference. The existing jail refused this host and valgrind was absent; none of the generated code was run.

```sh
python3 -I runner/proposals/native_construct.py freeze --task drift \
  --evidence runner/results/2026-12-03-k144/dryrun-dev-drift.json \
  --variants 1 --out /tmp/drift-construction
# Only if status=frozen, with the exact manifest_sha256 printed by freeze:
python3 -I runner/proposals/native_construct.py run --out /tmp/drift-construction \
  --manifest-sha MANIFEST_SHA --data /tmp/built
```

The `--source-root` option can name a previous construction's candidates directory along with that run's dev evidence.
This makes a new lineage possible, not a guarantee of improvement or authorization to adapt on a reused dev set.

The [fixed historical source recovery](proposals/HISTORICAL_RECOVERY_RESULT.md) matched all nine missing source rows,
restoring nine archival references. The three previously abstaining SAT records then freeze the same variant from
an old inference implementation that predates the F124 bounds check. **These recovered historical candidates are
archival evidence only; do not dispatch or admit them.** Exact source identity and compatible recorded task inputs
are not current semantic, safety or authority qualification. No generated source was executed or scored.
