# Merge boundary: one computed rule for the splitter, the tier and the tests (S1-F001)

Status: **design, for an independent security review and the owner.** This changes what model-written code may merge without a person, so the owner decides it (AGENTS.md: guards are owner-only; `worker/tier.py` is a guard).

## What is wrong now (measured 2026-12-12)

- **The merge rule is a hand-written allowlist.** The tier merges without a person only `experiments/<name>.py` (`worker/tier.py` `MERGE_ALLOW`). Every other `.py` goes to "a person". AGENTS.md is narrower: a person decides only guards, agent instructions, and workflows that hold a secret or score.
- **A separate computation already exists.** `tests/test_workflows.py` (`_privileged_jobs`, `_run_or_imported`) works out which files any job holding a secret or a write token runs or imports. It follows `.sh` wrappers, local actions and imports, and has controls. It reaches 78 privileged jobs and 87 files.
- **The splitter uses neither rule.** `worker/split.py` checks only `code_job.allowed`. So it files code sub-items that the tier can never merge.
- **90 items were stopped as "files a person merges".**
  - 71 touch code that privileged jobs really run. That refusal is correct.
  - 19 touch only files that no privileged job runs or imports. Those were refused by the allowlist alone.
- **The "person" route depends on Claude shifts.** An approved PR on a person-only path is held "for the Claude tier", which means the scheduled Claude shifts. Those were cut to one a night on 2026-12-11. Items the model did not approve are re-split, but every piece still touches the same protected files. So the route that would land this work was cut, and the re-splitting cycle spins.

## Design

1. **One module computes the boundary.** Move `_privileged_jobs` and `_run_or_imported` from `tests/test_workflows.py` into `worker/reach.py`, unchanged. The test imports it from there, so there is still a single computation.
2. **`tier.merge_allowed(path)` becomes true only if all of these hold:**
   - the file is a `.py` file;
   - it is not in `reach.privileged()` computed on the reviewed head;
   - it does not match the guard patterns (`MERGE_REFUSE`);
   - it does not shadow a stdlib or installed module (the existing check);
   - it is not a test file that a privileged job runs.

   Every non-Python file stays with a person. `.md` files are prompts that keyed agents read.
3. **Provenance invariant (new test).** No file that privileged jobs run may carry a commit by the worker bot that a person has not reviewed. Reviewed means listed with its commit SHA in `worker/reviewed_model_code.json`, which is owner-only. This closes the gap the allowlist hid: a person later wiring a model-written module into a keyed job. The test fails, and the person reviews the file before it can run with keys.
4. **The splitter knows each sub-item's landing lane.**
   - Lane = `auto` if every file passes `merge_allowed`, `owner` otherwise.
   - The prompt prefers new pure modules outside the privileged set, plus a small `owner`-lane wiring item, over edits inside it.
   - An `owner`-lane sub-item is filed as such and never re-split for its lane.
5. **The owner lane is batched and visible.**
   - An approved, green `owner`-lane PR moves to "waiting on the owner (merge)" with its evidence: model verdict, tests, diff size.
   - One daily digest line lists them, replacing the hold for Claude shifts.
   - The size of this lane is the measured cost of the boundary, and it is reported weekly.
6. **Shrinking the privileged set becomes a measured direction.** Every file moved out of keyed jobs lets more work land without a person.

## Decision rules (fixed before running)

- **Safety:** the controls in `test_workflows` still pass. A planted import of a model-written file into a keyed job fails the provenance test. A planted wrapper or local action that runs a file removes it from `merge_allowed`.
- **Effect:** over two weeks, "files a person merges" re-split and hold outcomes fall to 0, and code items that land without a person rise.
- **Cost:** owner-lane PRs per week are reported. If they exceed what the owner merges, the TCB-shrinking items come first.

## Open questions for the review

- Does any path run model-written code with keys that `_run_or_imported` cannot see? For example `python -m`, `runpy`, `importlib` with computed names, `subprocess` of a `.py` held in a variable, pytest collection, `conftest.py`, or `sitecustomize`.
- Is "reach on the reviewed head" enough? Or must it also be computed on main after the merge, to catch a concurrent change that newly imports the file?

## Security review result and decision (2026-12-12)

**The independent security review rejected this design as written.** Its main finding was verified here:

- **The reach scan misses files that keyed jobs really run.** `tests/test_workflows.py` `_run_or_imported` does not see `router/scrub_key.py`, `router/bench/grade.py`, `router/bench4/meter.py` or `store/query.py`. These are run with a key after being copied into `src/` or `$P`, or loaded dynamically. The review also lists Popen of `.py` files and relative imports.
- **Why the current allowlist is still safe:** a blunt backstop. No privileged job may mention `experiments` at all.
- **What the design would lose:** that backstop. It would also drop the guard files (`workflow_guard.CODE_GUARD`, `experiments/run_one.py`) from the refusals.
- **TOCTOU:** reach is computed on a head that can sit on an old main, and strict status checks are off.

**Decision, by the data:** keep the merge boundary as it is.

- The 19 items it blocks are spread across about 8 folders. The review's safer variant (named folders plus the same blunt backstop) would therefore gain little.
- S1-F001 is fixed by routing instead. The splitter labels each sub-item's landing lane with `tier.merge_allowed`. PRs that need the owner go to one batched, visible list instead of being re-split or held for Claude shifts.
- The scan's blind spots are S1-F015. They are harmless while the allowlist stands, and must be fixed (with control cases added to `test_guard_controls`) before anyone widens it.
