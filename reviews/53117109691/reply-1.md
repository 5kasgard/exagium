<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=53.36s -->

VERDICT FIX-FIRST
1. experiments/test_experiments.py:2620-2623 — The test writes a lost.jsonl line with `"run": "021"` (leading zero) and expects `P.lost("proposals")` to raise `RuntimeError`. However, `proposer_history.py:249` only validates `all(num(x) for x in runs)` where `num` matches `[0-9]+`, so "021" passes and no exception is raised. The test will fail.
2. experiments/proposer_history.py:249 — The `lost()` function validates that run ids are numeric but does not reject leading zeros, while the workflow guard in `.github/workflows/propose.yml:68` explicitly rejects them (`0?*` pattern). A leading-zero run id written to lost.jsonl (e.g., by an older version or manual edit) would be accepted by `lost()` but rejected by the rescore guard, creating an inconsistency.
3. tests/test_workflows.py:527-536 — The workflow guard test does not cover the input `"0"` (single zero). The pattern `0?*` requires at least two characters, so `"0"` falls through to the `*)` success case and is accepted, but a run id of "0" is likely invalid (batch numbers are positive).
