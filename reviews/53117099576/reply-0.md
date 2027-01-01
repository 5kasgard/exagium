<!-- openrouter nvidia/nemotron-3.5-super-vl:free status=200 latency=160.33s -->

VERDICT FIX-FIRST

1. `runner/proposals/recover.py` — `rec["other_records"]` (changed hunk `@@ -242,14 +244,22 @@`) reports records by their raw keys, e.g. `majority-n2-bbbb.json` and `prop-1-01-n2-eeee.json`, with no stripping. The new test `test_a_baseline_that_comes_out_differently_does_not_decide` in `runner/proposals/test_proposals.py` (inserted at `@@ -1657,6 +1657,24 @@`) asserts the stripped canonical form: `differ == ["majority-n2"]`, `missing == ["majority-n2"]`, and sibling `differ == ["prop-1-01-n2"]`. Concrete case: replay contains `majority-n2-bbbb.json` with different content ⇒ `verify` yields `differ: ["majority-n2-bbbb.json"]`, but the test requires `["majority-n2"]`. The code and its own test contradict, so the added test cannot pass as written.

2. `runner/proposals/test_proposals.py` — same test, sibling sub-case: `pair("sibling", orig_recs=sib, ...)` with `sib` keyed `prop-1-01-n2-eeee.json`, so `mine = [k for k in od if k.startswith("sibling-n")]` is empty and the case is reported "verified" without any own record being checked; it does not actually test sibling-proposal isolation, and it still expects the stripped name `["prop-1-01-n2"]` while the code reports the full key.
