<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=68.36s -->

VERDICT PASS

No concrete defects found. The changes correctly implement guards against treating unmeasured or incompletely measured runs as results across three components:

1. **counter/count.py**: Adds `stdout_identical` check so records with differing output between reps are rejected (code 2) and recounts with differing output return diff (code 1), matching the README's "same counts, processes and output" promise.

2. **experiments/packet_pilot.py**: Rewrites `rule()` to return "invalid" (not "fails") for runs with missing arms, error fields, zero proposals/calls, negative or non-integer counts, or impossible ratios (valid>proposals, correct>calls). The `run()` helper `_count` now rejects bool and negative values, dropping bad rows instead of summing them. Tests cover all boundaries.

3. **runner/proposals/judge.py**: Introduces `log_evidence()` and changes missing/empty dev.json entries from implicit failures to "not scored" with preserved log evidence, while still honoring a candidate's own FAILED line. Tests verify the three distinct "not scored" reasons and the log capture.

All new tests pass and existing behavior is preserved. The probabilistic test in `test_count.py` (1/256⁵ flake probability) is acceptable for a randomized output check. No bugs, bypasses, races, or security issues identified.
