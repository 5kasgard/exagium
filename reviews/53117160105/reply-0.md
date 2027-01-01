<!-- openrouter nvidia/nemotron-3.5-super-vl:free status=200 latency=76.52s -->

VERDICT FIX-FIRST

1. experiments/packet_pilot.py: `rule()` falls through and returns `None` when all counts are valid but the success criteria are not met (no `else`/final `return`). With input `{"baseline": {"proposals": 10, "valid": 3, "calls": 10, "correct": 3}, "repair": {"proposals": 10, "valid": 4, "calls": 10, "correct": 0}}`, `pc = 0` so `pc > 1/3` is false; the comment says a measured zero is "fails", and the new test in experiments/test_experiments.py asserts `rule(...)["verdict"] == "fails"`, but the code returns `None` (which also raises `TypeError` when subscripted with `["verdict"]`).
