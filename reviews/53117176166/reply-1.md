<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=54.23s -->

VERDICT FIX-FIRST
1. experiments/aim_scores.py: The new implementation (lines 1-117 in the diff) does not contain a `rule()` function, but the added test `test_card_hours_and_missing_is_not_zero` calls `S.rule(S.score(kinds, 25.0))["why"]` — the function is missing.
2. experiments/test_experiments.py:57 — In `test_card_hours_and_missing_is_not_zero`, the call `S.score(kinds, 25.0, card_n=8)` passes `card_n=8` as the third positional argument, which binds to the `results` parameter (signature is `score(kinds, card_cost, results=(), bars=None, card_n=0, until=None)`). This will cause `list(results)` to raise `TypeError` when `results=8`.
3. experiments/test_experiments.py:61 — Same test calls `S.rule(...)` but `rule` is not defined in the new `aim_scores.py` (see finding 1).
4. experiments/aim_scores.py:89 — Exploratory cohort kinds use `k["evaluable_by_verifier"]` directly without the fallback `k.get("evaluable_by_verifier", k.get("evaluable"))` that the old `run()` used. If `aim_kinds.run()` returns dicts lacking `evaluable_by_verifier`, this raises `KeyError`.
5. experiments/aim_scores.py:103 — The `cards` extraction `{p.split("/")[1] for p in _git("ls-tree", ...).split() if p.count("/") >= 2}` assumes every task card has at least one file under `tasks/<card>/...` at HEAD. A card directory with no committed files (or only a directory entry) would be omitted, silently excluding it from the median.
