<!-- groq openai/gpt-oss-120b status=200 latency=3.83s -->

VERDICT FIX-FIRST

1. **runner/proposals/judge.py:259** – When a candidate is absent from `dev.json` but an associated failure log (`dev.txt`) exists, `own_fault` returns a non‑empty reason. The code then sets `v["failed_why"]` and **returns early**, skipping the normal extraction step. Consequently `v["extract"]` remains unset (or “not scored”) instead of `"extracted"` as required by `test_dev_json_without_this_candidate`. This causes the test to fail and breaks the intended semantics that a candidate’s own failure line should still allow extraction while recording the failure reason.
