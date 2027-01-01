<!-- cloudflare @cf/meta/llama-4-scout-17b-16e-instruct status=200 latency=3.14s -->

VERDICT FIX-FIRST

1. worker/ledger.py: Before 2026-12-30, a failed `git push` left the local commit in place. This could lead to incorrect behavior in the `record()` function, where it might find its own unpushed mark and return 0 with the usage never pushed, and `reserve()` would book the same reservation twice.

2. worker/research_job.py: The function `post_json()` did not handle exceptions such as `ConnectionResetError` or `http.client.IncompleteRead` which could occur during a transport fault, leading to the whole read job ending.

3. worker/research_job.py: A JSON POST reply that is not an object (e.g., a list or null) would crash with an `AttributeError` when calling `.get()`.

4. router/engines.py: The function `_send()` did not handle cases where the JSON reply body is not an object (e.g., a list or null), which could raise an `AttributeError` in the caller.

5. worker/research_job.py: In the `card()` function, the checker's keep indexes were not correctly re-checked, which could publish a rejected claim and lose a kept one.
