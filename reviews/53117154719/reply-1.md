<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=59.19s -->

VERDICT FIX-FIRST
1. counter/count.py:466 — KeyError when rechecking a record created before the `stdout_identical` field was added. The `_recheck` function accesses `rec["verdict"]["stdout_identical"]` directly without `.get()`, so any on-disk record lacking this key (e.g., from before 2026-12-30) crashes the recheck instead of being handled gracefully. Concrete case: run `count check <old-record-path>` on a record file written by an older version.
