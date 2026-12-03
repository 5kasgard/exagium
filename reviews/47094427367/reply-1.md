<!-- openrouter nvidia/nemotron-3.5-super-vl:free status=200 latency=157.65s -->

1. **`KeyError` when a wake `item` condition names an existing item that lacks a `status` field**
   - **Location:** `wake_state`, `"item"` branch — `if other["status"] in want:`
   - **Failing input:**
     ```json
     {"items": [
       {"id":"A","status":"parked","parked_reason":"deferred-until: x",
        "runs":[{"at":"2026-12-03T00:00:00Z","to":"parked"}],
        "wake":[{"item":"G","status":["done"]}]},
       {"id":"G"}
     ]}
     ```
     `by.get("G")` returns `{"id":"G"}`, passes the validation checks, then `other["status"]` raises `KeyError: 'status'` instead of treating the item as unwatched / orphan.
   - **Fix:** use `.get()` and treat a missing status as not-yet-met:
     ```python
     ostatus = other.get("status")
     if ostatus is None or ostatus not in want:
         pending.append(f"{c['item']} in {'/'.join(want)}")
     else:
         return "due", f"{c['item']} is {ostatus}"
     ```

2. **Crash on offset-naive vs offset-aware datetime comparison**
   - **Location:** `wake_state`, `"after"` branch — `d = ts(...)` then `if now >= d:` (the same class of bug exists in the `"filed"` branch at `t > since_park`).
   - **Failing input:**
     ```json
     {"id":"A","status":"parked","parked_reason":"deferred-until: x",
      "runs":[{"at":"2026-12-03T00:00:00Z","to":"parked"}],
      "wake":[{"after":"2026-12-09T00:00:00"}]}
     ```
     with `now = 2026-12-10T00:00:00+00:00`. Because the string contains `T`, no `+00:00` is appended; if `ts` returns a naive datetime, `now >= d` raises `TypeError` (cannot compare offset-aware and offset-naive datetimes). In `"filed"`, `t` and `since_park` can disagree on offset awareness the same way.
   - **Fix:** coerce parsed datetimes to aware UTC before comparing:
     ```python
     raw = str(c["after"])
     if "T" not in raw:
         raw += "T00:00:00+00:00"
     d = ts(raw)
     if d is not None and d.tzinfo is None:
         d = d.replace(tzinfo=dt.timezone.utc)
     if d is None:
         return "unwatched", f"bad wake date {c['after']!r}"
     ```
     Apply the same normalization to `since_park` (from `parked_at`) and to each `t` before `t > since_park`.

3. **Test asserts an exit code that `report` can never produce**
   - **Location:** `test_report_flags_wake_and_exits_nonzero` — its name/claim (“exits nonzero”) and the implied expectation.
   - **Why it does not test what it claims:** `B.report` only returns `(text, L, orphans, stale)`; it never calls `sys.exit`, so no exit code can be observed from this test. The `stale == ["A"]` and `"WAKE"` assertions test reporting, not exiting.
   - **Fix:** drop the exit-code claim from this test, or test the caller/scheduled session that translates a non-empty `stale`/`wake` result into exit code 1.
