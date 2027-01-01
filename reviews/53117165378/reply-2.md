<!-- groq openai/gpt-oss-120b status=200 latency=5.58s -->

VERDICT FIX-FIRST
1. **worker/flowmap.py:31** – `owners[event_run_id(r.get("worker"))].add(item["id"])` groups runs solely by the numeric suffix extracted by `event_run_id`. Different runs that happen to share the same numeric suffix (e.g., `"worker-1"` vs `"generator-1"`) are incorrectly treated as a shared run, causing calls to be marked as “shared” and not attributed to either item.  
   *Concrete case*: Item A has a run with `worker="worker-1"` and Item B has a run with `worker="generator-1"`. A call with `"run":"worker-1"` is then counted as shared and omitted from both items.

2. **worker/flowmap.py:31** – The same line adds owners for runs whose `worker` field is missing or not a string. `event_run_id` returns `None` in that case, so `owners[None]` is populated. Later, calls whose `run` field lacks a dash also yield `rid=None`; the code then looks up `owners.get(None, ())`, potentially finding a non‑empty set and classifying such calls as “shared” instead of “unmatched”.  
   *Concrete case*: An item has a run with `worker=None`. A call record has `"run":"foo"` (no dash). The call is counted as shared rather than unmatched.

3. **worker/flowmap.py:20** – `duplicate_rows` is computed with `json.dumps(c, sort_keys=True)` on each call. If a call contains a non‑JSON‑serializable value (e.g., a `datetime` object), `json.dumps` raises a `TypeError`, breaking the whole `build` function.  
   *Concrete case*: `calls = [{"run":"w-1", "timestamp": datetime.datetime.now()}]` triggers an exception.

4. **worker/flowmap.py:68** – In `summary`, the key `"calls_per_finished_item"` is computed as `round(on_fin / finished, 2)`. When `finished` is zero the code correctly returns `None`, but the key is still present with a `None` value, which may be confusing to downstream consumers expecting a numeric value.  
   *Concrete case*: All items are drained, so `finished=0`; the result contains `"calls_per_finished_item": null`.

5. **worker/flowmap.py:55** – The function `known_tokens` treats a usage dict with `total_tokens` set to a boolean `True` as “unknown” and returns `None`. While intentional to exclude booleans, callers that rely on the presence of a numeric field may misinterpret `True` as a valid token count.  
   *Concrete case*: `row = {"usage": {"total_tokens": True}}` yields `known_tokens(row) is None` even though a truthy value is present.
