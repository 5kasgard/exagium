# Review: deferred-item wake check (worker/backlog.py)

Context: a queue of work items (JSON). Items can be "parked" with a reason "deferred-until: <condition>". Nothing
re-checked those conditions, so parked work could be forgotten. This change adds machine-checkable `wake` conditions
(another item's status, a newly filed item's title matching a regex, or a review date) that a pure report evaluates.
A met condition puts the item in a "wake" lane and flags it (exit code 1) for a scheduled session to reopen; a deferred
item that cannot be watched by a script is flagged as an orphan.

Find defects only: wrong logic, a condition that can silently never fire, false wakes, crashes on odd data, time-zone
or date parsing mistakes, tests that do not test what they claim. For each point give the line, a concrete failing
input, and the fix. Say "no defects found" if none. Do not restate the change.

```diff
diff --git a/worker/backlog.py b/worker/backlog.py
index 385a1f9..8a69b8b 100644
--- a/worker/backlog.py
+++ b/worker/backlog.py
@@ -18,6 +18,14 @@ Lanes, each with the job that consumes it:
                   the Claude shift, oldest first within value
   owner-only      transitions.OWNER_ONLY categories only (needs a reason starting "owner-only:" or an owner hold)
   parked          closed with a recorded reason; a resplit child whose parent is still moving is not a dead end
+  wake            a deferred item whose wake condition is met: reopened by the Claude shift (decide_open, reason
+                  naming the condition); flagged STALE at once so the shift and the dashboard see it
+Deferred items (parked_reason "deferred-until: ..." or a `wake` field) must carry machine-checkable wake conditions,
+any of which reopens the item (owner 2026-12-03: parking must not become forgetting):
+  {"item": "P7c", "status": ["open", "done"]}   that item has reached one of these statuses
+  {"filed": "approval gate|human approval"}    an item filed after this one was parked has a title matching this regex
+  {"after": "2026-12-31"}                      a review date (the backstop for conditions no script can see)
+A deferred item with no wake list, an unknown kind, a bad regex or a missing item id is an ORPHAN, not quietly parked.
 Limits (days in lane before STALE) are guesses, labelled so, until a week of lane ages is measured.
 """
 import datetime as dt, json, os, re, sys
@@ -49,6 +57,60 @@ def since(i):
     return None
 
 
+def parked_at(i):
+    """When the item was parked: its last run that moved it to parked, else its last run, else when it was filed."""
+    rs = i.get("runs") or []
+    for r in reversed(rs):
+        if r.get("to") == "parked" and ts(r.get("at") or ""):
+            return ts(r["at"])
+    return since(i)
+
+
+def wake_state(i, by, items, now):
+    """For a deferred parked item: ("due", why) if a wake condition is met, ("watched", why) if all are checkable and none
+    is met, ("unwatched", why) if the item cannot be watched by a script. None if the item is not deferred. Pure."""
+    conds = i.get("wake")
+    deferred = str(i.get("parked_reason") or "").lower().startswith("deferred-until")
+    if conds is None and not deferred:
+        return None
+    if not isinstance(conds, list) or not conds:
+        return "unwatched", "deferred with no wake conditions"
+    since_park = parked_at(i)
+    pending = []
+    for c in conds:
+        if not isinstance(c, dict) or len(c) != (2 if "item" in c else 1):
+            return "unwatched", f"bad wake condition {c!r}"
+        if "item" in c:
+            other, want = by.get(c["item"]), c.get("status")
+            if other is None or not isinstance(want, list) or not want or not set(want) <= set(T.STATES):
+                return "unwatched", f"wake condition names a missing item or bad statuses: {c!r}"
+            if other["status"] in want:
+                return "due", f"{c['item']} is {other['status']}"
+            pending.append(f"{c['item']} in {'/'.join(want)}")
+        elif "filed" in c:
+            if since_park is None:   # without a park date "filed after" cannot be judged: say so, never stay silent
+                return "unwatched", "a 'filed' wake condition needs a park date (a run or filed_at)"
+            try:
+                rx = re.compile(str(c["filed"]), re.I)
+            except re.error:
+                return "unwatched", f"bad wake regex {c['filed']!r}"
+            for o in items:
+                t = ts(o.get("filed_at") or o.get("generated_at") or "")
+                if o["id"] != i["id"] and t and since_park and t > since_park and rx.search(str(o.get("title", ""))):
+                    return "due", f"{o['id']} filed matching /{c['filed']}/"
+            pending.append(f"filed /{c['filed']}/")
+        elif "after" in c:
+            d = ts(str(c["after"]) + ("" if "T" in str(c["after"]) else "T00:00:00+00:00"))
+            if d is None:
+                return "unwatched", f"bad wake date {c['after']!r}"
+            if now >= d:
+                return "due", f"review date {c['after']} reached"
+            pending.append(f"after {c['after']}")
+        else:
+            return "unwatched", f"unknown wake condition {c!r}"
+    return "watched", "wakes on: " + "; ".join(pending)
+
+
 def lanes(q, now=None):
     import split as S
     now = now or Q.now()
@@ -73,6 +135,9 @@ def lanes(q, now=None):
         if st in ("in progress", "scheduled"):
             return st, ""
         if st == "parked":
+            w = wake_state(i, by, items, now)
+            if w:
+                return {"due": "wake", "watched": "parked", "unwatched": "orphan"}[w[0]], w[1]
             r = (i.get("runs") or [{}])[-1]
             if r.get("outcome") == "resplit" and i.get("split_from"):
                 p = by.get(i["split_from"])
@@ -104,6 +169,7 @@ def lanes(q, now=None):
         s = since(i)
         age = round((now - s).total_seconds() / 86400, 1) if s else None
         stale = ln in LIMIT_DAYS and age is not None and age > LIMIT_DAYS[ln]   # undated items are counted apart, not hidden
+        stale = stale or ln == "wake"   # a met wake condition is due now, whatever the item's age
         out[i["id"]] = {"lane": ln, "why": why, "age_days": age, "stale": stale, "value": i.get("value"),
                         "title": i.get("title", "")[:90]}
     return out
@@ -135,7 +201,7 @@ def report(q, now=None):
              f"orphans {len(orphans)}, stale {len(stale)}, undated (no run, no filed date) {len(undated)}: {' '.join(sorted(undated))}"]
     for k, v in rows:
         if v["lane"] == "orphan" or v["stale"]:
-            lines.append(f"  {'ORPHAN' if v['lane'] == 'orphan' else 'STALE '} {k:<6} {v['lane']:<11} {str(v['age_days']):>5}d  "
+            lines.append(f"  {'ORPHAN' if v['lane'] == 'orphan' else 'WAKE  ' if v['lane'] == 'wake' else 'STALE '} {k:<6} {v['lane']:<11} {str(v['age_days']):>5}d  "
                          f"{v['why'][:60]} | {v['title'][:60]}")
     return "\n".join(lines), L, orphans, stale
 
diff --git a/worker/test_backlog.py b/worker/test_backlog.py
index 0c54621..0395ed3 100644
--- a/worker/test_backlog.py
+++ b/worker/test_backlog.py
@@ -49,6 +49,59 @@ class Lanes(unittest.TestCase):
         self.assertIsNone(L["B"]["age_days"])
 
 
+class Wake(unittest.TestCase):
+    """Deferred items (owner 2026-12-03: parking must not become forgetting)."""
+    import datetime as _dt
+    NOW = _dt.datetime(2026, 12, 10, tzinfo=_dt.timezone.utc)
+    PARK = [{"at": "2026-12-03T00:00:00Z", "outcome": "filed", "from": None, "to": "parked", "result": "deferred"}]
+
+    def d(self, i, **k):
+        return item(i, "parked", parked_reason="deferred-until: x", runs=self.PARK, **k)
+
+    def test_unwatched_deferred_items_are_orphans(self):
+        q = {"items": [self.d("A"), self.d("B", wake=[{"nope": 1}]), self.d("C", wake=[{"item": "ZZ", "status": ["done"]}]),
+                       self.d("D", wake=[{"filed": "("}]), self.d("E", wake=[{"after": "soon"}]),
+                       self.d("F", wake=[{"item": "G", "status": ["finished"]}]), item("G", "open")]}
+        L = B.lanes(q, self.NOW)
+        self.assertEqual([L[k]["lane"] for k in "ABCDEF"], ["orphan"] * 6)
+
+    def test_plain_parked_items_are_unchanged(self):
+        L = B.lanes({"items": [item("A", "parked", parked_reason="piece-superseded: by B",
+                                    runs=[{"at": "2026-12-01T00:00:00Z", "outcome": "park", "result": "superseded"}])]}, self.NOW)
+        self.assertEqual(L["A"]["lane"], "parked")
+
+    def test_item_status_wakes(self):
+        w = [{"item": "G", "status": ["open", "done"]}]
+        L = B.lanes({"items": [self.d("A", wake=w), item("G", "blocked", blocked_by=["H"]), item("H", "open")]}, self.NOW)
+        self.assertEqual((L["A"]["lane"], L["A"]["stale"]), ("parked", False))
+        L = B.lanes({"items": [self.d("A", wake=w), item("G", "done")]}, self.NOW)
+        self.assertEqual((L["A"]["lane"], L["A"]["stale"]), ("wake", True))
+        self.assertIn("G is done", L["A"]["why"])
+
+    def test_filed_wakes_only_on_items_filed_after_parking(self):
+        w = [{"filed": "approval gate"}]
+        old = item("O", "open", title="An approval gate for agents", filed_at="2026-12-01T00:00:00Z")
+        L = B.lanes({"items": [self.d("A", wake=w), old]}, self.NOW)
+        self.assertEqual(L["A"]["lane"], "parked")     # filed before A was parked: not news
+        new = item("N", "open", title="Build an APPROVAL GATE in forge-agent", filed_at="2026-12-05T00:00:00Z")
+        L = B.lanes({"items": [self.d("A", wake=w), old, new]}, self.NOW)
+        self.assertEqual((L["A"]["lane"], L["A"]["why"]), ("wake", "N filed matching /approval gate/"))
+        undated = item("U", "parked", parked_reason="deferred-until: x", filed_at=None, wake=w)
+        self.assertEqual(B.lanes({"items": [undated, new]}, self.NOW)["U"]["lane"], "orphan")   # no park date: cannot judge
+
+    def test_review_date_is_the_backstop(self):
+        L = B.lanes({"items": [self.d("A", wake=[{"after": "2026-12-31"}])]}, self.NOW)
+        self.assertEqual(L["A"]["lane"], "parked")
+        L = B.lanes({"items": [self.d("A", wake=[{"after": "2026-12-09"}])]}, self.NOW)
+        self.assertEqual(L["A"]["lane"], "wake")
+
+    def test_report_flags_wake_and_exits_nonzero(self):
+        q = {"items": [self.d("A", wake=[{"after": "2026-12-09"}])]}
+        text, L, orphans, stale = B.report(q, self.NOW)
+        self.assertEqual(stale, ["A"])
+        self.assertTrue(any(l.lstrip().startswith("WAKE") for l in text.splitlines()))
+
+
 class RunItems(unittest.TestCase):
     def test_run_items_say_what_they_touch(self):
         """K71 was born with touches []; render.py refused opening it and the splitter crashed on every run (2026-11-25)."""

```
