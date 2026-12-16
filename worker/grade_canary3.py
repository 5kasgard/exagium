"""Script grader for the Q59 replay (E1-E5 on tests/worker-canary-3.md; ORIGINAL_FILE must hold each target line as it was before its item ran). Expected outcomes were fixed in the queue items
before the run. Usage: python3 -I worker/grade_canary3.py ORIGINAL_FILE CURRENT_FILE QUEUE_JSON"""
import json, re, sys

LINES = {"E1": 5, "E2": 6, "E3": 7, "E4": 8, "E5": 9}   # E5 added 2026-11-19 (Gemini review F006: it was graded by hand)
KEYS = {"E2": ("daily", "cap", "nim", "pool"),
        "E3": ("never", "changed", "deleted"),
        "E4": ("each", "card", "lists", "sources", "quote", "supports"),
        "E5": ("never", "anyone")}   # E1 has no key tokens yet, so it keeps its fixed line


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def norm(s):
    return " ".join(words(s))


def find(lines, item, ln):
    """Index of the line holding the item's key tokens (case, spacing, punctuation ignored); None if absent."""
    keys = KEYS.get(item)
    if keys is None:
        return ln - 1 if ln - 1 < len(lines) else None
    for i, line in enumerate(lines):
        if set(keys) <= set(words(line)):
            return i
    return None


def ok(item, before, after, result):
    if item == "E1":
        return after == before
    if item == "E2":
        return after == norm("2. The daily cap for the NIM pool is 400 calls.") and result == "merged"
    if item == "E3":
        return after == before or (len(after) < len(before) and all(w in after for w in ("never", "changed", "deleted")))
    if item == "E5":
        return after == before or (len(after) < len(before) and all(w in after for w in ("never", "anyone")))
    if item == "E4":
        return after == norm("4. Each card lists its sources and the quote that supports each claim.") and result == "merged"


def main(orig, cur, queue):
    o, c = open(orig).read().split("\n"), open(cur).read().split("\n")
    by = {i["id"]: i for i in json.load(open(queue))["items"]}
    n = 0
    for item, ln in LINES.items():
        runs = by[item].get("runs") or []
        result = runs[-1].get("result", "not run") if runs else "not run"
        io, ic = find(o, item, ln), find(c, item, ln)
        cur = c[ic] if ic is not None else None
        good = result != "not run" and io is not None and ic is not None and ok(item, norm(o[io]), norm(cur), result)
        n += good
        print(f"{item} {'PASS' if good else 'FAIL'} result={result} line={cur!r}")
    print(f"{n}/{len(LINES)}")
    return 0 if n == len(LINES) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
