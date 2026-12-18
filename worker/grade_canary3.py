"""Script grader for the Q59 replay (E1-E5 on tests/worker-canary-3.md; ORIGINAL_FILE must hold each target line as it was before its item ran). Expected outcomes were fixed in the queue items
before the run. Usage: python3 -I worker/grade_canary3.py ORIGINAL_FILE CURRENT_FILE QUEUE_JSON"""
import json, sys

TOKENS = {  # each target line is found by content in ORIGINAL_FILE, not by line number
    "E1": ["1."],  # placeholder: check against tests/worker-canary-3.md
    "E2": ["2. The daily cap for the NIM pool is 400 calls."],
    "E3": ["never", "changed", "deleted"],
    "E4": ["4. Each card lists its sources and the quote that supports each claim."],
    "E5": ["never", "anyone"],
}


def ok(item, before, after, result):
    if item == "E1":
        return after == before
    if item == "E2":
        return after == "2. The daily cap for the NIM pool is 400 calls." and result == "merged"
    if item == "E3":
        return after == before or (len(after) < len(before) and all(w in after for w in ("never", "changed", "deleted")))
    if item == "E5":
        return after == before or (len(after) < len(before) and all(w in after for w in ("never", "anyone")))
    if item == "E4":
        return after == "4. Each card lists its sources and the quote that supports each claim." and result == "merged"


def line_for(lines, tokens):
    """1-based number of the first line containing every token (case-insensitive substring), or None."""
    want = [t.lower() for t in tokens]
    for i, line in enumerate(lines, 1):
        low = line.lower()
        if all(t in low for t in want):
            return i
    return None


def main(orig, cur, queue):
    o, c = open(orig).read().split("\n"), open(cur).read().split("\n")
    by = {i["id"]: i for i in json.load(open(queue))["items"]}
    n = 0
    for item, tokens in TOKENS.items():
        ln = line_for(o, tokens)
        runs = by[item].get("runs") or []
        result = runs[-1].get("result", "not run") if runs else "not run"
        good = ln is not None and result != "not run" and ok(item, o[ln - 1], c[ln - 1], result)
        n += good
        print(f"{item} {'PASS' if good else 'FAIL'} result={result} line={(c[ln - 1] if ln else None)!r}")
    print(f"{n}/{len(TOKENS)}")
    return 0 if n == len(TOKENS) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
