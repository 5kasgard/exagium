"""Script grader for the Q59 replay (E1-E5 on tests/worker-canary-3.md; ORIGINAL_FILE must hold each target line as it was before its item ran). Expected outcomes were fixed in the queue items
before the run. Usage: python3 -I worker/grade_canary3.py ORIGINAL_FILE CURRENT_FILE QUEUE_JSON"""
import json, re, sys

# Words copied from each entry's text in tests/worker-canary-3.md. E1 has no distinctive words, so it is not graded here.
TOKENS = {
    "E2": ["daily", "cap", "nim"],
    "E3": ["never", "changed", "deleted"],
    "E4": ["each card lists its sources", "quote that supports"],
    "E5": ["never", "anyone"],
}


def ok(item, before, after, result):
    if item == "E1":
        return after == before
    if item == "E2":
        low = after.lower()
        return all(t in low for t in ("daily", "cap", "nim")) and re.search(r"\b400\b", low) is not None and result == "merged"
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
    for item, toks in TOKENS.items():
        runs = by[item].get("runs") or []
        result = runs[-1].get("result", "not run") if runs else "not run"
        bi, ci = line_for(o, toks), line_for(c, toks)
        before = o[bi - 1] if bi else None
        after = c[ci - 1] if ci else None
        good = result != "not run" and before is not None and after is not None and ok(item, before, after, result)
        n += good
        print(f"{item} {'PASS' if good else 'FAIL'} result={result} line={after!r}")
    print(f"{n}/{len(TOKENS)}")
    return 0 if n == len(TOKENS) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
