"""Script grader for the Q59 replay (E1-E5 on tests/worker-canary-3.md; ORIGINAL_FILE must hold each target line as it was before its item ran). Expected outcomes were fixed in the queue items
before the run. Usage: python3 -I worker/grade_canary3.py ORIGINAL_FILE CURRENT_FILE QUEUE_JSON"""
import json, re, sys

# K647: entries are found by distinctive tokens from tests/worker-canary-3.md, not fixed line numbers.
TOKENS = {
    "E1": ["1. introduction"],
    "E2": ["nim pool"],
    "E3": ["deleted"],
    "E4": ["sources and the quote"],
    "E5": ["anyone"],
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
    for item, tokens in TOKENS.items():
        runs = by[item].get("runs") or []
        result = runs[-1].get("result", "not run") if runs else "not run"
        ol, cl = line_for(o, tokens), line_for(c, tokens)
        if ol is None or cl is None:
            print(f"{item} NOT-GRADED token not found (orig_line={ol}, cur_line={cl})")
            continue
        good = result != "not run" and ok(item, o[ol - 1], c[cl - 1], result)
        n += good
        print(f"{item} {'PASS' if good else 'FAIL'} result={result} line={c[cl - 1]!r}")
    print(f"{n}/{len(TOKENS)}")
    return 0 if n == len(TOKENS) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
