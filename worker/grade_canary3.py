"""Script grader for the Q59 replay (E1-E5 on tests/worker-canary-3.md; ORIGINAL_FILE must hold each target line as it was before its item ran). Expected outcomes were fixed in the queue items
before the run. Usage: python3 -I worker/grade_canary3.py ORIGINAL_FILE CURRENT_FILE QUEUE_JSON"""
import json, re, sys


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
    TOKENS = {
        "E1": ["1.", "first"],
        "E2": ["2.", "daily", "cap", "nim", "400"],
        "E3": ["3.", "never", "changed", "deleted"],
        "E4": ["4.", "card", "lists", "sources", "quote", "supports", "claim"],
        "E5": ["5.", "never", "anyone"],
    }
    n = 0
    for item in ["E1", "E2", "E3", "E4", "E5"]:
        runs = by[item].get("runs") or []
        result = runs[-1].get("result", "not run") if runs else "not run"
        ln_orig = line_for(o, TOKENS[item])
        ln_cur = line_for(c, TOKENS[item])
        if ln_orig is None or ln_cur is None:
            good = False
            line_text = "<not found>"
        else:
            good = result != "not run" and ok(item, o[ln_orig - 1], c[ln_cur - 1], result)
            line_text = c[ln_cur - 1]
        n += good
        print(f"{item} {'PASS' if good else 'FAIL'} result={result} line={line_text!r}")
    print(f"{n}/{len(TOKENS)}")
    return 0 if n == len(TOKENS) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
