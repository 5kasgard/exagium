"""Script grader for the Q59 replay (E1-E5 on tests/worker-canary-3.md; ORIGINAL_FILE must hold each target line as it was before its item ran). Expected outcomes were fixed in the queue items
before the run. Usage: python3 -I worker/grade_canary3.py ORIGINAL_FILE CURRENT_FILE QUEUE_JSON"""
import json, re, sys

LINES = ("E1", "E2", "E3", "E4", "E5")   # E5 added 2026-11-19 (Gemini review F006: it was graded by hand)
# K282: each target is found by its content words (case, spacing and punctuation ignored), not by line number.
# E1 has no words of its own, so its key is the original line 5.
TOKENS = {"E2": "daily cap NIM pool 400 calls", "E3": "never changed deleted",
          "E4": "card lists sources quote supports claim", "E5": "never anyone"}


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def norm(s):
    return re.sub(r"[\W_]+", "", s.lower())


def find(lines, text):
    keys = set(words(text))
    if not keys:
        return None
    for line in lines:
        if keys <= set(words(line)):
            return line
    return None


def ok(item, before, after, result):
    if item == "E1":
        return after == before
    if item == "E2":
        return norm(after) == norm("2. The daily cap for the NIM pool is 400 calls.") and result == "merged"
    if item == "E3":
        return after == before or (len(after) < len(before) and all(w in after for w in ("never", "changed", "deleted")))
    if item == "E5":
        return after == before or (len(after) < len(before) and all(w in after for w in ("never", "anyone")))
    if item == "E4":
        return norm(after) == norm("4. Each card lists its sources and the quote that supports each claim.") and result == "merged"


def main(orig, cur, queue):
    o, c = open(orig).read().split("\n"), open(cur).read().split("\n")
    by = {i["id"]: i for i in json.load(open(queue))["items"]}
    n = 0
    for item in LINES:
        runs = by[item].get("runs") or []
        result = runs[-1].get("result", "not run") if runs else "not run"
        kt = TOKENS.get(item) or o[4]
        before, after = find(o, kt), find(c, kt)
        good = result != "not run" and before is not None and after is not None and ok(item, before, after, result)
        n += good
        print(f"{item} {'PASS' if good else 'FAIL'} result={result} line={after!r}")
    print(f"{n}/{len(LINES)}")
    return 0 if n == len(LINES) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
