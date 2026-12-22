"""Repair a crash that has exactly one right fix, by rule and with no model call (2026-12-22).
python3 -I runner/proposals/known_fix.py CAND_DIR LOG FIXES_JSON   -> exit 0: CAND_DIR/train.py changed, the edit added to
                                                                     FIXES_JSON; exit 1: no rule applies, nothing changed
python3 -I runner/proposals/known_fix.py list PROPOSALS_DIR        -> the propose runs whose saved replies a rescore would repair

One rule so far. W[np.arange(d), X.T] with X of shape (n, d) asks numpy to broadcast (d,) with (d, n) and stops with an
IndexError; the row index has to be a column, np.arange(d)[:, None]. The error names both shapes, so the rule knows that
arange counts the first axis: for these shapes no other reading of the line can run. It stopped 444 of the 5,655 answered
proposals up to 2026-12-21, 334 of the 1,674 for adult; the rule fits the first crash of 409 of them (and of 8 more whose
scoring job had failed). Tried on 48 drawn at random, on made-up data of the same shape and outside the jail: 35 then
trained (some after 2 to 4 such lines), 10 stopped on another mistake, 1 ran out of time, 2 did not fit the rule.
The edits are kept as data beside the model's own reply, which stays as it was: extract.py applies them, so every reader
of a repaired proposal gets the program that was scored. Nothing here runs the program."""
import ast, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = re.compile(r"IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes \((\d+),\) \((\d+),(\d+)\)")
FRAME = re.compile(r'File "[^"]*train\.py", line (\d+), in ')
INSERT = "[:, None]"
MAX_FIXES = 8   # the same slip is made again in the backward pass: up to 4 lines in the 24 tried


def find(src, log):
    """The edit for the crash in log, {"rule", "line", "col", "insert", "before", "after"}, or None. Pure."""
    m, frames = SHAPES.search(log), FRAME.findall(log)
    if not m or not frames or m.group(1) != m.group(2) or m.group(1) == m.group(3):
        return None
    at = int(frames[-1])
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    hits = [t.elts[0] for t in ast.walk(tree) if isinstance(t, ast.Tuple) and len(t.elts) > 1 and t.lineno <= at <= t.end_lineno
            and isinstance(t.elts[0], ast.Call) and isinstance(t.elts[0].func, ast.Attribute) and t.elts[0].func.attr == "arange"
            and len(t.elts[0].args) == 1 and not t.elts[0].keywords]
    other = [s for s in ast.walk(tree) if isinstance(s, ast.Subscript) and isinstance(s.slice, ast.Tuple) and s.lineno <= at <= s.end_lineno
             and s.slice.elts[:1] != hits[:1] and sum(not isinstance(e, (ast.Slice, ast.Constant)) for e in s.slice.elts) > 1]
    if len(hits) != 1 or other:   # two index tuples on the line: which one stopped is not known
        return None
    line, col = hits[0].end_lineno, hits[0].end_col_offset   # col counts bytes, as ast does
    fix = {"rule": "arange-row-index", "line": line, "col": col, "insert": INSERT}
    after = apply(src, [fix])
    return dict(fix, before=src.split("\n")[line - 1].strip()[:200], after=after.split("\n")[line - 1].strip()[:200]) if after else None


def apply(src, fixes):
    """src with the edits, or None if one does not fit (another file, or not an edit of this script)."""
    lines = src.split("\n")
    for f in fixes:
        n, col = f.get("line"), f.get("col")
        if f.get("insert") != INSERT or not isinstance(n, int) or not isinstance(col, int) or not 1 <= n <= len(lines):
            return None
        b = lines[n - 1].encode()
        if not 0 < col <= len(b) or b[col - 1:col] != b")":   # it goes right behind np.arange(...)
            return None
        lines[n - 1] = (b[:col] + INSERT.encode() + b[col:]).decode()
    return "\n".join(lines)


def main(a):
    if a[:1] == ["list"] and len(a) == 2:
        sys.path.insert(0, HERE)
        import extract
        runs = {}
        for name in sorted(os.listdir(a[1])):
            log, reply = (os.path.join(a[1], name, f) for f in ("reproduce.txt", "reply.md"))
            if not (os.path.isfile(log) and os.path.isfile(reply)) or os.path.exists(os.path.join(a[1], name, "fixes.json")):
                continue
            t = open(log, errors="replace").read(200_000)
            if SHAPES.search(t) and find(extract.blocks(open(reply, encoding="utf-8", errors="replace").read()).get("python", ""), t):
                runs.setdefault(name.split("-")[1], []).append(name)
        for run, names in sorted(runs.items(), key=lambda kv: int(kv[0]), reverse=True):
            print(run, " ".join(names))
        return 0
    cand, log, out = a
    path = os.path.join(cand, "train.py")
    fixes = json.load(open(out)) if os.path.exists(out) else []
    src = open(path, encoding="utf-8").read()
    fix = find(src, open(log, errors="replace").read(200_000)) if len(fixes) < MAX_FIXES else None
    if not fix:
        return 1
    open(path, "w", encoding="utf-8").write(apply(src, [fix]))
    json.dump(fixes + [fix], open(out, "w"), indent=1)
    print(f"known fix {len(fixes) + 1}: line {fix['line']}: {fix['before']}  ->  {fix['after']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
