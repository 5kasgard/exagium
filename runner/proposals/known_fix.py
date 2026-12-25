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
of a repaired proposal gets the program that was scored. Nothing here runs the program.

Version 2 (2026-12-23, after GPT's review of #700): only the exception that ended the run counts, with the frame of its own
traceback; only the indexing W[np.arange(..), Y] itself is a candidate, and none if anything else on the line may index
with arrays (W[idx], V[c][..], ufunc.at); each edit is pinned to the sha256 of the text before and after it, so a replay on
any other text fails closed, and an edit without them is refused. On the proposals branch of 2026-12-23 version 1 fits
419 saved replies and version 2 the same edit on 414 of them (none other); the 5 left are an ufunc.at line and four with
a third index or an indexed array that might be the one that stopped.

Version 3 (2026-12-25, after GPT's review #237): the line is not enough, the failing expression has to be shown. GPT ran
print(operator.getitem(V, (np.arange(d), X.T)), W[np.arange(d), Y.T]): the call stopped, version 2 edited the valid W[...]
and the edit crashed the same way. Python 3.11 to 3.13 print under the innermost frame's source line the span of the
instruction that raised, and for a subscript always as ~ over the indexed value and ^ from its "[" (checked on 3.11, 3.12
and 3.13; the jail's logs are 3.12). So an edit is made only if the frame's printed line is the line of this train.py,
the next line is that underline, the exception comes right after it, and the underline is exactly W[np.arange(..), Y]:
from its first character to its "]", with ^ starting at its "[". No underline (Python before 3.11, -X no_debug_ranges),
another span (a call, a whole chain), an index over two lines, a wide character on the line: no edit. Every guard of
version 2 stays. On the proposals branch of 2026-12-25 (457 saved replies stopped on the shape error) version 2 and
version 3 fit the same 415 and make the same edit on each: every one of their logs shows the underline, on the subscript."""
import ast, hashlib, json, os, re, sys, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
RULE, VERSION = "arange-row-index", 3   # 2 (2026-12-23): terminal exception only, subscripts only, hash-pinned edits;
                                        # 3 (2026-12-25): only the subscript the traceback underlines
SHAPES = re.compile(r"^IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes "
                    r"\((\d+),\) \((\d+),(\d+)\)[ \t]*$", re.M)   # exactly two index arrays, (d,) and (d, n)
HEADER = "Traceback (most recent call last):"
CHAINED = ("During handling of the above exception", "The above exception was the direct cause")
FRAME = re.compile(r'^\s*File "([^"]*)", line (\d+), in ')
UNDERLINE = re.compile(r"^    ( *)(~+)(\^+)(~*)[ \t]*$")   # a subscript's: ~ over the value, ^ from "[" (a slice's odd spacing: ~ after)
INDENT = "    "   # the printed source line: 4 spaces, then the line without its leading spaces, tabs and form feeds
INSERT = "[:, None]"
MAX_FIXES = 8   # the same slip is made again in the backward pass: up to 4 lines in the 24 tried


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _innermost(log):
    """(frame match, shape groups, the lines printed under the frame) of the exception that ended the run, or None: the LAST
    exception in log is the broadcast error, its line is the log's last line, and its own traceback's innermost frame is a
    line of train.py itself. A chained traceback is read from its last header: the error that ended the run."""
    block = log[log.rindex(HEADER) + len(HEADER):] if HEADER in log else log
    last = next((ln.strip() for ln in reversed(log.split("\n")) if ln.strip()), "")
    if any(c in block for c in CHAINED):   # a chain whose last header was cut off: which error ended it is not known
        return None
    frames, shown = [], []
    for ln in block.split("\n"):
        f = FRAME.match(ln)
        if f:
            frames.append(f)
            shown = []
        elif frames and ln[:1].strip():   # the first unindented line after the frames is the exception
            m = SHAPES.match(ln)
            if not m or os.path.basename(frames[-1].group(1)) != "train.py":
                return None
            if ln.strip() != last:   # printed and caught (traceback.print_exc()), then the run ended some other way
                return None
            return frames[-1], m.groups(), shown
        elif frames:
            shown.append(ln)
    return None


def terminal(log):
    """(line, shape groups) of the exception that ended the run (see _innermost), else None."""
    t = _innermost(log)
    return t and (int(t[0].group(2)), t[1])


def _chars(line, col):   # ast counts bytes
    return len(line.encode()[:col].decode(errors="replace"))


def underlined(src, log, s):
    """True if the traceback in log shows the subscript s of src as what raised: its frame's printed line is s's line of src,
    followed only by the underline, and the underline is s exactly. Python 3.11 to 3.13 underline a failing subscript
    always (its [ ] make anchors) and count columns in characters; no underline, no proof."""
    t = _innermost(log)
    if not t or len(t[2]) != 2 or s.lineno != s.end_lineno or s.lineno != int(t[0].group(2)):
        return False
    lines = src.split("\n")
    if not 1 <= s.lineno <= len(lines):
        return False
    line = lines[s.lineno - 1]
    cut = len(line) - len(line.lstrip(" \t\f"))
    if t[2][0].rstrip() != INDENT + line[cut:].rstrip() or any(unicodedata.east_asian_width(c) in "WF" for c in line):
        return False   # not this text, or a character a terminal may print two columns wide
    u = UNDERLINE.match(t[2][1])
    if not u:
        return False
    start, value_end, end = (_chars(line, c) for c in (s.col_offset, s.value.end_col_offset, s.end_col_offset))
    bracket = cut + len(u.group(1)) + len(u.group(2))   # where the ^ begin, in line
    return (cut + len(u.group(1)) == start and cut + len(u.group(1)) + len("".join(u.groups()[1:])) == end
            and line[bracket:bracket + 1] == "[" and value_end <= bracket and not line[value_end:bracket].strip(" \t)"))


def _trivial(e):   # an index element that cannot take part in a broadcast of index arrays
    return isinstance(e, (ast.Slice, ast.Constant)) or isinstance(e, ast.UnaryOp) and isinstance(e.operand, ast.Constant)


def _arange(e):
    return (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "arange" and len(e.args) == 1
            and not isinstance(e.args[0], ast.Starred) and not e.keywords)


def find(src, log):
    """The edit for the crash in log, {"rule", "version", "line", "col", "insert", "sha256_before", "sha256_after", "before",
    "after"}, or None. Pure. Only W[np.arange(...), Y] itself (slices and constants may follow), only if it is the one
    indexing on the failing line that could have raised the error, and only if the traceback underlines it (underlined)."""
    t = terminal(log)
    if not t or t[1][0] != t[1][1] or t[1][0] == t[1][2]:
        return None
    at = t[0]
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    on = [s for s in ast.walk(tree) if isinstance(s, (ast.Subscript, ast.Call)) and s.lineno <= at <= s.end_lineno]
    hits = [s for s in on if isinstance(s, ast.Subscript) and isinstance(s.slice, ast.Tuple) and s.slice.elts and _arange(s.slice.elts[0])
            and sum(not _trivial(e) for e in s.slice.elts) == 2 and not any(isinstance(e, ast.Starred) for e in s.slice.elts)]
    other = [s for s in on if s not in hits and (
        isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute) and s.func.attr == "at"   # ufunc.at indexes the same way
        or isinstance(s, ast.Subscript) and (sum(not _trivial(e) for e in s.slice.elts) > 1 if isinstance(s.slice, ast.Tuple)
                                             else not _trivial(s.slice)))]   # W[idx]: what idx holds is not known on this line
    if len(hits) != 1 or other or not underlined(src, log, hits[0]):   # which indexing stopped is not known
        return None
    a = hits[0].slice.elts[0]
    fix = {"rule": RULE, "version": VERSION, "line": a.end_lineno, "col": a.end_col_offset, "insert": INSERT}   # col counts bytes, as ast does
    after = _edit(src, fix)
    if after is None:
        return None
    line = fix["line"] - 1
    return dict(fix, sha256_before=sha(src), sha256_after=sha(after),
                before=src.split("\n")[line].strip()[:200], after=after.split("\n")[line].strip()[:200])


def _edit(src, f):
    lines = src.split("\n")
    n, col = f.get("line"), f.get("col")
    if f.get("insert") != INSERT or not isinstance(n, int) or not isinstance(col, int) or not 1 <= n <= len(lines):
        return None
    b = lines[n - 1].encode()
    if not 0 < col <= len(b) or b[col - 1:col] != b")":   # it goes right behind np.arange(...)
        return None
    lines[n - 1] = (b[:col] + INSERT.encode() + b[col:]).decode()
    return "\n".join(lines)


def apply(src, fixes):
    """src with the edits, or None if one does not fit: each edit is replayed only on the exact text it was made on and must
    give the exact text it gave (sha256 of both), under this rule and version. An edit without them is refused, not trusted."""
    if not isinstance(fixes, (list, tuple)):
        return None
    for f in fixes:
        if not isinstance(f, dict) or f.get("rule") != RULE or f.get("version") != VERSION or f.get("sha256_before") != sha(src):
            return None
        src = _edit(src, f)
        if src is None or sha(src) != f.get("sha256_after"):
            return None
    return src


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
    if fixes and (not isinstance(fixes, list) or not isinstance(fixes[-1], dict) or fixes[-1].get("sha256_after") != sha(src)):
        return 1   # train.py is not what the last recorded edit left: the chain would not replay
    fix = find(src, open(log, errors="replace").read(200_000)) if len(fixes) < MAX_FIXES else None
    if not fix:
        return 1
    open(path, "w", encoding="utf-8").write(apply(src, [fix]))
    json.dump(fixes + [fix], open(out, "w"), indent=1)
    print(f"known fix {len(fixes) + 1}: line {fix['line']}: {fix['before']}  ->  {fix['after']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
