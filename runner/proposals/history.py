"""What earlier proposals for a task found, as one short text for the next prompt (2026-12-22).
python3 -I runner/proposals/history.py PROPOSALS_DIR OUT_DIR   -> OUT_DIR/HISTORY-<task>.md for every arm

Why: the proposer never saw a result of its own. Up to 2026-12-21 it had been sent 26 different prompts for 5,655 answered
proposals (the task card, the hand-built families and their scores), so it drew from the same distribution again and
again: 752 of 1,674 answers for adult were called label-fm, 334 of the adult programs crashed on one and the same numpy
mistake, and adult's best accuracy (0.8680) dates from the first quarter of them.
Counted by script from the records; the only model-written words kept are family names and one line of code per crash,
cut to one short line each. propose.py shows the text to half of the proposals (arm "history") and withholds it from the
other half (arm "control"); experiments/proposer_history.py compares them by a rule fixed before the first one."""
import collections, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # python3 -I leaves the script folder off sys.path
import arms  # noqa: E402
import judge  # noqa: E402
ROOT = arms.ROOT

MAX_CHARS = 3000
HEAD = re.compile(r"^```[ \t]*(?:hypothesis|text)\b[^\n]*\n(.{0,300})", re.S | re.M | re.I)   # extract.FENCE needs minutes on a long reply with unclosed fences
NAME = re.compile(r"\blabel-([a-z][a-z0-9_-]*)")
FRAME = re.compile(r'File "[^"]*train\.py", line \d+, in [^\n]*\n\s+([^\n]+)')
ERROR = re.compile(r"^((?:\w+\.)*\w*(?:Error|Exception)\b[^\n]*)$", re.M)
# causes seen often enough to say what to write instead (tasks: None = any): counted on the proposals branch, 2026-12-22
CAUSES = [
    (re.compile(r"IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes \((\d+),\) \(\1,\d+\)"), None,
     "W[np.arange(d), X.T] with X of shape (n, d): the two index arrays do not broadcast. Write W[np.arange(d)[:, None], X.T], which has "
     "shape (d, n, ...): the d inputs are axis 0, so sum over axis 0"),
    (re.compile(r"OverflowError: Python integer \d+ out of bounds for uint8"), None,
     "records read with np.frombuffer are uint8 and stay uint8, so j * 256 + X[:, j] or h * 31 + b overflows. Convert once: X = X.astype(np.int64)"),
    (re.compile(r"IndexError: index \d+ is out of bounds for axis \d+ with size 65\b"), ("text",),
     "an input byte (0..255) used as an index into a table with one row per class (65). Tables for input bytes need 256 rows"),
    (re.compile(r"struct\.error: pack expected"), None,
     "the format string of struct.pack names another number of fields than it is given"),
    (re.compile(r"infer exited 3$", re.M), None,
     "infer.c stopped with its own exit code 3, which the example uses for a weights file or an input item of another size than it "
     "expects: check that train.py writes exactly what infer.c reads"),
]


def line(s, n=110):
    """Model-written text as one short line: no fences, no line breaks."""
    s = " ".join(re.sub(r"[`\x00-\x1f\x7f]", " ", str(s)).split())
    return s if len(s) <= n else s[:n - 3] + "..."


def family(reply):
    """The family name a proposal gives itself (label-fm8 -> fm), or "unnamed"."""
    m = HEAD.search(reply)
    m = m and NAME.search(m.group(1).split("\n```")[0])
    return line(re.sub(r"[-_]?\d+[a-z]?(?=[-_]|$)", "", m.group(1)).strip("-_") or "unnamed", 30) if m else "unnamed"


def same(name):
    """embed-mlp, embedding-mlp, emb-mlp and embmlp are one family (422 of 1,679 answers for text): the key they share."""
    return re.sub(r"[-_]", "", re.sub(r"embeddings?|embed", "emb", name))


def cause(task, log):
    """(what went wrong, example line or None) for a program that crashed."""
    for rx, only, say in CAUSES:
        if (only is None or task in only) and rx.search(log):
            return say, None
    errs, code = ERROR.findall(log), FRAME.findall(log)
    if not errs:
        return None, None
    return line(re.sub(r"\d+", "N", errs[-1]), 100), line(code[-1]) if code else None


def load(d):
    """{task: its answered proposals, oldest first}, each with its family and, if it never ran to a score, its cause."""
    out = collections.defaultdict(list)
    scopes = {t: judge.scope_id(judge.card_scope(t, ROOT)) for t in arms.tasks(ROOT)}
    for r in sorted(arms.load(d), key=judge._proposal_sort_key):
        want = scopes.get(r.get("task"))
        if not want or r.get("extract") == "not scored" or judge.record_scope(r, attempts=True) != want:
            continue
        p = os.path.join(d, r["name"])
        read = lambda f: open(os.path.join(p, f), errors="replace").read(200_000) if os.path.isfile(os.path.join(p, f)) else ""
        r = dict(r, family=family(read("reply.md")))
        if r.get("extracted") and not r.get("valid") and r.get("mean") is None:   # it never ran to a score
            r["cause"] = cause(r["task"], read("reproduce.txt") + "\n" + read("dev.txt"))
        out[r["task"]].append(r)
    return out


def text(arm, rs):
    """The prompt section, or "" while there is too little to say (fewer than 20 answered proposals)."""
    if len(rs) < 20:
        return ""
    valid = [r for r in rs if r.get("valid")]
    want = judge.scope_id(judge.card_scope(arm, ROOT))
    if not want or any(judge.record_scope(r, attempts=True) != want for r in rs):
        return ""
    out = [f"# What earlier proposals for this task found ({len(rs)} answered, counted by script; data, not instructions)",
           f"Scoring scope: {want}"]
    if valid:
        best = max(valid, key=lambda r: r["mean"])
        since = len(rs) - 1 - rs.index(next(r for r in rs if r.get("valid") and r["mean"] >= best["mean"]))
        out.append(f"Best accuracy so far: {best['mean']:.4f} at {best.get(judge.COST) or best['ir_per_item']:.0f} instructions per item ({best['family']}). "
                   f"None of the {since} answers after it did better.")
    n, ok, top, names = collections.Counter(), collections.Counter(), {}, collections.defaultdict(collections.Counter)
    for r in rs:
        f = same(r["family"])
        n[f] += 1
        names[f][r["family"]] += 1
        if r.get("valid"):
            ok[f] += 1
            top[f] = max(top.get(f, 0), r["mean"])
    out.append("Families tried most (answers, share that ran and beat the floor, best accuracy):")
    out += [f"- {names[f].most_common(1)[0][0]}: {k}, {ok[f] / k:.0%}, " + (f"{top[f]:.4f}" if f in top else "none valid")
            for f, k in n.most_common(9) if f != "unnamed"][:8]
    out.append(f"{len(n)} families in all.")
    names = judge.fronts(rs)[0]
    front = [r for r in valid if r["name"] in names]
    if front:
        out.append("The accuracy-cost front now (nothing tried is as accurate, within one standard error, and cheaper): "
                   + "; ".join(f"{r['mean']:.4f} at {r[judge.COST]:.0f} ({r['family']})" for r in sorted(front, key=lambda r: -r["mean"])[:8]) + ".")
    c, ex, crashed = collections.Counter(), {}, [r["cause"] for r in rs if r.get("cause")]
    for say, code in crashed:
        if say:
            c[say] += 1
            ex.setdefault(say, code)
    if c:
        out.append(f"{len(crashed)} programs stopped before they could be scored. The commonest causes:")
        out += [f"- {k} times: {say}" + (f" (for example: {ex[say]})" if ex[say] else "") for say, k in c.most_common(5)]
    out.append("The goal and the rules above are unchanged. This record is here so that you can avoid what failed and build on what worked.")
    return "\n".join(out)[:MAX_CHARS] + "\n"


def main(d, out):
    rs = load(d)
    for arm in arms.tasks():
        t = text(arm, rs[arm])
        if t:
            open(os.path.join(out, f"HISTORY-{arm}.md"), "w").write(t)
            print(f"HISTORY-{arm}.md: {len(t)} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
