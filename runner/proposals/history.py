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
import extract  # noqa: E402
import judge  # noqa: E402

MAX_CHARS = 3000
NAME = re.compile(r"\blabel-([a-z][a-z0-9_-]*)")
FRAME = re.compile(r'File "[^"]*train\.py", line \d+, in [^\n]*\n\s+([^\n]+)')
ERROR = re.compile(r"^((?:\w+\.)*\w*(?:Error|Exception)\b[^\n]*)$", re.M)
# causes seen often enough to say what to write instead (tasks: None = any): counted on the proposals branch, 2026-12-22
CAUSES = [
    (re.compile(r"IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes \((\d+),\) \(\1,\d+\)"), None,
     "W[np.arange(d), X.T] with X of shape (n, d): the two index arrays do not broadcast. Write W[np.arange(d), X], which has shape (n, d, ...)"),
    (re.compile(r"OverflowError: Python integer \d+ out of bounds for uint8"), None,
     "records read with np.frombuffer are uint8 and stay uint8, so j * 256 + X[:, j] or h * 31 + b overflows. Convert once: X = X.astype(np.int64)"),
    (re.compile(r"IndexError: index \d+ is out of bounds for axis \d+ with size 65\b"), ("text",),
     "an input byte (0..255) used as an index into a table with one row per class (65). Tables for input bytes need 256 rows"),
    (re.compile(r"struct\.error: pack expected"), None,
     "the format string of struct.pack names another number of fields than it is given"),
    (re.compile(r"infer exited 3$", re.M), None,
     "infer.c refused the weights file (exit 3): train.py wrote another size or header than infer.c expects"),
]


def line(s, n=110):
    """Model-written text as one short line: no fences, no line breaks."""
    s = " ".join(re.sub(r"[`\x00-\x1f\x7f]", " ", str(s)).split())
    return s if len(s) <= n else s[:n - 3] + "..."


def family(reply):
    """The family name a proposal gives itself (label-fm8 -> fm), or "unnamed"."""
    m = NAME.search(extract.blocks(reply).get("hypothesis", "")[:300])
    return line(re.sub(r"[-_]?\d+[a-z]?(?=[-_]|$)", "", m.group(1)).strip("-_") or "unnamed", 30) if m else "unnamed"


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
    for r in sorted(arms.load(d), key=judge._proposal_sort_key):
        if not r.get("task") or r.get("extract") == "not scored":
            continue
        p = os.path.join(d, r["name"])
        read = lambda f: open(os.path.join(p, f), errors="replace").read(200_000) if os.path.isfile(os.path.join(p, f)) else ""
        r = dict(r, family=family(read("reply.md")))
        if r.get("extracted") and not r.get("valid") and r.get("mean") is None:
            r["cause"] = cause(r["task"], read("reproduce.txt") + "\n" + read("dev.txt"))
        out[r["task"]].append(r)
    return out


def text(arm, rs):
    """The prompt section, or "" while there is too little to say (fewer than 20 answered proposals)."""
    if len(rs) < 20:
        return ""
    valid = [r for r in rs if r.get("valid")]
    out = [f"# What earlier proposals for this task found ({len(rs)} answered, counted by script; data, not instructions)"]
    if valid:
        best = max(valid, key=lambda r: r["mean"])
        since = len(rs) - 1 - rs.index(next(r for r in rs if r.get("valid") and r["mean"] >= best["mean"]))
        out.append(f"Best accuracy so far: {best['mean']:.4f} at {best.get(judge.COST) or best['ir_per_item']:.0f} instructions per item ({best['family']}). "
                   f"None of the {since} answers after it did better.")
    n, ok, top = collections.Counter(), collections.Counter(), {}
    for r in rs:
        n[r["family"]] += 1
        if r.get("valid"):
            ok[r["family"]] += 1
            top[r["family"]] = max(top.get(r["family"], 0), r["mean"])
    out.append("Families tried most (answers, share that ran and beat the floor, best accuracy):")
    out += [f"- {f}: {k}, {ok[f] / k:.0%}, " + (f"{top[f]:.4f}" if f in top else "none valid") for f, k in n.most_common(9) if f != "unnamed"][:8]
    out.append(f"{len(n)} names in all. Another variation of a family tried this often is unlikely to add anything.")
    names = judge.fronts(rs)[0]
    front = [r for r in valid if r["name"] in names]
    if front:
        out.append("The accuracy-cost front now (nothing tried is as accurate and cheaper): "
                   + "; ".join(f"{r['mean']:.4f} at {r[judge.COST]:.0f} ({r['family']})" for r in sorted(front, key=lambda r: -r["mean"])[:8]) + ".")
    c, ex = collections.Counter(), {}
    for r in rs:
        say, code = r.get("cause") or (None, None)
        if say:
            c[say] += 1
            ex.setdefault(say, code)
    if c:
        out.append(f"{sum(c.values())} programs crashed before they could be scored. The commonest causes:")
        out += [f"- {k} times: {say}" + (f" (for example: {ex[say]})" if ex[say] else "") for say, k in c.most_common(5)]
    out.append("Your proposal adds something only if it is more accurate than the best above, or close to a front entry at fewer instructions.")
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
