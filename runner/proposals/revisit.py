"""Revisit saved proposals that failed, when a constraint that stopped them has changed (owner 2026-12-30: "previously
unsuccessful mechanisms shouldn't automatically be discarded, because their usefulness may change under different
constraints or environments"). No model call: the reply saved on the proposals branch is scored again, unchanged, by
today's pipeline (the score step of propose.yml). The original record is never touched: a revisit is written beside it, to
proposals/revisits/<name>/<key>/, and one line per revisit to proposals/revisits/index.jsonl.

Measured before it was built (2026-12-30, 95 failures drawn at random, rule fixed first; audit/notes/2026-12-30/revisit.md):
12 of 30 crashes that known_fix now repairs and 2 of 30 'not scored' runs became valid, 0 of 35 controls did; 19 of the 43
runs whose train.py segfaulted (exit 139) on the runner trained when run again. None of the revived proposals extended a
task's accuracy-cost front, so a revisit is reported apart from the proposer's own results and does not enter arms.py.

python3 -I revisit.py pick PROPOSALS_DIR N         -> JSON list of up to N candidates not yet revisited under their key
python3 -I revisit.py record PROPOSALS_DIR OUT RUN  -> OUT/<name>/ (a scored revisit) into PROPOSALS_DIR/revisits/
python3 -I revisit.py summary PROPOSALS_DIR         -> PROPOSALS_DIR/revisits/SUMMARY.md, counts per class
python3 -I revisit.py remaining PROPOSALS_DIR       -> how many candidates are still waiting (a number)

A class names the changed constraint and the failures it may undo. Its key changes when the constraint changes again (a new
known_fix version), so the same failure is revisited once per key, never twice under one."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import known_fix  # noqa: E402

LOG_BYTES = 200_000
SEGV = re.compile(r"^FAILED: \S+ on \S+: train\.py exited 139:", re.M)   # the runner's report of a segfault in training
KEEP = ("task", "reply.md", "fixes.json", "reproduce.0.txt", "reproduce.txt", "dev.txt", "result.json", "peritem.json")
MAX_BYTES = 2_000_000


def _read(path, limit=LOG_BYTES):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(limit)
    except OSError:
        return ""


def _repairable(d, r):
    """known_fix fits the crash saved with the original run, and no edit was applied then."""
    if os.path.exists(os.path.join(d, "fixes.json")) or r.get("fixes"):
        return False
    log = _read(os.path.join(d, "reproduce.0.txt")) or _read(os.path.join(d, "reproduce.txt"))
    if not known_fix.SHAPES.search(log):
        return False
    import extract
    src = extract.blocks(_read(os.path.join(d, "reply.md"), 10 ** 6)).get("python", "")
    return bool(known_fix.find(src, log))


def _segfault(d, r):
    """Training died on a segfault (exit 139) with no traceback: numpy code alone does not do that, the host may."""
    return bool(SEGV.search(_read(os.path.join(d, "reproduce.txt")) + "\n" + _read(os.path.join(d, "dev.txt"))))


# (class, key, test). The key is what a revisit is done once under.
CLASSES = (("repair", f"known_fix-{known_fix.RULE}-v{known_fix.VERSION}", _repairable),
           ("retry-segfault", "retry-1", _segfault))


def _result(d):
    try:
        r = json.load(open(os.path.join(d, "result.json")))
        return r if isinstance(r, dict) else None
    except (OSError, ValueError):
        return None


def done(root):
    """{(name, key)} already revisited."""
    out = set()
    for line in _read(os.path.join(root, "revisits", "index.jsonl"), 10 ** 8).splitlines():
        try:
            x = json.loads(line)
            out.add((x["name"], x["key"]))
        except (ValueError, KeyError, TypeError):
            continue
    return out


def _run_order(name):
    try:
        _, run, k = name.split("-")
        return int(run), int(k)
    except ValueError:
        return (0, 0)


def candidates(root):
    """Every saved failure a class fits and that has not been revisited under that class's key, oldest first."""
    seen, out = done(root), []
    for name in sorted((n for n in os.listdir(root) if n.startswith("prop-")), key=_run_order):
        d = os.path.join(root, name)
        r = _result(d)
        if r is None or r.get("valid") or not os.path.isfile(os.path.join(d, "reply.md")):
            continue
        task = _read(os.path.join(d, "task"), 100).strip() or r.get("task") or ""
        if not re.fullmatch(r"[a-z0-9_]+", task):
            continue
        for cls, key, test in CLASSES:
            if (name, key) not in seen and test(d, r):
                out.append({"name": name, "task": task, "class": cls, "key": key})
                break   # one class per failure per pass: the first that fits
    return out


def pick(root, n):
    return candidates(root)[:max(0, n)]


def record(root, scored, run):
    """Copy each scored revisit in `scored` (scored/<name>/ with revisit.json naming its class and key) to
    root/revisits/<name>/<key>/ and append its line to root/revisits/index.jsonl. Returns the lines written."""
    rv = os.path.join(root, "revisits")
    os.makedirs(rv, exist_ok=True)
    seen, lines = done(root), []
    for name in sorted(os.listdir(scored)) if os.path.isdir(scored) else []:
        src = os.path.join(scored, name)
        meta = os.path.join(src, "revisit.json")
        if not (name.startswith("prop-") and os.path.isfile(meta) and os.path.isdir(os.path.join(root, name))):
            continue
        m = json.load(open(meta))
        key = m.get("key", "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", key) or (name, key) in seen:
            continue
        dst = os.path.join(rv, name, key)
        os.makedirs(dst, exist_ok=True)
        for f in KEEP:
            p = os.path.join(src, f)
            if os.path.isfile(p) and os.path.getsize(p) <= MAX_BYTES:
                with open(p, "rb") as a, open(os.path.join(dst, f), "wb") as b:
                    b.write(a.read())
        r = _result(dst) or {"valid": False, "extract": "not scored", "not_scored_why": "no result.json"}
        line = {"name": name, "key": key, "class": m.get("class"), "task": m.get("task"), "run": run,
                "valid": bool(r.get("valid")), "beats_linear": bool(r.get("beats_linear")), "extract": r.get("extract"),
                "mean": r.get("mean"), "se": r.get("se"), "ir_per_item": r.get("ir_per_item"), "fixes": r.get("fixes", 0),
                "why": (r.get("failed_why") or r.get("not_scored_why") or "")[:200]}
        with open(os.path.join(rv, "index.jsonl"), "a") as f:
            f.write(json.dumps(line, separators=(",", ":")) + "\n")
        seen.add((name, key))
        lines.append(line)
    return lines


def front_hits(root, rows):
    """Names among the valid revisits that no measured family and no valid proposal covers (arms._covered: as accurate
    within the revisit's SE and no dearer, marginal Ir/item) - a revisit that extends its task's front today."""
    import arms, judge
    pop = [r for r in (_result(os.path.join(root, n)) for n in os.listdir(root) if n.startswith("prop-")) if r]
    refs = {t: arms.refs(t, results=sorted(pop, key=judge._proposal_sort_key)) for t in {x.get("task") for x in rows}}
    valid = [dict(r, _c=r["ir_per_item"]) for r in pop if r.get("valid") and r.get("ir_per_item") and "mean" in r and "se" in r]
    hits = set()
    for x in rows:
        if not (x.get("valid") and x.get("ir_per_item") and x.get("mean") is not None and x.get("se") is not None):
            continue
        p = dict(x, _c=x["ir_per_item"])
        if refs.get(x["task"]) and not any(arms._covered(p, b) for b in refs[x["task"]] + valid if b.get("name") != x["name"]):
            hits.add(x["name"])
    return hits


def summary(root):
    rows = []
    for line in _read(os.path.join(root, "revisits", "index.jsonl"), 10 ** 8).splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    hits = front_hits(root, rows) if rows else set()
    by = {}
    for x in rows:
        c = by.setdefault((x.get("class"), x.get("key")), {"revisited": 0, "valid": 0, "beats_linear": 0, "front": 0})
        c["revisited"] += 1
        c["valid"] += bool(x.get("valid"))
        c["beats_linear"] += bool(x.get("beats_linear"))
        c["front"] += x["name"] in hits
    left = len(candidates(root))
    out = ["# Revisits: saved failures scored again after a constraint changed (runner/proposals/revisit.py)", "",
           "Each row is a class of failure and the change that may undo it. The original record stays as it was; the revisit "
           "is in revisits/<name>/<key>/. 'On the front' = valid and not covered by any measured family or valid proposal "
           "today. Revisits do not enter arms.py's rewards.", "",
           "| class | key | revisited | now valid | beats linear | on the front |", "|---|---|---|---|---|---|"]
    for (cls, key), c in sorted(by.items(), key=lambda kv: str(kv[0])):
        out.append(f"| {cls} | {key} | {c['revisited']} | {c['valid']} | {c['beats_linear']} | {c['front']} |")
    out += ["", f"Waiting to be revisited: {left}.", ""]
    if hits:
        out += ["On the front today: " + ", ".join(sorted(hits)), ""]
    os.makedirs(os.path.join(root, "revisits"), exist_ok=True)
    with open(os.path.join(root, "revisits", "SUMMARY.md"), "w") as f:
        f.write("\n".join(out))
    return by, left


def main(a):
    if a[:1] == ["pick"] and len(a) == 3:
        print(json.dumps(pick(a[1], int(a[2])), separators=(",", ":")))
    elif a[:1] == ["record"] and len(a) == 4:
        for line in record(a[1], a[2], a[3]):
            print(json.dumps(line, separators=(",", ":")))
    elif a[:1] == ["summary"] and len(a) == 2:
        by, left = summary(a[1])
        print(f"{sum(c['revisited'] for c in by.values())} revisited; {left} waiting")
    elif a[:1] == ["remaining"] and len(a) == 2:
        print(len(candidates(a[1])))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
