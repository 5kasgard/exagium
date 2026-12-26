"""Proposer stall (queue K260, K265): why did proposals stop reaching the front: chance, fewer valid programs, repeats, or a harder front?"""
import json, math, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("The rolling verdict stopped the proposer on 2026-12-16 because none of its last 1,000 proposals reached the front. Four "
        "explanations, tested on every proposal the model answered, in run order, the last 1,000 against all earlier ones. A hit "
        "is what runner/proposals/judge.py counts: on its task's accuracy-cost front, or better than the task's best known "
        "method. chance: the hits of the last 1,000 are consistent with the earlier rate (one-sided exact binomial p >= 0.05). "
        "validity: the valid share is at most 0.75 x the earlier one. exhaustion: the share of programs identical to an earlier "
        "one for the same task is at least 1.5 x the earlier one, and validity does not hold. harder_front: hits fell beyond "
        "chance, but the share that beats label-linear, the original fixed bar, did not. Rule: invalid under 3,000 proposals; "
        "holds if exactly one explanation holds (why names it); fails otherwise. Calls the provider never answered are left out, "
        "because nothing was proposed in them; what the same rule says with them counted is reported beside it.")
LAST, NEED, PER = 1000, 3000, 300
NO_REPLY = re.compile(r"\(no reply: status (?!200\b)\w+")   # propose.py's own line; status 200 is an answer without a program


def blocks(results, size=500):
    """Cut the list into consecutive blocks of `size` and return, per block, {n, valid, hits}.
    valid and hits are counts of records in the block with valid=True and hit=True respectively."""
    out = []
    for i in range(0, len(results), size):
        block = results[i:i + size]
        n = len(block)
        valid = sum(1 for r in block if r.get("valid"))
        hits = sum(1 for r in block if r.get("hit"))
        out.append({"n": n, "valid": valid, "hits": hits})
    return out


def git(*a, data=None):
    return subprocess.run(["git", "-C", ROOT, *a], input=data, capture_output=True, check=True).stdout


def read(paths, ref):
    """{path: bytes} for the files of a commit that exist, in one git process."""
    out, buf, at = {}, git("cat-file", "--batch", data="".join(f"{ref}:{p}\n" for p in paths).encode()), 0
    for p in paths:
        end = buf.index(b"\n", at)
        head, at = buf[at:end], end + 1
        if not head.endswith(b" missing"):
            size = int(head.rsplit(b" ", 1)[1])
            out[p], at = buf[at:at + size], at + size + 1
    return out


def records(ref="origin/proposals"):
    """(answered, all, by_task) in run order: {valid, hit, repeat, bar} per proposal whose scoring did not fail; by_task: of the
    answered ones, how many were new front entries in the verified current cohort (arms.py), per PER verified attempts.
    Unscoped historical rows are retained in the other historical diagnostics, not invented as misses here."""
    sys.path.insert(0, os.path.join(ROOT, "runner", "proposals"))
    import arms, extract, judge
    names = [p for p in git("ls-tree", "--name-only", ref, "proposals/").decode().split() if re.fullmatch(r"proposals/prop-\d+-\d+", p)]
    files = read([f"{p}/{f}" for p in names for f in ("result.json", "reply.md")], ref)
    rs = []
    for p in names:
        r = json.loads(files.get(f"{p}/result.json") or b"{}")
        reply = files.get(f"{p}/reply.md", b"").decode("utf-8", "replace")
        if r.get("name") and (NO_REPLY.match(reply) or r.get("extract") != "not scored"):
            b = extract.blocks(reply)
            rs.append(dict(r, answered=not NO_REPLY.match(reply), program=(r.get("task"), b.get("python", "").strip(), b.get("c", "").strip())))
    rs.sort(key=judge._proposal_sort_key)
    front, seen, rows = judge.fronts(rs)[0], set(), []
    for r in rs:
        code = r["program"] if any(r["program"][1:]) else None
        rows.append({"answered": r["answered"], "valid": bool(r.get("valid")), "hit": r["name"] in front or bool(r.get("beats_bar")),
                     "repeat": code in seen, "bar": bool(r.get("beats_linear"))})
        if code:
            seen.add(code)
    new = arms.histories([r for r in rs if r["answered"]], sorted({r.get("task") for r in rs} - {None, ""}))[0]
    return [r for r in rows if r["answered"]], rows, {t: [sum(h[i:i + PER]) for i in range(0, len(h), PER)] for t, h in new.items()}


def tally(rows):
    return dict({k: sum(bool(r.get(k)) for r in rows) for k in ("valid", "hit", "repeat", "bar")}, n=len(rows))


def run(rows=None):
    answered, everything, by_task = (rows, rows, {}) if rows is not None else records()
    cut = lambda x: {"before": tally(x[:-LAST]), "last": tally(x[-LAST:])}
    return dict(cut(answered), blocks=blocks(answered), unanswered=len(everything) - len(answered), counted_as_recorded=cut(everything),
                new_front_entries=by_task)


def at_most(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), exact terms."""
    return min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1)))


def explain(before, last):
    """({explanation: bool}, the numbers in words)"""
    s = lambda t, k: t[k] / t["n"]
    a, b = (lambda k: last[k] * before["n"]), (lambda k: before[k] * last["n"])   # shares compared as whole numbers, exactly
    p = at_most(last["hit"], last["n"], s(before, "hit"))
    out = {"chance": p >= 0.05, "validity": 4 * a("valid") <= 3 * b("valid")}
    out["exhaustion"] = not out["validity"] and last["repeat"] > 0 and 2 * a("repeat") >= 3 * b("repeat")
    out["harder_front"] = not out["chance"] and a("bar") >= b("bar")
    return out, (f"last {last['n']:,} against {before['n']:,} before: hits {last['hit']} against {before['hit']} (p {p:.3f}); " +
                 "; ".join(f"{name} {s(last, k):.1%} against {s(before, k):.1%}" for name, k in (("valid", "valid"), ("repeats", "repeat"), ("beat label-linear", "bar"))))


def rule(r):
    n = r["before"]["n"] + r["last"]["n"]
    if n < NEED:
        return {"verdict": "invalid", "why": f"{n} answered proposals, fewer than {NEED:,}"}
    got, words = explain(r["before"], r["last"])
    names = [k for k, v in got.items() if v]
    raw = [k for k, v in explain(r["counted_as_recorded"]["before"], r["counted_as_recorded"]["last"])[0].items() if v]
    return {"verdict": "holds" if len(names) == 1 else "fails",
            "why": f"{' and '.join(names) or 'none of the four'}: {words}. With {r['unanswered']:,} unanswered calls counted as proposals: "
                   f"{' and '.join(raw) or 'none'}. Verified current-cohort front entries, per {PER} verified attempts (legacy unverified omitted): "
                   + "; ".join(f"{t} {'/'.join(map(str, h)) or 'no verified attempts'}" for t, h in sorted(r["new_front_entries"].items()))}
