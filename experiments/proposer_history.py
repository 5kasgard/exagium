"""Does showing the proposer what its earlier proposals found make its next ones better? (2026-12-22)"""
import json, math, os, re, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("A coin per proposal (runner/proposals/propose.py --history) shows the task's record to half of the proposals (arm "
        "history) and withholds it from the other half (arm control). Cohort: the first 800 proposals assigned to each arm, in "
        "the order their results reached the proposals branch (then by run), each with its result as first recorded on the proposals branch (a later rescore never "
        "changes it). Measure: the normalised gain per assigned proposal, 0 if the program did not run, did not beat the "
        "floor or was not scored (no reply, an outage, a lost score), else its accuracy above the floor over BEST above the "
        "floor (BEST: each task's best accuracy on 2026-12-21, before the first toss). The difference history - control is "
        "taken per task and weighted by the task's share of the cohort. A task counts only with at least 30 proposals in "
        "each arm. Rule: invalid under 800 assigned in either arm, under 600 scored in either arm, or if the counted tasks "
        "hold under 90% of the cohort; holds if the difference is at least 2 standard errors above 0; fails otherwise. "
        "Reported beside it, never deciding: the gain among scored proposals only, the not-scored and repaired counts per arm.")
BEST = {"adult": 0.8680, "text": 0.4998, "optdigits": 0.9906, "anomaly": 0.9770}   # proposals branch f45668ee
# per arm: the difference then has a standard error of 0.018 (SD within a task 0.357 over the 5,655 answered so far), so a true
# gain of 0.05 (on a mean of 0.43) is found 4 times in 5. About 10 days at the 158 answered a day of 2026-12-05..18
NEED = 800
SCORED = 600      # amendment 2026-12-23 (GPT review), before the first toss: a cohort mostly lost to outages decides nothing
PER_TASK = 30     # a task is compared only with this many proposals in each arm
SUPPORT = 0.9     # and the compared tasks must hold this share of the cohort, or the result is invalid


def git(*a, data=None):
    return subprocess.run(["git", "-C", ROOT, *a], input=data, capture_output=True, check=True).stdout


def records(ref="origin/proposals"):
    """Every result.json on the branch that names an arm of this test, as it was first committed: the record job adds it
    once, and a rescore that rewrites it later cannot change a cohort already counted (GPT review of #699, 2026-12-23).
    Fails closed (RuntimeError) where "first committed" cannot be known: a shallow clone, whose oldest commit seems to add
    every file, or a result.json whose adding commit the log does not show (a merge) or whose content is missing."""
    if git("rev-parse", "--is-shallow-repository").decode().strip() == "true":
        raise RuntimeError("shallow clone: the first version of each result is not known (fetch the full proposals history)")
    log, first, commit, order, seq = git("log", "--reverse", "--no-renames", "--diff-filter=A", "--format=@%H", "--name-only", ref, "--", "proposals/").decode(), {}, None, {}, -1
    for line in log.splitlines():
        if line.startswith("@"):
            commit, seq = line[1:], seq + 1
        elif line.endswith("/result.json") and line not in first:
            first[line], order[line] = commit, seq
    now = [n for n in git("ls-tree", "-r", "--name-only", ref, "proposals/").decode().split() if n.endswith("/result.json")]
    lost = [n for n in now if n not in first]
    if lost:
        raise RuntimeError(f"{len(lost)} results with no commit that adds them, e.g. {lost[0]}")
    names = sorted(first)
    at = iter(order[n] for n in names)
    raw, out, i = git("cat-file", "--batch", data="".join(f"{first[n]}:{n}\n" for n in names).encode()), [], 0
    while i < len(raw):
        nl = raw.index(b"\n", i)
        head = raw[i:nl].split()
        if head[-1] == b"missing":
            raise RuntimeError(f"missing object: {head[0].decode(errors='replace')}")
        size = int(head[2])
        body, i, k = raw[nl + 1:nl + 1 + size], nl + 2 + size, next(at)
        if re.search(rb'"arm":\s*"(history|control)"', body):
            out.append(dict(json.loads(body), _recorded=k))   # the order it reached the branch: a late result joins at the end
    return out


def gain(r):
    if not r.get("valid"):
        return 0.0
    return r["over_floor"] / (BEST[r["task"]] - (r["mean"] - r["over_floor"]))


def run(rs=None):
    try:
        rs = records() if rs is None else rs
    except subprocess.CalledProcessError as e:
        return {"error": f"proposals branch not readable: {e.stderr.decode(errors='replace')[-200:]}"}
    except RuntimeError as e:
        return {"error": f"proposals branch not usable for a fixed cohort: {e}"}
    out, taken = {}, {"history": 0, "control": 0}
    # in the order the results reached the branch, then by run and proposal number (prop-<run>-<k>): a result recorded late
    # (a record push redone later) joins the cohort at the end and cannot displace one already counted
    for r in sorted(rs, key=lambda r: [r.get("_recorded", 0)] + [int(x) for x in re.findall(r"\d+", r.get("name", ""))]):
        if r.get("arm") not in taken or taken[r["arm"]] >= NEED:
            continue
        taken[r["arm"]] += 1   # assigned: counted whether or not it was answered or scored
        a = out.setdefault(r.get("task") or "?", {}).setdefault(r["arm"], {"gains": [], "scored": 0, "valid": 0, "crashed": 0, "new_best": 0, "repaired": 0})
        scored = r.get("extract") != "not scored" and r.get("task") in BEST
        g = gain(r) if scored else 0.0
        a["gains"].append(g)
        a["scored"] += scored
        a["valid"] += bool(r.get("valid"))
        a["crashed"] += bool(r.get("extracted")) and not r.get("valid") and r.get("mean") is None
        a["new_best"] += bool(r.get("valid")) and r.get("task") in BEST and r["mean"] > BEST[r["task"]]
        a["repaired"] += bool(r.get("fixes"))
    return {"tasks": out}


def _var(xs):
    """Sample variance in two passes, never negative (a sum of squares minus a square can be, by rounding)."""
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def rule(r):
    if r.get("error"):
        return {"verdict": "invalid", "why": r["error"]}
    t, arms = r.get("tasks") or {}, ("history", "control")
    n = {a: sum(len(x.get(a, {}).get("gains", [])) for x in t.values()) for a in arms}
    sc = {a: sum(x.get(a, {}).get("scored", 0) for x in t.values()) for a in arms}
    if min(n.values()) < NEED:
        return {"verdict": "invalid", "why": f"{n['history']} history and {n['control']} control proposals assigned (each needs {NEED})"}
    if min(sc.values()) < SCORED:
        return {"verdict": "invalid", "why": f"only {sc['history']} history and {sc['control']} control proposals scored of {NEED} each (needs {SCORED})"}
    both = {k: x for k, x in t.items() if min(len(x.get(a, {}).get("gains", [])) for a in arms) >= PER_TASK}
    total = sum(n.values())
    inside = sum(len(x[a]["gains"]) for x in both.values() for a in arms)
    support = f"tasks compared {sorted(both)}, {inside} of {total} proposals; left out {sorted(set(t) - set(both))}"
    if inside < SUPPORT * total:
        return {"verdict": "invalid", "why": f"too little common support: {support} (needs {SUPPORT:.0%})"}
    d, var, dc = 0.0, 0.0, 0.0
    for x in both.values():
        w = sum(len(x[a]["gains"]) for a in arms) / inside
        m = {a: sum(x[a]["gains"]) / len(x[a]["gains"]) for a in arms}
        d += w * (m["history"] - m["control"])
        var += w * w * sum(_var(x[a]["gains"]) / len(x[a]["gains"]) for a in arms)
        ms = {a: sum(x[a]["gains"]) / x[a]["scored"] if x[a]["scored"] else 0.0 for a in arms}
        dc += w * (ms["history"] - ms["control"])
    se = math.sqrt(var)
    tot = {k: {a: sum(x[a][k] for x in both.values()) for a in arms} for k in ("valid", "new_best", "repaired", "scored")}
    share = {a: tot["valid"][a] / sum(len(x[a]["gains"]) for x in both.values()) for a in arms}
    why = (f"gain per assigned proposal {d:+.3f} (SE {se:.3f}); {support}; scored {sc['history']} and {sc['control']} of {NEED}; "
           f"gain among scored only {dc:+.3f} (not deciding); valid {share['history']:.2f} against {share['control']:.2f}; "
           f"new best {tot['new_best']['history']} against {tot['new_best']['control']}; "
           f"repaired by rule {tot['repaired']['history']} against {tot['repaired']['control']}")
    return {"verdict": "holds" if d > 0 and d >= 2 * se else "fails", "why": why}
