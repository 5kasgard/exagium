"""Does showing the proposer what its earlier proposals found make its next ones better? (2026-12-22)"""
import json, math, os, re, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("A coin per proposal (runner/proposals/propose.py --history) shows the task's record to half of the proposals (arm "
        "history) and withholds it from the other half (arm control). Measured on the proposals branch, per answered proposal: "
        "the normalised gain, 0 if the program did not run or did not beat the floor, else its accuracy above the floor over "
        "BEST above the floor (BEST: each task's best accuracy on 2026-12-21, before the first toss). The difference history - "
        "control is taken per task and weighted by the task's share of all answered proposals. Only the first 800 answered "
        "proposals of each arm count, in the order of their runs, so a later look sees the same numbers. Rule: invalid under "
        "800 in either arm; holds if the difference is at least 2 standard errors above 0; fails otherwise.")
BEST = {"adult": 0.8680, "text": 0.4998, "optdigits": 0.9906, "anomaly": 0.9770}   # proposals branch f45668ee
# per arm: the difference then has a standard error of 0.018 (SD within a task 0.357 over the 5,655 answered so far), so a true
# gain of 0.05 (on a mean of 0.43) is found 4 times in 5. About 10 days at the 158 answered a day of 2026-12-05..18
NEED = 800


def git(*a, data=None):
    return subprocess.run(["git", "-C", ROOT, *a], input=data, capture_output=True, check=True).stdout


def records(ref="origin/proposals"):
    """Every result.json on the branch that names an arm of this test."""
    names = [n for n in git("ls-tree", "-r", "--name-only", ref, "proposals/").decode().split() if n.endswith("/result.json")]
    raw, out, i = git("cat-file", "--batch", data="".join(f"{ref}:{n}\n" for n in names).encode()), [], 0
    while i < len(raw):
        nl = raw.index(b"\n", i)
        size = int(raw[i:nl].split()[2])
        body, i = raw[nl + 1:nl + 1 + size], nl + 2 + size
        if re.search(rb'"arm":\s*"(history|control)"', body):
            out.append(json.loads(body))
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
    out, taken = {}, {"history": 0, "control": 0}
    for r in sorted(rs, key=lambda r: [int(x) for x in re.findall(r"\d+", r.get("name", ""))]):   # prop-<run>-<k>
        if r.get("extract") == "not scored" or r.get("task") not in BEST or taken[r["arm"]] >= NEED:
            continue
        taken[r["arm"]] += 1
        a = out.setdefault(r["task"], {}).setdefault(r["arm"], {"n": 0, "sum": 0.0, "sq": 0.0, "valid": 0, "crashed": 0, "new_best": 0})
        g = gain(r)
        a["n"] += 1; a["sum"] += g; a["sq"] += g * g
        a["valid"] += bool(r.get("valid"))
        a["crashed"] += bool(r.get("extracted")) and not r.get("valid") and r.get("mean") is None
        a["new_best"] += bool(r.get("valid")) and r["mean"] > BEST[r["task"]]
    return {"tasks": out}


def rule(r):
    t = r.get("tasks") or {}
    n = {arm: sum(x.get(arm, {}).get("n", 0) for x in t.values()) for arm in ("history", "control")}
    if r.get("error") or min(n.values()) < NEED:
        return {"verdict": "invalid", "why": r.get("error") or f"{n['history']} history and {n['control']} control proposals answered (each needs {NEED})"}
    both = {k: x for k, x in t.items() if min(x.get(a, {}).get("n", 0) for a in ("history", "control")) >= 2}
    total, d, var = sum(a["n"] for x in both.values() for a in x.values()), 0.0, 0.0
    for x in both.values():
        w = sum(a["n"] for a in x.values()) / total
        m = {a: x[a]["sum"] / x[a]["n"] for a in ("history", "control")}
        d += w * (m["history"] - m["control"])
        var += w * w * sum((x[a]["sq"] / x[a]["n"] - m[a] ** 2) / (x[a]["n"] - 1) for a in m)
    se = math.sqrt(var)
    share = {a: sum(x[a]["valid"] for x in both.values()) / sum(x[a]["n"] for x in both.values()) for a in ("history", "control")}
    best = {a: sum(x[a]["new_best"] for x in both.values()) for a in share}
    why = (f"gain {d:+.3f} (SE {se:.3f}) over {n['history']} and {n['control']} answered; valid {share['history']:.2f} against {share['control']:.2f}; "
           f"new best {best['history']} against {best['control']}")
    return {"verdict": "holds" if d > 0 and d >= 2 * se else "fails", "why": why}
