"""Q54 for the rule family (PLAN.md, step 2): as accurate as the better of linear and mlp16, for fewer instructions?

python3 transfer/decide_cp.py RESULT_JSON... [--out DECISION_JSON]      the meter outputs of optdigits, text and adult

On a task a size of the family leads when its accuracy is not below the better baseline's by more than 2 SE (decide.py's SE) and its
instructions per item x 1.10 (decide.py's tolerance) are below those of every baseline that counts. A baseline counts unless it is more
than 2 SE behind both the better baseline and that size. cp512 decides, the other sizes are reported: supported if it leads on text and on adult, weakened if on neither, mixed if on one.
A problem listed by the meter, a missing task or a missing family: invalid.
Exit codes: 0 done, 1 invalid.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide  # noqa: E402

BASE, SIZES, DECIDES, NON_DIGIT = ("linear", "mlp16"), ("cp512", "cp128", "cp32"), "cp512", ("text", "adult")


def gap(s, f, g):
    """(accuracy of f minus that of g, its standard error)"""
    (a, _), v = next(iter(decide.orders({f: s[f], g: s[g]}).items()))
    return (v["acc_diff"] if a == f else -v["acc_diff"]), v["acc_se"]


def compare(res):
    """per size: accuracy against the better baseline of this task, instructions against the cheapest baseline that counts"""
    s = decide.task_summary(res)
    if any(f not in s for f in BASE):
        return {}
    best = max(BASE, key=lambda f: s[f]["acc"])
    behind = lambda f, g: f != g and gap(s, f, g)[0] < -2 * gap(s, f, g)[1]
    out = {}
    for f in SIZES:
        if f not in s:
            continue
        diff, se = gap(s, f, best)
        cheap = min((b for b in BASE if not (behind(b, best) and behind(b, f))), key=lambda b: s[b]["ir"])
        matched, cheaper = diff >= -2 * se, s[f]["ir"] * 1.10 < s[cheap]["ir"]
        out[f] = dict(against=best, accuracy=s[f]["acc"], baseline=s[best]["acc"], diff=diff, se=se, matched=bool(matched),
                      ir=s[f]["ir"], cost_against=cheap, baseline_ir=s[cheap]["ir"], leads=bool(matched and cheaper))
    return out


def verdict(tables, problems):
    if problems or any(DECIDES not in tables.get(t, {}) for t in ("optdigits",) + NON_DIGIT):
        return "invalid"
    n = sum(tables[t][DECIDES]["leads"] for t in NON_DIGIT)
    return ("weakened", "mixed", "supported")[n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = [json.load(open(p)) for p in a.results]
    problems = [f"{r['task']}: {p}" for r in res for p in r["problems"]]
    tables = {r["task"]: compare(r) for r in res}
    v = verdict(tables, problems)
    if a.out:
        json.dump(dict(verdict=v, decides=DECIDES, problems=problems, tasks=tables), open(a.out, "w"), indent=1, sort_keys=True)
    for t in sorted(tables):
        for f, x in tables[t].items():
            print(f"{t:9s} {f:5s} acc {x['accuracy']:.4f} against {x['against']} {x['baseline']:.4f}: {100 * x['diff']:+.2f} points (SE {100 * x['se']:.2f}), "
                  f"{'matched' if x['matched'] else 'not matched'}; Ir/item {x['ir']:.0f} against {x['cost_against']} {x['baseline_ir']:.0f}: {'LEADS' if x['leads'] else 'no lead'}")
    print(f"VERDICT for Q54, rule family ({DECIDES}): {v}" + "".join(f"\n  problem: {p}" for p in problems))
    sys.exit(1 if v == "invalid" else 0)


if __name__ == "__main__":
    main()
