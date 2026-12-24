"""Q54 for the rule family (PLAN.md, step 2): as accurate as the better of linear and mlp16, for fewer instructions?

python3 transfer/decide_cp.py RESULT_JSON... [--out DECISION_JSON]      the meter outputs of optdigits, text and adult

On a task a size of the family leads when its accuracy is not below that baseline's by more than 2 SE (decide.py's SE) and its
instructions per item x 1.10 are below that baseline's (decide.py's tolerance). cp512 decides, the other sizes are reported:
  supported on text and on adult; weakened on neither; mixed on one of them. A listed problem or a missing task: invalid.
Exit codes: 0 done, 1 invalid.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide  # noqa: E402

BASE, SIZES, DECIDES, NON_DIGIT = ("linear", "mlp16"), ("cp512", "cp128", "cp32"), "cp512", ("text", "adult")


def compare(res):
    """per size: accuracy and instructions against the better baseline of this task"""
    s = decide.task_summary(res)
    base = max(BASE, key=lambda f: s[f]["acc"])
    out = {}
    for f in SIZES:
        if f not in s:
            continue
        o = decide.orders({base: s[base], f: s[f]})
        (a, _), v = next(iter(o.items()))
        diff = v["acc_diff"] if a == f else -v["acc_diff"]
        matched, cheaper = diff >= -2 * v["acc_se"], s[f]["ir"] * 1.10 < s[base]["ir"]
        out[f] = dict(against=base, accuracy=s[f]["acc"], baseline=s[base]["acc"], diff=diff, se=v["acc_se"], matched=bool(matched),
                      ir=s[f]["ir"], baseline_ir=s[base]["ir"], leads=bool(matched and cheaper))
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
                  f"{'matched' if x['matched'] else 'not matched'}; Ir/item {x['ir']:.0f} against {x['baseline_ir']:.0f}: {'LEADS' if x['leads'] else 'no lead'}")
    print(f"VERDICT for Q54, rule family ({DECIDES}): {v}" + "".join(f"\n  problem: {p}" for p in problems))
    sys.exit(1 if v == "invalid" else 0)


if __name__ == "__main__":
    main()
