"""P5d decision by PLAN-P5d.md's fixed rules (written before the test result was read).
python3 -I decide_p5d.py TEST.json > DECISION.md      (TEST.json: gate.yml's out/test-text.json)"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from judge import paired  # noqa: E402

FAMILIES = ("label-gbdt", "label-mlp16", "label-linear")
P, REF = "label-ngram", "label-kn"


def main(path):
    r = json.load(open(path))
    if r.get("split") != "test" or r.get("task") != "text":
        raise SystemExit("not a text test result")
    c = r["candidates"]
    out = [f"# P5d decision (plan: runner/proposals/confirm/PLAN-P5d.md; ledger plan entry {r.get('plan')})", "",
           f"text / test, {r['n']} items, {r['rounds']} rounds, host {r.get('host')}, jail {r.get('jail')}", "",
           "| candidate | accuracy | SE | Ir/item |", "|---|---|---|---|"]
    for k in sorted(c, key=lambda k: -c[k]["mean"]):
        out.append(f"| {k} | {c[k]['mean']:.4f} | {c[k]['se']:.4f} | {c[k]['ir_per_item']:.0f} |")
    out += ["", "## Rule 1: label-ngram above every family by more than 2 paired SE", ""]
    held = True
    for f in FAMILIES:
        m, se = paired(c[P]["items"], c[f]["items"])
        ok = m > 2 * se
        held &= ok
        out.append(f"- vs {f}: {m:+.4f} ± {se:.4f} ({m / se:.1f} SE) -> {'yes' if ok else 'no'}")
    out += ["", f"**Rule 1 {'holds' if held else 'fails'}.**", "", "## Rule 2: label-ngram against label-kn", ""]
    m, se = paired(c[P]["items"], c[REF]["items"])
    verdict = "the reference is better" if m < -2 * se else ("beats the reference" if m > 2 * se else "matches the reference")
    out += [f"- d(ngram, kn) = {m:+.4f} ± {se:.4f} ({m / se:.1f} SE)", "", f"**Rule 2: {verdict}.**", "",
            "## Rule 3: accuracy-cost front, label-ngram against label-kn", ""]
    m2, se2 = paired(c[REF]["items"], c[P]["items"])
    kn_ok = m2 >= -se2 and c[REF]["ir_per_item"] < c[P]["ir_per_item"]
    out += [f"- label-kn at least as accurate within 1 SE: {m2 >= -se2}; cheaper in Ir/item: "
            f"{c[REF]['ir_per_item'] < c[P]['ir_per_item']} ({c[REF]['ir_per_item']:.0f} vs {c[P]['ir_per_item']:.0f}, "
            f"{c[REF]['ir_per_item'] / c[P]['ir_per_item']:.2f}x)",
            f"- **label-ngram {'does not advance' if kn_ok else 'advances'} over label-kn on the front.**",
            f"- the other way: label-kn advances over label-ngram unless ngram is at least as accurate within 1 SE and "
            f"cheaper: {'no' if (m >= -se and c[P]['ir_per_item'] < c[REF]['ir_per_item']) else 'yes'}."]
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
