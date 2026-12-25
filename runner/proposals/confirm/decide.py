"""P5b/P5c/P5f decision by the plan's fixed rules.
python3 -I decide.py CONFIRM.json LEADERBOARD.md [TASK PROP ...] > DECISION.md
With no TASK it decides P5b (optdigits, the five in PLAN.md); P5c passes its task and candidates (PLAN-P5c.md), as does P5f (anomaly)."""
import json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from judge import paired  # noqa: E402

PROPS = ["prop-44492370928-2", "prop-44587812936-1", "prop-44610648477-1", "prop-44549931886-1", "prop-44601956368-1"]
BASE = ["label-gbdt", "label-mlp16", "label-linear"]
MORE = {"anomaly": ["label-mlp2l"]}   # P5f: that task's most accurate family is a baseline too (PLAN-P5f.md)
# the baselines' dev accuracy, the control for rule 3: runner/results/2026-11-19-p3-step1/DECISION.md (run 44486290814)
DEV_BASES = {"optdigits": {"label-gbdt": 0.9791, "label-mlp16": 0.9770, "label-linear": 0.9613},
             "text": {"label-gbdt": 0.3923, "label-mlp16": 0.3260, "label-linear": 0.3375},
             "adult": {"label-gbdt": 0.8664, "label-mlp16": 0.8591, "label-linear": 0.8524},
             # `refs` of each of P5f's five candidates (proposals branch). Not those of the task's first proposals (0.9240, 0.9290,
             # 0.9240, 0.9405), which this held until 2026-12-24: they are from the data before PR #631 changed it (2026-12-18)
             "anomaly": {"label-gbdt": 0.9315, "label-mlp16": 0.9345, "label-linear": 0.9290, "label-mlp2l": 0.9500}}


def dev_scores(board, props=None):
    props = props or PROPS
    out = {}
    for line in open(board):
        c = [x.strip() for x in line.split("|")]
        if len(c) > 7 and c[1].startswith("prop-"):
            try:
                out[c[1]] = float(c[6].split("±")[0])
            except ValueError:   # unscored rows are normal on the board; one of the five decided here is an error (GLM F063)
                if c[1] in props:
                    raise SystemExit(f"{c[1]}: unreadable dev score on the board: {c[6]!r}")
    return out


def same_data(board, props, task):
    """Stop unless the candidates' dev scores are from the data that the baselines' dev scores above are from. The board gives a
    candidate's accuracy and its difference from label-linear on the same items, so the two give label-linear's accuracy there.
    Without it rule 3 can set a drop between two different tasks: P5f's plan did, and two reviews read past it (2026-12-24)."""
    want, seen = DEV_BASES[task]["label-linear"], {}
    for line in open(board):
        c = [x.strip() for x in line.split("|")]
        if len(c) > 7 and c[1] in props:
            try:
                seen[c[1]] = float(c[6].split("±")[0]) - float(c[7].split("±")[0])
            except ValueError:
                pass
    bad = [f"{p}: " + (f"label-linear had {seen[p]:.4f} beside it" if p in seen else "no difference from label-linear on the board")
           for p in props if abs(seen.get(p, 9) - want) > 0.00015]   # both numbers are rounded to four places
    if bad:
        raise SystemExit(f"{task}: the baselines' dev scores (label-linear {want:.4f}) are not from the candidates' data: " + "; ".join(bad))


def main(conf_path, board, task="optdigits", props=None):
    PROPS, BASE = props or globals()["PROPS"], globals()["BASE"] + MORE.get(task, [])
    r = json.load(open(conf_path))["candidates"]
    dev = dev_scores(board, PROPS)
    same_data(board, PROPS, task)
    DEV_BASE = DEV_BASES[task]
    L = [f"# {'P5b' if props is None else 'P5f' if task == 'anomaly' else 'P5c'} decision, {task} (rules fixed before the run)", "",
         "| candidate | confirmation acc | SE | Ir/item | ns/item | " + " | ".join("vs " + b[len("label-"):] for b in BASE) + " | rule 1 | rule 2 |",
         "|---" * (7 + len(BASE)) + "|"]
    held, front, above = 0, 0, []
    for p in PROPS + BASE:
        c = r.get(p)
        if not c or "items" not in c:
            L.append(f"| {p} | missing |" + " |" * (5 + len(BASE))); continue
        diffs = {b: paired(c["items"], r[b]["items"]) for b in BASE if b != p and b in r}
        cells = [f"{m:+.4f} ± {s:.4f}" for m, s in (diffs.get(b, (0, 0)) for b in BASE)]
        r1 = r2 = ""
        if p in PROPS and any(b not in diffs for b in BASE):   # GLM F061: all() over a partial set held vacuously
            r1 = r2 = "undecidable (a baseline is missing)"
        elif p in PROPS:
            ok1 = all(m > 2 * s for m, s in diffs.values())
            # diffs[b] = (proposal - baseline, SE). PLAN.md rule 2 as registered: dominated if a baseline is at least as
            # accurate within 1 paired SE and cheaper in Ir/item. (A second clause, "more accurate and no dearer", was not
            # registered and is gone, GLM F062; on the recorded run it changed no outcome.)
            dominated = any(diffs[b][0] <= diffs[b][1] and r[b]["ir_per_item"] < c["ir_per_item"] for b in BASE)
            ok2 = not dominated
            held += ok1; front += ok2; above += [(c["ir_per_item"], p)] * ok1
            r1, r2 = ("holds" if ok1 else "no"), ("advance" if ok2 else "dominated")
        L.append(f"| {p} | {c['mean']:.4f} | {c['se']:.4f} | {c.get('ir_per_item')} | {c.get('ns_per_item')} | " + " | ".join(cells) + f" | {r1} | {r2} |")
    drops_p = [dev[p] - r[p]["mean"] for p in PROPS if p in dev and p in r]
    drops_b = [DEV_BASE[b] - r[b]["mean"] for b in BASE if b in r]
    if not drops_p:   # GLM F063: no proposal with both a dev and a confirmation score makes rule 3 invalid, not NaN
        raise SystemExit("rule 3 invalid: no proposal has both a dev score and a confirmation score")
    mp = sum(drops_p) / len(drops_p)
    mb = sum(drops_b) / len(drops_b) if drops_b else float("nan")
    L += ["", f"Rule 1 (above every family): **{held} of {len(PROPS)}** hold.",
          f"Rule 2 (accuracy-cost front, no baseline as accurate within 1 SE and cheaper): **{front} of {len(PROPS)}** advance.",
          f"Rule 3 (winner's curse): mean drop dev -> confirmation, proposals {mp:+.4f}, baselines {mb:+.4f}; excess {mp - mb:+.4f}."]
    if task in MORE:
        top = r.get(MORE[task][0]) or {}
        L += ["Reported: " + (f"the cheapest proposal above every family is {min(above)[1]}, {min(above)[0]:.0f} Ir/item, {min(above)[0] / top['ir_per_item']:.3f} of {MORE[task][0]}'s."
                              if above and top.get("ir_per_item") else "no proposal is above every family.")]
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or []), props=sys.argv[4:] or None)
