"""Do parts that fail on different items combine into something better than the best one? (queue P11 follow-up)"""
import base64, json, math, os, random, struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {   # name -> results file (committed; per-item outputs and scores of every part)
    "adult-dev": "runner/results/2026-11-20-p5a/dev-adult.json",
    "text-dev": "runner/results/2026-11-20-p5a/dev-text.json",
    "text-heldout": "runner/results/2026-12-02-p5c/confirm-text.json",
    "digits-heldout": "runner/results/2026-12-02-p5c/confirm-optdigits.json",
}
JUDGED = ("adult-dev", "text-dev", "text-heldout")
FOLDS, SEED = 5, 0

PLAN = ("Question: the store (P11, PR #309) found that parts fail on different items: on text's held-out 20% the best "
        "part scores 0.538 while some part is right on 0.670 of items; adult dev 0.866 against 0.947. Is any of that gap "
        "reachable by a simple combination, or is it only a ceiling? Data: the committed results files in SETS, which "
        "hold every part's per-item output and score; no download. Labels: where some part scored 1, its output is the "
        "label; where no part did, every combination that picks among the parts' outputs is wrong, so no label is "
        "needed. Method, fixed: 5-fold cross-fitting over items (seeded permutation, seed 0). Primary combination: a "
        "weighted vote, each part's weight log(a/(1-a)) with a its accuracy on the 4 training folds (clipped to "
        "0.01-0.99), the answer with the largest summed weight, ties to the training-best part's answer. Baseline: the "
        "training-best single part, scored on the same held-out fold (also cross-fitted, so both are honest). Reported, "
        "not judged: a plain plurality vote, the any-part-right ceiling, and digits-heldout as a set where the ceiling "
        "gap is small. Rule, fixed before the run: holds if the weighted vote minus the cross-fitted best part is at "
        "least max(0.01, 2 paired SE) on at least 2 of the 3 judged sets (adult-dev, text-dev, text-heldout). Fails "
        "otherwise. Invalid if a file is missing, the parts' item counts differ, or an item has two parts scored right "
        "with different outputs (the label derivation would be wrong). If it holds: combinations are a part kind in the "
        "library, and a runner candidate that fits one inside train is filed. If it fails: the gap is a signal for "
        "compartments (README Next step 5), not a cheap win. Caveat either way: dev was used to pick the families "
        "kept in these files, so dev-set results lean optimistic; text-heldout is the cleanest set.")


def records(b64):
    b, i, out = base64.b64decode(b64), 0, []
    while i < len(b):
        n = struct.unpack("<I", b[i:i + 4])[0]
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        c = json.load(f)["candidates"]
    parts = sorted(c)
    outs = {p: records(c[p]["output_b64"]) for p in parts}
    right = {p: [it["score"] for it in c[p]["items"]] for p in parts}
    return parts, outs, right


def labels(parts, outs, right):
    n = len(right[parts[0]])
    if any(len(right[p]) != n or len(outs[p]) != n for p in parts):
        return None, "item counts differ"
    lab = []
    for i in range(n):
        ok = {outs[p][i] for p in parts if right[p][i] == 1}
        if len(ok) > 1:
            return None, f"item {i}: parts scored right with different outputs"
        lab.append(ok.pop() if ok else None)
    return lab, None


def combine(parts, outs, right, idx_train, idx_test, weighted):
    acc = {p: sum(right[p][i] for i in idx_train) / len(idx_train) for p in parts}
    best = max(parts, key=lambda p: (acc[p], p))
    w = {p: math.log(min(max(acc[p], .01), .99) / (1 - min(max(acc[p], .01), .99))) if weighted else 1.0 for p in parts}
    picks = []
    for i in idx_test:
        score = {}
        for p in parts:
            score[outs[p][i]] = score.get(outs[p][i], 0.0) + w[p]
        top = max(score.values())
        tied = [o for o, s in score.items() if s == top]
        picks.append(outs[best][i] if outs[best][i] in tied else sorted(tied)[0])
    return best, picks


def evaluate(path):
    parts, outs, right = load(path)
    lab, err = labels(parts, outs, right)
    if err:
        return {"error": err}
    n = len(lab)
    order = list(range(n)); random.Random(SEED).shuffle(order)
    folds = [order[k::FOLDS] for k in range(FOLDS)]
    diff_w, diff_v, single, wvote, vote = [], [], 0, 0, 0
    for k in range(FOLDS):
        test = folds[k]; train = [i for j, f in enumerate(folds) if j != k for i in f]
        best, pw = combine(parts, outs, right, train, test, True)
        _, pv = combine(parts, outs, right, train, test, False)
        for i, a, b in zip(test, pw, pv):
            s, x, y = right[best][i], int(a == lab[i]), int(b == lab[i])
            single += s; wvote += x; vote += y
            diff_w.append(x - s); diff_v.append(y - s)
    se = lambda d: (sum((x - sum(d) / n) ** 2 for x in d) / (n - 1)) ** .5 / n ** .5
    return {"n": n, "parts": parts, "best_single_crossfit": single / n, "weighted_vote": wvote / n,
            "plurality_vote": vote / n, "gain_weighted": sum(diff_w) / n, "se_weighted": se(diff_w),
            "gain_plurality": sum(diff_v) / n, "se_plurality": se(diff_v),
            "ceiling_any_right": sum(x is not None for x in lab) / n}


def run():
    return {name: evaluate(path) if os.path.exists(os.path.join(ROOT, path)) else {"error": "missing " + path}
            for name, path in SETS.items()}


def rule(result):
    bad = {k: v["error"] for k, v in result.items() if "error" in v}
    if bad:
        return {"verdict": "invalid", "why": json.dumps(bad)}
    passed = [k for k in JUDGED
              if result[k]["gain_weighted"] >= max(0.01, 2 * result[k]["se_weighted"])]
    why = "; ".join(f"{k}: {result[k]['gain_weighted']:+.4f} (SE {result[k]['se_weighted']:.4f})" for k in JUDGED)
    return {"verdict": "holds" if len(passed) >= 2 else "fails", "why": f"{len(passed)} of 3 judged sets clear the bar. {why}"}
