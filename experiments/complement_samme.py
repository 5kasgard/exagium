"""complement.py, second version: class-count-aware vote weights (queue P11 follow-up)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import complement as C  # noqa: E402

PLAN = ("Why a second version: complement.py (rule committed in 56086111 before its run) failed on 0 of 3 judged sets, "
        "but its primary weight log(a/(1-a)) is negative for any part under 0.5 accuracy, which on many-class tasks "
        "(next-character text: most parts under 0.5) makes a vote count against the answer. Its text results measured "
        "that defect, not combination; its adult result (2 classes, all parts above 0.5) stands: -0.0064. This version "
        "changes only the weight, to the multi-class form used by SAMME (Zhu et al. 2009, multi-class AdaBoost): "
        "log((K-1) a/(1-a)), K the number of distinct labels among the items, positive whenever a part beats chance "
        "(a > 1/K); a part at or below chance gets weight 0. Everything else as in complement.py: data, labels, 5-fold "
        "cross-fitting with seed 0, the cross-fitted best part as baseline, and the rule: holds if the vote minus the "
        "best part is at least max(0.01, 2 paired SE) on at least 2 of adult-dev, text-dev, text-heldout; fails "
        "otherwise; invalid on the same conditions. Fixed before this version's run.")


def combine(parts, outs, right, idx_train, idx_test, weighted=True):
    k = len({outs[p][i] for p in parts for i in idx_train}) or 2
    acc = {p: sum(right[p][i] for i in idx_train) / len(idx_train) for p in parts}
    best = max(parts, key=lambda p: (acc[p], p))
    w = {}
    for p in parts:
        a = min(max(acc[p], 1e-6), 1 - 1e-6)
        w[p] = max(0.0, math.log((k - 1) * a / (1 - a)))
    picks = []
    for i in idx_test:
        score = {}
        for p in parts:
            score[outs[p][i]] = score.get(outs[p][i], 0.0) + w[p]
        top = max(score.values())
        tied = [o for o, s in score.items() if s == top]
        picks.append(outs[best][i] if outs[best][i] in tied else sorted(tied)[0])
    return best, picks


def run():
    orig = C.combine
    C.combine = lambda parts, outs, right, tr, te, weighted: (
        combine(parts, outs, right, tr, te) if weighted else orig(parts, outs, right, tr, te, False))
    try:
        return C.run()
    finally:
        C.combine = orig


rule = C.rule
