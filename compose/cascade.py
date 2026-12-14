"""Zero-token confidence-gated cascade calibration, diagnostics, and Pareto checks (queue P12).

Pure stdlib module; reusable for product model cascades and S1-10 slot cascades.
"""


def calibrate_threshold(
    margins,
    pred1,
    pred2,
    y_true,
    cost1,
    cost2,
    max_acc_drop=0.002,
    min_agreement=0.975,
):
    """Pick confidence margin threshold tau strictly on an internal calibration split.

    Items with margin < tau escalate from stage 1 to stage 2; items with margin >= tau accept pred1.
    Returns dict with tau, expected/observed validation metrics, fallback tier used, and sweep curve.
    """
    n = len(margins)
    if n == 0 or not (len(pred1) == len(pred2) == len(y_true) == n):
        raise ValueError("margins, pred1, pred2, and y_true must be non-empty and equal length")
    cost1_f = float(cost1)
    cost2_f = float(cost2)
    if cost2_f <= 0.0 or cost1_f < 0.0:
        raise ValueError("cost1 must be >= 0 and cost2 must be > 0")

    order = sorted(range(n), key=lambda i: float(margins[i]))
    s1_right = [1 if int(pred1[i]) == int(y_true[i]) else 0 for i in order]
    s2_right = [1 if int(pred2[i]) == int(y_true[i]) else 0 for i in order]
    s1_eq_s2 = [1 if int(pred1[i]) == int(pred2[i]) else 0 for i in order]

    total_s1 = sum(s1_right)
    total_s2 = sum(s2_right)
    total_eq = sum(s1_eq_s2)

    s1_val_acc = total_s1 / float(n)
    s2_val_acc = total_s2 / float(n)

    # Prefix sums for indices 0..k-1 (escalated to stage 2), suffix sums for k..n-1 (accepted at stage 1).
    pref_s2 = 0
    pref_s1 = 0
    pref_eq = 0
    candidates = []

    def make_point(k, tau_val):
        esc_rate = k / float(n)
        right = pref_s2 + (total_s1 - pref_s1)
        agree = k + (total_eq - pref_eq)
        acc = right / float(n)
        agr = agree / float(n)
        exp_cost = cost1_f + esc_rate * cost2_f
        return {
            "k": k,
            "tau": float(tau_val),
            "escalation_rate": esc_rate,
            "val_acc": acc,
            "val_agreement": agr,
            "expected_cost": exp_cost,
            "cost_ratio": exp_cost / cost2_f,
        }

    # k = 0: accept every item at stage 1
    candidates.append(make_point(0, -1.0))

    for k in range(1, n):
        i_prev = order[k - 1]
        pref_s2 += s2_right[k - 1]
        pref_s1 += s1_right[k - 1]
        pref_eq += s1_eq_s2[k - 1]
        m_prev = float(margins[i_prev])
        m_next = float(margins[order[k]])
        if m_prev < m_next:
            candidates.append(make_point(k, 0.5 * (m_prev + m_next)))

    # k = n: escalate every item to stage 2
    pref_s2 += s2_right[n - 1]
    pref_s1 += s1_right[n - 1]
    pref_eq += s1_eq_s2[n - 1]
    candidates.append(make_point(n, float(margins[order[-1]]) + 1.0))

    acc_floor = s2_val_acc - float(max_acc_drop)
    tier0 = [p for p in candidates if p["val_acc"] >= acc_floor and p["val_agreement"] >= float(min_agreement)]
    if tier0:
        best = min(tier0, key=lambda p: (p["expected_cost"], -p["val_acc"], -p["val_agreement"]))
        fallback = 0
    else:
        tier1 = [p for p in candidates if p["val_acc"] >= acc_floor]
        if tier1:
            best = min(tier1, key=lambda p: (p["expected_cost"], -p["val_acc"], -p["val_agreement"]))
            fallback = 1
        else:
            best = max(candidates, key=lambda p: (p["val_acc"], p["val_agreement"], -p["expected_cost"]))
            fallback = 2

    if len(candidates) <= 11:
        curve = [{k: v for k, v in p.items() if k != "k"} for p in candidates]
    else:
        curve = []
        last_idx = -1
        for step in range(11):
            idx = round(step * (len(candidates) - 1) / 10.0)
            if idx != last_idx:
                curve.append({k: v for k, v in candidates[idx].items() if k != "k"})
                last_idx = idx

    return {
        "tau": best["tau"],
        "escalation_rate": best["escalation_rate"],
        "val_acc": best["val_acc"],
        "stage1_val_acc": s1_val_acc,
        "stage2_val_acc": s2_val_acc,
        "val_agreement": best["val_agreement"],
        "expected_cost": best["expected_cost"],
        "cost_ratio": best["cost_ratio"],
        "fallback_used": fallback,
        "val_items": n,
        "curve": curve,
    }


def cascade_stats(margins, tau, pred1, pred2, y_true):
    """Compute realized cascade behavior and stage2 McNemar breakdown on any evaluation split."""
    n = len(margins)
    if n == 0 or not (len(pred1) == len(pred2) == len(y_true) == n):
        raise ValueError("margins, pred1, pred2, and y_true must be non-empty and equal length")

    escalated = 0
    cas_right = s1_right = s2_right = 0
    acc_n = acc_right = esc_right = 0
    agree = both_right = s2_only = cas_only = both_wrong = 0

    for m, p1, p2, y in zip(margins, pred1, pred2, y_true):
        p1i, p2i, yi = int(p1), int(p2), int(y)
        is_esc = float(m) < float(tau)
        cp = p2i if is_esc else p1i
        if is_esc:
            escalated += 1
            if cp == yi:
                esc_right += 1
        else:
            acc_n += 1
            if cp == yi:
                acc_right += 1
        if p1i == yi:
            s1_right += 1
        s2_ok = (p2i == yi)
        cas_ok = (cp == yi)
        if s2_ok:
            s2_right += 1
        if cas_ok:
            cas_right += 1
        if cp == p2i:
            agree += 1
        if s2_ok and cas_ok:
            both_right += 1
        elif s2_ok and not cas_ok:
            s2_only += 1
        elif cas_ok and not s2_ok:
            cas_only += 1
        else:
            both_wrong += 1

    return {
        "n": n,
        "escalated": escalated,
        "escalation_rate": escalated / float(n),
        "cascade_acc": cas_right / float(n),
        "stage1_acc": s1_right / float(n),
        "stage2_acc": s2_right / float(n),
        "accepted_acc": (acc_right / float(acc_n)) if acc_n > 0 else None,
        "escalated_acc": (esc_right / float(escalated)) if escalated > 0 else None,
        "agreement_with_stage2": agree / float(n),
        "both_right": both_right,
        "stage2_only": s2_only,
        "cascade_only": cas_only,
        "both_wrong": both_wrong,
    }


def dominates(a, b):
    """True if point a matches or beats b on both dev_acc (higher) and ir_per_item (lower) with one strict win."""
    return (
        float(a["dev_acc"]) >= float(b["dev_acc"])
        and float(a["ir_per_item"]) <= float(b["ir_per_item"])
        and (
            float(a["dev_acc"]) > float(b["dev_acc"])
            or float(a["ir_per_item"]) < float(b["ir_per_item"])
        )
    )


def pareto_front(points):
    """Return non-dominated subset of points sorted by ir_per_item ascending."""
    front = [
        p for i, p in enumerate(points)
        if not any(dominates(q, p) for j, q in enumerate(points) if j != i)
    ]
    return sorted(front, key=lambda p: (float(p["ir_per_item"]), -float(p["dev_acc"])))
