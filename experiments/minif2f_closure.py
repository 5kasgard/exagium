"""One-step closure of minif2f dev statements against the set.mm train split."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("For each dev statement, count train theorems whose conclusion unifies with the dev conclusion "
        "and whose hypotheses are exactly the dev $e hypotheses under the same substitution. Proved counts "
        "dev statements whose train proof substitutes to the dev statement.")
def _bind(v, expr, s, var):
    expr = tuple(expr)
    if v in s: return _unify(s[v], expr, s, var)
    if v in expr: return None
    d = dict(s); d[v] = expr; return d
def _unify(a, b, s, var):
    a, b = tuple(a), tuple(b)
    if a == b: return s
    if len(a) == 1 and var(a[0]): return _bind(a[0], b, s, var)
    if len(b) == 1 and var(b[0]): return _bind(b[0], a, s, var)
    if len(a) != len(b): return None
    for x, y in zip(a, b):
        if x == y: continue
        s = _bind(x, (y,), s, var) if var(x) else _bind(y, (x,), s, var) if var(y) else None
        if s is None: return None
    return s
def _apply(e, s):
    out = []
    for t in e: out.extend(_apply(s[t], s) if t in s else [t])
    return tuple(out)
def run():
    try:
        sys.path.insert(0, os.path.join(ROOT, "tasks", "minif2f"))
        import source as S, train_split as T
        dev = S.statements(S.CACHE).get("dev") or []
        text = S.setmm(S.CACHE)
        if not dev: return {"error": "dev input missing or empty"}
        if not text: return {"error": "train input missing or empty"}
    except Exception as e:
        return {"error": f"minif2f inputs missing: {e}"}
    try:
        train = list(T.theorems(text))
    except Exception as e:
        return {"error": f"train input missing: {e}"}
    if not train: return {"error": "train input missing or empty"}
    toks = T.tokens(text); const = set(); i = 0
    while i < len(toks):
        if toks[i] == "$c":
            i += 1
            while i < len(toks) and not toks[i].startswith("$"):
                const.add(toks[i]); i += 1
        else: i += 1
    var = lambda t: t not in const and not t.startswith("$")
    checked = unifiers = proved = 0
    for _, stmt, _ in dev:
        th = list(T.theorems(stmt))
        if not th: continue
        _, _, dhyps, dconcl, _ = th[0]
        want = sorted(tuple(h) for _, h in dhyps)
        checked += 1; u = p = False
        for _, _, thyps, tconcl, tproof in train:
            s = _unify(tconcl, dconcl, {}, var)
            if s is None: continue
            if sorted(_apply(h, s) for _, h in thyps) != want: continue
            u = True
            if tproof and _apply(tconcl, s) == tuple(dconcl):
                p = True; break
        unifiers += u; proved += p
    return {"dev_statements_checked": checked, "train_theorems_checked": len(train),
            "statements_with_unifying_train_theorem": unifiers, "statements_proved": proved}
def rule(result):
    if not result or "error" in result:
        return {"verdict": "invalid", "why": (result or {}).get("error", "empty result")}
    if not result.get("dev_statements_checked") or not result.get("train_theorems_checked"):
        return {"verdict": "invalid", "why": "dev or train input missing or empty"}
    if result.get("statements_proved", 0) > 0:
        return {"verdict": "holds", "why": f"{result['statements_proved']} dev statement(s) proved"}
    return {"verdict": "fails", "why": "no dev statement proved"}
