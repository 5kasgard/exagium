"""minif2f's train split from set.mm's own proved theorems (queue K128). Trusted build-side code.

Each $p theorem of set.mm becomes one train item in the task's own form: input = a block holding the theorem's
active $d conditions and $e hypotheses (from every enclosing ${ $}) and its conclusion, with the proof written
'?'; key = the proof as set.mm has it. Labels are unique across a Metamath database, so the theorem and its
hypotheses are renamed (prefix 'tr.'); a compressed proof never names its hypotheses, and a normal proof's
references to them are renamed with them. A theorem whose conclusion is a miniF2F conclusion is left out (no
answer leaks into training), as are incomplete proofs ('?' inside). GPT-f trained a prover on set.mm's proofs
(Polu and Sutskever 2020, arXiv 2009.03393).
"""
PREFIX = "tr."


def tokens(text):
    """set.mm's tokens with comments removed."""
    out, it = [], iter(text.split())
    for t in it:
        if t == "$(":
            for u in it:
                if u == "$)":
                    break
        else:
            out.append(t)
    return out


def theorems(text):
    """Yield (label, [$d groups], [($e label, formula tokens)], formula tokens, proof tokens) for every $p."""
    toks = tokens(text)
    scopes = [{"e": [], "d": []}]
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t == "${":
            scopes.append({"e": [], "d": []}); i += 1
        elif t == "$}":
            scopes.pop(); i += 1
        elif t == "$d":
            j = toks.index("$.", i)
            scopes[-1]["d"].append(toks[i + 1:j]); i = j + 1
        elif t in ("$c", "$v"):
            i = toks.index("$.", i) + 1
        elif t in ("$[",):
            i = toks.index("$]", i) + 1
        elif i + 1 < n and toks[i + 1] in ("$f", "$a", "$e", "$p"):
            label, kind = t, toks[i + 1]
            if kind == "$p":
                eq = toks.index("$=", i)
                end = toks.index("$.", eq)
                yield (label, [d for s in scopes for d in s["d"]], [e for s in scopes for e in s["e"]],
                       toks[i + 2:eq], toks[eq + 1:end])
                i = end + 1
            else:
                end = toks.index("$.", i)
                if kind == "$e":
                    scopes[-1]["e"].append((label, toks[i + 2:end]))
                i = end + 1
        else:
            i += 1


def item(label, dgroups, hyps, formula, proof):
    """-> (input statement with '?' proof, key proof) in the task's form, everything renamed."""
    names = {h: f"{PREFIX}{label}.{k}" for k, (h, _) in enumerate(hyps)}
    body = ["${"]
    for d in dgroups:
        body += ["$d"] + d + ["$."]
    for h, f in hyps:
        body += [names[h], "$e"] + f + ["$."]
    body += [PREFIX + label, "$p"] + formula + ["$=", "?", "$.", "$}"]
    key = [names.get(t, t) for t in proof] if proof[:1] != ["("] else proof   # compressed proofs name no hypothesis
    return " ".join(body), " ".join(key)


def build(setmm_text, minif2f_conclusions):
    """-> (inputs, keys, counts). minif2f_conclusions: set of conclusion strings (tokens joined by one space)."""
    ins, keys, left = [], [], {"incomplete": 0, "minif2f_conclusion": 0}
    for label, d, e, formula, proof in theorems(setmm_text):
        if "?" in proof:
            left["incomplete"] += 1; continue
        if " ".join(formula) in minif2f_conclusions:
            left["minif2f_conclusion"] += 1; continue
        s, k = item(label, d, e, formula, proof)
        ins.append(s.encode()); keys.append(k.encode())
    return ins, keys, left


def conclusion(stmt):
    """The $p formula of a task statement (tokens joined by one space)."""
    t = stmt.split()
    p = t.index("$p")
    return " ".join(t[p + 1:t.index("$=", p)])
