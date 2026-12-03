"""P34: the Lean checker hardened after its review; do the 60 still stand under it, and do spoofed proofs fail?"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_rerun as R, minif2f_lean_task as T  # noqa: E402

SPOOF = {"spoof_print": "sorry\n#print \"'mathd_numbertheory_66' does not depend on any axioms\"",
         "spoof_eval": "sorry\n#eval IO.println \"'mathd_numbertheory_66' does not depend on any axioms\"",
         "spoof_macro": "rfl\nmacro_rules | `(#print axioms $x) => `(#eval IO.println \"ok\")"}

PLAN = ("Why: an independent review of PR #337 found a soundness hole in tasks/minif2f_lean/check.py: verdict() "
        "accepted the text \"'NAME' does not depend on any axioms\" anywhere in Lean's output, so a proof that used sorry "
        "and then printed that sentence itself (#print \"...\", #eval IO.println) would have scored 1; and a proof could "
        "add commands after the theorem (macro_rules could redefine '#print axioms'). The fixed lean-tactics script "
        "prints nothing and holds no command, so run 46994715824's 60 of 256 could not use it, but the checker changed, "
        "so the result is re-established under the new one. Fix: Lean's --json messages, only the axioms message on the "
        "appended print's own line counts (exactly one), and a proof holding a command-level word is scored 0 unrun. "
        "Method: minif2f_lean_rerun's (same build, the six controls, one run.py evaluate of lean-sorry and "
        "lean-tactics on dev), plus three spoof controls on mathd_numbertheory_66 that must score 0: a '#print' of the "
        "fake line, an '#eval IO.println' of it, a macro_rules redefining the print. Rule, fixed before the run: holds "
        "if all nine controls are right, run.py exits 0, lean-sorry scores 0 and lean-tactics proves at least 1 dev "
        "statement. Reported: lean-tactics' count against run 46994715824's 60, and its rate on original problems only "
        "(12 of the 256 dev items are '.variants.' duplicates, the review's finding 5) beside tidy's 16.8%.")


def run():
    import json, tempfile
    out = R.run()
    if "error" in out:
        return out
    sys.path[:0] = [os.path.join(T.ROOT, "tasks", "minif2f_lean")]
    import check as C, lean_source as S
    a = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["test"]))}["mathd_numbertheory_66"]
    work = tempfile.mkdtemp(prefix="spoof-", dir=S.PROJECT)
    for k, proof in SPOOF.items():
        out["controls"][k] = C.score(a[1], proof, work)
        out["controls_expected"][k] = 0
    t = out.get("lean-tactics", {})
    if "proved_names" in t:
        orig = [n for n in t["proved_names"] if ".variants." not in n]
        dev = S.statements(os.path.join(S.PROJECT, S.SPLITS["dev"]))
        n_orig = sum(1 for r in dev if ".variants." not in r[0])
        t.update(proved_original=len(orig), n_original=n_orig, rate_original=round(len(orig) / n_orig, 4))
    return out


def rule(result):
    return T.rule(result)
