"""Q100: does the code reviewer stop refusing changes on grounds a script has settled, once the prompt gives it what the script
found (worker/code_job.judged)? Each frozen case once with today's prompt and once with the facts above the diff, same model as
in production. PLAN.md holds the rule, fixed before the first call; decide() applies it.
Usage (decisions-probe.yml checker=review:q100-facts): python3 -I router/review/q100-facts/probe.py OUT_DIR
The loop is K191's: free Groq calls, at most MAX_CALLS a dispatch, minute limits waited out, resumed from rows.jsonl here."""
import importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("k191_probe", os.path.join(HERE, "..", "k191-reviewer-context", "probe.py"))
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
C = K.code_job
ARMS = ("current", "facts")


def prompt(c, arm):
    p = C.REVIEW.format(id=c["id"], title=c["title"], next=c["next"], diff=c["diff"])
    return C.judged(p, [C.CHECKED] + c["facts"]) if arm == "facts" else p


def decide(rows, cases):
    """PLAN.md's rule. (verdict, counts); "invalid" while a case lacks a verdict in either arm."""
    got = {(r["run"], r["arm"]): r["verdict"] for r in rows if r["verdict"]}
    missing = sum((c["run"], a) not in got for c in cases for a in ARMS)
    n = {g: {a: sum(got.get((c["run"], a)) == "reject" for c in cases if c["group"] == g) for a in ARMS} for g in "abc"}
    size = {g: sum(c["group"] == g for c in cases) for g in "abc"}
    detail = {"rejects": n, "of": size, "missing": missing}
    if missing:
        return "invalid", detail
    fall_a, lose_b, gain_c = n["a"]["current"] - n["a"]["facts"], n["b"]["current"] - n["b"]["facts"], n["c"]["facts"] - n["c"]["current"]
    if n["a"]["current"] < 4:
        return "noise", detail   # asked again, today's prompt does not refuse them either: nothing for facts to mend
    ok = 2 * fall_a >= n["a"]["current"] and fall_a >= 4 and lose_b <= 3 and gain_c <= 1
    return "adopt" if ok else "does_not_help", detail


K.ARMS, K.REPEATS, K.prompt, K.decide = ARMS, 1, prompt, decide

if __name__ == "__main__":
    sys.exit(K.main(sys.argv[1], cases_path=os.path.join(HERE, "cases.json"), prior=os.path.join(HERE, "rows.jsonl")))
