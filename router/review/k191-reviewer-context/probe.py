"""K191 step 2: replay the code reviewer (worker/code_job.REVIEW, same slot model: groq openai/gpt-oss-120b, router/slots.py
code_reviewer) on the frozen cases.json, REPEATS times with the current prompt and REPEATS times with ADDED inserted
before the DIFF. The decision rule is in PLAN.md, fixed before the first call; decide() applies it to the recorded rows.
Usage (decisions-probe.yml checker=review:k191-reviewer-context): python3 -I router/review/k191-reviewer-context/probe.py OUT_DIR
Spread over days: Groq's free tier for this model allows 30 requests and 8K tokens a minute, 1K requests and 200K tokens
a day (console.groq.com/docs/rate-limits, read 2026-12-09), shared with the worker's own reviewer; the 174 calls need about
435K tokens (29 cases x 6, ~2.5K each: a hypothesis from the frozen diffs' median 2,858 chars). So each dispatch asks at
most MAX_CALLS (40, about half a day's tokens), starting after the rows already committed here in rows.jsonl; the agent
that reads a run's artifact appends its rows here before the next dispatch. Verdict only when every case has answers."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path[:0] = [os.path.join(ROOT, "worker"), os.path.join(ROOT, "router")]
import code_job, doc_job  # noqa: E402

REPEATS = 3
POOL, MODEL = "groq", "openai/gpt-oss-120b"
ADDED = "Test files insert their own directory into sys.path, so a sibling module is imported by its bare name.\n\n"
ARMS = ("current", "added")
MAX_CALLS = 40   # about 100K tokens: half of Groq's 200K a day for this model (see the docstring), half left for the worker
PAUSE_S = 20     # 8K tokens a minute / ~2.5K a call = 3 calls a minute (docstring)


def prompt(c, arm):
    p = code_job.REVIEW.format(id=c["id"], title=c["title"], next=c["next"], diff=c["diff"])
    return p.replace("DIFF:\n", ADDED + "DIFF:\n", 1) if arm == "added" else p


def verdict(text):
    j = doc_job.parse_json(text or "")
    v = j.get("verdict") if isinstance(j, dict) else None
    return v if v in ("approve", "reject") else None


def majority_rejects(rows, group, arm):
    """Cases in a group whose majority verdict (of the answered repeats) under arm is reject."""
    by = {}
    for r in rows:
        if r["group"] == group and r["arm"] == arm and r["verdict"]:
            by.setdefault(r["run"], []).append(r["verdict"] == "reject")
    return sum(sum(v) * 2 > len(v) for v in by.values()), len(by)


def decide(rows, cases):
    """PLAN.md rule. Returns (verdict, counts). 'invalid' if any case lacks a majority-capable answer set in either arm."""
    need = {(c["run"], a) for c in cases for a in ARMS}
    got = {}
    for r in rows:
        if r["verdict"]:
            got[(r["run"], r["arm"])] = got.get((r["run"], r["arm"]), 0) + 1
    if any(got.get(k, 0) < 2 for k in need):
        return "invalid", {"answered": {f"{run}/{arm}": n for (run, arm), n in sorted(got.items())},
                           "missing": len([k for k in need if got.get(k, 0) < 2])}
    n = {g: {a: majority_rejects(rows, g, a) for a in ARMS} for g in "abc"}
    fall_a = n["a"]["current"][0] - n["a"]["added"][0]
    lose_b = n["b"]["current"][0] - n["b"]["added"][0]
    gain_c = n["c"]["added"][0] - n["c"]["current"][0]
    adopt = fall_a >= 5 * n["a"]["current"][1] / 8 and lose_b <= 1 and gain_c <= 1
    return ("adopt" if adopt else "does_not_help"), {"counts": n, "fall_a": fall_a, "lose_b": lose_b, "gain_c": gain_c}


def main(out_dir, cases_path=os.path.join(HERE, "cases.json"), prior=os.path.join(HERE, "rows.jsonl"), pause=PAUSE_S,
         max_calls=MAX_CALLS):
    import engines, slots
    os.makedirs(out_dir, exist_ok=True)
    cases = json.load(open(cases_path))["cases"]
    path = os.path.join(out_dir, "rows.jsonl")
    rows = [json.loads(l) for l in open(prior)] if os.path.exists(prior) else []
    done = {(r["run"], r["arm"], r["k"]) for r in rows if r["verdict"]}
    calls = tpm_hits = 0
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
        for c in cases:
            for arm in ARMS:
                for k in range(REPEATS):
                    if (c["run"], arm, k) in done:
                        continue
                    if calls >= max_calls:
                        print(f"call cap {max_calls} reached: commit rows.jsonl here and dispatch again"); return finish(out_dir, rows, cases)
                    calls += 1
                    r = slots.call(engines, POOL, MODEL, prompt(c, arm))
                    row = {"run": c["run"], "group": c["group"], "arm": arm, "k": k, "status": r.get("status"),
                           "verdict": verdict(r.get("text")), "error": str(r.get("error") or "")[:200],
                           "tokens": (r.get("usage") or {}).get("total_tokens")}
                    rows.append(row)
                    f.write(json.dumps(row) + "\n"); f.flush()
                    if r.get("status") == 429:
                        # batch 2 (run 48423180488) stopped on a tokens-per-MINUTE 429 at call 30 (the worker shares the
                        # 8K TPM): wait the minute out and go on (the row has no verdict, so the next dispatch redoes it);
                        # a daily limit, or a third minute limit, still stops the dispatch
                        tpm_hits += 1
                        if "per minute" in row["error"] and tpm_hits < 3:
                            print("minute limit: waiting 65 s"); time.sleep(65); continue
                        print("rate limited: stopping; rerun to resume"); return finish(out_dir, rows, cases)
                    time.sleep(pause)
    return finish(out_dir, rows, cases)


def finish(out_dir, rows, cases):
    v, detail = decide(rows, cases)
    json.dump({"verdict": v, **detail}, open(os.path.join(out_dir, "verdict.json"), "w"), indent=1, default=str)
    print("verdict:", v, json.dumps(detail, default=str)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
