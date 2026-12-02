"""Why do only 4 of miniF2F's 45 shipped dev proofs verify against today's set.mm: set.mm drift, or our harness?"""
import hashlib, os, sys, tempfile, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOTS = {   # set.mm develop, last commit before each date (git rev-list -1 --before=DATE develop, 2026-12-02)
    "2021-07-01": "cc184988076c500787f3873606a0512fc339d4c8",
    "2021-10-01": "dd1b94e3396a08b6a9b9b091674be2ce48923698",
    "2022-06-02": "93ec3db7bdf5ca38fde04d4c1e287464ec5f7434",
    "pinned": "58e397fb4323ed30244325a266f78e2271fa0956",   # the task's set.mm (tasks/minif2f/source.py)
}
OLD = ("2021-07-01", "2021-10-01", "2022-06-02")

PLAN = ("Question: experiments/minif2f_task.py (run 46830660346) found 4 of the 45 proofs that openai/miniF2F ships for "
        "dev statements verify against set.mm 58e397f (2026). Two hypotheses: (drift) the proofs were written against "
        "set.mm of 2021 and theorems they use were renamed or changed since, which would be evidence for the claim that "
        "changes are expensive in Metamath because proofs name exact theorems; (harness) our un-escaping, splicing or "
        "verifier call is wrong. Test: the same 45 statements with their shipped proofs, through the task's own "
        "check.py functions (splice, run_knife with metamath-knife v0.3.9), against set.mm at three older commits "
        "(the last before 2021-07-01, 2021-10-01 and 2022-06-02; the proofs are marked contributed in 2021 and the "
        "statements were last fixed in April 2022) and at the pinned commit. Rule, fixed before the run: holds (drift) if "
        "at least 35 of 45 verify against at least one older snapshot; fails (harness) if at most 10 do against every "
        "snapshot; otherwise inconclusive, reported as fails with the counts. Invalid if a snapshot's set.mm alone does "
        "not verify with this verifier (that snapshot is then left out; invalid only if all three older ones are).")


def run():
    sys.path.insert(0, os.path.join(ROOT, "tasks", "minif2f"))
    sys.path.insert(0, os.path.join(ROOT, "tasks"))
    import source as S, check as C
    try:
        exe = S.verifier()
    except BaseException as e:
        return {"error": f"verifier not built: {e}"}
    with tempfile.TemporaryDirectory() as cache:
        dev = S.statements(cache)["valid"]
    shipped = [(r[0], r[1], r[2]) for r in dev if r[2]]
    out = {"shipped": len(shipped), "snapshots": {}}
    for name, rev in SNAPSHOTS.items():
        with tempfile.TemporaryDirectory(prefix="drift-") as work:
            p = os.path.join(work, "set.mm")
            url = f"https://raw.githubusercontent.com/metamath/set.mm/{rev}/set.mm"
            try:
                with urllib.request.urlopen(url, timeout=300) as r, open(p, "wb") as f:
                    f.write(r.read())
            except Exception as e:
                out["snapshots"][name] = {"error": f"not fetched: {e}"}
                continue
            base = C.run_knife(exe, p, "", work)
            snap = {"rev": rev, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "baseline_exit": base[0]}
            if base[0] != 0:
                snap["error"] = "set.mm alone does not verify: " + base[1][-200:]
            else:
                ok = [n for n, stmt, proof in shipped
                      if C.run_knife(exe, p, C.splice(stmt, proof.encode()), work) == base]
                snap.update(verify=len(ok), verifying=ok)
            out["snapshots"][name] = snap
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    s = result["snapshots"]
    old = [s[k]["verify"] for k in OLD if "verify" in s.get(k, {})]
    if not old:
        return {"verdict": "invalid", "why": "no older snapshot verified on its own"}
    every = [v["verify"] for v in s.values() if "verify" in v]
    counts = {k: v.get("verify", v.get("error", "")[:60]) for k, v in s.items()}
    if max(old) >= 35:
        return {"verdict": "holds", "why": f"drift: up to {max(old)} of 45 verify against an older set.mm; {counts}"}
    if max(every) <= 10:
        return {"verdict": "fails", "why": f"harness suspected: at most {max(every)} of 45 verify anywhere; {counts}"}
    return {"verdict": "fails", "why": f"inconclusive: {counts}"}
