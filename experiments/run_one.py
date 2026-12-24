#!/usr/bin/env python3
"""Run one experiment and apply its own rule (experiments/README.md). python3 -I experiments/run_one.py NAME OUT_DIR [--draft]
Exit 0 with OUT_DIR/result.json and verdict.json whatever the verdict; exit 1 if the experiment could not run or its
rule gave no valid verdict (verdict.json then says invalid, with the reason).
--draft runs a file that is not committed yet, only to see whether a verdict comes out (worker/code_job.py dry_run); its
verdict.json says "draft": true and is never a result."""
import hashlib, importlib.util, json, os, re, subprocess, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
VERDICTS = ("holds", "fails", "invalid")


def load(name):
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise SystemExit(f"bad experiment name: {name!r}")
    path = os.path.join(HERE, name + ".py")
    # -I leaves the script's folder off sys.path, so an experiment importing a sibling (anomaly_scale -> anomaly_baseline)
    # crashed before writing a verdict: K202 lost twice (runs 49606108924, 49696355306, ModuleNotFoundError)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location(f"experiment_{name}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for k in ("PLAN", "run", "rule"):
        if not hasattr(m, k):
            raise SystemExit(f"{name}: no {k} (see experiments/README.md)")
    return m, path


def main(name, out, draft=False):
    os.makedirs(out, exist_ok=True)
    m, path = load(name)
    # F017 (review 2026-11-22): "the rule was fixed before the run" was enforced by nothing - a tracked experiment
    # edited but not committed could run() and rule() from bytes that differ from its recorded commit. Refuse a
    # modified tracked file; untracked ad-hoc files cannot be dispatched (the workflow schedules committed
    # experiments only). content_sha256 below pins the exact bytes that ran either way.
    st = subprocess.run(["git", "status", "--porcelain", "--", path], capture_output=True, text=True, cwd=HERE).stdout.strip()
    if st and not st.startswith("??") and not draft:
        raise SystemExit(f"{name}: the experiment file has uncommitted changes ({st[:80]}); commit it before running it")
    commit = subprocess.run(["git", "log", "-1", "--format=%H %cI", "--", path], capture_output=True, text=True, cwd=HERE).stdout.strip()
    meta = {"name": name, "plan": m.PLAN, "file": os.path.relpath(path, os.path.dirname(HERE)), "file_commit": commit,
            "content_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if draft:
        meta["draft"] = True
    try:
        result = m.run()
        json.dumps(result)
    except (Exception, SystemExit):   # sys.exit() in run() left no verdict at all
        v = {"verdict": "invalid", "why": "run() failed: " + traceback.format_exc()[-1500:]}
        json.dump(dict(meta, verdict=v), open(os.path.join(out, "verdict.json"), "w"), indent=1)
        print(json.dumps(v)); return 1
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=1)
    try:
        v = m.rule(result)
        ok = isinstance(v, dict) and v.get("verdict") in VERDICTS and isinstance(v.get("why"), str)
    except (Exception, SystemExit):
        v, ok = {"why": "rule() failed: " + traceback.format_exc()[-1500:]}, False
    if not ok:
        v = {"verdict": "invalid", "why": v["why"] if isinstance(v, dict) and str(v.get("why")).startswith("rule() failed: ")
             else f"rule gave no valid verdict: {str(v)[:500]}"}
    json.dump(dict(meta, verdict=v, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
              open(os.path.join(out, "verdict.json"), "w"), indent=1)
    print(json.dumps(v))
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--draft"]):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:] == ["--draft"]))
