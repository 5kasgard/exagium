"""K191 step 1: freeze the code reviewer's inputs from worker runs' artifacts (no model call; needs gh, run once by an
agent). For each worker code run since 2026-12-01 whose queue record shows a reviewer verdict, rebuild the exact REVIEW
prompt inputs (item, diff) from the draft artifact's bundle and proposal, read the run's test result, and assign a group
by the rule in PLAN.md (fixed before any probe call):
  a: reviewer rejected, the run's tests passed, and the reason predicts an import / name / test failure (refuted)
  b: reviewer rejected and the run's tests failed (controls: must stay rejected)
  c: reviewer approved and the tests passed (controls: must stay approved); the 10 most recent
Usage: python3 -I router/review/k191-reviewer-context/freeze.py QUEUE_JSON WORK_DIR OUT_JSON"""
import io, json, os, re, subprocess, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "worker"))
import code_job, doc_job  # noqa: E402

R = "5kasgard/exagium"
SINCE = "2026-12-01"
PREDICTS_FAILURE = re.compile(r"imports? (`?\w+`? )?(directly|incorrectly|as a top.level|the wrong)|ImportError|"
                              r"import (will|would) fail|will not resolve|without importing|causing import errors|"
                              r"not defined|NameError|(test|tests) (will|would) fail", re.I)


def gh(path, tries=3):
    for k in range(tries):
        r = subprocess.run(["gh", "api", path], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"gh api {path}: {r.stderr.decode()[:200]}")


def artifact(run, name, work):
    d = os.path.join(work, run, name)
    if not os.path.isdir(d):
        arts = json.loads(gh(f"repos/{R}/actions/runs/{run}/artifacts"))["artifacts"]
        a = next((x for x in arts if x["name"] == name and not x["expired"]), None)
        if a is None:
            return None
        try:
            zipfile.ZipFile(io.BytesIO(gh(f"repos/{R}/actions/artifacts/{a['id']}/zip"))).extractall(d)
        except (RuntimeError, zipfile.BadZipFile):
            return None
    return d


def runs(queue):
    """(item id, run id, queue outcome) for worker code runs since SINCE, newest first."""
    out = []
    for i in json.load(open(queue))["items"]:
        for r in i.get("runs", []):
            run = str(r.get("run") or "").rstrip("/").split("/")[-1]
            if (r.get("at") or "") >= SINCE and str(r.get("worker", "")).startswith("worker-") and run.isdigit() \
                    and r.get("outcome") in ("guard_blocked", "pr", "merged"):
                out.append((r["at"], i["id"], run, r["outcome"]))
    return [x[1:] for x in sorted(out, reverse=True)]


def case(item_id, run, outcome, work):
    d = artifact(run, "draft", work)
    t = artifact(run, "test", work)
    if d is None or t is None or not os.path.exists(os.path.join(d, "bundle.json")):
        return None
    b, dr = json.load(open(os.path.join(d, "bundle.json"))), json.load(open(os.path.join(d, "draft.json")))
    rv = dr.get("review") or {}
    if rv.get("verdict") not in ("approve", "reject"):
        return None
    edits, _ = code_job.check_edits(b["files"], (dr.get("proposal") or {}).get("edits"))
    try:
        new = code_job.apply_edits(b["files"], edits)
    except ValueError:
        return None
    test = json.load(open(os.path.join(t, "test.json")))
    passed = str(test.get("passed")) == "True"
    it = b["item"]
    return {"item": item_id, "run": run, "queue_outcome": outcome, "verdict": rv["verdict"], "reason": rv.get("reason", ""),
            "tests_passed": passed, "id": it["id"], "title": it["title"], "next": it["next"][:1500],
            "diff": doc_job.diff(b["files"], new)[:20000]}


def group(c):
    if c["verdict"] == "reject" and c["tests_passed"] and PREDICTS_FAILURE.search(c["reason"]):
        return "a"
    if c["verdict"] == "reject" and not c["tests_passed"]:
        return "b"
    if c["verdict"] == "approve" and c["tests_passed"]:
        return "c"
    return None


def main(queue, work, out):
    cases, skipped = [], {"no artifact or verdict": 0, "no group": 0}
    for item_id, run, outcome in runs(queue):
        c = case(item_id, run, outcome, work)
        if c is None:
            skipped["no artifact or verdict"] += 1
            continue
        c["group"] = group(c)
        if c["group"] is None or (c["group"] == "c" and sum(x["group"] == "c" for x in cases) >= 10):
            skipped["no group"] += 1
            continue
        cases.append(c)
    json.dump({"since": SINCE, "skipped": skipped, "cases": cases}, open(out, "w"), indent=1)
    print({g: sum(c["group"] == g for c in cases) for g in "abc"}, skipped)


if __name__ == "__main__":
    main(*sys.argv[1:4])
