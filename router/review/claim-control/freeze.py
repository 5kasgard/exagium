"""Q85 step 1: freeze the quote-verified claims of research runs, with the question each run was asked, for a labelled
replay of worker/research_job.py decide_claims. Input: a queue.json (to list research runs) and a cache dir of
downloaded 'result' artifacts. Output: claims.json, one record per script-kept claim, with the decider's p at the time.
Usage: python3 -I freeze.py QUEUE_JSON SINCE CACHE_DIR OUT_JSON   (downloads with `gh api` into CACHE_DIR when missing)"""
import glob, json, os, subprocess, sys, zipfile


def research_runs(q, since):
    """(run_id, item_id) for every worker attempt on a research item that reached the claim decider."""
    out = []
    for i in q["items"]:
        if not i.get("research"):
            continue
        for r in i.get("runs", []):
            if (str(r.get("worker", "")).startswith("worker-") and r.get("at", "") >= since
                    and r.get("outcome") in ("no_claims", "merged", "pr")):
                out.append((r["worker"].split("-", 1)[1], i["id"]))
    return sorted(set(out))


def fetch(run, cache, repo="5kasgard/exagium"):
    d = os.path.join(cache, run)
    if os.path.isdir(d):
        return d
    ids = subprocess.run(["gh", "api", f"repos/{repo}/actions/runs/{run}/artifacts", "--jq",
                          '.artifacts[]|select(.name=="result" and (.expired|not))|.id'], capture_output=True, text=True).stdout.split()
    if not ids:
        return None
    z = d + ".zip"
    with open(z, "wb") as f:
        subprocess.run(["gh", "api", f"repos/{repo}/actions/artifacts/{ids[0]}/zip"], stdout=f, check=True)
    zipfile.ZipFile(z).extractall(d)
    return d


def claims_of(d, run, item):
    rd = glob.glob(os.path.join(d, "**", "read.json"), recursive=True)
    sj = glob.glob(os.path.join(d, "**", "search.json"), recursive=True)
    if not rd or not sj:
        return []
    read, search = json.load(open(rd[0])), json.load(open(sj[0]))
    res = search["item"].get("research")
    if isinstance(res, str):   # older artifacts stringified nested fields
        import ast
        res = ast.literal_eval(res)
    question = res["question"]
    kept = read.get("script_kept_all") or read.get("script_kept") or []
    p = (read.get("decided_all") or {}).get("p_keep") or [None] * len(kept)
    return [dict(id=f"{run}-{n}", run=run, item=item, question=question, claim=c["claim"], quote=c["quote"],
                 kind=c.get("kind"), p_old=p[n] if n < len(p) else None) for n, c in enumerate(kept)]


def main(qpath, since, cache, out):
    q = json.load(open(qpath))
    os.makedirs(cache, exist_ok=True)
    rows, missing = [], []
    for run, item in research_runs(q, since):
        d = fetch(run, cache)
        if d is None:
            missing.append(run); continue
        rows += claims_of(d, run, item)
    json.dump({"since": since, "runs_missing_artifacts": missing, "claims": rows}, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"{len(rows)} claims from {len({r['run'] for r in rows})} runs; {len(missing)} runs without artifacts")


if __name__ == "__main__":
    main(*sys.argv[1:5])
