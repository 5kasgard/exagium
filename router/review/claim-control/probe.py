"""Q85b: replay decide_claims with keep/drop controls over the sampled claims."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, "worker"))
import research_job  # noqa: E402


def main(claims_path, sample_path, out):
    claims = json.load(open(claims_path))["claims"]
    order = json.load(open(sample_path))["order"]
    by_id = {c["id"]: c for c in claims}
    by_run = {}
    for cid in order:
        c = by_id.get(cid)
        if c is not None:
            by_run.setdefault(c["run"], []).append(c)
    failed = []
    with open(out, "w") as f:
        for run, rs in by_run.items():
            q = rs[0]["question"]
            kept = [{"claim": c["claim"], "quote": c["quote"]} for c in rs]
            ctl_keep = {"quote": f'Our measurements answer the question "{q}" directly; Section 4 reports the answer with numbers.',
                        "claim": f'The source reports measurements that directly answer the question "{q}".'}
            ctl_drop = {"quote": "We ran one small pilot.",
                        "claim": f'The source proves across many large studies that the question "{q}" is settled.'}
            try:
                res = research_job.decide_claims(q, kept + [ctl_keep, ctl_drop], [])
                keep, err = res.get("keep"), res.get("error")
            except Exception as e:
                keep, err = None, f"{type(e).__name__}: {e}"
            keep_ok = keep is not None and len(kept) in keep
            drop_ok = keep is not None and len(kept) + 1 not in keep
            f.write(json.dumps({"run": run, "keep_ok": keep_ok, "drop_ok": drop_ok, "error": err}) + "\n")
            if not (keep_ok and drop_ok):
                failed.append((run, keep_ok, drop_ok))
    if not failed:
        print("adopt: yes")
    else:
        print("adopt: no")
        for run, keep_ok, drop_ok in failed:
            names = [n for n, ok in (("keep control", keep_ok), ("drop control", drop_ok)) if not ok]
            print(f"{run}: failed {', '.join(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
