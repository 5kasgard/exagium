"""Queue Q100: at which step does each worker attempt end, and what did it cost? No model calls.

python3 -I failure_classes.py QUEUE_JSON ARTIFACT_DIR PRS_TSV OUT_TSV

ARTIFACT_DIR/<run>/result/ holds the `result` artifact of one worker run (result.json, draft.json, test.json, read.json,
search.json, calls.jsonl). PRS_TSV: number, state, merged_at, closed_at, head branch. The classes, their order and the
decision rule are fixed in audit/notes/2026-12-11/failure-classes.md, committed before the first count (b64f12ff8); not_started
and landing_failed were added after it, for attempts the table did not foresee. The table of 2026-12-22 is failure-classes.tsv
beside this file: the artifacts it was made from expire after 90 days.
"""
import collections, json, os, re, sys

NOT_APPLIED = re.compile(r"'old' occurs|malformed edit|not a file this item may change|: no change$|a block ended before|"
                         r"an earlier edit changed|no usable reply|^no edits$")


def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def tokens(d):
    """(calls, tokens) this run used, from its own call records."""
    n = t = 0
    try:
        for line in open(os.path.join(d, "calls.jsonl"), encoding="utf-8"):
            if line.strip():
                u = json.loads(line).get("usage") or {}
                n += 1
                t += int(u.get("total_tokens") or 0)
    except (OSError, ValueError):
        pass
    return n, t


def problems(draft):
    """What the script had against the edits that were on the table last."""
    return [str(p) for p in (draft or {}).get("static") or []] or [str(p) for p in (draft or {}).get("pre_check") or []]


def code_class(res, draft):
    r = res.get("result")
    if r in ("failed_call", "quota"):
        return "no_reply"
    if r == "stale":
        return "stale"
    if r == "rejected":
        return "reviewer_refused"
    if r == "tests_failed":
        return "tests_failed"
    if r == "no_edits":
        ps = problems(draft)
        return "not_applied" if not ps or any(NOT_APPLIED.search(p) for p in ps) else "script_refused"
    return None


def research_class(res, read, search):
    why = " ".join(res.get("why") or [])
    if "relevance filter failed" in why:
        return "filter_failed"
    if res.get("result") in ("failed_call", "quota"):
        return "no_reply"
    if res.get("result") == "no claims":
        rd = read or {}
        claims = (rd.get("reading") or {}).get("claims") or []
        if "no relevant sources" in str(rd.get("error") or "") or not (search or {}).get("sources"):
            return "no_source"
        if not claims:
            return "reader_none"
        return "checker_refused" if rd.get("script_kept") else "quote_failed"
    return None


def rows(queue, art, prs):
    for it in queue["items"]:
        kind = "code" if it.get("code") else "research" if it.get("research") else "experiment" if it.get("experiment") else "doc"
        for r in it.get("runs") or []:
            m = re.fullmatch(r"worker-(\d+)", str(r.get("worker") or ""))
            o = r.get("outcome") or {"merged": "merged", "pr": "pr"}.get(r.get("result"))
            base = {"item": it["id"], "at": r["at"], "why": " | ".join(r.get("why") or []) or str(r.get("result"))}
            if str(r.get("worker")).startswith("experiment") and o in ("invalid", "verdict"):
                yes = re.search(r"^experiment [\w-]+: holds", str(r.get("result")))
                yield dict(base, kind="experiment", run="", cls="invalid" if o == "invalid" else "ok" if yes else "answered_no",
                           calls=0, tokens=0)
            elif r.get("worker") == "expiry" and o == "lost":
                yield dict(base, kind="experiment", run="", cls="lost", calls=0, tokens=0)
            elif m and r.get("run") and o in ("failed", "guard_blocked", "no_claims", "budget", "pr", "merged"):
                d = os.path.join(art, m.group(1), "result")
                res, draft = load(f"{d}/result.json") or {}, load(f"{d}/draft.json")
                k = "code" if draft is not None and "coder_tries" in draft or (res.get("code")) else \
                    "research" if os.path.exists(f"{d}/read.json") else kind
                n, t = tokens(d)
                pr = re.search(r"/pull/(\d+)", str(r.get("where") or ""))
                if o == "merged":
                    c = "ok"
                elif o == "pr":
                    st = prs.get(pr.group(1)) if pr else None
                    c = "unknown" if st is None else "ok" if st[1] else "open" if st[0] == "open" else "pr_refused"
                elif not res:
                    c = "not_started"
                elif res.get("result") in ("pr", "merge"):   # the change passed every check and still got no PR
                    c = "landing_failed"
                elif k == "research":
                    c = research_class(res, load(f"{d}/read.json"), load(f"{d}/search.json"))
                else:
                    c = code_class(res, draft)
                yield dict(base, kind=k, run=m.group(1), cls=c or f"?{res.get('result')}", calls=n, tokens=t,
                           pr=pr.group(1) if pr else "")


def main(a):
    prs = {l.split("\t")[0]: l.rstrip("\n").split("\t")[1:] for l in open(a[2], encoding="utf-8")}
    out = sorted(rows(json.load(open(a[0], encoding="utf-8")), a[1], prs), key=lambda r: (r["at"], r["item"]))
    with open(a[3], "w", encoding="utf-8") as f:
        f.write("at\titem\tkind\trun\tpr\tclass\tcalls\ttokens\twhy\n")
        for r in out:
            why = re.sub(r"\s+", " ", r["why"])[:160]
            f.write("\t".join(str(x) for x in (r["at"], r["item"], r["kind"], r["run"], r.get("pr", ""), r["cls"], r["calls"], r["tokens"], why)) + "\n")
    for name, part in (("all", out), ("since 2026-12-12", [r for r in out if r["at"] >= "2026-12-12"])):
        done = [r for r in part if r["cls"] not in ("open", "unknown")]
        bad = [r for r in done if r["cls"] != "ok"]
        print(f"\n{name}: {len(part)} attempts, {len(done)} settled, {len(done) - len(bad)} ok, {len(bad)} failed; tokens {sum(r['tokens'] for r in part):,}")
        c, tk = collections.Counter((r["kind"], r["cls"]) for r in bad), collections.Counter()
        for r in bad:
            tk[(r["kind"], r["cls"])] += r["tokens"]
        for k, n in c.most_common():
            print(f"  {n:4d} {100 * n / len(bad):5.1f}%  {tk[k]:>11,} tokens  {k[0]:10s} {k[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
