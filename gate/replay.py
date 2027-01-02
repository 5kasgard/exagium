"""Replay gate/reach.py's route over merged PRs: what each past PR would have been routed to (report-only).

    python3 -I gate/replay.py --since 2026-11-21 --until 2027-01-01 --out REPLAY.csv [--policy-rev REV] [--jobs N]

PRs come from the GitHub API (`gh api`, merged into main, merged_at within the dates, both ends inclusive, UTC). Each PR's
base and head commits come from the API too (base.sha, head.sha); any that is missing locally is fetched by sha or from
refs/pull/N/head, never checked out. The route is computed as in the merge gate: the changed files of the merge-base diff,
classed on both revisions. The reservations are read from --policy-rev (default: this checkout's HEAD, so every PR is
judged by today's reservations; `base` reads them from each PR's own base, which fails where a base predates them).
"""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reach  # noqa: E402

FIELDS = ["number", "merged_at", "base", "head", "route", "route_from_classes", "files", "guard", "keyed_exec", "keyed_read",
          "unknown", "unseen", "delta_kinds", "unknown_files", "error", "title"]


def merged_prs(repo, since, until):
    out = subprocess.run(["gh", "api", "--paginate", f"repos/{repo}/pulls?state=closed&base=main&sort=created&direction=desc&per_page=100",
                          "--jq", ".[] | select(.merged_at != null) | {number, merged_at, title, base: .base.sha, head: .head.sha, ref: .base.ref}"],
                         capture_output=True, text=True, check=True).stdout
    prs = [json.loads(l) for l in out.splitlines() if l.strip()]
    prs = [p for p in prs if p["ref"] == "main" and since <= p["merged_at"][:10] <= until]
    return sorted(prs, key=lambda p: p["merged_at"])


def have(repo, sha):
    return subprocess.run(["git", "-C", repo, "cat-file", "-e", sha + "^{commit}"], capture_output=True).returncode == 0


def ensure(repo, pr):
    for sha, ref in ((pr["base"], None), (pr["head"], f"refs/pull/{pr['number']}/head")):
        if have(repo, sha):
            continue
        subprocess.run(["git", "-C", repo, "fetch", "-q", "--no-tags", "origin", sha], capture_output=True)
        if not have(repo, sha) and ref:
            subprocess.run(["git", "-C", repo, "fetch", "-q", "--no-tags", "origin", ref], capture_output=True)
        if not have(repo, sha):
            raise RuntimeError(f"commit {sha[:12]} not reachable")


def row(repo, pr, policy_rev):
    r = {"number": pr["number"], "merged_at": pr["merged_at"], "base": pr["base"], "head": pr["head"], "title": pr["title"][:100]}
    try:
        ensure(repo, pr)
        out = reach.route(repo, pr["base"], pr["head"], None if policy_rev == "base" else policy_rev)
    except Exception as e:     # a PR that cannot be judged is reported as such, and counts as unknown
        r.update(route="unknown", error=f"{type(e).__name__}: {str(e)[:200]}")
        return r
    n = {c: 0 for c in reach.ORDER}
    for v in out["classes"].values():
        n[v["class"]] += 1
    r.update(route=out["route"], route_from_classes=out["route_from_classes"], files=len(out["classes"]), guard=n["guard"],
             keyed_exec=n["keyed-exec"], keyed_read=n["keyed-read"], unknown=n["unknown"], unseen=n["unseen"],
             delta_kinds=";".join(sorted({d["kind"] for d in out["deltas"]})),
             unknown_files=";".join(sorted(out["unknown_reasons"])[:5]), error="")
    return r


def _chunk(args):
    repo, prs, policy_rev = args
    return [row(repo, p, policy_rev) for p in prs]


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-name", default="5kasgard/exagium")
    ap.add_argument("--repo", default=os.path.dirname(HERE))
    ap.add_argument("--since", required=True)
    ap.add_argument("--until", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy-rev", default="HEAD", help="revision to read the reservations from, or 'base'")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    policy_rev = a.policy_rev
    if policy_rev != "base":
        policy_rev = subprocess.run(["git", "-C", a.repo, "rev-parse", policy_rev], capture_output=True, text=True, check=True).stdout.strip()
    prs = merged_prs(a.repo_name, a.since, a.until)
    if a.jobs > 1:         # contiguous chunks keep each process's parse cache warm
        import multiprocessing
        k = (len(prs) + a.jobs - 1) // a.jobs
        with multiprocessing.Pool(a.jobs) as pool:
            rows = [r for part in pool.map(_chunk, [(a.repo, prs[i:i + k], policy_rev) for i in range(0, len(prs), k)]) for r in part]
    else:
        rows = _chunk((a.repo, prs, policy_rev))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tally = {}
    for r in rows:
        tally[r["route"]] = tally.get(r["route"], 0) + 1
    print(json.dumps({"prs": len(rows), "routes": dict(sorted(tally.items())), "policy_rev": policy_rev,
                      "errors": sum(1 for r in rows if r.get("error")), "policy_version": reach.POLICY_VERSION}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
