#!/usr/bin/env python3
"""Offline output-per-session numerator from authors/log/*.json (complement to analyse.py).

    python3 -I investigations/inference-economics-2026-11/session_metrics.py [--repo .] [--json]
"""
import argparse, glob, json, os


def analyse_repo(repo="."):
    sessions = {}
    all_prs, all_runs, all_commits = set(), set(), set()
    by_attr, by_via = {}, {}
    logs = sorted(glob.glob(os.path.join(repo, "authors", "log", "*.json")))
    for path in logs:
        with open(path, encoding="utf-8") as fh:
            log = json.load(fh)
        sref = log.get("session_ref") or f"log:{log.get('id', os.path.basename(path))}"
        via = log.get("via_account") or "unspecified"
        attr = log.get("attribution_source") or "unspecified"
        by_via[via] = by_via.get(via, 0) + 1
        by_attr[attr] = by_attr.get(attr, 0) + 1
        st = sessions.setdefault(sref, {
            "segments": 0, "authors": set(), "prs": set(), "runs": set(),
            "commits": set(), "via_accounts": set(), "attribution_sources": set(),
        })
        st["segments"] += 1
        st["via_accounts"].add(via)
        st["attribution_sources"].add(attr)
        for c in (log.get("commits") or []):
            st["commits"].add(c)
            all_commits.add(c)
        for p in (log.get("participants") or []):
            if p.get("author"):
                st["authors"].add(p["author"])
            for t in (p.get("targets") or []):
                if str(t).startswith("pr:"):
                    st["prs"].add(t)
                    all_prs.add(t)
                elif str(t).startswith("run:"):
                    st["runs"].add(t)
                    all_runs.add(t)

    seg_total = sum(v["segments"] for v in sessions.values())
    sess_total = len(sessions)
    return {
        "note": "Output numerator from authors/log/*.json; pair with provider quota/spend exports in analyse.py for before/after efficiency.",
        "logs_read": len(logs),
        "sessions_total": sess_total,
        "segments_total": seg_total,
        "total_prs_targeted": len(all_prs),
        "total_runs_targeted": len(all_runs),
        "total_commits": len(all_commits),
        "prs_per_session": round(len(all_prs) / sess_total, 2) if sess_total else 0.0,
        "prs_per_segment": round(len(all_prs) / seg_total, 2) if seg_total else 0.0,
        "commits_per_segment": round(len(all_commits) / seg_total, 2) if seg_total else 0.0,
        "by_attribution_source": dict(sorted(by_attr.items())),
        "by_via_account": dict(sorted(by_via.items())),
        "by_session": {
            k: {
                "segments": v["segments"],
                "authors": sorted(v["authors"]),
                "prs": len(v["prs"]),
                "runs": len(v["runs"]),
                "commits": len(v["commits"]),
                "via_accounts": sorted(v["via_accounts"]),
                "attribution_sources": sorted(v["attribution_sources"]),
            }
            for k, v in sorted(sessions.items())
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = analyse_repo(os.path.abspath(args.repo))
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        print(
            f"sessions={res['sessions_total']} segments={res['segments_total']} "
            f"prs={res['total_prs_targeted']} runs={res['total_runs_targeted']} "
            f"commits={res['total_commits']} prs/seg={res['prs_per_segment']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
