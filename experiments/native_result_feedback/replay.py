"""Replay every native experiment record at the predeclared queue and artifact commits.
Offline: python3 -I experiments/native_result_feedback/replay.py --repo REPO --queue-ref SHA --artifact-commit SHA
For connector-materialized data: --queue-file PATH --artifact-dir DIR (caller verifies pinned blob identities).
"""
import argparse
import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "worker"))
import result_evidence as E
import split


def replay(q, commit, read):
    rows = []
    for item in q["items"]:
        if not item.get("experiment"):
            continue
        for ordinal, event in enumerate(item.get("runs") or []):
            if not isinstance(event, dict) or not E.ACTOR.fullmatch(str(event.get("worker", ""))):
                continue
            ref = E.G.event_ref(item, ordinal)
            obs = E.observe(q, ref, commit, read)
            historical = dict(item, runs=item["runs"][:ordinal + 1], status=event.get("to"))
            old = split.outcome_line(historical)
            view = E.projection(obs)
            row = {k: v for k, v in obs.items() if k != "data"}
            row["old_context"] = old
            row["projection"] = view
            row["native_history"] = split.outcome_line(historical, obs)
            if "data" in obs:
                data = obs["data"]
                row["data_type"] = type(data).__name__
                row["data_bytes_compact"] = len(E.compact(data).encode("ascii"))
                exact = obs["verdict"] + " data:" + E.compact(data)
                row["complete_projection"] = view == exact
                row["complete_native_history"] = row["native_history"].endswith(" | last: " + exact)
            rows.append(row)
    return dict(items=len({r["event"]["item"] for r in rows}), events=len(rows),
                statuses=dict(collections.Counter(r["status"] for r in rows)),
                with_data=sum("data_type" in r for r in rows),
                complete_projections=sum(r.get("complete_projection", False) for r in rows),
                complete_native_history=sum(r.get("complete_native_history", False) for r in rows),
                rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=".")
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--queue-ref")
    q.add_argument("--queue-file", type=pathlib.Path)
    p.add_argument("--artifact-commit", required=True)
    p.add_argument("--artifact-dir", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    if not E.SHA.fullmatch(a.artifact_commit):
        p.error("artifact commit must be pinned")
    if a.queue_file:
        q = json.loads(a.queue_file.read_bytes())
    else:
        if not E.SHA.fullmatch(a.queue_ref):
            p.error("queue ref must be a pinned commit")
        src = E.run_git(a.repo, "show", a.queue_ref + ":audit/2026-11-17/queue.json")
        src.check_returncode()
        q = json.loads(src.stdout)
    def read(commit, path):
        if a.artifact_dir:
            f = a.artifact_dir / path
            return f.read_bytes() if f.is_file() else None
        return E.git_read(a.repo, commit, path)
    result = replay(q, a.artifact_commit, read)
    result["artifact_commit"] = a.artifact_commit
    result["queue_ref"] = a.queue_ref
    result["materialized"] = bool(a.queue_file or a.artifact_dir)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
