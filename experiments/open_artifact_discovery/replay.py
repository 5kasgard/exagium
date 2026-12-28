"""Compare native repository observations using the fixed queue/source population.
Use this script from the PR branch, --repo pointing to the pinned main checkout.
Connector replay accepts --inventory and --queue-file for verified materialized data.
"""
import argparse
import collections
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "worker"))
import repo_index as RI
import code_job as CJ


def mask(query, paths):
    # Remove the known explicit targets and their basenames. Residual terms
    # can still be related; this is a proxy, not an independent relevance label.
    names = {n for p in paths for n in (p, pathlib.PurePosixPath(p).name)}
    for name in sorted(names, key=len, reverse=True):
        query = re.sub(re.escape(name), " ", query, flags=re.I)
    return query


def replay(repo, inventory, q, mixed=False):
    t = time.monotonic()
    modules = RI.build(repo)
    old = [m for m in modules if CJ.allowed(m["path"])]
    paths = {a["path"] for a in inventory["artifacts"]}
    old_paths = {m["path"] for m in old}
    corpus = RI.observations(inventory, modules)
    matched = {m["path"] for m in corpus if m["view"] == "python-ast"}
    rows = []
    for i in q["items"]:
        touches = sorted({p for p in (i.get("touches") or []) if isinstance(p, str) and p in paths})
        if not touches:
            continue
        target = set(touches)
        query = i["title"] + " " + i.get("next", "")[:3000]
        exact_query = query + " " + " ".join(touches)
        masked = mask(query, touches)
        def old_hits(text):
            return sorted(target & {m["path"] for m in RI.rank(old, text, 8)})
        def new_hits(text, explicit=()):
            return sorted(target & {m["path"] for m in RI.context_rank(modules, inventory, text, 8, preferred=old_paths, ranker=RI.rank if mixed else None, explicit=explicit)})
        rows.append(dict(id=i["id"], paths=touches, old_visible=sorted(target & old_paths),
                         new_visible=touches, old_exact=old_hits(exact_query), new_exact=new_hits(query, touches),
                         old_masked=old_hits(masked), new_masked=new_hits(masked)))
    metrics = {k: sum(len(r[k]) for r in rows) for k in ("paths", "old_visible", "new_visible",
                                                           "old_exact", "new_exact", "old_masked", "new_masked")}
    metrics.update(population=len(q["items"]), items_with_existing_touches=len(rows),
                   old_index_modules=len(modules), old_splitter_modules=len(old), tracked_blobs=len(paths),
                   matched_ast=len(matched), old_masked_better=sum(len(r["old_masked"]) > len(r["new_masked"]) for r in rows),
                   new_masked_better=sum(len(r["new_masked"]) > len(r["old_masked"]) for r in rows),
                   masked_equal=sum(len(r["new_masked"]) == len(r["old_masked"]) for r in rows),
                   seconds=round(time.monotonic()-t, 3))
    return dict(metrics=metrics, source_commit=inventory["commit"], rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--queue-ref")
    p.add_argument("--queue-file", type=pathlib.Path)
    p.add_argument("--inventory", type=pathlib.Path)
    p.add_argument("--mixed", action="store_true", help="compare the alternative all-artifact lexical ranker")
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.queue_file:
        q = json.loads(a.queue_file.read_bytes())
    elif a.queue_ref and re.fullmatch(r"[0-9a-f]{40}", a.queue_ref):
        import subprocess
        q = json.loads(subprocess.check_output(["git", "-C", a.repo, "show",
                       a.queue_ref + ":audit/2026-11-17/queue.json"]))
    else:
        p.error("an exact queue ref or materialized file is needed")
    inv = json.loads(a.inventory.read_bytes()) if a.inventory else RI.artifact_inventory(a.repo)
    if inv is None:
        p.error("artifact inventory unavailable")
    out = replay(a.repo, inv, q, mixed=a.mixed)
    out["view"] = "mixed" if a.mixed else "legacy-preferred"
    out["queue_ref"] = a.queue_ref
    out["materialized"] = bool(a.queue_file or a.inventory)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["metrics"]))


if __name__ == "__main__":
    main()
