"""Offline replay of observed Forge-generated queries; use a pinned corpus, not live state.

Usage: python replay.py CORPUS OLD_INDEX QUERIES_JSON
The old index must be from the plan's pinned source and the corpus from the
recorded manifest for exact reproduction. Nothing in the corpus is imported.
"""
import importlib.util
import json
import pathlib
import sys
import time

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def paths(modules):
    return [m["path"] for m in modules]

def replay(repo, old, queries):
    new = load_module("index_new", pathlib.Path(repo) / "worker/repo_index.py")
    old = load_module("index_old", old)
    t0 = time.perf_counter()
    before = old.build(repo)
    t1 = time.perf_counter()
    after = new.build(repo)
    t2 = time.perf_counter()
    assert paths(before) == paths(after)
    result = {"modules": len(after), "build_ms_single_run": {
        "old": round((t1-t0)*1000, 3), "new": round((t2-t1)*1000, 3)},
        "queries": [], "interfaces": {}}
    for record in queries:
        text = record["title"] + " " + record["next"]
        known = set(record["code"]["files"] + record["code"]["context"] + [record["code"]["test"]])
        row = {"id": record["id"], "known": sorted(known), "indexed_known": sorted(known & set(paths(after)))}
        for ranking in ("rank", "rank_bm25"):
            old_fn, new_fn = getattr(old, ranking), getattr(new, ranking)
            a, b = old_fn(before, text), new_fn(after, text)
            assert paths(old_fn(after, text)) == paths(b), (record["id"], ranking)
            assert paths(a) == paths(b), (record["id"], ranking)
            c = new_fn(after, text, include_members=True)
            row[ranking] = {"default_unchanged": True, "default_paths": paths(b),
                "member_paths": paths(c),
                "known_hits_default": len(known & set(paths(b))),
                "known_hits_member": len(known & set(paths(c))),
                "primary_hits_default": len(set(record["code"]["files"]) & set(paths(b))),
                "primary_hits_member": len(set(record["code"]["files"]) & set(paths(c))),
                "prompt_bytes_old": len(old.show(a).encode()),
                "prompt_bytes_new_default": len(new.show(b).encode()),
                "prompt_bytes_new_members": len(new.show(c).encode())}
        result["queries"].append(row)
    for path in ("worker/state_session.py", "worker/admission_probe.py"):
        a = next(m for m in before if m["path"] == path)
        b = next(m for m in after if m["path"] == path)
        result["interfaces"][path] = {"old_test_refs": a["tested_by"], "new_test_refs": b["test_imports"],
            "old_summary": old.show([a]), "new_summary": new.show([b])}
    return result

if __name__ == "__main__":
    repo, old, records = sys.argv[1:]
    print(json.dumps(replay(repo, old, json.loads(pathlib.Path(records).read_text())), indent=2))
