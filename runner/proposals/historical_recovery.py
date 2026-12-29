"""Replay the fixed source-recovery population without executing candidate code.

Requires the pinned source/result bytes and the exact historical directories
under --history-root/<commit>/<repo-relative path>. The checked manifest
records the complete commits-by-path API inventory (including empty page 2).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from historical_replay import checked, verify_source

TARGETS = {"label-knn", "sat-walksat"}


def replay(history_root):
    pinned = verify_source()
    sys.path.insert(0, str(REPO))
    from runner.proposals import native_construct as N

    previous = json.loads((HERE / "historical-replay-result.json").read_bytes())
    history = json.loads((HERE / "recovery-history.json").read_bytes())
    assert previous["source_commit"] == history["source_commit"] == pinned["source_commit"]
    assert previous["population_commit"] == pinned["population_commit"]
    directories = {}
    inventory = []
    for d in history["directories"]:
        key = d["path"], d["commit"]
        assert key not in directories
        directory = history_root / d["commit"] / d["path"]
        assert directory.is_dir() and not directory.is_symlink()
        expected = {Path(f["path"]).name for f in d["files"]}
        assert {p.name for p in directory.iterdir()} == expected == {"train.py", "infer.c"}
        assert all(f["type"] == "file" and Path(f["path"]).parent == Path(d["path"])
                   for f in d["files"])
        code = {Path(f["path"]).name: checked(history_root / d["commit"] / f["path"],
                                                f["size"], f["sha"]) for f in d["files"]}
        directories[key] = (directory, N.hashes(code))
        inventory.append(dict(path=d["path"], commit=d["commit"], files=d["files"],
                              code=N.hashes(code)))
    paths = {Path(p["path"]).name: p for p in history["paths"]}
    assert set(paths) == TARGETS
    for p in paths.values():
        assert p["page_1"] and not p["page_2"]
        assert len(p["page_1"]) == len(set(p["page_1"]))
        assert set(p["page_1"]) == {c for (path, c) in directories if path == p["path"]}
    assert len(directories) == sum(len(p["page_1"]) for p in paths.values())

    out = []
    for prior in previous["records_detail"]:
        affected = [row for row in prior.get("row_diagnostics", [])
                    if prior.get("contract_compatible") and row["name"] in TARGETS
                    and "source_changed" in row["flags"]]
        if not affected:
            continue
        raw = checked(REPO / prior["path"], prior["bytes"], prior["blob"])
        record = json.loads(raw)
        evidence = REPO / prior["path"]
        task = prior["task"]
        t, native = N.contract(task)
        assert N.compatible(record, t, native)
        baselines = {name: N.source(Path(N.R.CANDS) / name, t["card"])
                     for name in t["card"]["baselines"]}
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            recovered_roots = []
            recovery = []
            for row in affected:
                name = row["name"]
                assert record["candidates"][name]["code"] == row["recorded_code"]
                path = paths[name]["path"]
                matches = [c for c in paths[name]["page_1"]
                           if directories[path, c][1] == row["recorded_code"]]
                if matches:
                    commit = matches[0]
                    src, sha = directories[path, commit]
                    target = tmp / ("source-" + name) / name
                    shutil.copytree(src, target)
                    recovered_roots.append(target.parent)
                    assert N.hashes(N.source(target, t["card"])) == sha
                recovery.append(dict(name=name, exact_matches=matches,
                                     selected_commit=matches[0] if matches else None,
                                     recorded_code=row["recorded_code"]))

            def inspect(roots, label):
                choices, refused = N.references([evidence], t, native, (N.R.CANDS, *roots), baselines)
                assert not refused
                names = [choice[1] for choice in choices]
                result = dict(references=names)
                dst = tmp / label
                m, _ = N.freeze(task, [evidence], dst, variants=1, roots=roots)
                result["status"] = m["status"]
                if m["status"] == "frozen":
                    parent, edit = m["parent"], m["mutations"][0]
                    oldcode = N.source(Path(parent["source_root"]) / parent["name"], t["card"])
                    child = N.source(dst / "candidates" / edit["candidate"], t["card"])
                    train, start, end = oldcode["train.py"], edit["start"], edit["end"]
                    assert parent["evidence_sha256"] == hashlib.sha256(raw).hexdigest()
                    assert N.hashes(oldcode) == parent["code"]
                    assert child["infer.c"] == oldcode["infer.c"]
                    assert train[start:end] == edit["before"].encode()
                    assert child["train.py"] == train[:start] + edit["after"].encode() + train[end:]
                    assert child["train.py"] != train
                    assert N.hashes(child) == m["candidates"][edit["candidate"]]
                    result.update(parent=parent["name"], parent_code=parent["code"],
                                  edit=edit, variant_code=N.hashes(child))
                return result

            before = inspect((), "before")
            after = inspect(tuple(recovered_roots), "after")
            assert before["references"] == prior["native_references"]
            assert (before["status"] == "frozen") == (prior["status"] == "frozen")
            if before["status"] == "frozen":
                assert all(before[k] == prior[k] for k in ("parent", "parent_code", "edit", "variant_code"))
            for rec in recovery:
                rec["new_reference"] = rec["name"] in after["references"] and rec["name"] not in before["references"]
            out.append(dict(path=prior["path"], blob=prior["blob"], bytes=prior["bytes"], task=task,
                            recovery=recovery, before=before, after=after))
    def variants(key):
        return {tuple(sorted(r[key]["variant_code"].items())) for r in out if r[key]["status"] == "frozen"}
    rows = [r for entry in out for r in entry["recovery"]]
    assert len(rows) == 9  # fixed population specified by the predeclared plan
    return dict(source_commit=history["source_commit"], population_commit=previous["population_commit"],
                verified_source_blobs=len(pinned["files"]), history_inventory=inventory,
                records=len(out), target_rows=len(rows),
                exact_matches=sum(bool(r["exact_matches"]) for r in rows),
                new_native_references=sum(r["new_reference"] for r in rows),
                references_before=sum(len(r["before"]["references"]) for r in out),
                references_after=sum(len(r["after"]["references"]) for r in out),
                freeze_before=dict(Counter(r["before"]["status"] for r in out)),
                freeze_after=dict(Counter(r["after"]["status"] for r in out)),
                distinct_variants_before=len(variants("before")), distinct_variants_after=len(variants("after")),
                newly_frozen=sum(r["before"]["status"] != "frozen" and r["after"]["status"] == "frozen" for r in out),
                details=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = replay(args.history_root.resolve())
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
