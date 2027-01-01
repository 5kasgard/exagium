"""Replay the fixed historical population using the unmodified native constructor.

Run from a checkout containing replay-population.json, replay-source-blobs.json
and the exact tracked source/result bytes: python3 -I runner/proposals/historical_replay.py
No candidate is executed, no score is generated, and no admission is attempted.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def checked(path, size, sha):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing/nonregular pinned file: {path}")
    raw = path.read_bytes()
    if len(raw) != size or blob(raw) != sha:
        raise ValueError(f"pinned file mismatch: {path}")
    return raw


def verify_source():
    pinned = json.loads((HERE / "replay-source-blobs.json").read_bytes())
    tracked = set()
    for row in pinned["files"]:
        path = row["path"]
        checked(REPO / path, row["size"], row["sha"])
        tracked.add(path)
    # A local untracked candidate must not silently expand the historical source
    # population. The repository's candidate validator also refuses extra files.
    actual = {str(p.relative_to(REPO)) for p in (REPO / "runner/candidates").rglob("*")
              if not p.is_dir() or p.is_symlink()}
    if actual != {p for p in tracked if p.startswith("runner/candidates/")}:
        raise ValueError("candidate source population differs from pinned tree")
    return pinned


def diagnose(N, d, t, native, compatible_names):
    # These flags describe the evidence and its source independently. They are
    # diagnostics only; native references()/freeze() decide eligibility.
    by_name = []
    for name, row in sorted(d["candidates"].items()):
        flags = []
        if row.get("lane", "pure") != "pure":
            flags.append("non_pure_lane")
        if (row.get("invalid", False) is not False or
                (name.startswith("online-") and row.get("invalid") is not False)):
            flags.append("invalid_or_missing_feedback_verdict")
        exit_pair = row.get("counter_exit")
        if exit_pair != [0, 0] or any(type(x) is not int for x in exit_pair):
            flags.append("counter_exit_not_success")
        items = row.get("items")
        if not isinstance(items, list) or len(items) != d["n"]:
            flags.append("incomplete_item_scores")
        elif any(not isinstance(x, dict) or type(x.get("score")) not in (int, float)
                 or not 0 <= x["score"] <= 1 for x in items):
            flags.append("invalid_item_scores")
        path = Path(N.R.CANDS) / name
        source_hash = None
        if not path.is_dir():
            flags.append("source_unavailable")
        else:
            try:
                source_hash = N.hashes(N.source(path, t["card"]))
                if source_hash != row["code"]:
                    flags.append("source_changed")
            except (OSError, ValueError, UnicodeError, N.R.Failed, KeyError):
                flags.append("source_not_accepted_by_native_contract")
        by_name.append({"name": name, "flags": flags,
                        "native_reference": name in compatible_names,
                        "recorded_code": row.get("code"), "current_code": source_hash})
    return by_name


def replay():
    pinned = verify_source()
    # Import only after verifying the source bytes.
    sys.path.insert(0, str(REPO))
    from runner.proposals import native_construct as N

    population = json.loads((HERE / "replay-population.json").read_bytes())
    output = []
    # Report pinned relative paths and content identities rather than the
    # temporary output and source-root paths in native freeze manifests.
    for row in population:
        p = REPO / row["path"]
        result = dict(row)
        try:
            raw = checked(p, row["bytes"], row["blob"])
        except (OSError, ValueError) as exc:
            result.update(status="unavailable_or_identity_mismatch", reason=str(exc))
            output.append(result)
            continue
        try:
            d = json.loads(raw)
        except (UnicodeError, ValueError):
            result.update(status="unparseable")
            output.append(result)
            continue
        if not isinstance(d, dict) or not {"task", "split", "digests", "candidates"} <= d.keys():
            result.update(status="not_runner_result")
            output.append(result)
            continue
        result.update(task=d["task"], split=d["split"], candidate_rows=len(d["candidates"]))
        t, native = N.contract(d["task"])
        matches = N.compatible(d, t, native)
        required = {N.R.rel(t["card_path"]), N.R.rel(t["checker"])}
        required |= {f"built/{d['task']}/{f}" for f in ("train.in", "train.key", "dev.in", "dev.key")}
        old = {x["name"]: x["sha256"] for x in d["digests"]}
        new = {x["name"]: x["sha256"] for x in native}
        mismatched = sorted(k for k in required if k not in old or old[k] != new[k])
        baseline = {name: N.source(Path(N.R.CANDS) / name, t["card"]) for name in t["card"]["baselines"]}
        choices, refused = N.references([p], t, native, (N.R.CANDS,), baseline)
        names = [x[1] for x in choices]
        result.update(contract_compatible=matches, identity_mismatches=mismatched,
                      native_references=names, row_diagnostics=diagnose(N, d, t, native, names))
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "frozen"
            m, _ = N.freeze(d["task"], [p], dst, variants=1)
            if m["status"] == "frozen":
                parent = m["parent"]
                assert parent["evidence_sha256"] == hashlib.sha256(raw).hexdigest()
                assert parent["name"] in names and len(m["mutations"]) == 1
                edit = m["mutations"][0]
                oldcode = N.source(Path(N.R.CANDS) / parent["name"], t["card"])
                child = {name: (dst / "candidates" / edit["candidate"] / name).read_bytes()
                         for name in oldcode}
                assert child["infer.c"] == oldcode["infer.c"]
                train, start, end = oldcode["train.py"], edit["start"], edit["end"]
                assert train[start:end] == edit["before"].encode()
                assert child["train.py"] == train[:start] + edit["after"].encode() + train[end:]
                assert child["train.py"] != train
                assert N.hashes(child) == m["candidates"][edit["candidate"]]
                assert N.hashes(oldcode) == parent["code"]
                result.update(status="frozen", parent=parent["name"], edit=edit,
                              parent_code=parent["code"], variant_code=N.hashes(child),
                              evidence_sha256=parent["evidence_sha256"])
            else:
                result.update(status=("contract_mismatch" if not matches else
                                      "no_eligible_reference" if not names else "no_applicable_mutation"))
        output.append(result)

    return {"source_commit": pinned["source_commit"], "population_commit": pinned["population_commit"],
            "verified_source_blobs": len(pinned["files"]),
            "records": len(output), "population_bytes": sum(x["bytes"] for x in population),
            "status_counts": dict(sorted(Counter(x["status"] for x in output).items())),
            "candidate_rows": sum(x.get("candidate_rows", 0) for x in output),
            "native_references": sum(len(x.get("native_references", [])) for x in output),
            "distinct_variant_code": len({tuple(sorted(x["variant_code"].items()))
                                          for x in output if x["status"] == "frozen"}),
            "task_contracts_with_freeze": sorted({x["task"] for x in output if x["status"] == "frozen"}),
            "records_detail": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay()
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
