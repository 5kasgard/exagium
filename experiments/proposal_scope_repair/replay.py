"""Reconcile the pinned proposal archive without rescoring or modifying it.

Optional run metadata and score-source files are from GitHub's actual
score-run IDs, not the proposal IDs. Reconstruction remains a distinct
class of provenance rather than a replacement for the runner's raw digests.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runner/proposals"))
import arms
import judge
import peritem

PIN = "f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6"
TASKS = ("adult", "anomaly", "optdigits", "text")


def read_archive(path):
    rows, heads, prompts, items = {}, {}, {}, {}
    with tarfile.open(path, "r|gz") as archive:
        for m in archive:
            p = m.name.split("/")
            if not m.isfile() or len(p) != 4 or p[1] != "proposals" or not p[2].startswith("prop-"):
                continue
            if p[0] != "exagium-" + PIN:
                raise ValueError("wrong archive revision")
            name, f = p[2:]
            if f == "result.json":
                if name in rows:
                    raise ValueError("duplicate result")
                r = json.load(archive.extractfile(m))
                if r.get("name", name) != name:
                    raise ValueError("result name differs from its path")
                rows[name] = dict(r, name=name)
            elif f == "reply.md":
                heads[name] = archive.extractfile(m).read(judge.REPLY_HEAD * 4).decode(errors="replace")[:judge.REPLY_HEAD]
            elif f == "prompt.md":
                s = archive.extractfile(m).read().decode(errors="replace")
                try:
                    i = s.index("# The task card")
                    c, _ = json.JSONDecoder().raw_decode(s[s.index("{", i):])
                    prompts[name] = c
                except (ValueError, TypeError):
                    pass
            elif f == "peritem.json":
                items[name] = json.load(archive.extractfile(m))
    return {k: judge.with_reply(r, heads.get(k, "")) for k, r in rows.items()}, prompts, items


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source_scope(source, task):
    files = {"card": f"tasks/{task}/card.json", "checker": judge.LABEL_CHECKER,
             "records": judge.RECORD_PARSER, "runner": "runner/run.py", "workflow": ".github/workflows/propose.yml"}
    digests = {k: sha(source / path) for k, path in files.items()}
    card = json.loads((source / files["card"]).read_text())
    scope = {"task": task, "data": {k: card["data"][k] for k in judge.SCOPE_FILES},
             "checker_sha256": digests["checker"], "records_sha256": digests["records"]}
    if not judge.scope_id(scope):
        raise ValueError("bad source scope")
    return scope, digests


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("run_metadata", type=Path)
    p.add_argument("score_sources", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows, prompts, items = read_archive(a.archive)
    now = {t: judge.card_scope(t, ROOT) for t in TASKS}
    mismatch = []
    for name, r in rows.items():
        if r.get("task") != "anomaly" or "over_linear" not in r or round(r["mean"] - r["over_linear"], 5) != .929:
            continue
        card = prompts.get(name, {}).get("data", {})
        if all(k in card for k in judge.SCOPE_FILES) and any(card[k] != now["anomaly"]["data"][k] for k in judge.SCOPE_FILES):
            mismatch.append(name)
    runs = json.loads(a.run_metadata.read_text())
    reconstructed, pins, copy = {}, {}, dict(rows)
    for name in sorted(mismatch):
        r, item = rows[name], items[name]
        rid = str(item.get("run_id"))
        run = runs[rid]
        if not (str(run["id"]) == rid and run["head_branch"] == "main" and run["run_attempt"] == 1
                and run["conclusion"] == "success" and run["path"] == ".github/workflows/propose.yml"):
            raise ValueError("score-run provenance not proven")
        head = run["head_sha"]
        scope, hashes = source_scope(a.score_sources / head, "anomaly")
        if scope != now["anomaly"]:
            raise ValueError("score checkout is not current anomaly scope")
        # All three exact source pins were inspected: checkout defaults to
        # the workflow head, builds the named task, runner task() validates
        # every card digest before evaluate and peritem extracts that run.
        # Refuse any other source revision in this targeted reconstruction.
        if hashes["runner"] != '47f90d724713ee3f007395baf32bf96be4e950890b5e485618986c41efb6cb36' or hashes["workflow"] != 'deb75b1956f5fdd60af3b58e5ef521e70f9a92c2326a37813812f8da14fcddd2':
            raise ValueError("unreviewed runner/workflow")
        if not (item.get("candidate") == name and item.get("task") == "anomaly" and item.get("split") == "dev"
                and all(item.get(k) == r.get(k) for k in ("mean", "se", "ir_per_item"))):
            raise ValueError("summary and per-item mismatch")
        scores, _ = peritem.unpack(item)
        if len(scores) != item["n"] or not judge.score_fingerprint(scores) or abs(sum(scores)/len(scores)-r["mean"]) > 1e-12:
            raise ValueError("score vector mismatch")
        pins[head] = {"scope": scope, "source_hashes": hashes}
        reconstructed[name] = {"score_run_id": rid, "score_head_sha": head, "valid": r["valid"],
                               "score_vector_sha256": judge.score_fingerprint(scores)}
        copy[name] = dict(r, score_scope=scope)  # demonstration only; no archive write
    with a.archive.open("rb") as f:
        archive_hash = hashlib.file_digest(f, "sha256").hexdigest()
    current = arms.decide(list(rows.values()), 0, "read-only", ROOT)
    example = arms.decide(list(copy.values()), 0, "read-only", ROOT)
    out = {"archive_commit": PIN, "archive_sha256": archive_hash, "base_main": "a515782e8e8a3c5afeb826d4a1643b50db86368a",
           "records": len(rows), "peritem_records": len(items),
           "peritem_run_differs_from_proposal": sum(str(v.get("run_id")) != k.split("-")[1] for k, v in items.items()),
           "peritem_distinct_scoring_runs": len({v.get("run_id") for v in items.values()}),
           "mismatch_old_prompt_new_reference": len(mismatch), "score_run_metadata": runs,
           "source_pins": pins, "reconstructed_example": reconstructed,
           "current_reference_sources": {t: arms.refs(t, ROOT) for t in TASKS},
           "strict_without_backfill": current, "targeted_reconstruction_scenario": example,
           "note": "No records changed. Historical score checkout reconstructed for a targeted subset only. "
                   "Raw guarded eval JSON was not retained, so reconstruction is not identical to newly recorded raw digests. "
                   "Do not activate strict allocation by replaying an empty historical cohort."}
    a.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
