"""Read-only Q104 scenario, using the existing proposer reward code, not scoring new proposals.

Pass the exact proposals branch tarball. Neither extract files nor read per-item
test data. Historical dataset compatibility is only a reference-score proxy.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runner/proposals"))
import arms
import judge

HERE = Path(__file__).resolve().parent
ARCHIVE = "f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6"
SIGNATURE = {"optdigits": .96130, "text": .33750, "adult": .85245,
             "anomaly": .92900}  # P5f current-dev linear reference; other 3 direct local/card refs


def read_archive(path):
    rows, heads = {}, {}
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            p = m.name.split("/")
            if not m.isfile() or len(p) != 4 or p[1] != "proposals" or not p[2].startswith("prop-"):
                continue
            if p[0] != "exagium-" + ARCHIVE:
                raise ValueError("wrong archive revision")
            if p[3] == "result.json":
                if p[2] in rows:
                    raise ValueError("duplicate proposal result")
                row = json.load(tf.extractfile(m))
                if row.get("name", p[2]) != p[2]:
                    raise ValueError("proposal name/path mismatch")
                row.setdefault("name", p[2])
                rows[p[2]] = row
            elif p[3] == "reply.md":
                heads[p[2]] = tf.extractfile(m).read(judge.REPLY_HEAD * 4).decode(errors="replace")[:judge.REPLY_HEAD]
    return [judge.with_reply(r, heads.get(k, "")) for k, r in rows.items()]


def sig(r):
    if "mean" in r and "over_linear" in r:
        return round(r["mean"] - r["over_linear"], 5)
    return None


def summary(d):
    return {k: d[k] for k in ("verdict", "why", "window", "arms", "no_reply")}


def replay(rs, trees, scale=None):
    original = arms.refs

    def refs(t, root=arms.ROOT, results=()):
        b = original(t, root, results)
        if scale is not None and t in trees:
            x = trees[t]
            b = b + [dict(name="label-tree", task=t, mean=x["dev_accuracy"],
                          _c=x["ir_per_item"] * scale, source="local scenario")]
        return b

    with patch.object(arms, "refs", refs):
        return summary(arms.decide(rs, 0, "Q104-read-only"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    rs = read_archive(a.archive)
    lc = json.loads((HERE / "local_counts.json").read_text())["tasks"]
    direct = json.loads((HERE / "result.json").read_text())["tasks"]
    trees = {t: lc[t]["candidates"]["label-tree"] for t in SIGNATURE}
    # Keep unknown-signature attempts in the operational history; they cannot earn
    # hits unless scored valid. Exclude only known incompatible scores. Fail if
    # any valid record lacks the signature needed for this comparison.
    if any(r.get("valid") and r.get("task") in SIGNATURE and sig(r) is None for r in rs):
        raise ValueError("valid result with unknown dataset signature")
    clean = [r for r in rs if r.get("task") not in SIGNATURE or sig(r) in (None, SIGNATURE[r["task"]])]
    known = [r for r in rs if r.get("task") != "anomaly" or sig(r) == SIGNATURE["anomaly"]
             or r.get("extract") == "not scored"]
    signatures = {t: dict(Counter(str(sig(r)) for r in rs if r.get("task") == t
                                  and sig(r) is not None)) for t in SIGNATURE}
    valid_signatures = {t: dict(Counter(str(sig(r)) for r in rs if r.get("task") == t and r.get("valid")))
                        for t in SIGNATURE}
    refs = {t: arms.refs(t, results=clean) for t in SIGNATURE}
    comparisons = {}
    # Whole-run board uses a different rule than arms.py. Only count existing
    # board points that the hypothetical tree would cover; do not insert it as
    # a formally valid proposal, because the guarded scorer has not run.
    front, prov, rescore = judge.fronts(clean)
    for t, x in trees.items():
        p = dict(name="label-tree", task=t, mean=x["dev_accuracy"],
                 _c=x["irN"] / direct[t]["dev"])
        old = [r for r in clean if r.get("task") == t and r["name"] in front]
        comparisons[t] = {
            "tree_marginal_ir": x["ir_per_item"], "tree_whole_ir": p["_c"],
            "tree_mean": p["mean"], "confirmed_board_points": len(old),
            "board_points_tree_would_cover": [r["name"] for r in old
                if judge._beaten(dict(r, _c=r[judge.COST]), p, "_c")],
            "other_reference_dominators": [b["name"] for b in refs[t]
                if b["mean"] >= p["mean"] and b["_c"] <= x["ir_per_item"]],
            "reference_sources": refs[t],
        }
    with a.archive.open("rb") as stream:
        archive_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "archive_commit": ARCHIVE, "archive_sha256": archive_sha256,
        "source_pin": "457527c421fe045b45ad4edd1919f0cca423c047",
        "record_count": len(rs), "not_scored": sum(r.get("extract") == "not scored" for r in rs),
        "signatures": signatures, "valid_signatures": valid_signatures,
        "excluded_known_mismatches": len(rs) - len(clean),
        "anomaly_unknown_signature_scored_attempts_retained": sum(r.get("task") == "anomaly" and sig(r) is None
            and r.get("extract") != "not scored" for r in rs),
        "recorded_code_replay": replay(rs, trees),
        "compatible_score_proxy_replay": replay(clean, trees),
        "compatible_anomaly_known_only_sensitivity": replay(known, trees),
        "tree_scenarios": {str(s): replay(clean, trees, s) for s in (.8, 1., 1.2)},
        "tree_scenarios_known_anomaly_only": {str(s): replay(known, trees, s) for s in (.8, 1., 1.2)},
        "whole_run_board_scenario": comparisons,
        "warning": "Read-only counterfactual, not a guarded score or exact dataset audit. "
                   "Reference signatures are proxies, unknown unsuccessful attempts retained except in sensitivity. "
                   "Cross-host local Ir scales are illustrative, not measured calibration.",
    }
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
