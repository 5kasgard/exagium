"""Keep one proposal's per-item scores and outputs beside its result.json (queue K125).

    python3 -I peritem.py DEV_JSON NAME OUT

DEV_JSON is runner/run.py evaluate's --out file (all candidates of the run); OUT gets only NAME's per-item scores
and outputs plus the run's task, split and run id, so the store (store/build.py) can compare proposals item by item.
Before this, the proposals branch kept summaries and counter records only: 1,703 valid proposals had no per-item
scores (store debt, PR #309). Writes nothing when NAME has no per-item scores (an unscored or failed run).

Packed, because the proposer runs around the clock (the branch held 126 MB, about 41 KB per proposal, on
2026-12-02): scores of 0 or 1 as bits (base64, item i is bit i % 8 of byte i // 8), any other scores as a list;
outputs whose records all have one length as their bytes run together (base64), others as run.py's length-prefixed
records. Adult dev (6,513 items) packs to about 10 KB instead of about 120 KB as plain JSON. Lossless: unpack().
"""
import base64
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import dev_provenance, score_vector


def records(b):
    i, out = 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def pack(scores, output_b64):
    out = {"n": len(scores)}
    if all(s in (0, 1) for s in scores):
        bits = bytearray((len(scores) + 7) // 8)
        for i, s in enumerate(scores):
            if s:
                bits[i // 8] |= 1 << (i % 8)
        out["score_bits"] = base64.b64encode(bytes(bits)).decode()
    else:
        out["scores"] = scores
    recs = records(base64.b64decode(output_b64 or ""))
    if recs and len(recs) == len(scores) and len({len(r) for r in recs}) == 1:
        out["output_width"] = len(recs[0])
        out["outputs"] = base64.b64encode(b"".join(recs)).decode()
    elif output_b64:
        out["output_b64"] = output_b64
    return out


def unpack(p):
    """-> (scores, outputs as a list of bytes or None)"""
    n = p["n"]
    if "score_bits" in p:
        bits = base64.b64decode(p["score_bits"])
        scores = [(bits[i // 8] >> (i % 8)) & 1 for i in range(n)]
    else:
        scores = p["scores"]
    if "outputs" in p:
        b, w = base64.b64decode(p["outputs"]), p["output_width"]
        outs = [b[i * w:(i + 1) * w] for i in range(n)]
    elif "output_b64" in p:
        outs = records(base64.b64decode(p["output_b64"]))
    else:
        outs = None
    return scores, outs


def extract(dev, name):
    c = (dev.get("candidates") or {}).get(name)
    if not isinstance(c, dict) or not c.get("items"):
        return None
    scores = [it.get("score") for it in c["items"]]
    return dict({"task": dev.get("task"), "split": dev.get("split"), "run_id": dev.get("run_id"), "candidate": name,
                 "mean": c.get("mean"), "se": c.get("se"), "ir_per_item": c.get("ir_per_item")},
                **dev_provenance(dev), **score_vector(c), **pack(scores, c.get("output_b64")))


def main(a):
    try:
        with open(a[0]) as f:
            dev = json.load(f)
    except (OSError, ValueError):
        return 0
    out = extract(dev, a[1])
    if out:
        with open(a[2], "w") as f:
            json.dump(out, f, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
