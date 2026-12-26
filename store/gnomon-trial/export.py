"""K542: export the trial record as claims.json, discovered from result files (stdlib only, no subprocess, no dates typed in)."""
import json
import os
import re

QMD = os.path.join("store", "gnomon-trial", "QUESTIONS.md")


def cards(root):
    """R1-R8 card paths, as named in QUESTIONS.md."""
    md = open(os.path.join(root, QMD)).read()
    out = {}
    for n in range(1, 9):
        rel = "research/cards/R%d.md" % n
        if rel in md:
            out["R%d" % n] = rel if os.path.exists(os.path.join(root, rel)) else None
    return out


def claims(root):
    """One claim per result file that names a run_id."""
    out = []
    for sub in ("transfer/results", "runner/results"):
        base = os.path.join(root, sub)
        for d, _, fs in os.walk(base):
            for f in sorted(fs):
                if not f.endswith(".json"):
                    continue
                try:
                    data = json.load(open(os.path.join(d, f)))
                except (ValueError, OSError):
                    continue
                run = data.get("run_id") if isinstance(data, dict) else None
                if run is None:
                    continue
                stem = f[:-5]
                out.append({"id": "claim:" + stem, "text": stem.replace("-", " "),
                            "state": "supported",
                            "evidence": os.path.relpath(os.path.join(d, f), root),
                            "run_ids": [str(run)]})
    return out


def build(root):
    """Write store/gnomon-trial/claims.json and return the claim records."""
    out = claims(root)
    with open(os.path.join(root, "store", "gnomon-trial", "claims.json"), "w") as f:
        json.dump({"cards": cards(root), "claims": out}, f, indent=1, sort_keys=True)
    return out
