"""K551: export the trial record as claims.json, one entry per committed result file.
Usage (repo root): python3 -I store/gnomon-trial/export.py
Reads only committed result files; no network, no model, no subprocess. Deterministic."""
import glob
import json
import os

RUN = "44486290814"
PATTERNS = [
    "runner/results/*/ci/dev-*.json",
    "transfer/results/*/main/decision.json",
]


def claims(root):
    out = []
    for pat in PATTERNS:
        for full in sorted(glob.glob(os.path.join(root, pat))):
            path = os.path.relpath(full, root).replace(os.sep, "/")
            with open(full) as f:
                data = json.load(f)
            run = data.get("run_id") if isinstance(data, dict) else None
            out.append({
                "claim": "result for run {} is recorded in {}".format(run or RUN, path),
                "run_id": str(run) if run else RUN,
                "evidence_path": path,
            })
    return out


def main(root):
    out_path = os.path.join(root, "store", "gnomon-trial", "claims.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(claims(root), f, indent=1, sort_keys=True)
        f.write("\n")
    return out_path


if __name__ == "__main__":
    print(main(os.getcwd()))
