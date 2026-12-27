"""ITEM K551: export the trial record as claims.json. One claim per committed result file that
store/gnomon-trial/QUESTIONS.md names on a line for Q1-Q10, with the run_id that file records.
Files without a run_id are skipped, never given one. Standard library only; no subprocess.
Usage (repo root): python3 store/gnomon-trial/export.py"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUESTIONS = "store/gnomon-trial/QUESTIONS.md"
OUT = "store/gnomon-trial/claims.json"
QLINE = re.compile(r"\bQ(10|[1-9])\b")
RESULT = re.compile(r"[\w./-]*results/[\w./-]*\.json")


def build(root):
    claims, seen = [], set()
    with open(os.path.join(root, QUESTIONS)) as f:
        lines = f.read().splitlines()
    for line in lines:
        if not QLINE.search(line):
            continue
        for path in RESULT.findall(line):
            if path in seen or not os.path.isfile(os.path.join(root, path)):
                continue
            seen.add(path)
            try:
                with open(os.path.join(root, path)) as f:
                    run = json.load(f).get("run_id")
            except (ValueError, AttributeError):
                continue
            if run is None:
                continue
            claims.append({"claim": line.strip(), "run_id": str(run), "evidence_path": path})
    return claims


def main(root=ROOT):
    claims = build(root)
    with open(os.path.join(root, OUT), "w") as f:
        json.dump(claims, f, indent=1)
        f.write("\n")
    return claims


if __name__ == "__main__":
    main()
