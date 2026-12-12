#!/usr/bin/env python3
"""Load Forge results into Gnomon claim format (dev data only)."""
import json, os, re, sys

RUN_ID = "44486290814"
OUT = "store/gnomon-trial/claims.jsonl"

FILES = {
    "transfer": "transfer/results/2026-11-18/main/decision.json",
    "p2_sat": "runner/results/2026-11-18/ci/dev-sat.json",
    "p3_text": "runner/results/2026-11-19-p3-step1/ci/dev-text.json",
    "p3_optdigits": "runner/results/2026-11-19-p3-step1/ci/dev-optdigits.json",
    "p3_adult": "runner/results/2026-11-19-p3-step1/ci/dev-adult.json",
}

def add(claims, text, evidence, state="supported"):
    claims.append({"id": f"claim-{len(claims)}", "text": text,
                   "evidence_file": evidence, "run_id": RUN_ID, "state": state})

def main():
    claims = []

    # Transfer step 1
    tr = FILES["transfer"]
    if os.path.exists(tr):
        with open(tr) as f:
            for flip in json.load(f).get("flips", []):
                add(claims, f"Flip for pair {flip.get('pair')} on {flip.get('measure')}", tr)

    # Runner P2
    p2 = FILES["p2_sat"]
    if os.path.exists(p2):
        with open(p2) as f:
            for k, v in json.load(f).get("candidates", {}).items():
                add(claims, f"SAT candidate {k} mean={v.get('mean')}", p2)

    # Runner P3 step 1
    for task, path in [("text", FILES["p3_text"]), ("optdigits", FILES["p3_optdigits"]), ("adult", FILES["p3_adult"])]:
        if os.path.exists(path):
            with open(path) as f:
                for k, v in json.load(f).get("candidates", {}).items():
                    add(claims, f"P3 {task} candidate {k} mean={v.get('mean')}", path)

    # Research cards R1-R8
    for i in range(1, 9):
        path = f"research/cards/R{i}.md"
        if os.path.exists(path):
            with open(path) as f:
                content = f.read()
            for section, count in re.findall(r"^## ([A-Za-z ]+) \((\d+)\)", content, re.M):
                add(claims, f"R{i} section '{section}' has {count} items", path)
        else:
            add(claims, f"Research card R{i} is missing", path, state="missing")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for c in claims:
            f.write(json.dumps(c) + "\n")

if __name__ == "__main__":
    main()
