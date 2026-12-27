"""K542: export the trial record as claims.json, found by walking the result folders.
Usage (repo root): python3 store/gnomon-trial/export.py
Standard library only; no subprocess; no dates typed in here."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CLAIM = re.compile(r"^CLAIM (\S+): (.+)$", re.M)


def build(root):
    """One record per claim in a card that QUESTIONS.md names, with the first result file that names it."""
    with open(os.path.join(root, "store/gnomon-trial/QUESTIONS.md")) as f:
        names = sorted(set(re.findall(r"research/cards/R\d+\.md", f.read())))
    found = {}
    for p in names:
        if os.path.exists(os.path.join(root, p)):
            with open(os.path.join(root, p)) as f:
                for cid, text in CLAIM.findall(f.read()):
                    found.setdefault(cid, {"id": cid, "text": text.strip(), "state": "supported",
                                           "evidence": None, "run_ids": []})
    for base in ("transfer/results", "runner/results"):
        for dp, dn, fn in os.walk(os.path.join(root, base)):
            dn.sort()
            for name in sorted(fn):
                p = os.path.join(dp, name)
                try:
                    with open(p) as f:
                        d = json.load(f)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                for cid in d.get("claims", []):
                    if cid in found:
                        rec = found[cid]
                        rec["evidence"] = rec["evidence"] or os.path.relpath(p, root).replace(os.sep, "/")
                        if d.get("run_id") is not None and str(d["run_id"]) not in rec["run_ids"]:
                            rec["run_ids"].append(str(d["run_id"]))
    return [found[k] for k in sorted(found) if found[k]["evidence"]]


def main():
    with open(os.path.join(HERE, "claims.json"), "w") as f:
        f.write(json.dumps(build(REPO), indent=1) + "\n")


if __name__ == "__main__":
    main()
