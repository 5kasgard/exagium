"""Workflow security gate: zizmor (a static auditor for GitHub Actions) on every workflow, compared with a baseline.

Why a deterministic tool and not a model (2026-12-12, S1-F015 follow-up): on real code a security-specialised scanner
scored 73.0 F3 against 51.7 for the best general LLM (RealVuln, arXiv 2604.13764), and about half of LLM-only findings
appeared in just 1 of 5 identical scans (Snyk VulnBench JS 1.0, 2026-06-29). A gate has to give the same answer twice.

python3 -I tests/workflow_audit.py ZIZMOR_JSON BASELINE_JSON        # exit 1 on a finding the baseline does not have
python3 -I tests/workflow_audit.py ZIZMOR_JSON BASELINE_JSON --write # record the current findings as the baseline

The baseline counts findings per (workflow file, rule, severity), so line moves do not fail the gate; a new kind of
finding in a file, or more of one, does. Shrinking the baseline is how existing findings get fixed.
"""
import collections, json, sys


def counts(findings):
    c = collections.Counter()
    for f in findings:
        for loc in f.get("locations") or []:
            key = (loc.get("symbolic") or {}).get("key", {}).get("Local", {})
            path = key.get("verbatim_path") or key.get("given_path") or str(key)
            c[f"{path}|{f['ident']}|{f['determinations']['severity']}"] += 1
            break
    return c


def main(a):
    now = counts(json.load(open(a[0])))
    if "--write" in a:
        json.dump(dict(sorted(now.items())), open(a[1], "w"), indent=1)
        print(f"baseline written: {sum(now.values())} findings in {len(now)} groups")
        return 0
    base = collections.Counter(json.load(open(a[1])))
    new = {k: (base.get(k, 0), n) for k, n in now.items() if n > base.get(k, 0)}
    for k, (was, n) in sorted(new.items()):
        print(f"NEW: {k}: {n} (baseline {was})")
    fixed = sum((base - now).values())
    print(f"{sum(now.values())} findings, {len(new)} groups above the baseline, {fixed} fixed since it (shrink it with --write)")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
