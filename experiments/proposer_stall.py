"""Measure whether the proposer's last 1,000 proposals show chance, validity collapse, or neither/both,
on the judge.py counts (front entry or beating the fixed bar)."""
import json, re, sys

PLAN = ("Measure whether the proposer's last 1,000 proposals show chance, validity collapse, or neither/both, "
        "on the judge.py counts. A proposal 'hits' if it enters the accuracy-cost front of its task or beats "
        "the fixed bar (judge.py's beats_bar). Split the last 1,000 scored proposals (by run-id order) into "
        "consecutive blocks of 500. For each block compute n (proposals), valid (count of valid), and hits "
        "(proposals on the front or beating the bar). If the first block has hits ≈ 0 and valid ≈ 0, the "
        "proposer has collapsed (validity collapse). If the first block has hits ≈ 0 but valid > 0, the proposer "
        "is generating valid proposals that never hit (chance). If both blocks have hits > 0, neither collapse "
        "nor chance. The rule will compare the two blocks' hit rates and valid rates to classify.")


def _sort_key(r):
    name = str(r.get("name") or "")
    m = re.match(r"^prop-(\d+)-(\d+)$", name)
    return (1, int(m.group(1)), int(m.group(2)), name) if m else (0, 0, 0, name)


def blocks(results, size=500):
    """Split results in run-id order into consecutive blocks of `size`.
    Returns list of dicts with keys: n (block size), valid (count of valid), hits (count on front or beating bar)."""
    ordered = sorted(results, key=_sort_key)
    out = []
    for i in range(0, len(ordered), size):
        block = ordered[i:i + size]
        n = len(block)
        valid = sum(1 for r in block if r.get("valid"))
        hits = sum(1 for r in block if r.get("name") in r.get("_front", set()) or r.get("beats_bar"))
        out.append({"n": n, "valid": valid, "hits": hits})
    if not out:
        return [{"n": 0, "valid": 0, "hits": 0}]
    return out


def run():
    """Load results and return proposals count and blocks. Currently returns empty blocks."""
    return {"proposals": 0, "blocks": blocks([])}


def rule(r):
    """Stub rule returning invalid."""
    return {"verdict": "invalid", "why": "stub"}
