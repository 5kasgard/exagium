"""Pure proposer-board counts with design dedupe by hash.
python3 -m unittest worker/test_worker.py
"""
import hashlib
import math


def design_key(train_bytes: bytes, infer_bytes: bytes) -> str:
    """Return sha256 hex of train_bytes and infer_bytes joined with a separator."""
    h = hashlib.sha256()
    h.update(train_bytes)
    h.update(b"|")
    h.update(infer_bytes)
    return h.hexdigest()


def board(designs: list[dict]) -> dict:
    """Deduplicate designs by design_key and return counts.

    Each design dict has keys: 'train' (bytes), 'infer' (bytes), 'valid' (bool), 'beat_label_linear' (bool).
    Returns: {'proposals': total rows, 'unique': distinct keys, 'valid': valid unique designs,
              'beat_label_linear': unique designs that beat it}.
    """
    seen = {}
    for d in designs:
        key = design_key(d["train"], d["infer"])
        if key not in seen:
            seen[key] = d
    unique_designs = list(seen.values())
    valid_unique = [d for d in unique_designs if d["valid"]]
    beat_linear = [d for d in valid_unique if d["beat_label_linear"]]
    return {
        "proposals": len(designs),
        "unique": len(unique_designs),
        "valid": len(valid_unique),
        "beat_label_linear": len(beat_linear),
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval (lo, hi) for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    d = 1 + z2 / n
    return (centre - half) / d, (centre + half) / d


def render_proposer_row(board: dict, meta: dict) -> str:
    """README proposer row from deduped board() counts.

    meta holds 'calls' (free calls made), 'keep' (valid count among the first 20) and 'date'.
    Proposals are the unique designs; the Wilson denominator is the valid/proposals pair.
    """
    n, v = board["unique"], board["valid"]
    lo, hi = wilson(v, n)
    rate = v / n if n else 0.0
    per_valid = meta["calls"] / v if v else 0.0
    return (
        "| [`runner/proposals/`](runner/proposals/) free proposer | running 24/7: "
        f"{n} proposals, {v} valid ({rate:.2f}, {lo:.2f}\u2013{hi:.2f}), "
        f"{board['beat_label_linear']} beat label-linear, {per_valid:.1f} free calls per valid; "
        f"first 20 \u2192 KEEP ({meta['keep']} valid) "
        f"(proposals branch `LEADERBOARD.md`, {meta['date']}) |"
    )
