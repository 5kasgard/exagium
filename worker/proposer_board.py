"""Pure proposer-board counts with design dedupe by hash.
python3 -m unittest worker/test_worker.py
"""
import hashlib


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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (z=1.96 gives 95%) for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * (p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5 / denom
    return centre - half, centre + half


def proposer_row(board_out: dict) -> str:
    """Render the proposer row of the README table from board()'s return dict.

    The denominator is the unique-design count, because the leaderboard counts
    duplicates: the share and Wilson interval are over `unique`, not `proposals`.
    Columns: proposals, valid (share of unique), Wilson 95% interval, beat label-linear.
    Not yet included: calls per valid and first-20 KEEP count (board() does not return them).
    """
    proposals = board_out["proposals"]
    unique = board_out["unique"]
    valid = board_out["valid"]
    beat = board_out["beat_label_linear"]
    share = valid / unique if unique else 0.0
    lo, hi = wilson(valid, unique)
    return f"| proposer | {proposals} | {valid} ({share:.0%}) | {lo:.0%}–{hi:.0%} | {beat} |"
