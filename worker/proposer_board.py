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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; (0.0, 0.0) when n is 0."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def proposer_row(board_out: dict, calls: int, first20_keep: int) -> str:
    """Proposer row text rendered from board()'s return dict.

    The denominator is the unique-design count ('unique'), because the leaderboard
    counts duplicates; 'proposals' is shown as the raw row count only.
    board() returns no call count and no first-20 KEEP count, so the caller must
    supply them: calls-per-valid is calls divided by the valid unique count.
    """
    proposals = board_out["proposals"]
    unique = board_out["unique"]
    valid = board_out["valid"]
    beat = board_out["beat_label_linear"]
    share = valid / unique if unique else 0.0
    lo, hi = wilson(valid, unique)
    per_valid = calls / valid if valid else 0.0
    return (f"| {proposals} | {valid} ({share:.0%}) | [{lo:.2f}, {hi:.2f}] | {beat} "
            f"| {per_valid:.2f} | {first20_keep} |")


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
