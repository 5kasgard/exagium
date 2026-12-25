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
    """Wilson score interval for k successes out of n trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def render_proposer_row(board_out: dict, meta: dict) -> str:
    """Render the README proposer row from board() output and meta (calls, kept, date).

    N = unique (deduped) designs, V = valid among them; Wilson uses V successes out of N.
    """
    n = board_out["unique"]
    v = board_out["valid"]
    b = board_out["beat_label_linear"]
    rate = v / n if n else 0.0
    lo, hi = wilson(v, n)
    per_valid = f"{meta['calls'] / v:.1f}" if v else "n/a"
    return (f"| [`runner/proposals/`](runner/proposals/) free proposer | running 24/7: {n} proposals, "
            f"{v} valid ({rate:.2f}, Wilson {lo:.2f}–{hi:.2f}), {b} beat label-linear, "
            f"{per_valid} free calls per valid; first 20 → KEEP ({meta['kept']} valid) "
            f"(proposals branch `LEADERBOARD.md`, {meta['date']}) |")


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
