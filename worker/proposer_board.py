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


def readme_proposer_row(board: dict) -> str:
    """Return README proposer table row text from board counts.

    Expects board dict with keys: proposals, unique, valid, beat_label_linear,
    free_calls_per_valid, first_20_keep.
    """
    proposals = board["proposals"]
    unique = board["unique"]
    valid = board["valid"]
    beat_linear = board["beat_label_linear"]
    free_calls = board.get("free_calls_per_valid", "N/A")
    first_20 = board.get("first_20_keep", "N/A")

    # Valid rate with Wilson 95% interval
    if unique > 0:
        rate = valid / unique
        z = 1.96  # 95% confidence
        denom = 1 + z**2 / unique
        centre = (rate + z**2 / (2 * unique)) / denom
        half = z * (rate * (1 - rate) / unique + z**2 / (4 * unique**2))**0.5 / denom
        wilson_low = centre - half
        wilson_high = centre + half
        wilson_str = f"{rate*100:.1f}% ({wilson_low*100:.1f}–{wilson_high*100:.1f}%)"
    else:
        wilson_str = "N/A"

    return (f"| {proposals} proposals | {unique} unique | {valid} valid | "
            f"{wilson_str} | {beat_linear} beat label-linear | "
            f"{free_calls} | {first_20} |")
