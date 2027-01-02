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


def sync_proposer_row(readme_text: str, row: str) -> str:
    """Replace the README line that starts with the proposer row; all other lines stay byte-identical.

    Raises ValueError when no such line exists.
    """
    lines = readme_text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("| [`runner/proposals/`]"):
            lines[i] = row
            return "\n".join(lines)
    raise ValueError("README has no line starting with '| [`runner/proposals/`]'")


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


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for binomial proportion (95% CI by default)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def proposer_row(board_out: dict) -> str:
    """Return the proposer row for README.md from board() output.

    Six cells: proposals, valid with rate and Wilson CI, beat_label_linear,
    calls per valid, first-20 KEEP count.
    """
    proposals = board_out["proposals"]
    unique = board_out["unique"]
    valid = board_out["valid"]
    beat = board_out["beat_label_linear"]

    if unique > 0:
        rate = valid / unique
        low, high = _wilson(valid, unique)
        valid_cell = f"{valid} ({rate:.1%} [{low:.1%}, {high:.1%}])"
    else:
        valid_cell = "0 (0.0% [0.0%, 0.0%])"

    calls_per_valid = proposals / valid if valid > 0 else 0.0
    first_20_keep = min(valid, 20)

    return f"| [`runner/proposals/`](runner/proposals/) | {proposals} | {valid_cell} | {beat} | {calls_per_valid:.1f} | {first_20_keep} |"
