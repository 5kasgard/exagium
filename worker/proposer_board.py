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


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for binomial proportion k/n at z sigma (default 95%)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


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

    Each design dict has keys: 'train' (bytes), 'infer' (bytes), 'valid' (bool),
    'beat_label_linear' (bool), and optionally 'calls' (int) and 'keep' (bool).
    Returns: {'proposals': total rows, 'unique': distinct keys, 'valid': valid unique designs,
              'beat_label_linear': unique designs that beat it,
              'calls_per_valid': calls of valid unique designs / valid count (0 if no valid),
              'first_20_keep': keep count in first 20 unique designs,
              'wilson_low': lower bound of valid count (95% CI),
              'wilson_high': upper bound of valid count (95% CI)}.
    """
    seen = {}
    for d in designs:
        key = design_key(d["train"], d["infer"])
        if key not in seen:
            seen[key] = d
    unique_designs = list(seen.values())
    valid_unique = [d for d in unique_designs if d["valid"]]
    beat_linear = [d for d in valid_unique if d["beat_label_linear"]]

    total_calls = sum(d.get("calls", 0) for d in valid_unique)
    valid_count = len(valid_unique)
    calls_per_valid = total_calls / valid_count if valid_count else 0.0

    first_20_keep = sum(1 for d in unique_designs[:20] if d.get("keep", False))

    low_p, high_p = _wilson(valid_count, len(unique_designs))
    wilson_low = round(low_p * len(unique_designs))
    wilson_high = round(high_p * len(unique_designs))

    return {
        "proposals": len(designs),
        "unique": len(unique_designs),
        "valid": valid_count,
        "beat_label_linear": len(beat_linear),
        "calls_per_valid": calls_per_valid,
        "first_20_keep": first_20_keep,
        "wilson_low": wilson_low,
        "wilson_high": wilson_high,
    }


def render_proposer_row(stats: dict) -> str:
    """Format board() stats as the README.md line-111 proposer row."""
    return (
        f"| [`runner/proposals/`](runner/proposals/) "
        f"| {stats['proposals']} "
        f"| {stats['valid']} ({stats['wilson_low']}-{stats['wilson_high']}) "
        f"| {stats['beat_label_linear']} "
        f"| {stats['calls_per_valid']:.1f} "
        f"| {stats['first_20_keep']} |"
    )
