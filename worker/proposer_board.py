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


def render_proposer_row(board: dict) -> str:
    """Render the proposer board row for README.md line 111 format."""
    from runner.proposals.judge import wilson
    proposals = board["proposals"]
    unique = board["unique"]
    valid = board["valid"]
    beat = board["beat_label_linear"]
    # Wilson interval for valid/unique (deduped board)
    if unique > 0:
        lo, hi = wilson(valid, unique, 1.96)
        wilson_str = f"{valid} ({lo:.0%}-{hi:.0%})"
    else:
        wilson_str = "0 (0%-0%)"
    # calls per valid and first-20 KEEP count not tracked in board; use 0
    calls_per_valid = 0.0
    keep_count = 0
    return f"| [`runner/proposals/`](runner/proposals/) | {proposals} | {wilson_str} | {beat} | {calls_per_valid:.1f} | {keep_count} |"
