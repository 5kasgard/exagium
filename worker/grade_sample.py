"""Blind sampling and Cohen's kappa for the 30-claim grade check (queue K185)."""
from collections import Counter
import random


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length label lists."""
    if not a or not b:
        raise ValueError("empty label list")
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def blind_sample(claims, k, seed):
    """Pick k claims without grade fields, reproducibly by seed."""
    if k > len(claims):
        raise ValueError("k larger than the claim pool")
    if k < 0:
        raise ValueError("k must be non-negative")
    picked = random.Random(seed).sample(claims, k)
    return [{"id": c.get("id"), "text": c.get("text", "")} for c in picked]


def reveal(sample_ids, grades):
    """Map the grades the model gave back onto the sampled ids."""
    if isinstance(grades, dict):
        return {sid: grades[sid] for sid in sample_ids if sid in grades}
    if len(sample_ids) != len(grades):
        raise ValueError("one grade per sample id required")
    return dict(zip(sample_ids, grades))
